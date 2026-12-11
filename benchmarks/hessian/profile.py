"""Attribute the device time of one profiled HVP to phases and operator categories.

`analyze_trace` reads a Chrome trace written by `torch.profiler` and assigns
every CUDA kernel, memcpy and memset event one phase and one category, so the
categories sum to the total device time. Rules, in order:

1. CUDA memset and memcpy events are `memset` and `copy/cat/layout`.
2. A kernel is matched to its launching CPU event by trace correlation id,
   then to that event's innermost autograd-node ancestor. Nodes named after an
   operator (convolution, norm, GELU and so on) decide the category.
3. A generic double-backward node (`MulBackward`, `SumBackward`, ...) inherits
   the category of the operation that created it, found by creating thread and
   autograd sequence number. Sequence counters are per thread and can overlap,
   so logical thread ids are mapped to OS thread ids from unambiguous typed
   creator/backward matches, and an ambiguous match is left generic. The last
   matching creator wins, because no-grad calls can expose the same counter.
   Operations inside the second backward do not create entries. This assigns
   a decomposed LayerNorm second derivative to LayerNorm instead of `mul`.
4. In the forward pass the innermost `hvp_op::` scope decides for RMSNorm and
   RoPE; otherwise the ATen operator name does. The `hvp_op::attention` scope
   marks attention without its projections. Unscoped `linear`, `mm` and `bmm`
   are GEMM.
5. Otherwise the kernel name decides, with the same name rules. The Triton
   kernels of `bob` and `ops` are always assigned by name. Unrecognized kernels
   are `other`. The summary keeps the top kernel names of `other` and
   of the generic elementwise, reduction and layout categories.

Phases come from the `hvp_phase::` ranges of the pruned harness. For the
upstream harness the vendored `Tensor.backward` calls are labelled first and
second backward, and device time outside them is assigned by launch time.
`*BackwardBackward*` nodes are always second backward. The forward-over-reverse
harnesses have no separable phases and report one `transformed HVP` phase.

Each category also gets two Amdahl bounds on the whole-HVP speedup from
removing it: one from its share of summed device time, which assumes the device
work is serial, and one from its share of profiled wall time, which also
assumes that saved device time shortens wall time equally.
"""

import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity

from benchmarks.harness import sync_device


# ATen operation -> the autograd node it creates. composite operations such as
# reshape and contiguous are absent because an inner operation creates their node
CREATORS = {
    "mul": ("MulBackward",),
    "add": ("AddBackward",),
    "sub": ("SubBackward",),
    "div": ("DivBackward",),
    "pow": ("PowBackward",),
    "neg": ("NegBackward",),
    "exp": ("ExpBackward",),
    "tanh": ("TanhBackward",),
    "sigmoid": ("SigmoidBackward",),
    "rsqrt": ("RsqrtBackward",),
    "sqrt": ("SqrtBackward",),
    "sum": ("SumBackward",),
    "mean": ("MeanBackward",),
    "clone": ("CloneBackward",),
    "_to_copy": ("ToCopyBackward",),
    "copy_": ("CopyBackwards",),
    "view": ("ViewBackward",),
    "_unsafe_view": ("UnsafeViewBackward",),
    "_reshape_alias": ("ReshapeAliasBackward",),
    "transpose": ("TransposeBackward",),
    "t": ("TBackward",),
    "permute": ("PermuteBackward",),
    "expand": ("ExpandBackward",),
    "slice": ("SliceBackward",),
    "select": ("SelectBackward",),
    "index": ("IndexBackward",),
    "index_select": ("IndexSelectBackward",),
    "cat": ("CatBackward",),
    "split": ("SplitBackward",),
    "split_with_sizes": ("SplitWithSizesBackward",),
    "unfold": ("UnfoldBackward",),
    "repeat": ("RepeatBackward",),
    "squeeze": ("SqueezeBackward",),
    "unsqueeze": ("UnsqueezeBackward",),
    "as_strided": ("AsStridedBackward",),
    "mm": ("MmBackward",),
    "bmm": ("BmmBackward",),
    "addmm": ("AddmmBackward",),
    "silu": ("SiluBackward",),
    "gelu": ("GeluBackward",),
    "gelu_backward": ("GeluBackwardBackward",),
    "_softmax": ("SoftmaxBackward",),
    "_log_softmax": ("LogSoftmaxBackward",),
    "_softmax_backward_data": ("SoftmaxBackwardDataBackward",),
    "_log_softmax_backward_data": ("LogSoftmaxBackwardDataBackward",),
    "native_layer_norm": ("NativeLayerNormBackward",),
    "native_layer_norm_backward": ("NativeLayerNormBackwardBackward",),
    "embedding": ("EmbeddingBackward",),
    "nll_loss_forward": ("NllLossBackward",),
    "nll_loss_backward": ("NllLossBackwardBackward",),
}
# operations whose creator/backward match identifies a thread on its own
THREAD_ANCHORS = (
    "embedding",
    "mm",
    "bmm",
    "addmm",
    "silu",
    "sigmoid",
    "gelu",
    "native_layer_norm",
    "_softmax",
    "_log_softmax",
    "nll_loss_forward",
)


def creates_node(operation, node):
    """Whether the CPU event `operation` creates the autograd node named `node`."""
    if operation.startswith("aten::"):
        name = operation.split("::", 1)[1]
        return any(
            node == prefix
            or (node.startswith(prefix) and node[len(prefix) :].isdigit())
            for prefix in CREATORS.get(name, ())
        )
    return node == operation + "Backward"


def category(name):
    """Operator category of an event, kernel or autograd-node name."""
    s = name.lower()
    if "memset" in s:
        return "memset"
    if any(
        x in s
        for x in (
            "memcpy",
            "copy",
            "clone",
            "contiguous",
            "cat",
            "transpose",
            "permute",
            "reshape",
            "view",
            "asstrided",
            "slice",
            "expand",
            "split",
            "unfold",
        )
    ):
        return "copy/cat/layout"
    if any(
        x in s
        for x in (
            "flash",
            "bob",
            "_row_kernel",
            "_col_kernel",
            "_row_pass_kernel",
            "_col_pass_kernel",
            "_prepare_",
            "_attn_",
        )
    ):
        return "attention"
    if any(x in s for x in ("layernorm", "layer_norm")):
        return "LayerNorm"
    if any(x in s for x in ("rmsnorm", "_rms_first_kernel", "_rms_second_kernel")):
        return "RMSNorm"
    if "gelu" in s:
        return "GELU"
    if any(x in s for x in ("silu", "swiglu")):
        return "SiLU/SwiGLU"
    if any(
        x in s
        for x in ("softmax", "cross_entropy", "crossentropy", "nllloss", "nll_loss")
    ):
        return "softmax/cross-entropy"
    if "embedding" in s:
        return "embedding"
    if any(x in s for x in ("batchnorm", "batch_norm")):
        return "BatchNorm"
    if any(
        x in s for x in ("convolution", "conv2d", "conv_backward", "cudnn", "winograd")
    ):
        return "conv"
    if any(x in s for x in ("relu", "threshold")):
        return "ReLU/threshold"
    if "rope" in s or "rotary" in s:
        return "RoPE elementwise"
    if any(
        x in s
        for x in (
            "gemm",
            "gemv",
            "matmul",
            "bmm",
            "addmm",
            "mmbackward",
            "aten::mm",
            "aten::linear",
            "sgemm",
            "hgemm",
        )
    ):
        return "GEMM"
    if any(
        x in s
        for x in (
            "reduce",
            "reduction",
            "aten::sum",
            "sumbackward",
            "aten::mean",
            "meanbackward",
            "aten::norm",
        )
    ):
        return "reduction"
    if any(
        x in s
        for x in (
            "elementwise",
            "vectorized",
            "addbackward",
            "mulbackward",
            "subbackward",
            "divbackward",
            "powbackward",
            "negbackward",
            "rsqrtbackward",
            "expbackward",
            "tanhbackward",
            "aten::add",
            "aten::mul",
            "aten::sub",
            "aten::div",
            "aten::pow",
            "aten::neg",
            "aten::rsqrt",
            "aten::eq",
            "aten::where",
            "aten::fill",
            "aten::zero",
            "aten::triu",
        )
    ):
        return "other elementwise"
    return "other"


def analyze_trace(path, functional=False):
    """Device time per phase and category for one Chrome trace.

    `functional` assigns every kernel to the `transformed HVP` phase. Times are
    milliseconds of summed kernel duration. The module docstring lists the rules.
    """
    trace = json.loads(Path(path).read_text())["traceEvents"]
    cpu = [
        e
        for e in trace
        if e.get("ph") == "X"
        and e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset")
    ]
    device = [
        e
        for e in trace
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]
    # per thread, a stack sweep over time-sorted events gives each event its ancestors
    threads = defaultdict(list)
    for e in cpu:
        threads[e["tid"]].append(e)
    ancestors, correlation = {}, {}
    sequence = {}
    for events in threads.values():
        events.sort(key=lambda e: (e["ts"], -e.get("dur", 0)))
        stack = []
        for e in events:
            while stack and e["ts"] >= stack[-1]["ts"] + stack[-1].get("dur", 0):
                stack.pop()
            ancestors[id(e)] = stack.copy()
            if "correlation" in e.get("args", {}):
                correlation[e["args"]["correlation"]] = e
            stack.append(e)
    backward_nodes = [
        e
        for e in cpu
        if "Backward" in e["name"]
        and "autograd::engine" not in e["name"]
        and e.get("args", {}).get("Sequence number", -1) >= 0
    ]
    creators = defaultdict(list)
    for e in cpu:
        seq = e.get("args", {}).get("Sequence number", -1)
        if seq < 0 or "Backward" in e["name"]:
            continue
        # only the forward and first backward build the graph the second
        # backward differentiates; operations inside it create nothing to inherit
        if any(a["name"] == "hvp_phase::second_backward" for a in ancestors[id(e)]):
            continue
        if (
            e["name"].startswith("aten::")
            and e["name"].split("::", 1)[1] not in CREATORS
        ):
            continue
        creators[seq].append(e)
    votes = defaultdict(lambda: defaultdict(int))
    anchor_votes = defaultdict(lambda: defaultdict(int))
    for node in backward_nodes:
        seq = node["args"]["Sequence number"]
        fwd = node["args"].get("Fwd thread id", 0)
        if not fwd:
            continue
        matches = [
            e
            for e in creators[seq]
            if e["ts"] < node["ts"] and creates_node(e["name"], node["name"])
        ]
        tids = {e["tid"] for e in matches}
        if len(tids) == 1:
            tid = next(iter(tids))
            votes[tid][fwd] += 1
            if any(e["name"].removeprefix("aten::") in THREAD_ANCHORS for e in matches):
                anchor_votes[tid][fwd] += 1
    thread_ids = {}
    for tid, counts in anchor_votes.items():
        # a thread whose matches disagree stays unmapped
        if len(counts) == 1:
            thread_ids[tid] = next(iter(counts))
    node_types = defaultdict(set)
    for e in backward_nodes:
        node_types[e["args"].get("Fwd thread id", 0), e["args"]["Sequence number"]].add(
            e["name"]
        )

    def semantic(e):
        chain = ancestors.get(id(e), []) + [e]
        # this scope holds attention without its projections, so it also
        # decides for the Bmm and Softmax backward nodes created inside it
        if any(a["name"] == "hvp_op::attention" for a in chain):
            return "attention", "explicit attention scope"
        for a in reversed(chain):
            n = a["name"]
            if "Backward" in n and "autograd::engine" not in n:
                direct = category(n)
                seq = a.get("args", {}).get("Sequence number", -1)
                key = a.get("args", {}).get("Fwd thread id", 0), seq
                if sequence.get(key) == "attention":
                    return "attention", "attention autograd thread/sequence"
                # a node named after an operator keeps its own category: some
                # non-differentiable ATen calls expose the current sequence
                # counter without creating a node and would relabel it
                if direct not in (
                    "other",
                    "other elementwise",
                    "reduction",
                    "copy/cat/layout",
                ):
                    return direct, "autograd node"
                key = a.get("args", {}).get("Fwd thread id", 0), seq
                if key in sequence:
                    return sequence[key], "autograd thread/sequence"
                if direct != "other":
                    return direct, "autograd node"
        # a projection or convolution inside an hvp_op scope keeps its own
        # category; generic elementwise, reduction and layout operations take
        # the scope's
        for a in reversed(chain):
            if a.get("cat") == "cpu_op":
                c = category(a["name"])
                if c not in (
                    "other",
                    "other elementwise",
                    "reduction",
                    "copy/cat/layout",
                ):
                    return c, "specific ATen ancestor"
        for a in reversed(chain):
            if a["name"].startswith("hvp_op::"):
                return a["name"].split("::", 1)[1], "explicit scope"
        for a in reversed(chain):
            if a.get("cat") == "cpu_op":
                c = category(a["name"])
                if c != "other":
                    return c, "ATen ancestor"
        return "other", "kernel fallback"

    # sequence numbers connect a node to its creator on the creating thread.
    # the last matching creator wins over earlier no-grad operations that
    # expose the same counter without creating a node
    for e in sorted(cpu, key=lambda e: (e["ts"], -e.get("dur", 0))):
        seq = e.get("args", {}).get("Sequence number")
        if seq is None or seq < 0 or "Backward" in e["name"]:
            continue
        tid = thread_ids.get(e["tid"])
        key = tid, seq
        if not any(creates_node(e["name"], name) for name in node_types.get(key, ())):
            continue
        if any(a["name"] == "hvp_phase::second_backward" for a in ancestors[id(e)]):
            continue
        c, _ = semantic(e)
        if c == "other":
            c = category(e["name"])
        if c != "other":
            sequence[key] = c
    markers = sorted(
        [e for e in cpu if e["name"].startswith("hvp_phase::")], key=lambda e: e["ts"]
    )
    second_starts = [
        e["ts"] for e in markers if e["name"] == "hvp_phase::second_backward"
    ]
    first_starts = [
        e["ts"] for e in markers if e["name"] == "hvp_phase::first_backward"
    ]
    groups = defaultdict(lambda: dict(device_ms=0.0, kernel_count=0))
    other = defaultdict(lambda: dict(device_ms=0.0, kernel_count=0))
    generic = defaultdict(lambda: dict(device_ms=0.0, kernel_count=0))
    nonattention = defaultdict(lambda: dict(device_ms=0.0, kernel_count=0))
    sources = defaultdict(int)
    for e in device:
        launch = correlation.get(e.get("args", {}).get("correlation"))
        phase = "forward"
        c, source = "other", "unmatched kernel"
        if functional:
            phase = "transformed HVP"
        if launch:
            chain = ancestors[id(launch)] + [launch]
            if not functional:
                for a in reversed(chain):
                    if a["name"].startswith("hvp_phase::"):
                        phase = a["name"].split("::", 1)[1]
                        break
                else:
                    ts = launch["ts"]
                    if second_starts and ts >= second_starts[0]:
                        phase = "second_backward"
                    elif first_starts and ts >= first_starts[0]:
                        phase = "first_backward"
                if any("BackwardBackward" in a["name"] for a in chain):
                    phase = "second_backward"
            c, source = semantic(launch)
        # memory operations keep their own category, whatever launched them
        if e.get("cat") == "gpu_memset":
            c, source = "memset", "CUDA activity"
        elif e.get("cat") == "gpu_memcpy":
            c, source = "copy/cat/layout", "CUDA activity"
        elif c == "other":
            c, source = category(e["name"]), "kernel name"
        if category(e["name"]) == "attention":
            c, source = "attention", "attention kernel name"
        if any(
            n in e["name"]
            for n in (
                "_rms_first_kernel",
                "_rms_second_kernel",
                "_swiglu_first_kernel",
                "_swiglu_second_kernel",
                "_rotary_kernel",
            )
        ):
            c, source = category(e["name"]), "known transformer kernel name"
        ms = e["dur"] / 1000
        groups[phase, c]["device_ms"] += ms
        groups[phase, c]["kernel_count"] += 1
        sources[source] += 1
        if c != "attention":
            nonattention[c, e["name"]]["device_ms"] += ms
            nonattention[c, e["name"]]["kernel_count"] += 1
        if c == "other":
            other[e["name"]]["device_ms"] += ms
            other[e["name"]]["kernel_count"] += 1
        if c in ("other elementwise", "reduction", "copy/cat/layout"):
            generic[c, e["name"]]["device_ms"] += ms
            generic[c, e["name"]]["kernel_count"] += 1
    total = sum(e["dur"] / 1000 for e in device)
    rows = []
    for (phase, c), values in sorted(
        groups.items(), key=lambda kv: -kv[1]["device_ms"]
    ):
        f = values["device_ms"] / total if total else 0
        rows.append(
            dict(
                phase=phase,
                category=c,
                **values,
                percent_device=100 * f,
                amdahl_device_bound=None if f >= 1 else 1 / (1 - f),
            )
        )
    return dict(
        categories=rows,
        total_device_ms=total,
        kernel_count=len(device),
        nonattention_top=[
            dict(category=c, kernel=n, **v, percent_device=100 * v["device_ms"] / total)
            for (c, n), v in sorted(
                nonattention.items(), key=lambda kv: -kv[1]["device_ms"]
            )[:20]
        ],
        other_top=[
            dict(kernel=n, **v)
            for n, v in sorted(other.items(), key=lambda kv: -kv[1]["device_ms"])[:30]
        ],
        generic_top=[
            dict(category=c, kernel=n, **v)
            for (c, n), v in sorted(
                generic.items(), key=lambda kv: -kv[1]["device_ms"]
            )[:30]
        ],
        attribution_counts=dict(sources),
        trace_sequence_categories=len(sequence),
        creator_thread_ids=thread_ids,
        creator_thread_votes={tid: dict(v) for tid, v in votes.items()},
        creator_thread_anchor_votes={tid: dict(v) for tid, v in anchor_votes.items()},
        unmatched_creator_threads=[tid for tid in threads if tid not in thread_ids],
    )


def profile_call(call, device, json_path, backend, harness, full):
    """Profile one `call()` and return its attributed summary as row fields.

    The Chrome trace is written next to `json_path`. Memory is the sum of
    positive device allocations per phase, which is not the phase's peak.
    """
    functional = harness in ("fwd_over_rev", "compiled")
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    sync_device(device)
    start = time.perf_counter()
    with torch.profiler.profile(
        activities=activities, profile_memory=True, record_shapes=False
    ) as prof:
        output = call()
        sync_device(device)
    wall_ms = (time.perf_counter() - start) * 1000
    del output
    routine = "full" if full else "blockwise"
    trace = json_path.with_name(
        f"{json_path.stem}.{backend}.{harness}.{routine}.trace.json"
    )
    trace.parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(trace))
    summary = analyze_trace(trace, functional)
    # profiler startup and trace collection inflate the measured wall time, so
    # the HVP wall time is the hvp_upstream range if present, otherwise the span
    # of the CPU events
    spans = [e for e in prof.events() if e.name == "hvp_upstream"]
    if spans:
        hvp_wall_ms = sum(e.cpu_time_total for e in spans) / 1000
    else:
        events = [
            e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CPU
        ]
        hvp_wall_ms = (
            max(e.time_range.end for e in events)
            - min(e.time_range.start for e in events)
        ) / 1000
    memory = defaultdict(int)
    first_starts = [
        e.time_range.start
        for e in prof.events()
        if e.name == "hvp_phase::first_backward"
    ]
    second_starts = [
        e.time_range.start
        for e in prof.events()
        if e.name == "hvp_phase::second_backward"
    ]
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CPU:
            continue
        a = e
        phase = "forward"
        while a:
            if a.name.startswith("hvp_phase::"):
                phase = a.name.split("::", 1)[1]
                break
            a = a.cpu_parent
        else:
            if second_starts and e.time_range.start >= min(second_starts):
                phase = "second_backward"
            elif first_starts and e.time_range.start >= min(first_starts):
                phase = "first_backward"
        if functional:
            phase = "transformed HVP"
        memory[phase] += max(0, e.self_device_memory_usage)
    for row in summary["categories"]:
        fraction = row["device_ms"] / hvp_wall_ms if hvp_wall_ms else 0
        row["amdahl_wall_bound"] = None if fraction >= 1 else 1 / (1 - fraction)
    return dict(
        profile=summary,
        profile_wall_ms=hvp_wall_ms,
        profiler_inclusive_wall_ms=wall_ms,
        host_launch_gap_ms=hvp_wall_ms - summary["total_device_ms"],
        positive_allocated_bytes_per_phase=dict(memory),
        trace_file=str(trace),
        memory_note="positive self device allocations, not phase peak; unscoped allocations use backward-call boundaries",
    )
