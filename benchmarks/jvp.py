r"""Attention JVP benchmark: correctness against FP64, then paired timing.

Every backend computes $(O, \dot O)$ for the same causal BF16 inputs:

- `bob`: `bob.sdpa_jvp`, one Triton launch.
- `scm`: the preserved Flash-JVP baseline (`baselines/hvp_baselines/jvp_attention.py`,
  arXiv 2410.11081) through its dual-tensor entry point. Its tile is a module
  global (BLOCK_M = BLOCK_N = `MIN_SEQUENCE_LENGTH`, stages
  `NUM_STAGES_OPTIONS[0]`, warps fixed at 4), so the benchmark sweeps blocks
  {32, 64, 128} x stages {2, 3, 4} per shape and times the fastest.
- `math`: forward-mode AD through materialized attention in the input dtype.
- `flash_fwd`: the aten FlashAttention forward. It computes no tangent, so it
  gives the cost of the forward alone.

Correctness: each backend's output on the first batch element and first two heads
is compared with forward-mode AD in FP64 on that slice; nonfinite values are
counted first. `bob` must pass `err <= max(1.5 * err_math, unit)`, or
the run exits 1; a baseline that fails is reported and not timed.

Timing: CUDA events per call, backends rotated every sample, after each
backend's warmup.
The first call of each backend is reported separately as cold time; it includes
Triton compilation and autotuning unless the Triton cache is warm.

    python -m benchmarks.jvp --shapes gpt2 150m-1k --iters 40 --json runs/jvp.json
"""

import argparse
import functools
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.autograd.forward_ad as fwAD
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from bob import sdpa_jvp
from benchmarks import harness
from benchmarks.attention import attention_reference

ROOT = Path(__file__).resolve().parents[1]

# batch, heads, length, head dim; all causal MHA
SHAPES = {
    "gpt2": (12, 12, 1024, 64),       # Zhang et al.'s GPT-2 124M micro-batch
    "d128": (4, 16, 2048, 128),
    "45m-1k": (32, 8, 1024, 64),      # FlashBoB-2 Gauss-Newton shapes
    "150m-1k": (32, 12, 1024, 64),
    "150m-8k": (4, 12, 8192, 64),
}
UNIT = {torch.bfloat16: 2.0 ** -8, torch.float16: 2.0 ** -11}


def scm_module():
    root = str(ROOT / "benchmarks" / "baselines")
    sys.path.insert(0, root)
    try:
        from hvp_baselines import jvp_attention
    finally:
        sys.path.remove(root)
    return jvp_attention


def scm_backend(module, block, stages):
    def run(q, k, v, u_q, u_k, u_v):
        module.MIN_SEQUENCE_LENGTH, module.NUM_STAGES_OPTIONS = block, [stages]
        with fwAD.dual_level():
            duals = [fwAD.make_dual(t, u) for t, u in ((q, u_q), (k, u_k), (v, u_v))]
            out = module.JVPAttn.fwd_dual(*duals, causal=True, USE_TMA=False)
            primal, tangent = fwAD.unpack_dual(out)
        return primal, tangent
    return run


def math_backend(q, k, v, u_q, u_k, u_v):
    reference = functools.partial(attention_reference, is_causal=True)
    return torch.func.jvp(reference, (q, k, v), (u_q, u_k, u_v))


def flash_forward(q, k, v, *_):
    return torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, True)[0], None


def relative_l2(result, reference):
    error = (result.double() - reference).norm()
    norm = reference.norm()
    return (error / norm).item() if norm > 0 else error.item()


def slice_errors(outputs, operands):
    """FP64 errors of a backend's outputs on batch 0, heads 0-1, and the tolerance.

    The bound comes from the same-dtype materialized backend on the same slice, so
    it exists even when that backend cannot run at the full shape.
    """
    piece = tuple(t[:1, :2] for t in operands)
    exact = math_backend(*(t.double() for t in piece))
    same_dtype = relative_l2(math_backend(*piece)[1], exact[1])
    errors = {"bound": max(1.5 * same_dtype, UNIT[operands[0].dtype])}
    for name, result, reference in zip(("O", "O_dot"), outputs, exact):
        if result is None:
            continue
        result = result[:1, :2]
        errors[f"{name}_nonfinite"] = int((~torch.isfinite(result)).sum())
        errors[f"{name}_rel_l2"] = relative_l2(result, reference)
    return errors


def first_call(fn, operands, device):
    harness.sync_device(device)
    started = time.perf_counter()
    with torch.no_grad():
        out = fn(*operands)
    harness.sync_device(device)
    return out, time.perf_counter() - started


def run_shape(name, args, device, scm):
    batch, heads, length, head_dim = SHAPES[name]
    generator = torch.Generator(device=device).manual_seed(0)
    operands = tuple(
        torch.randn(batch, heads, length, head_dim, device=device, generator=generator,
                    dtype=torch.bfloat16)
        for _ in range(6)
    )
    backends = {"bob": lambda *ops: sdpa_jvp(*ops, is_causal=True), "flash_fwd": flash_forward}
    if not args.no_math:
        backends["math"] = math_backend
    rows = {backend: {"shape": name, "backend": backend, "batch": batch, "heads": heads,
                  "length": length, "head_dim": head_dim} for backend in backends}

    # the baseline is tuned before it is compared: time each tile briefly
    scm_choice = None
    for block in (32, 64, 128):
        for stages in (2, 3, 4):
            backend = scm_backend(scm, block, stages)
            try:
                out, _ = first_call(backend, operands, device)
                errors = slice_errors(out, operands)
                samples = [harness.time_once(lambda: backend(*operands), device) for _ in range(5)]
            except (OutOfResources, CompilationError, AssertionError) as error:
                # a tile the baseline cannot compile or launch is skipped
                print(f"{name} scm b{block} s{stages}: {type(error).__name__}: {error}"[:200])
                harness.cleanup_device(device)
                continue
            ms = statistics.median(samples)
            accurate = errors["O_nonfinite"] + errors["O_dot_nonfinite"] == 0 and max(
                errors["O_rel_l2"], errors["O_dot_rel_l2"]) <= errors["bound"]
            # only a tile that passes the accuracy check may be the baseline
            if accurate and (scm_choice is None or ms < scm_choice[0]):
                scm_choice = (ms, block, stages)
    if scm_choice is not None:
        _, block, stages = scm_choice
        backends["scm"] = scm_backend(scm, block, stages)
        rows["scm"] = {**rows["bob"], "backend": "scm", "scm_block": block, "scm_stages": stages}

    for backend, fn in list(backends.items()):
        try:
            out, cold = first_call(fn, operands, device)
        except torch.OutOfMemoryError:
            rows[backend]["status"] = "oom"
            backends.pop(backend)
            harness.cleanup_device(device)
            continue
        rows[backend].update(cold_s=cold, **slice_errors(out, operands))
        del out
    for backend in backends:
        row = rows[backend]
        if backend == "flash_fwd":
            row["status"] = "floor"
            continue
        nonfinite = row["O_nonfinite"] + row["O_dot_nonfinite"]
        passed = nonfinite == 0 and max(row["O_rel_l2"], row["O_dot_rel_l2"]) <= row["bound"]
        row["status"] = "pass" if passed else "fail"
    timed = [backend for backend in backends if rows[backend]["status"] in ("pass", "floor")]

    with torch.no_grad():
        for backend in timed:
            for _ in range(args.warmup):
                backends[backend](*operands)
        samples = {backend: [] for backend in timed}
        for index in range(args.iters):
            # rotate the order every sample so no backend always runs first
            for backend in timed[index % len(timed):] + timed[:index % len(timed)]:
                samples[backend].append(harness.time_once(lambda: backends[backend](*operands), device))
    # useful work of the one-pass algorithm: six N x N x D products per head (S, two for F,
    # three value dots), halved by the causal mask; a kernel that repeats products does not
    # get credit for them
    flops = 12 * batch * heads * length * length * head_dim * 0.5
    for backend in timed:
        ms = sorted(samples[backend])
        rows[backend].update(
            ms=statistics.median(ms), ms_p10=harness.percentile(ms, 0.1),
            ms_p90=harness.percentile(ms, 0.9), samples=ms,
            jvp_tflops=None if backend == "flash_fwd" else flops / (statistics.median(ms) * 1e9),
        )
    for backend in timed:
        if backend != "bob" and "ms" in rows["bob"]:
            rows[backend]["bob_speedup"] = rows[backend]["ms"] / rows["bob"]["ms"]
    return list(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=list(SHAPES))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--no-math", action="store_true", help="skip the materialized backend")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    device = torch.device("cuda")
    scm = scm_module()
    rows = []
    for name in args.shapes:
        rows.extend(run_shape(name, args, device, scm))
        harness.cleanup_device(device)
    record = {
        "runtime": harness.runtime_provenance(device),
        "source": harness.source_provenance(ROOT),
        "command": sys.argv,
        "rows": rows,
    }
    print(f"{'shape':9} {'backend':9} {'status':6} {'ms':>8} {'p10':>8} {'p90':>8} {'vs bob':>7} "
          f"{'cold s':>7} {'O_dot err':>9}")
    for row in rows:
        def fmt(key, spec):
            value = row.get(key)
            return format(value, spec) if isinstance(value, (int, float)) else "-"
        print(f"{row['shape']:9} {row['backend']:9} {row.get('status', '-'):6} {fmt('ms', '8.3f')} "
              f"{fmt('ms_p10', '8.3f')} {fmt('ms_p90', '8.3f')} {fmt('bob_speedup', '7.2f')} "
              f"{fmt('cold_s', '7.2f')} {fmt('O_dot_rel_l2', '9.2e')}")
    print(json.dumps({key: record["runtime"][key] for key in ("gpu_name", "torch_version",
                                                              "triton_version", "driver_version")}))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(record, indent=1, default=str))
    failed = [row for row in rows if row["backend"] == "bob" and row.get("status") != "pass"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
