r"""Whole-model Hessian-vector and Gauss-Newton vector product timing.

`hvp`: the parameter Hessian-vector product $Hv$ of a GPT-2 cross-entropy loss,
the primitive behind the Hessian spectra of Zhang et al., "Why Transformers Need
Adam: A Hessian Perspective" (arXiv 2402.16788).

`gnvp`: the Gauss-Newton vector product $J^\top H_y J v$ of a LLaMA-style
language model, the per-step primitive of full Gauss-Newton training (Abreu et
al., arXiv 2510.09378, Algorithm 3): a forward-mode JVP through the model, the
logit-space Hessian of cross-entropy, and a VJP. `llama-45m` is that paper's 45M
configuration. `llama-150m` keeps its 12 layers and hidden size 768 with 12
heads of dimension 64; `benchmarks.gauss_newton` runs the paper's model, with
16 heads of dimension 48 and rotary embeddings.

Each product runs the same model and inputs on two attention backends:

- `torch`: PyTorch SDPA. Its fused kernels have no forward-mode or second-order
  rule, so those passes use the math backend, which materializes the
  `[B, H, N, N]` attention matrix. A first-order pass stays fused.
- `bob`: `bob.sdpa_bob`.

Timed interval: one whole product on the device, launch-inclusive, measured with
CUDA events after warmup, so compilation and autotuning are excluded. Backends
alternate in rotated order over `--rounds`, each round on a freshly built model.
Both run in the same dtype; `--dtype fp32` enables TF32 matmuls for both.

Run: python -m benchmarks.paper_probes --probe hvp --batch 4
     python -m benchmarks.paper_probes --probe gnvp --batch 32 --profile
     python -m benchmarks.paper_probes --probe gnvp --check
"""

import argparse
import functools
import json
import statistics
import time

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F
import triton
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

from bob import sdpa_bob
from bob.kernels import common

# layers, heads, hidden, MLP hidden, vocabulary, LLaMA-style (RMSNorm, SwiGLU,
# no biases)
PRESETS = {
    "gpt2": (12, 12, 768, 3072, 50257, False),
    "gpt2-medium": (24, 16, 1024, 4096, 50257, False),
    "gpt2-large": (36, 20, 1280, 5120, 50257, False),
    "gpt2-xl": (48, 25, 1600, 6400, 50257, False),
    "llama-45m": (4, 8, 512, 2048, 32000, True),
    "llama-150m": (12, 12, 768, 3072, 32000, True),
    # TinyLlama-1.1B and Llama-3.2-3B dimensions, with full multi-head attention
    "llama-1b": (22, 32, 2048, 5632, 32000, True),
    "llama-3b": (28, 24, 3072, 8192, 128256, True),
}
# the model each product runs on when --model is not given
PROBE_PRESET = {"hvp": "gpt2", "gnvp": "llama-45m"}
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
# the --check model: small enough for a materialized FP64 reference
CHECK_SHAPE = (2, 4, 256, 512, 1000)


def sdpa_math(q, k, v, *, is_causal=False):
    """PyTorch SDPA on the math backend, which supports every derivative order."""
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)


def sdpa_fused_unless_dual(q, k, v, *, is_causal=False):
    """PyTorch SDPA: math backend for forward-mode duals, fused kernels otherwise."""
    if fwAD.unpack_dual(q).tangent is not None:
        return sdpa_math(q, k, v, is_causal=is_causal)
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)


def sdpa_chunked(q, k, v, *, is_causal=False, chunk=512):
    """`sdpa_fused_unless_dual` with causal duals evaluated `chunk` queries at a time.

    The math backend then materializes `chunk` rows of the attention matrix at once
    and not all of them.
    """
    if not is_causal or fwAD.unpack_dual(q).tangent is None:
        return sdpa_fused_unless_dual(q, k, v, is_causal=is_causal)
    positions = torch.arange(q.shape[-2], device=q.device)
    pieces = []
    with sdpa_kernel(SDPBackend.MATH):
        for start in range(0, q.shape[-2], chunk):
            stop = min(start + chunk, q.shape[-2])
            # a chunk attends to the keys up to its last query; is_causal would
            # restart the mask at row zero, so the mask uses global positions
            allowed = positions[:stop] <= positions[start:stop, None]
            pieces.append(
                F.scaled_dot_product_attention(
                    q[..., start:stop, :],
                    k[..., :stop, :],
                    v[..., :stop, :],
                    attn_mask=allowed,
                )
            )
    return torch.cat(pieces, dim=-2)


class RMSNorm(nn.Module):
    """RMS normalization with an FP32 statistic and the input's dtype on output.

    `nn.RMSNorm` returns an FP32 tensor for a BF16 forward-mode dual on CUDA,
    which the following linear layer rejects.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # vector_norm reduces in FP32 and autograd saves only x for it; squaring an
        # FP32 copy would keep that copy, twice the size of a BF16 x, until backward
        norm = torch.linalg.vector_norm(
            x, dim=-1, keepdim=True, dtype=torch.promote_types(x.dtype, torch.float32)
        )
        scale = torch.rsqrt(norm.square() / x.shape[-1] + self.eps)
        return x * scale.to(x.dtype) * self.weight


class Block(nn.Module):
    """Pre-norm transformer block: causal attention, then a GELU or SwiGLU MLP."""

    def __init__(self, dim, heads, mlp_dim, llama, attention):
        super().__init__()
        self.heads, self.attention = heads, attention
        norm = RMSNorm if llama else nn.LayerNorm
        self.norm1, self.norm2 = norm(dim), norm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=not llama)
        self.proj = nn.Linear(dim, dim, bias=not llama)
        self.up = nn.Linear(dim, mlp_dim, bias=not llama)
        self.gate_proj = nn.Linear(dim, mlp_dim, bias=False) if llama else None
        self.down = nn.Linear(mlp_dim, dim, bias=not llama)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = (
            t.view(B, N, self.heads, C // self.heads).transpose(1, 2)
            for t in self.qkv(self.norm1(x)).split(C, dim=2)
        )
        y = self.attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, N, C))
        h = self.norm2(x)
        h = (
            F.gelu(self.up(h))
            if self.gate_proj is None
            else F.silu(self.gate_proj(h)) * self.up(h)
        )
        return x + self.down(h)


class LanguageModel(nn.Module):
    """Pre-norm causal language model with tied input and output embeddings."""

    def __init__(
        self, layers, heads, dim, mlp_dim, vocab, llama, *, attention, max_len
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.position = None if llama else nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList(
            Block(dim, heads, mlp_dim, llama, attention) for _ in range(layers)
        )
        self.norm = (RMSNorm if llama else nn.LayerNorm)(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.embed.weight
        # GPT-2's embedding scale: the default unit variance saturates the tied
        # output softmax, which zeroes the logit-space Hessian
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, tokens):
        x = self.embed(tokens)
        if self.position is not None:
            x = x + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def no_mark(phase):
    """Default phase hook of the products: does nothing.

    A product calls `mark(name)` at the end of each phase; `profile_product`
    passes a hook that records the phase time and peak memory.
    """


def hvp(model, tokens, targets, vectors, mark=no_mark):
    """$Hv$ of the mean cross-entropy over all parameters, by double backward."""
    params = list(model.parameters())
    logits = model(tokens)
    # the loss is at least FP32; an FP64 reference stays FP64
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    mark("forward")
    grads = torch.autograd.grad(loss, params, create_graph=True)
    mark("first_backward")
    result = torch.autograd.grad(
        sum((g * v).sum() for g, v in zip(grads, vectors)), params
    )
    mark("second_backward")
    return result


def cross_entropy_hessian_product(logits, j_v):
    r"""$H_y\,(Jv)$ with $H_y = (\mathrm{diag}(p) - pp^\top) / (BN)$.

    `logits` and `j_v` are `[B, N, V]`; the result has their dtype. The product
    is formed in at least FP32 one sequence at a time, so a single `[N, V]` FP32 slab is
    live instead of several `[B, N, V]` ones, which would otherwise set the
    product's peak memory.
    """
    count = logits.shape[0] * logits.shape[1]
    result = torch.empty_like(j_v)
    dtype = torch.promote_types(j_v.dtype, torch.float32)
    for row in range(logits.shape[0]):
        p, t = torch.softmax(logits[row].to(dtype), dim=-1), j_v[row].to(dtype)
        result[row] = p * (t - (p * t).sum(-1, keepdim=True)) / count
    return result


def gnvp(model, tokens, targets, vectors, mark=no_mark):
    r"""$J^\top H_y J v$ of the mean cross-entropy over all parameters.

    $H_y$ does not depend on the targets; they are accepted so both products
    share a signature.
    """
    params = dict(model.named_parameters())
    with torch.no_grad(), fwAD.dual_level():
        duals = {
            name: fwAD.make_dual(p, v) for (name, p), v in zip(params.items(), vectors)
        }
        logits, j_v = fwAD.unpack_dual(functional_call(model, duals, (tokens,)))
    mark("jvp")
    h_j_v = cross_entropy_hessian_product(logits, j_v)
    del logits, j_v
    mark("logit_hessian")
    result = torch.autograd.grad(model(tokens), list(params.values()), h_j_v)
    mark("vjp")
    return result


PROBES = {"hvp": (hvp, sdpa_math), "gnvp": (gnvp, sdpa_fused_unless_dual)}


def make_case(shape, attention, *, batch, seq_len, device, dtype, seed=0):
    """A seeded model with its tokens, targets, and one random vector per parameter.

    `shape` is a `PRESETS` entry. Tokens and targets are `[batch, seq_len]`
    integers; the vectors have the parameters' shapes and `dtype`.
    """
    torch.manual_seed(seed)
    model = LanguageModel(*shape, attention=attention, max_len=seq_len).to(
        device, dtype
    )
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    vocab = shape[4]
    tokens, targets = (
        torch.randint(vocab, (batch, seq_len), device=device, generator=generator)
        for _ in range(2)
    )
    vectors = [
        torch.randn(p.shape, device=device, dtype=dtype, generator=generator)
        for p in model.parameters()
    ]
    return model, tokens, targets, vectors


def relative_l2(result, reference):
    """Relative L2 error of a per-parameter tuple, taken over all entries at once."""
    error = sum(
        (a.double() - b.double()).square().sum() for a, b in zip(result, reference)
    )
    return (error / sum(b.double().square().sum() for b in reference)).sqrt().item()


def time_product(product, case, *, warmup, iters):
    """Latency samples in ms, peak allocated MiB, and the last result.

    Each sample is one `product(*case)` between two CUDA events, after `warmup`
    untimed calls. The peak covers the timed calls only.
    """
    for _ in range(warmup):
        product(*case)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(iters):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = product(*case)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return samples, torch.cuda.max_memory_allocated() / 2**20, result


def record_phase(records, phase):
    """Synchronize, then append `(phase, time in s, peak MiB since the last record)`."""
    torch.cuda.synchronize()
    now = time.perf_counter()
    records.append((phase, now, torch.cuda.max_memory_allocated() / 2**20))
    torch.cuda.reset_peak_memory_stats()


def profile_product(product, case, *, warmup, iters):
    """Per-phase latency and peak memory, and the GPU kernels that take the time.

    Phases are separated by a synchronize, so their sum is slightly above the
    unprofiled latency. Kernel shares come from `torch.profiler` over `iters`
    products and count device time of CUDA kernels only.
    """
    for _ in range(warmup):
        product(*case)
    phases = {}
    for _ in range(iters):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        records = [("start", time.perf_counter(), 0.0)]
        product(*case, functools.partial(record_phase, records))
        for (_, started, _), (phase, ended, peak) in zip(records, records[1:]):
            ms, peaks = phases.setdefault(phase, ([], []))
            ms.append((ended - started) * 1e3)
            peaks.append(peak)

    activities = [
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]
    with torch.profiler.profile(activities=activities) as profiler:
        for _ in range(iters):
            product(*case)
        torch.cuda.synchronize()
    kernels = [
        event
        for event in profiler.key_averages()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    total = sum(event.self_device_time_total for event in kernels)
    kernels.sort(key=lambda event: event.self_device_time_total, reverse=True)
    return {
        "phases": {
            phase: {"median_ms": statistics.median(ms), "peak_mib": max(peaks)}
            for phase, (ms, peaks) in phases.items()
        },
        "kernel_ms_per_product": total / 1e3 / iters,
        "top_kernels": [
            {
                "name": event.key[:70],
                "share": event.self_device_time_total / total,
                "calls_per_product": event.count / iters,
            }
            for event in kernels[:12]
        ],
    }


def summarize(samples, peaks, round_medians):
    """Median, first and ninth decile of the pooled samples, and the largest peak."""
    deciles = statistics.quantiles(samples, n=10)
    return {
        "median_ms": statistics.median(samples),
        "p10_ms": deciles[0],
        "p90_ms": deciles[-1],
        "round_medians_ms": round_medians,
        "peak_mib": max(peaks),
    }


def is_triton_out_of_memory(error):
    """Whether a RuntimeError is a CUDA out-of-memory raised inside `triton.runtime`.

    Triton raises RuntimeError when a kernel launch runs out of CUDA memory, so
    `except torch.OutOfMemoryError` does not catch it.
    """
    traceback = error.__traceback__
    from_triton = False
    while traceback is not None:
        module = traceback.tb_frame.f_globals.get("__name__", "")
        from_triton |= module.startswith("triton.runtime")
        traceback = traceback.tb_next
    return from_triton and "Triton Error [CUDA]: out of memory" in str(error)


def measure(product, build_case, backends, *, rounds, warmup, iters, profile):
    """Summaries, or profiles, of `product(*build_case(backend))` for each backend.

    `product` returns a tuple of tensors. With both backends measured, the
    report also holds their latency and memory ratios and the relative L2
    between their results. A backend that runs out of memory is reported as a
    string and skipped in later rounds.
    """
    samples = {backend: [] for backend in backends}
    peaks = {backend: [] for backend in backends}
    medians = {backend: [] for backend in backends}
    results, profiles, out_of_memory = {}, {}, {}

    for round_index in range(rounds):
        first = round_index % len(backends)
        for backend in backends[first:] + backends[:first]:
            if backend in out_of_memory:
                continue
            try:
                case = build_case(backend)
                if profile:
                    profiles[backend] = profile_product(
                        product, case, warmup=warmup, iters=iters
                    )
                else:
                    ms, peak, result = time_product(
                        product, case, warmup=warmup, iters=iters
                    )
                    samples[backend] += ms
                    peaks[backend].append(peak)
                    medians[backend].append(statistics.median(ms))
                    results[backend] = [t.cpu() for t in result]
                    del result
            except torch.OutOfMemoryError:
                out_of_memory[backend] = "out_of_memory"
            except RuntimeError as error:
                if not is_triton_out_of_memory(error):
                    raise
                out_of_memory[backend] = "autotune_out_of_memory"
            case = None
            torch.cuda.empty_cache()

    report = {
        "rounds": rounds,
        "warmup": warmup,
        "iters": iters,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "autotune_length_ceiling": common.AUTOTUNE_LENGTH_CEILING,
    }
    for backend in backends:
        if backend in out_of_memory:
            report[backend] = out_of_memory[backend]
        elif profile:
            report[backend] = profiles[backend]
        else:
            report[backend] = summarize(
                samples[backend], peaks[backend], medians[backend]
            )
    if set(results) == {"torch", "bob"} and not out_of_memory:
        report["speedup"] = report["torch"]["median_ms"] / report["bob"]["median_ms"]
        report["memory_ratio"] = report["torch"]["peak_mib"] / report["bob"]["peak_mib"]
        report["bob_vs_torch_relative_l2"] = relative_l2(
            results["bob"], results["torch"]
        )
    return report


def run(probe, *, model, backends, batch, seq_len, dtype, seed, **measurement):
    """Time or profile one product on CUDA; `measurement` is passed to `measure`."""
    product, torch_attention = PROBES[probe]
    attentions = {"torch": torch_attention, "bob": sdpa_bob}

    def build_case(backend):
        return make_case(
            PRESETS[model],
            attentions[backend],
            batch=batch,
            seq_len=seq_len,
            device="cuda",
            dtype=DTYPES[dtype],
            seed=seed,
        )

    return {
        "probe": probe,
        "model": model,
        "batch": batch,
        "seq_len": seq_len,
        "dtype": dtype,
        "seed": seed,
        **measure(product, build_case, backends, **measurement),
    }


def run_check(probe, *, device, seq_len=200):
    """Relative L2 of each BF16 backend against an FP64 math-backend reference.

    Runs the product's architecture at `CHECK_SHAPE` with batch 2.
    """
    product, torch_attention = PROBES[probe]
    llama = PRESETS[PROBE_PRESET[probe]][5]
    shape = (*CHECK_SHAPE, llama)
    errors = {}
    for backend, attention in (("torch", torch_attention), ("bob", sdpa_bob)):
        model, tokens, targets, vectors = make_case(
            shape,
            attention,
            batch=2,
            seq_len=seq_len,
            device=device,
            dtype=torch.bfloat16,
        )
        exact = LanguageModel(*shape, attention=sdpa_math, max_len=seq_len).to(device)
        exact.load_state_dict(model.state_dict())
        reference = product(
            exact.double(), tokens, targets, [v.double() for v in vectors]
        )
        errors[backend] = relative_l2(
            product(model, tokens, targets, vectors), reference
        )
    return {"probe": probe, "check_relative_l2_vs_fp64": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--probe",
        choices=tuple(PROBES),
        required=True,
        help="hvp: Hessian-vector product; gnvp: Gauss-Newton vector product",
    )
    parser.add_argument(
        "--model",
        choices=tuple(PRESETS),
        help="default: gpt2 for hvp, llama-45m for gnvp",
    )
    parser.add_argument(
        "--backends", nargs="+", choices=("torch", "bob"), default=["torch", "bob"]
    )
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="report per-phase time and memory and the top GPU kernels",
    )
    parser.add_argument(
        "--autotune-ceiling",
        type=int,
        help="reuse the tiles tuned at this length for every longer one",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare both backends with an FP64 reference on a small model",
    )
    parser.add_argument("--device", default="cuda", help="device for --check")
    args = parser.parse_args()
    if args.probe == "gnvp" and args.dtype == "fp32" and "bob" in args.backends:
        parser.error("sdpa_bob has no FP32 forward mode on CUDA; use --dtype bf16")
    if args.check:
        report = run_check(args.probe, device=args.device)
    else:
        if args.autotune_ceiling:
            common.AUTOTUNE_LENGTH_CEILING = args.autotune_ceiling
        if args.dtype == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        report = run(
            args.probe,
            model=args.model or PROBE_PRESET[args.probe],
            backends=args.backends,
            batch=args.batch,
            seq_len=args.seq_len,
            dtype=args.dtype,
            seed=args.seed,
            rounds=1 if args.profile else args.rounds,
            warmup=args.warmup,
            iters=args.iters,
            profile=args.profile,
        )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
