r"""Long-context forward-mode and curvature timing.

Three probes run on PyTorch math attention and on FlashBoB at lengths where the
`[B, H, N, N]` attention matrix of the math backend no longer fits:

- `jvp`: the causal attention output and its Jacobian-vector product, batch 1,
  eight heads, head dimension 64 and 48.
- `lanczos`: the largest Hessian eigenvalue of a GPT-2 loss from 12 Lanczos
  steps on `benchmarks.paper_probes.hvp`.
- `hutchinson`: the Hutchinson estimate $\frac{1}{m}\sum_i z_i \odot Hz_i$ of
  the Hessian diagonal of a one-layer language model.

Each probe first compares both backends with an FP64 reference at 257 tokens.
Timed interval: one call between device synchronizations, after one warmup call.
Peak memory is the allocator's peak during the timed calls, inputs included. A
backend that runs out of memory is reported and skipped at longer lengths.

Run: python -m benchmarks.long_context --probe jvp
     python -m benchmarks.long_context --probe lanczos
     python -m benchmarks.long_context --probe hutchinson
"""

import argparse
import functools
import json
import statistics
import time

import torch
import torch.autograd.forward_ad as fwAD

from bob import sdpa_bob, sdpa_jvp
from benchmarks import harness
from benchmarks.paper_probes import PRESETS, hvp, make_case, relative_l2, sdpa_math

# layers, heads, width, MLP width, vocabulary, LLaMA-style
SMALL_GPT = (2, 4, 256, 512, 1000, False)
ONE_LAYER = (1, 8, 512, 2048, 1024, False)
CHECK_LENGTH = 257
CHECK_RTOL = 2e-2
LANCZOS_STEPS = 12


def math_jvp(q, k, v, u_q, u_k, u_v):
    with fwAD.dual_level():
        duals = [fwAD.make_dual(t, u) for t, u in ((q, u_q), (k, u_k), (v, u_v))]
        return fwAD.unpack_dual(sdpa_math(*duals, is_causal=True))


def bob_jvp(*operands):
    return sdpa_jvp(*operands, is_causal=True)


def timed(fn, device):
    """Result and seconds of one call between device synchronizations."""
    harness.sync_device(device)
    started = time.perf_counter()
    result = fn()
    harness.sync_device(device)
    return result, time.perf_counter() - started


def measure(fn, device, calls):
    """Median, 10th and 90th percentile seconds of `calls` calls, and peak GiB."""
    with torch.no_grad():
        fn()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        seconds = [timed(fn, device)[1] for _ in range(calls)]
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
    return {
        "seconds": statistics.median(seconds),
        "seconds_p10": harness.percentile(seconds, 0.1),
        "seconds_p90": harness.percentile(seconds, 0.9),
        "peak_gib": peak,
    }


def attention_operands(length, head_dim, device, dtype, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    return tuple(
        torch.randn(1, 8, length, head_dim, device=device, generator=generator).to(dtype)
        for _ in range(6)
    )


def check_jvp(device, dtype):
    for head_dim in (64, 48):
        operands = attention_operands(CHECK_LENGTH, head_dim, device, dtype, seed=0)
        with torch.no_grad():
            exact = math_jvp(*(t.double() for t in operands))
            for name, fn in (("math", math_jvp), ("bob", bob_jvp)):
                error = relative_l2(fn(*operands), exact)
                if not error <= CHECK_RTOL:
                    raise RuntimeError(f"{name} D{head_dim}: JVP error {error:.3g} vs FP64")


def run_jvp(args, device, dtype):
    check_jvp(device, dtype)
    for length in args.seq_lens or (1024, 2048, 4096, 8192, 16384, 32768):
        for head_dim in (64, 48):
            for name, fn in (("math", math_jvp), ("bob", bob_jvp)):
                for seed in range(3):
                    row = {"length": length, "head_dim": head_dim, "backend": name, "seed": seed}
                    try:
                        operands = attention_operands(length, head_dim, device, dtype, seed)
                        row.update(measure(lambda: fn(*operands), device, args.calls))
                    except torch.OutOfMemoryError:
                        row["status"] = "out of memory"
                    operands = None
                    harness.cleanup_device(device)
                    yield row


def set_attention(model, attention):
    for block in model.blocks:
        block.attention = attention


def check_hvp(shape, device, dtype):
    model, tokens, targets, vectors = make_case(
        shape, sdpa_math, batch=1, seq_len=CHECK_LENGTH, device=device, dtype=dtype
    )
    exact = make_case(
        shape, sdpa_math, batch=1, seq_len=CHECK_LENGTH, device=device, dtype=torch.float64
    )[0]
    exact.load_state_dict(model.state_dict())
    reference = hvp(exact, tokens, targets, [v.double() for v in vectors])
    for name, attention in (("math", sdpa_math), ("bob", sdpa_bob)):
        set_attention(model, attention)
        error = relative_l2(hvp(model, tokens, targets, vectors), reference)
        if not error <= CHECK_RTOL:
            raise RuntimeError(f"{name}: HVP error {error:.3g} vs FP64")


def unit_vector(size, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    vector = torch.randn(size, device=device, generator=generator)
    return vector / vector.norm()


def lanczos(product, start):
    r"""Largest Ritz value of `product` and the relative residual $\|Hx - \theta x\| / |\theta|$."""
    basis, diagonal, off_diagonal = [start], [], []
    for step in range(LANCZOS_STEPS):
        residual = product(basis[-1])
        diagonal.append(basis[-1].dot(residual).item())
        # two passes of Gram-Schmidt against the whole basis; this also removes
        # the $\alpha$ and $\beta$ terms of the three-term recurrence
        for _ in range(2):
            for vector in basis:
                residual -= vector.dot(residual) * vector
        norm = residual.norm().item()
        # a zero residual means the basis already spans an invariant subspace
        if step + 1 == LANCZOS_STEPS or norm == 0:
            break
        off_diagonal.append(norm)
        basis.append(residual / norm)
    off = torch.diag(torch.tensor(off_diagonal, dtype=torch.float64), diagonal=1)
    tridiagonal = torch.diag(torch.tensor(diagonal, dtype=torch.float64)) + off + off.T
    values, vectors = torch.linalg.eigh(tridiagonal)
    ritz_vector = sum(c * vector for c, vector in zip(vectors[:, -1].tolist(), basis))
    ritz_vector /= ritz_vector.norm()
    value = values[-1].item()
    residual = (product(ritz_vector) - value * ritz_vector).norm().item()
    return value, residual / abs(value)


def run_lanczos(args, device, dtype):
    check_hvp(SMALL_GPT, device, dtype)
    shape = SMALL_GPT if args.small else PRESETS["gpt2"]
    for length in args.seq_lens or (4096, 8192):
        model, tokens, targets, _ = make_case(
            shape, sdpa_math, batch=1, seq_len=length, device=device, dtype=dtype
        )
        params = list(model.parameters())
        sizes = [p.numel() for p in params]

        def product(vector):
            pieces = [v.view_as(p).to(dtype) for v, p in zip(vector.split(sizes), params)]
            return torch.cat([h.float().flatten() for h in hvp(model, tokens, targets, pieces)])

        for name, attention in (("math", sdpa_math), ("bob", sdpa_bob)):
            set_attention(model, attention)
            for seed in (11, 12):
                row = {"length": length, "backend": name, "seed": seed}
                try:
                    product(unit_vector(sum(sizes), device, seed))
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    start = unit_vector(sum(sizes), device, seed)
                    (value, residual), seconds = timed(
                        functools.partial(lanczos, product, start), device
                    )
                    row.update(eigenvalue=value, relative_residual=residual, seconds=seconds)
                    if device.type == "cuda":
                        row["peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                except torch.OutOfMemoryError:
                    row["status"] = "out of memory"
                harness.cleanup_device(device)
                yield row


def hutchinson(model, tokens, targets, probes, seed):
    params = list(model.parameters())
    generator = torch.Generator(device=tokens.device).manual_seed(seed)
    diagonal = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    for _ in range(probes):
        vectors = [
            torch.randn(p.shape, device=p.device, generator=generator).to(p.dtype)
            for p in params
        ]
        for total, z, product in zip(diagonal, vectors, hvp(model, tokens, targets, vectors)):
            total += (z * product).float() / probes
    return diagonal


def run_hutchinson(args, device, dtype):
    check_hvp(ONE_LAYER, device, dtype)
    for length in args.seq_lens or (8192, 16384):
        model, tokens, targets, _ = make_case(
            ONE_LAYER, sdpa_math, batch=1, seq_len=length, device=device, dtype=dtype
        )
        for name, attention in (("math", sdpa_math), ("bob", sdpa_bob)):
            set_attention(model, attention)
            for probes in (1, 8, 32):
                row = {"length": length, "backend": name, "probes": probes}
                try:
                    estimate = functools.partial(hutchinson, model, tokens, targets, probes, 31)
                    estimate()
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    seconds = [timed(estimate, device)[1] for _ in range(args.calls)]
                    row.update(
                        seconds=statistics.median(seconds),
                        seconds_p10=harness.percentile(seconds, 0.1),
                        seconds_p90=harness.percentile(seconds, 0.9),
                    )
                    if device.type == "cuda":
                        row["peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                except torch.OutOfMemoryError:
                    row["status"] = "out of memory"
                harness.cleanup_device(device)
                yield row
                if "status" in row:
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--probe", choices=("jvp", "lanczos", "hutchinson"), required=True)
    parser.add_argument("--seq-lens", type=int, nargs="+", help="default: the probe's lengths")
    parser.add_argument("--calls", type=int, default=16, help="timed calls per row")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--small", action="store_true", help="lanczos on a two-layer model")
    args = parser.parse_args()
    if args.probe == "jvp" and args.device == "cuda" and args.dtype == "fp32":
        parser.error("sdpa_jvp on CUDA requires --dtype bf16")

    device = torch.device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    run = {"jvp": run_jvp, "lanczos": run_lanczos, "hutchinson": run_hutchinson}[args.probe]
    print(json.dumps({"probe": args.probe, **harness.runtime_provenance(device)}), flush=True)
    for row in run(args, device, dtype):
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
