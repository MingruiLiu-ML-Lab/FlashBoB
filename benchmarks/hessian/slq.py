r"""Stochastic Lanczos quadrature (SLQ) on the Hessian, one start vector per seed.

SLQ estimates a spectral density from the eigenvalues (Ritz values) of the
tridiagonal matrix that $m$ Lanczos steps build from a random start vector,
weighted by the squared first components of its eigenvectors. The `upstream`
harness calls the vendored
recurrence of Zhang et al. unchanged. The `pruned` harness runs the same
three-term recurrence on the pruned HVP with FP64 vectors on the model device:
Gaussian start vectors, no reorthogonalization, and $\beta_j$ clamped below at
`BETA_FLOOR` before the division.

Blockwise start vectors are drawn on the model device, as `randn_like` does in
the vendored code; full start vectors are drawn on the CPU.
"""

import copy
import time
from functools import partial
from itertools import product

import numpy as np
import torch

from benchmarks.hessian.ops import patch_model
from benchmarks.harness import cleanup_device, sync_device
from benchmarks.hessian.graphs import graphed
from benchmarks.hessian.hvp import (
    cpu_vendor,
    make_hessian,
    pruned,
    save,
    status_error,
    upstream_hvp_method,
)
from benchmarks.hessian.models import (
    LANGUAGE_MODELS,
    backend_model,
    patch_loss_and_rope,
)

BETA_FLOOR = 1e-8


def start_vectors(model, names, full, seed):
    """Unit-norm FP64 Gaussian starts: `{block: vector}` or `{"full": vector}`."""
    torch.manual_seed(seed)
    params = {
        n: p
        for n, p in model.named_parameters()
        if p.requires_grad and (full or n in names)
    }
    if full:
        v = torch.randn(sum(p.numel() for p in params.values()), dtype=torch.float64)
        v /= torch.norm(v)
        return {"full": v.to(next(model.parameters()).device)}
    result = {}
    for n, p in params.items():
        v = torch.randn_like(p, dtype=torch.float64)
        v /= torch.norm(v)
        result[n] = v
    return result


def pruned_call(args, model, data, names, full, device):
    """Pruned HVP as `hvp(vectors)`, and the seconds spent capturing its CUDA graph.

    Each call copies the vectors into fixed parameter-dtype buffers, so a
    captured graph replays on new Lanczos vectors.
    """
    language = args.model in LANGUAGE_MODELS
    params = {
        n: p
        for n, p in model.named_parameters()
        if p.requires_grad and (full or n in names)
    }
    x, y = data[:2]
    x = x.to(
        device=device, dtype=x.dtype if language else next(model.parameters()).dtype
    )
    y = y.to(device)
    buffers = {n: torch.zeros_like(p) for n, p in params.items()}

    def raw():
        return pruned(model, x, y, buffers, full, language)

    setup_seconds = 0.0
    if args.graph:
        sync_device(device)
        before = time.perf_counter()
        raw = graphed(raw)
        sync_device(device)
        setup_seconds = time.perf_counter() - before

    def hvp(vectors):
        offset = 0
        for n, p in params.items():
            if full:
                value = vectors["full"][offset : offset + p.numel()].view_as(p)
                offset += p.numel()
            else:
                value = vectors[n]
            buffers[n].copy_(value)
        result = raw()
        if full:
            return {"full": torch.cat([result[n].reshape(-1).double() for n in params])}
        return {n: value.double() for n, value in result.items()}

    return hvp, setup_seconds


def lanczos(model, names, hvp, steps=20, seed=20261008, full=False, checkpoint=None):
    r"""Tridiagonal matrices `{block: [steps, steps] array}` of the Lanczos recurrence.

    Only the two previous vectors are kept. `checkpoint(step, matrices)` is
    called after every step.
    """
    if steps < 1:
        raise ValueError("Lanczos steps must be positive")
    vectors = start_vectors(model, names, full, seed)
    matrices = {n: np.zeros((steps, steps), dtype=np.float64) for n in vectors}
    previous, residual = {}, {}
    for j in range(steps):
        beta = {}
        if j:
            for n in vectors:
                beta[n] = torch.norm(residual[n])
                following = residual[n] / beta[n].clamp_min(BETA_FLOOR)
                previous[n], vectors[n] = vectors[n], following
        h = hvp(vectors)
        nonfinite = {n: int((~torch.isfinite(v)).sum()) for n, v in h.items()}
        if any(nonfinite.values()):
            raise FloatingPointError(f"nonfinite SLQ HVP at step {j}: {nonfinite}")
        for n, v in vectors.items():
            alpha = torch.sum(h[n] * v)
            residual[n] = h[n] - alpha * v
            if j:
                residual[n] = residual[n] - beta[n] * previous[n]
                matrices[n][j - 1, j] = matrices[n][j, j - 1] = float(beta[n])
            matrices[n][j, j] = float(alpha)
        del h
        if checkpoint:
            checkpoint(j + 1, matrices)
        print(
            f"SLQ seed={seed} step={j + 1}/{steps} blocks={len(matrices)}", flush=True
        )
    return matrices


def eigenspectra(matrices):
    """Ritz values, their SLQ weights, and the top-1 and top-5 values per block."""
    result = {}
    for n, matrix in matrices.items():
        if not np.isfinite(matrix).all():
            raise FloatingPointError(f"nonfinite Lanczos matrix for {n}")
        values, vectors = np.linalg.eigh(matrix)
        result[n] = dict(
            values=values.tolist(),
            weights=(vectors[0, :] ** 2).tolist(),
            top1=float(values[-1]),
            top5=values[-5:][::-1].tolist(),
        )
    return result


def warmed_upstream(args, model, data, names, full, device, seed):
    """The vendored `Hessian` object after one HVP, and that HVP's seconds."""
    language = args.model in LANGUAGE_MODELS
    dtype = next(model.parameters()).dtype
    upstream = data[2] if language else [(data[0].to(dtype=dtype), data[1])]
    hessian = make_hessian(args, model, upstream, names, device)
    hessian.m, hessian.num_v = args.slq_steps, 1
    warm = start_vectors(model, names, full, seed)
    warm = warm["full"].cpu() if full else {n: [v.cpu()] for n, v in warm.items()}
    sync_device(device)
    first = time.perf_counter()
    with cpu_vendor(device):
        getattr(hessian, upstream_hvp_method(full, language))(warm, 0, 0)
    sync_device(device)
    return hessian, time.perf_counter() - first


def run(
    args, template, data, names, backend, harness, full, device, seed, checkpoint=None
):
    """One Lanczos run after one warm HVP, as a result row.

    `wall_seconds` covers start-vector construction, the recurrence, direction
    copies and HVP output processing. Model transfer and graph capture are
    outside it; `first_hvp_seconds` and `graph_setup_seconds` record them.
    """
    model, hvp = None, None
    try:
        model = backend_model(template, backend, device)
        if args.ops == "bob":
            patch_model(model)
            patch_loss_and_rope(model)
        if harness == "upstream":
            if args.graph:
                raise ValueError("graph SLQ requires the pruned harness")
            hessian, first_seconds = warmed_upstream(
                args, model, data, names, full, device, seed
            )
            method = "tridiagonalize_by_lanzcos" + ("" if full else "_layer_by_layer")
            # the vendored recurrence draws its start vectors from the global generator
            torch.manual_seed(seed)
            setup_seconds = 0.0
        elif harness == "pruned":
            hvp, setup_seconds = pruned_call(args, model, data, names, full, device)
            sync_device(device)
            first = time.perf_counter()
            hvp(start_vectors(model, names, full, seed))
            sync_device(device)
            first_seconds = time.perf_counter() - first
        else:
            raise ValueError("SLQ supports upstream and pruned harnesses")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync_device(device)
        before = time.perf_counter()
        if harness == "upstream":
            with cpu_vendor(device):
                raw = getattr(hessian, method)(0)
            matrices = {"full": raw} if full else raw
        else:
            matrices = lanczos(
                model, names, hvp, args.slq_steps, seed, full, checkpoint
            )
        sync_device(device)
        elapsed = time.perf_counter() - before
        return dict(
            status="measured",
            seed=seed,
            steps=args.slq_steps,
            num_v=1,
            routine="full" if full else "blockwise",
            backend=backend,
            harness=harness,
            ops=args.ops,
            graph=args.graph,
            wall_seconds=elapsed,
            first_hvp_seconds=first_seconds,
            graph_setup_seconds=setup_seconds,
            peak_bytes=torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
            nonfinite_matrices=sum(
                int((~np.isfinite(v)).sum()) for v in matrices.values()
            ),
            matrices={n: v.tolist() for n, v in matrices.items()},
            spectra=eigenspectra(matrices),
        )
    finally:
        if model is not None:
            model.zero_grad(set_to_none=True)
        # the hvp closure and a captured graph keep the model alive until here
        del hvp, model


def save_checkpoint(result, path, run_fields, step, matrices):
    """Record the leading `step` rows and columns of an unfinished pruned run."""
    result["slq_checkpoint"] = dict(
        run_fields,
        completed_steps=step,
        matrices={n: m[:step, :step].tolist() for n, m in matrices.items()},
    )
    save(result, path)


def run_all(args, template, data, names, backends, harnesses, device, result):
    """Run every routine, backend, harness and seed; append one row per run."""
    for routine, backend, harness, seed in product(
        args.routines, backends, harnesses, args.slq_seeds
    ):
        settings = copy.copy(args)
        if backend == "fp64":
            # the reference keeps the original operators and no CUDA graph
            settings.ops, settings.graph = "none", False
        run_fields = dict(backend=backend, harness=harness, routine=routine, seed=seed)
        try:
            row = run(
                settings,
                template,
                data,
                names,
                backend,
                harness,
                routine == "full",
                device,
                seed,
                partial(save_checkpoint, result, args.json, run_fields),
            )
        except (RuntimeError, FloatingPointError, NotImplementedError) as exc:
            row = dict(
                status=status_error(exc),
                error=str(exc),
                **run_fields,
                ops=settings.ops,
                graph=settings.graph,
            )
        result["rows"].append(row)
        result.pop("slq_checkpoint", None)
        save(result, args.json)
        print(
            f"SLQ {backend}/{harness} {routine} seed={seed} {row['status']} "
            f"{row.get('wall_seconds')} s",
            flush=True,
        )
        cleanup_device(device)
