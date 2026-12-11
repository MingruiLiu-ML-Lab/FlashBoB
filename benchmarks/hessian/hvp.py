r"""Seeded data, directions and the four ways this benchmark computes an HVP.

A harness is the code that computes the product for a given model:

- `upstream`: the vendored `Hessian` methods of Zhang et al., unchanged.
- `pruned`: the same double backward through `torch.autograd.grad`, in the
  parameter dtype, with outputs left on the device. `upstream` promotes
  gradients to FP64 and copies outputs to the CPU.
- `fwd_over_rev`: `torch.func.jvp` of `torch.func.grad`.
- `compiled`: `fwd_over_rev` under `torch.compile`.

The blockwise routine computes $H_{bb} d_b$ for each sampled parameter block
$b$ independently. The full routine computes $H d$ over all parameters,
including the cross-block terms.
"""

import hashlib
import io
import json
import math
import os
import tempfile
import time
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.profiler import record_function

from benchmarks.hessian.ops import patch_model
from benchmarks.harness import cleanup_device, is_oom_error, sync_device
from benchmarks.hessian.graphs import graphed
from benchmarks.hessian.models import (
    GPT_SIZES,
    LANGUAGE_MODELS,
    backend_model,
    patch_loss_and_rope,
    vendored,
)

DATA_SEED, DIRECTION_SEED = 20261013, 20261007
FUNCTIONAL_HARNESSES = ("fwd_over_rev", "compiled")


def make_data(args, template):
    """Seeded CPU inputs and targets, the vendored loader's input, and a digest.

    Language models get random tokens with next-token targets; vision models
    get Gaussian images with random labels in 1000 classes.
    """
    g = torch.Generator().manual_seed(DATA_SEED)
    if args.model in LANGUAGE_MODELS:
        vocab = (
            template.config.vocab_size
            if args.model in GPT_SIZES
            else template.vocab_size
            if args.model == "bert"
            else template.cfg.vocab_size
        )
        if args.weights == "openai":
            vocab = 50257
        stream = torch.randint(vocab, (args.batch * args.sequence + 1,), generator=g)
        x, y = (
            stream[:-1].reshape(args.batch, args.sequence),
            stream[1:].reshape(args.batch, args.sequence),
        )
        upstream = stream.numpy()
    else:
        x = torch.randn(args.batch, 3, args.image_size, args.image_size, generator=g)
        y = torch.randint(1000, (args.batch,), generator=g)
        upstream = [(x, y)]
    digest = hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest()
    return x, y, upstream, digest


def directions(model, names=None, seed=DIRECTION_SEED, full=False):
    """Seeded FP64 Gaussian directions, unit norm per block or over all blocks."""
    g = torch.Generator().manual_seed(seed)
    result = {
        n: torch.randn(p.shape, dtype=torch.float64, generator=g)
        for n, p in model.named_parameters()
        if names is None or n in names
    }
    if full:
        norm = sum(v.square().sum() for v in result.values()).sqrt()
        return {n: v / norm for n, v in result.items()}
    return {n: v / v.norm() for n, v in result.items()}


@contextmanager
def chdir(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


@contextmanager
def cpu_vendor(device):
    """Let the vendored code, which calls `.cuda()` and `.pin_memory()`, run on CPU."""
    if device.type == "cuda":
        yield
    else:
        with (
            patch.object(torch.Tensor, "cuda", lambda x, *a, **kw: x),
            patch.object(torch.nn.Module, "cuda", lambda x, *a, **kw: x),
            patch.object(torch.Tensor, "pin_memory", lambda x, *a, **kw: x),
        ):
            yield


@contextmanager
def backward_ranges():
    """Label the vendored code's first and second `backward` calls for the profiler."""
    original = torch.Tensor.backward
    count = 0

    def backward(tensor, *a, **kw):
        nonlocal count
        phase = "first_backward" if count == 0 else "second_backward"
        count += 1
        with record_function(f"hvp_phase::{phase}"):
            return original(tensor, *a, **kw)

    with patch.object(torch.Tensor, "backward", backward):
        yield


def make_hessian(args, model, data, names, device):
    """The vendored `Hessian` object for `model` and the sampled blocks `names`."""
    kind = "language" if args.model in LANGUAGE_MODELS else "vision"
    source = vendored(kind)[-1]
    # the constructor creates a files/ directory in the working directory
    with (
        tempfile.TemporaryDirectory() as scratch,
        cpu_vendor(device),
        chdir(scratch),
        redirect_stdout(io.StringIO()),
    ):
        return source.Hessian(
            model=model,
            train_data=data,
            sample_layer=names,
            batch_size=args.batch,
            block_size=args.sequence,
            gradient_accumulation_steps=1,
            ctx=nullcontext(),
            device=str(device),
            use_minibatch=True,
            num_v=1,
            m=20,
            comment="hvp",
        )


def upstream_hvp_method(full, language):
    """Name of the vendored `Hessian` method for this routine and model kind."""
    return (
        "hessian_vector_product_with_"
        + ("tensor" if full else "dic")
        + "_input"
        + ("" if language else "_image")
    )


def loss_fn(model, x, y, language):
    if language:
        return model(x, y)[1]
    logits = model(x)
    with record_function("hvp_op::softmax/cross-entropy"):
        return F.cross_entropy(logits, y)


def pruned(model, x, y, direction, full, language):
    """Double-backward HVP in the parameter dtype; returns `{name: tensor}`."""
    params = {n: p for n, p in model.named_parameters() if full or n in direction}
    with record_function("hvp_phase::forward"):
        loss = loss_fn(model, x, y, language)
    with record_function("hvp_phase::first_backward"):
        grads = torch.autograd.grad(loss, tuple(params.values()), create_graph=True)
    with record_function("hvp_phase::second_backward"):
        if full:
            product = sum(
                (g * direction[n]).sum() for (n, p), g in zip(params.items(), grads)
            )
            hv = torch.autograd.grad(product, tuple(params.values()))
            return {n: v.detach() for n, v in zip(params, hv)}
        out = {}
        for (n, p), g in zip(params.items(), grads):
            product = (g * direction[n]).sum()
            out[n] = torch.autograd.grad(product, p, retain_graph=True)[0].detach()
        return out


def functional_hvp(model, x, y, direction, full, language, compile_it=False):
    """Forward-over-reverse HVP as a zero-argument call."""
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    def f(p):
        if language:
            return torch.func.functional_call(model, (p, buffers), (x, y))[1]
        return F.cross_entropy(torch.func.functional_call(model, (p, buffers), (x,)), y)

    grad = torch.func.grad(f)

    def hvp(p, d):
        return torch.func.jvp(grad, (p,), (d,))[1]

    if compile_it:
        hvp = torch.compile(hvp, fullgraph=True)

    def call():
        if full:
            return hvp(params, direction)
        out = {}
        for name in direction:
            d = {
                n: direction[n] if n == name else torch.zeros_like(p)
                for n, p in params.items()
            }
            out[name] = hvp(params, d)[name]
        return out

    return call


def make_call(args, template, data, names, direction, backend, harness, full, device):
    """Model on `device` and a zero-argument call returning `{name: HVP block}`.

    Inputs and directions are moved to the device and rounded to the parameter
    dtype here, outside the call.
    """
    model = backend_model(template, backend, device)
    if args.ops == "bob":
        patch_model(model)
        patch_loss_and_rope(model)
    language = args.model in LANGUAGE_MODELS
    x, y, upstream, _ = data
    x, y = (
        x.to(
            device=device,
            dtype=next(model.parameters()).dtype if not language else x.dtype,
        ),
        y.to(device),
    )
    d = {
        n: v.to(device=device, dtype=dict(model.named_parameters())[n].dtype)
        for n, v in direction.items()
    }
    if harness in FUNCTIONAL_HARNESSES:
        call = functional_hvp(model, x, y, d, full, language, harness == "compiled")
    elif harness == "pruned":

        def call():
            return pruned(model, x, y, d, full, language)

        if args.graph:
            call = graphed(call)
    else:
        # images stay on the CPU so the vendored .cuda() copy is inside the call
        source_data = upstream if language else [(x.cpu(), y.cpu())]
        h = make_hessian(args, model, source_data, names, device)
        method = upstream_hvp_method(full, language)
        seed = (
            torch.cat([d[n].reshape(-1) for n, p in model.named_parameters()])
            if full
            else {n: [v] for n, v in d.items()}
        )

        def call():
            with cpu_vendor(device), backward_ranges(), record_function("hvp_upstream"):
                output = getattr(h, method)(seed, 0, 0)
            if not full:
                return output
            result, offset = {}, 0
            for n, p in model.named_parameters():
                result[n] = output[offset : offset + p.numel()].reshape(p.shape)
                offset += p.numel()
            return result

    return model, call


def nonfinite(values):
    return {n: int((~torch.isfinite(v)).sum()) for n, v in values.items()}


def relative_l2(candidate, reference):
    """Relative L2 error per block and over all blocks, computed in FP64 on CPU.

    Nonfinite values are counted first; if any exist the errors are `None`.
    """
    counts = {"candidate": nonfinite(candidate), "reference": nonfinite(reference)}
    if any(v for c in counts.values() for v in c.values()):
        return dict(nonfinite=counts, per_block=None, relative_l2=None)
    errors, norms, blocks, maxabs = 0.0, 0.0, {}, {}
    for n in reference:
        a, b = (
            candidate[n].detach().cpu().double(),
            reference[n].detach().cpu().double(),
        )
        error, norm = float((a - b).square().sum()), float(b.square().sum())
        blocks[n] = math.sqrt(error) / max(math.sqrt(norm), 1e-30)
        maxabs[n] = float((a - b).abs().max())
        errors += error
        norms += norm
    return dict(
        nonfinite=counts,
        per_block=blocks,
        relative_l2=math.sqrt(errors) / max(math.sqrt(norms), 1e-30),
        max_abs=maxabs,
    )


def cleanup(model, device):
    model.zero_grad(set_to_none=True)
    cleanup_device(device)


def status_error(exc):
    return "oom" if is_oom_error(exc) else "failed"


def measured_call(call, device):
    """Output, synchronized wall seconds, and peak allocated bytes (CUDA only)."""
    sync_device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    out = call()
    sync_device(device)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return out, elapsed, peak


def save(result, path):
    """Write the record to `path` atomically; no-op without a path."""
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        tmp.replace(path)
