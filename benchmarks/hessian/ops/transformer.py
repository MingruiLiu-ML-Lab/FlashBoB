r"""Second-order rules for transformer operators.

Each rule is a chain of `torch.autograd.Function`s: the operator, its first
backward, and a hand-written backward of that first backward. The rules support
reverse-mode derivatives through second order, without autocast.

- `LayerNorm` and `GELU` keep the native forward and first backward.
- `CrossEntropy` keeps the native loss and uses the softmax Hessian
  $\mathrm{diag}(p) - pp^\top$.
- For CUDA FP32 inputs, the backward passes of `RMSNorm` and `SwiGLU` and every
  pass of `Rotary` are single Triton kernels.
- `SwiGLU` and `Linear` are callable, but `patch` does not install them because
  whole-model timings did not favor them.

The second-derivative algebra is ordinary PyTorch. On CUDA, under `no_grad`, it
is compiled with `torch.compile`, which fuses the pointwise operations and
reductions; FP32 results can then differ from native autograd in rounding.
"""

import math
import types

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F
from torch.profiler import record_function

CONSTANTS = {
    "sqrt_two": math.sqrt(2),
    "inv_sqrt_two_pi": 1 / math.sqrt(2 * math.pi),
    "gpt_layer_norm_eps": 1e-5,
    "pointwise_block": 512,
}


def evaluate(function, *args):
    """Call `function(*args)`, compiled with `torch.compile` on CUDA under `no_grad`.

    A `Function.forward` and a second backward without `create_graph` run under
    `no_grad`. Calls that build a graph stay uncompiled so they remain
    differentiable.
    """
    if args[0].is_cuda and not torch.is_grad_enabled():
        if not hasattr(function, "_compiled"):
            function._compiled = torch.compile(function, fullgraph=True)
        return function._compiled(*args)
    return function(*args)


def leading_sum(x):
    """Sum `[..., D]` over every dimension but the last; returns `[D]`."""
    return x.reshape(-1, x.shape[-1]).sum(0)


def second_order_only():
    """Reject a third derivative: the second backwards build no graph."""
    if torch.is_grad_enabled():
        raise NotImplementedError(
            "transformer rules support derivatives through second order only"
        )


def norm_first(g, x, w, r, centered):
    r"""First backward of $y = w z r$ over the last dimension; returns `(dx, dw)`.

    `g` is the output cotangent. If `centered` (LayerNorm),
    $z = x - \mathrm{mean}(x)$ and `r` `[..., 1]` is the reciprocal standard
    deviation; otherwise (RMSNorm) $z = x$ and `r` is the reciprocal root mean
    square.
    """
    z = x - x.mean(-1, keepdim=True) if centered else x
    h = g * w
    a = h - h.mean(-1, keepdim=True) if centered else h
    dx = r * (a - z * r.square() * (h * z).mean(-1, keepdim=True))
    return dx, leading_sum(g * z * r)


def norm_second(x, w, g, r, u, v, t, centered):
    """Backward of the first backward; returns the cotangents of `(x, w, g)`.

    `u`, `v`, `t` are the cotangents of `(dx, dw, db)`. The result includes the
    dependence of the mean and of `r` on `x`.
    """
    z = x - x.mean(-1, keepdim=True) if centered else x
    h = g * w
    a = h - h.mean(-1, keepdim=True) if centered else h
    b = u - u.mean(-1, keepdim=True) if centered else u
    hz = (h * z).mean(-1, keepdim=True)
    uz = (u * z).mean(-1, keepdim=True)
    uh = (u * a).mean(-1, keepdim=True)
    gv = g * v
    c = gv - gv.mean(-1, keepdim=True) if centered else gv
    gx = -r.pow(3) * (z * uh + a * uz + b * hz) + 3 * r.pow(5) * z * hz * uz
    gx = gx + r * (c - z * r.square() * (gv * z).mean(-1, keepdim=True))
    projected = r * (b - z * r.square() * uz)
    return gx, leading_sum(g * projected), w * projected + v * z * r + t


class NormFirst(torch.autograd.Function):
    """First backward of `LayerNorm` (`centered`) and `RMSNorm`."""

    @staticmethod
    def forward(ctx, x, w, bias, g, mean, r, centered):
        ctx.save_for_backward(x, w, g, r)
        ctx.centered = centered
        ctx.set_materialize_grads(False)
        if centered:
            return torch.ops.aten.native_layer_norm_backward(
                g, x, [x.shape[-1]], mean, r, w, bias, [True, True, bias is not None]
            )
        dx, dw = (
            rms_first_cuda(x, w, g, r)
            if x.is_cuda and x.dtype == torch.float32
            else evaluate(norm_first, g, x, w, r, False)
        )
        return dx, dw, None

    @staticmethod
    def backward(ctx, u, v, t):
        second_order_only()
        x, w, g, r = ctx.saved_tensors
        if not ctx.centered and x.is_cuda and x.dtype == torch.float32:
            with record_function("hvp_op::RMSNorm"):
                gx, gw, gg = rms_second_cuda(x, w, g, r, u, v)
            return gx, gw, None, gg, None, None, None
        u = torch.zeros_like(x) if u is None else u
        v = torch.zeros_like(w) if v is None else v
        t = torch.zeros_like(w) if t is None else t
        with record_function("hvp_op::" + ("LayerNorm" if ctx.centered else "RMSNorm")):
            gx, gw, gg = evaluate(norm_second, x, w, g, r, u, v, t, ctx.centered)
        return gx, gw, None, gg, None, None, None


class LayerNorm(torch.autograd.Function):
    """Layer normalization over the last dimension, with affine weight `[D]`."""

    @staticmethod
    def forward(ctx, x, w, bias, eps):
        out, mean, r = torch.native_layer_norm(x, [x.shape[-1]], w, bias, eps)
        ctx.save_for_backward(x, w, mean, r)
        ctx.bias = bias
        return out

    @staticmethod
    def backward(ctx, g):
        x, w, mean, r = ctx.saved_tensors
        dx, dw, db = NormFirst.apply(x, w, ctx.bias, g, mean, r, True)
        return dx, dw, db, None


class RMSNorm(torch.autograd.Function):
    r"""$y = w x \, (\mathrm{mean}(x^2) + \epsilon)^{-1/2}$ over the last dimension."""

    @staticmethod
    def forward(ctx, x, w, eps):
        r = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(x, w, r)
        return w * (x * r)

    @staticmethod
    def backward(ctx, g):
        x, w, r = ctx.saved_tensors
        dx, dw, _ = NormFirst.apply(x, w, None, g, None, r, False)
        return dx, dw, None


def gelu_second(x, g, u):
    r"""Backward of $g \, \mathrm{GELU}'(x)$ with cotangent `u`, for `(x, g)`.

    $\mathrm{GELU}''(x) = \phi(x)(2 - x^2)$ with $\phi$ the standard normal
    density.
    """
    density = torch.exp(-0.5 * x.square()) * CONSTANTS["inv_sqrt_two_pi"]
    derivative = 0.5 * (1 + torch.erf(x / CONSTANTS["sqrt_two"])) + x * density
    return u * g * density * (2 - x.square()), u * derivative


class GELUFirst(torch.autograd.Function):
    """First backward of `GELU`."""

    @staticmethod
    def forward(ctx, x, g):
        ctx.save_for_backward(x, g)
        return torch.ops.aten.gelu_backward(g, x, approximate="none")

    @staticmethod
    def backward(ctx, u):
        second_order_only()
        return evaluate(gelu_second, *ctx.saved_tensors, u)


class GELU(torch.autograd.Function):
    """Exact (erf) GELU."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return F.gelu(x, approximate="none")

    @staticmethod
    def backward(ctx, g):
        return GELUFirst.apply(ctx.saved_tensors[0], g)


def swiglu_first(a, b, g):
    """First backward of `silu(a) * b` with output cotangent `g`; returns `(da, db)`."""
    return torch.ops.aten.silu_backward(g * b, a), g * F.silu(a)


def swiglu_second(a, b, g, u, v):
    """Backward of `swiglu_first` with cotangents `(u, v)`, for `(a, b, g)`."""
    s = a.sigmoid()
    first = s * (1 + a * (1 - s))
    second = s * (1 - s) * (2 + a * (1 - 2 * s))
    return g * (u * b * second + v * first), g * u * first, u * b * first + v * (a * s)


class SwiGLUFirst(torch.autograd.Function):
    """First backward of `SwiGLU`."""

    @staticmethod
    def forward(ctx, a, b, g):
        ctx.save_for_backward(a, b, g)
        ctx.set_materialize_grads(False)
        return (
            swiglu_first_cuda(a, b, g)
            if a.is_cuda and a.dtype == torch.float32
            else evaluate(swiglu_first, a, b, g)
        )

    @staticmethod
    def backward(ctx, u, v):
        second_order_only()
        a, b, g = ctx.saved_tensors
        if a.is_cuda and a.dtype == torch.float32:
            return swiglu_second_cuda(a, b, g, u, v)
        u = torch.zeros_like(a) if u is None else u
        v = torch.zeros_like(b) if v is None else v
        return evaluate(swiglu_second, a, b, g, u, v)


class SwiGLU(torch.autograd.Function):
    """`silu(a) * b`."""

    @staticmethod
    def forward(ctx, a, b):
        # the CUDA kernels index both inputs as flat arrays of one size
        if a.shape != b.shape:
            raise ValueError(f"SwiGLU inputs must have equal shapes, got {a.shape} and {b.shape}")
        ctx.save_for_backward(a, b)
        return F.silu(a) * b

    @staticmethod
    def backward(ctx, g):
        return SwiGLUFirst.apply(*ctx.saved_tensors, g)


def ce_first(logp, targets, g, count, ignore):
    r"""Gradient of the mean cross-entropy in the logits: $g\,(p - e_y) / n$.

    `logp` is `[M, V]` log-probabilities, `targets` is `[M]`, and `count` is the
    number $n$ of targets that differ from `ignore`; ignored rows get zero.
    """
    p = logp.exp()
    valid = targets != ignore
    grad = p * (g / count) * valid[:, None]
    correction = -(g / count) * valid.to(p.dtype)[:, None]
    index = torch.where(valid, targets, 0)
    return grad.scatter_add(1, index[:, None], correction)


def ce_second(logp, targets, g, count, ignore, u, need_scale_grad):
    r"""Backward of `ce_first` with cotangent `u` `[M, V]`, for the logits and `g`.

    The logit term is $g\,(\mathrm{diag}(p) - pp^\top)\,u / n$ per row. The
    cotangent of `g` is computed only if `need_scale_grad`.
    """
    p = logp.exp()
    valid = (targets != ignore).to(p.dtype)
    dot = (u * p).sum(-1, keepdim=True)
    gz = (g / count) * valid[:, None] * p * (u - dot)
    gg = None
    if need_scale_grad:
        index = torch.where(targets != ignore, targets, 0)
        selected = u.gather(1, index[:, None]).squeeze(1)
        gg = ((dot.squeeze(1) - selected) * valid).sum() / count
    return gz, gg


class CrossEntropyFirst(torch.autograd.Function):
    """First backward of `CrossEntropy`."""

    @staticmethod
    def forward(ctx, logits, logp, targets, g, count, ignore):
        ctx.save_for_backward(logp, targets, g, count)
        ctx.ignore = ignore
        return evaluate(ce_first, logp, targets, g, count, ignore)

    @staticmethod
    def backward(ctx, u):
        second_order_only()
        logp, targets, g, count = ctx.saved_tensors
        gz, gg = evaluate(
            ce_second, logp, targets, g, count, ctx.ignore, u, ctx.needs_input_grad[3]
        )
        return gz, None, None, gg, None, None


class CrossEntropy(torch.autograd.Function):
    """Mean cross-entropy of logits `[M, V]` and targets `[M]` that skips `ignore`."""

    @staticmethod
    def forward(ctx, logits, targets, ignore):
        # the backwards reuse the native log-probabilities and valid-target count;
        # the logits are saved because they are the edge the Hessian flows to
        logp = F.log_softmax(logits, -1)
        loss, count = torch.ops.aten.nll_loss_forward(logp, targets, None, 1, ignore)
        ctx.save_for_backward(logits, logp, targets, count.clamp_min(1))
        ctx.ignore = ignore
        return loss

    @staticmethod
    def backward(ctx, g):
        logits, logp, targets, count = ctx.saved_tensors
        return (
            CrossEntropyFirst.apply(logits, logp, targets, g, count, ctx.ignore),
            None,
            None,
        )


def rotary_forward(x, cosine, sine, dim):
    """Rotate the first `dim` features of `x` `[B, H, N, D]`; the rest pass through.

    `cosine` and `sine` are `[N, dim]`. Features `i` and `i + dim / 2` form a pair.
    """
    first, second = x[..., :dim].chunk(2, -1)
    c, s = cosine[None, None], sine[None, None]
    return torch.cat(
        (
            torch.cat((first, second), -1) * c + torch.cat((-second, first), -1) * s,
            x[..., dim:],
        ),
        -1,
    )


def rotary_backward(g, cosine, sine, dim):
    """Transpose of `rotary_forward` applied to the cotangent `g`.

    The two halves of each table may differ, so the transpose is written out
    instead of applying the inverse rotation.
    """
    first, second = g[..., :dim].chunk(2, -1)
    c1, c2 = cosine.chunk(2, -1)
    s1, s2 = sine.chunk(2, -1)
    return torch.cat(
        (
            first * c1[None, None] + second * s2[None, None],
            second * c2[None, None] - first * s1[None, None],
            g[..., dim:],
        ),
        -1,
    )


class RotaryFirst(torch.autograd.Function):
    """First backward of `Rotary`."""

    @staticmethod
    def forward(ctx, g, cosine, sine, dim):
        ctx.save_for_backward(cosine, sine)
        ctx.dim = dim
        return (
            rotary_cuda(g, cosine, sine, dim, True)
            if g.is_cuda and g.dtype == torch.float32
            else evaluate(rotary_backward, g, cosine, sine, dim)
        )

    @staticmethod
    def backward(ctx, u):
        second_order_only()
        value = (
            rotary_cuda(u, *ctx.saved_tensors, ctx.dim, False)
            if u.is_cuda and u.dtype == torch.float32
            else evaluate(rotary_forward, u, *ctx.saved_tensors, ctx.dim)
        )
        return value, None, None, None


class Rotary(torch.autograd.Function):
    """Rotary position embedding with constant `cosine` and `sine` tables."""

    @staticmethod
    def forward(ctx, x, cosine, sine, dim):
        if cosine.requires_grad or sine.requires_grad:
            raise NotImplementedError(
                "rotary rule treats trigonometric caches as constants"
            )
        ctx.save_for_backward(cosine, sine)
        ctx.dim = dim
        return (
            rotary_cuda(x, cosine, sine, dim, False)
            if x.is_cuda and x.dtype == torch.float32
            else evaluate(rotary_forward, x, cosine, sine, dim)
        )

    @staticmethod
    def backward(ctx, g):
        return RotaryFirst.apply(g, *ctx.saved_tensors, ctx.dim), None, None, None


def linear_first(x, w, g):
    """First backward of `F.linear(x, w, bias)`; returns `(dx, dw, db)`."""
    return (
        g @ w,
        g.reshape(-1, g.shape[-1]).T @ x.reshape(-1, x.shape[-1]),
        leading_sum(g),
    )


class LinearFirst(torch.autograd.Function):
    """First backward of `Linear`."""

    @staticmethod
    def forward(ctx, x, w, g, has_bias):
        ctx.save_for_backward(x, w, g)
        ctx.set_materialize_grads(False)
        dx, dw, db = linear_first(x, w, g)
        return dx, dw, db if has_bias else None

    @staticmethod
    def backward(ctx, u, v, t):
        second_order_only()
        x, w, g = ctx.saved_tensors
        gx = None if v is None else g @ v
        gw = (
            None
            if u is None
            else g.reshape(-1, g.shape[-1]).T @ u.reshape(-1, u.shape[-1])
        )
        gg = None
        if u is not None:
            gg = u @ w.T
        if v is not None:
            value = x @ v.T
            gg = value if gg is None else gg + value
        if t is not None:
            gg = t.expand_as(g) if gg is None else gg + t
        return gx, gw, gg, None


class Linear(torch.autograd.Function):
    """`F.linear(x, w, bias)`."""

    @staticmethod
    def forward(ctx, x, w, bias):
        ctx.save_for_backward(x, w)
        ctx.has_bias = bias is not None
        return F.linear(x, w, bias)

    @staticmethod
    def backward(ctx, g):
        dx, dw, db = LinearFirst.apply(*ctx.saved_tensors, g, ctx.has_bias)
        return dx, dw, db


def layer_norm_forward(module, x):
    # a LayerNorm matched by class name may not store eps
    eps = getattr(module, "eps", CONSTANTS["gpt_layer_norm_eps"])
    return LayerNorm.apply(x, module.weight, module.bias, eps)


def rms_norm_forward(module, x):
    return RMSNorm.apply(x, module.weight, module.eps)


def gelu_forward(module, x):
    return GELU.apply(x)


def patch(model):
    """Swap LayerNorm, RMSNorm and exact GELU forwards in place; returns the count.

    Modules are matched by class name for the two norms, which must hold a 1-D
    affine weight, and repeated calls swap nothing new. A model with a parameter
    that is neither FP32 nor FP64 is left unchanged. Cross-entropy and rotary
    embeddings are function calls inside a model's forward, so the caller applies
    `CrossEntropy` and `Rotary` there.
    """
    count = 0
    if any(p.dtype not in (torch.float32, torch.float64) for p in model.parameters()):
        return 0
    for module in model.modules():
        if getattr(module, "_bob_transformer_patched", False):
            continue
        kind = type(module).__name__
        forward = None
        if (
            kind == "LayerNorm"
            and module.weight is not None
            and module.weight.ndim == 1
        ):
            forward = layer_norm_forward
        elif (
            kind == "RMSNorm"
            and module.eps is not None
            and module.weight is not None
            and module.weight.ndim == 1
        ):
            forward = rms_norm_forward
        elif isinstance(module, nn.GELU) and module.approximate == "none":
            forward = gelu_forward
        if forward is not None:
            module.forward = types.MethodType(forward, module)
            module._bob_transformer_patched = True
            count += 1
    return count


# CUDA FP32 kernels for the RMSNorm, SwiGLU and rotary rules: one launch per
# pass, with no zero tensor allocated for an absent cotangent. other dtypes and
# devices use the PyTorch algebra above.
@triton.jit
def _rms_first_kernel(X, W, G, R, DX, DW, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    x = tl.load(X + row * D + j, j < D, 0)
    g = tl.load(G + row * D + j, j < D, 0)
    w = tl.load(W + j, j < D, 0)
    r = tl.load(R + row)
    h = g * w
    hz = tl.sum(h * x, 0) / D
    tl.store(DX + row * D + j, r * (h - x * r * r * hz), j < D)
    tl.store(DW + row * D + j, g * x * r, j < D)


@triton.jit
def _rms_second_kernel(
    X,
    W,
    G,
    R,
    U,
    V,
    GX,
    GW,
    GG,
    D: tl.constexpr,
    HAS_U: tl.constexpr,
    HAS_V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    x = tl.load(X + row * D + j, j < D, 0)
    g = tl.load(G + row * D + j, j < D, 0)
    w = tl.load(W + j, j < D, 0)
    u = (
        tl.load(U + row * D + j, j < D, 0)
        if HAS_U
        else tl.full((BLOCK,), 0, tl.float32)
    )
    v = tl.load(V + j, j < D, 0) if HAS_V else tl.full((BLOCK,), 0, tl.float32)
    r = tl.load(R + row)
    h = g * w
    hz = tl.sum(h * x, 0) / D
    uz = tl.sum(u * x, 0) / D
    uh = tl.sum(u * h, 0) / D
    gv = g * v
    gvz = tl.sum(gv * x, 0) / D
    r2 = r * r
    r3 = r2 * r
    r5 = r3 * r2
    gx = -r3 * (x * uh + h * uz + u * hz) + 3 * r5 * x * hz * uz
    gx += r * (gv - x * r2 * gvz)
    projected = r * (u - x * r2 * uz)
    tl.store(GX + row * D + j, gx, j < D)
    tl.store(GW + row * D + j, g * projected, j < D)
    tl.store(GG + row * D + j, w * projected + v * x * r, j < D)


def rms_first_cuda(x, w, g, r):
    width = x.shape[-1]
    dx, partial = (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format),
    )
    _rms_first_kernel[(x.numel() // width,)](
        x.contiguous(),
        w.contiguous(),
        g.contiguous(),
        r,
        dx,
        partial,
        width,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return dx, leading_sum(partial)


def rms_second_cuda(x, w, g, r, u, v):
    width = x.shape[-1]
    gx, partial, gg = (
        torch.empty_like(x, memory_format=torch.contiguous_format) for _ in range(3)
    )
    _rms_second_kernel[(x.numel() // width,)](
        x.contiguous(),
        w.contiguous(),
        g.contiguous(),
        r,
        x if u is None else u.contiguous(),
        w if v is None else v.contiguous(),
        gx,
        partial,
        gg,
        width,
        u is not None,
        v is not None,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return gx, leading_sum(partial), gg


@triton.jit
def _swiglu_first_kernel(A, B, G, DA, DB, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + i, i < N, 0)
    b = tl.load(B + i, i < N, 0)
    g = tl.load(G + i, i < N, 0)
    s = 1 / (1 + tl.exp(-a))
    first = s * (1 + a * (1 - s))
    tl.store(DA + i, g * b * first, i < N)
    tl.store(DB + i, g * a * s, i < N)


@triton.jit
def _swiglu_second_kernel(
    A,
    B,
    G,
    U,
    V,
    GA,
    GB,
    GG,
    N: tl.constexpr,
    HAS_U: tl.constexpr,
    HAS_V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + i, i < N, 0)
    b = tl.load(B + i, i < N, 0)
    g = tl.load(G + i, i < N, 0)
    u = tl.load(U + i, i < N, 0) if HAS_U else tl.full((BLOCK,), 0, tl.float32)
    v = tl.load(V + i, i < N, 0) if HAS_V else tl.full((BLOCK,), 0, tl.float32)
    s = 1 / (1 + tl.exp(-a))
    first = s * (1 + a * (1 - s))
    second = s * (1 - s) * (2 + a * (1 - 2 * s))
    tl.store(GA + i, g * (u * b * second + v * first), i < N)
    tl.store(GB + i, g * u * first, i < N)
    tl.store(GG + i, u * b * first + v * a * s, i < N)


def swiglu_first_cuda(a, b, g):
    da, db = (
        torch.empty_like(a, memory_format=torch.contiguous_format) for _ in range(2)
    )
    block = CONSTANTS["pointwise_block"]
    _swiglu_first_kernel[(triton.cdiv(a.numel(), block),)](
        a.contiguous(),
        b.contiguous(),
        g.contiguous(),
        da,
        db,
        a.numel(),
        block,
        enable_fp_fusion=False,
    )
    return da, db


def swiglu_second_cuda(a, b, g, u, v):
    ga, gb, gg = (
        torch.empty_like(a, memory_format=torch.contiguous_format) for _ in range(3)
    )
    block = CONSTANTS["pointwise_block"]
    _swiglu_second_kernel[(triton.cdiv(a.numel(), block),)](
        a.contiguous(),
        b.contiguous(),
        g.contiguous(),
        a if u is None else u.contiguous(),
        b if v is None else v.contiguous(),
        ga,
        gb,
        gg,
        a.numel(),
        u is not None,
        v is not None,
        block,
        enable_fp_fusion=False,
    )
    return ga, gb, gg


@triton.jit
def _rotary_kernel(
    X,
    C,
    S,
    Y,
    N: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    ROT: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    feature = i % D
    position = (i // D) % T
    first = feature < ROT // 2
    paired = feature + tl.where(first, ROT // 2, -ROT // 2)
    x = tl.load(X + i, i < N, 0)
    partner = tl.load(X + i + paired - feature, (i < N) & (feature < ROT), 0)
    c = tl.load(C + position * ROT + feature, (i < N) & (feature < ROT), 0)
    sf = paired if TRANSPOSE else feature
    s = tl.load(S + position * ROT + sf, (i < N) & (feature < ROT), 0)
    sign = tl.where(first, 1.0, -1.0) if TRANSPOSE else tl.where(first, -1.0, 1.0)
    y = tl.where(feature < ROT, x * c + sign * partner * s, x)
    tl.store(Y + i, y, i < N)


def rotary_cuda(x, cosine, sine, dim, transpose):
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    block = CONSTANTS["pointwise_block"]
    _rotary_kernel[(triton.cdiv(x.numel(), block),)](
        x.contiguous(),
        cosine.contiguous(),
        sine.contiguous(),
        out,
        x.numel(),
        x.shape[-1],
        x.shape[-2],
        dim,
        transpose,
        block,
        enable_fp_fusion=False,
    )
    return out
