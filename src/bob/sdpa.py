"""Scaled dot-product attention with a Triton FlashBoB second backward."""

import math
import numbers
import operator

import torch
import torch.autograd.forward_ad as fwAD
from torch.autograd import Function

from bob import attention
from bob.attention import effective_window, sdpa_jvp_math, sdpa_math
from bob.kernels import gqa, jvp, rectangular, square

__all__ = ["sdpa_bob", "sdpa_jvp"]

CUDA_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
CUDA_HEAD_DIMS = (32, 48, 64, 128)
CPU_DTYPES = CUDA_DTYPES


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool,
    scale: float | None,
    window_size: int,
    q_offset: int | None,
    k_offset: int,
) -> int:
    """Validate every public argument before selecting a backend."""
    if torch._C._are_functorch_transforms_active():
        raise NotImplementedError(
            "torch.func transforms are unsupported; use torch.autograd reverse "
            "mode through second order"
        )

    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.ndim != 4:
            raise ValueError(
                f"{name} must be rank 4 [B, H, N, D], got shape {tuple(tensor.shape)}"
            )

    if any(dimension <= 0 for tensor in (q, k, v) for dimension in tensor.shape):
        raise ValueError(
            "q, k, and v dimensions must all be positive, got "
            f"q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)}"
        )
    if v.shape != k.shape:
        raise ValueError(
            f"v shape {tuple(v.shape)} must exactly match k shape {tuple(k.shape)}"
        )
    if q.shape[0] != k.shape[0]:
        raise ValueError(
            "q, k, and v must have the same batch size, got "
            f"{q.shape[0]}, {k.shape[0]}, and {v.shape[0]}"
        )
    if q.shape[-1] != k.shape[-1]:
        raise ValueError(
            "q, k, and v must have the same head dimension, got "
            f"{q.shape[-1]}, {k.shape[-1]}, and {v.shape[-1]}"
        )
    if q.shape[1] % k.shape[1]:
        raise ValueError(
            f"query heads H_Q={q.shape[1]} must be divisible by KV heads H_KV={k.shape[1]}"
        )
    if not (q.device == k.device == v.device):
        raise ValueError(
            "q, k, and v must be on the same device, got "
            f"q={q.device} k={k.device} v={v.device}"
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(
            "q, k, and v must have the same dtype, got "
            f"q={q.dtype} k={k.dtype} v={v.dtype}"
        )

    supported_dtypes = CUDA_DTYPES if q.device.type == "cuda" else CPU_DTYPES
    if q.dtype not in supported_dtypes:
        names = ", ".join(str(dtype) for dtype in supported_dtypes)
        raise TypeError(f"q, k, and v dtype must be one of {{{names}}}, got {q.dtype}")
    if q.device.type == "cuda" and q.shape[-1] not in CUDA_HEAD_DIMS:
        raise ValueError(
            f"CUDA head dimension D must be one of {CUDA_HEAD_DIMS}, got {q.shape[-1]}"
        )

    # a string or an integer would be read by its truth value and change the mask
    if not isinstance(is_causal, bool):
        raise TypeError(f"is_causal must be bool, got {type(is_causal).__name__}")
    window_size = _nonnegative_integer("window_size", window_size)
    if window_size > 0 and not is_causal:
        raise NotImplementedError("window_size>0 requires is_causal=True")
    if q_offset is not None:
        _nonnegative_integer("q_offset", q_offset)
    _nonnegative_integer("k_offset", k_offset)
    if q.device.type == "cuda" and q.dtype == torch.float32 and (
        q.shape[1] != k.shape[1] or q.shape[-2] != k.shape[-2] or window_size
        or (q_offset is not None and q_offset != k_offset)
    ):
        raise NotImplementedError(
            "FP32 CUDA attention requires equal query and key heads and lengths and no window"
        )

    if scale is not None:
        # True would scale by 1, and a tensor would carry a graph into the kernels
        if isinstance(scale, bool) or not isinstance(scale, numbers.Real):
            raise TypeError(f"scale must be a finite positive number, got {scale!r}")
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError(f"scale must be a finite positive number, got {scale!r}")
    return window_size


def _nonnegative_integer(name: str, value: int) -> int:
    # a float would be truncated and True read as 1, silently changing the mask
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        value = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer, got {value!r}") from error
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _check_gqa_support(q: torch.Tensor, k: torch.Tensor, *, window_size: int) -> None:
    if q.device.type != "cuda":
        raise NotImplementedError("FlashBoB GQA/MQA requires CUDA")
    if q.dtype != torch.bfloat16:
        raise TypeError("FlashBoB GQA/MQA requires bfloat16")
    if window_size > 0:
        raise NotImplementedError("FlashBoB GQA/MQA does not support sliding windows")
    if q.shape[1] // k.shape[1] > 32:
        raise NotImplementedError("FlashBoB GQA/MQA supports grouping factors up to 32")


def _first_backward(q, k, v, dO, out, lse, meta, *, q_offset, k_offset,
                    is_causal, window_size, scale):
    """Run the first attention backward on contiguous saved tensors."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    dO, out, lse = dO.contiguous(), out.contiguous(), lse.contiguous()
    if q_offset is not None:
        grads = rectangular.rect_first_backward(
            dO,
            q,
            k,
            v,
            out,
            lse,
            q_offset=q_offset,
            k_offset=k_offset,
            is_causal=is_causal,
            window_size=window_size,
            scale=scale,
        )
        return (q, k, v, dO, out, lse), grads

    aux = attention.aux_from_meta(out, lse, meta)
    grads = attention.first_backward(
        dO,
        q,
        k,
        v,
        aux,
        is_causal=is_causal,
        window_size=window_size,
        scale=scale,
    )
    return (q, k, v, dO, out, lse), grads


def _second_backward(q, k, v, out, lse, dO, dQ, ddQ, ddK, ddV, *,
                     q_offset, k_offset, is_causal, window_size, scale):
    if q.shape[-1] == 48:
        raise NotImplementedError(
            "the second backward does not support head dimension 48"
        )
    zero_tangents = (ddQ is None, ddK is None, ddV is None)
    ddQ = q if ddQ is None else ddQ.contiguous()
    ddK = k if ddK is None else ddK.contiguous()
    ddV = v if ddV is None else ddV.contiguous()

    if q_offset is not None:
        return rectangular.bob_2pass_rect(
            q,
            k,
            v,
            out,
            lse,
            dO,
            ddQ,
            ddK,
            ddV,
            q_offset=q_offset,
            k_offset=k_offset,
            causal=is_causal,
            window_size=window_size,
            scale=scale,
            bf16_source_dots=q.dtype == torch.bfloat16,
            dQ=dQ,
            reuse_dq=True,
            zero_tangents=zero_tangents,
        )
    if q.shape[1] != k.shape[1]:
        return gqa.bob_gqa(
            q,
            k,
            v,
            out,
            lse,
            dO,
            ddQ,
            ddK,
            ddV,
            causal=is_causal,
            dQ=dQ.contiguous(),
            zero_tangents=zero_tangents,
            scale=scale,
        )
    return square.bob_2pass(
        q,
        k,
        v,
        out,
        lse,
        dO,
        ddQ,
        ddK,
        ddV,
        causal=is_causal,
        window_size=window_size,
        dQ=dQ.contiguous(),
        reuse_dq=True,
        bf16_source_dots=q.dtype == torch.bfloat16,
        zero_tangents=zero_tangents,
        scale=scale,
    )


class BoBSecondOrder(Function):
    """Differentiate PyTorch's first attention backward with Triton."""

    @staticmethod
    def forward(ctx, q, k, v, dO, out, lse, meta, q_offset, k_offset,
                is_causal, window_size, scale, k_centered, v_centered):
        ctx.set_materialize_grads(False)
        # k and v stay inputs so their gradients reach the graph; the kernels read
        # the centered copies, which have the same derivatives (see SDPAWithBoB)
        (q, k, v, dO, out, lse), (dQ, dK, dV) = _first_backward(
            q,
            k_centered,
            v_centered,
            dO,
            out,
            lse,
            meta,
            q_offset=q_offset,
            k_offset=k_offset,
            is_causal=is_causal,
            window_size=window_size,
            scale=scale,
        )
        if q_offset is None:
            lse = attention.lse_rows(lse, q.shape[-2])
        ctx.save_for_backward(
            q,
            k,
            v,
            out,
            lse,
            dO,
            dQ,
        )
        ctx.q_offset = q_offset
        ctx.k_offset = k_offset
        ctx.is_causal = is_causal
        ctx.window_size = window_size
        ctx.scale = scale
        return dQ, dK, dV

    @staticmethod
    def backward(ctx, ddQ, ddK, ddV):
        # Raw Triton launches cannot record a derivative graph for third order.
        if torch.is_grad_enabled():
            raise RuntimeError(
                "FlashBoB third-order differentiation is unsupported; "
                "compute the second derivative with create_graph=False"
            )
        q, k, v, out, lse, dO, dQ = ctx.saved_tensors
        grads = _second_backward(
            q,
            k,
            v,
            out,
            lse,
            dO,
            dQ,
            ddQ,
            ddK,
            ddV,
            q_offset=ctx.q_offset,
            k_offset=ctx.k_offset,
            is_causal=ctx.is_causal,
            window_size=ctx.window_size,
            scale=ctx.scale,
        )
        return (*grads, None, None, None, None, None, None, None, None, None, None)


class SDPAWithBoB(Function):
    @staticmethod
    def forward(ctx, q, k, v, q_offset, k_offset, is_causal, window_size, scale):
        ctx.set_materialize_grads(False)
        # FP32 activations develop a large per-head common-mode vector, which leaks
        # into the q-side derivatives through the not-exactly-zero row sums of the
        # kernels' rounded statistics. Every output derivative is invariant to
        # shifting k and v by a constant, and O shifts by the value shift, so the
        # kernels run on centered k and v and the mean is added back to O. Only FP32:
        # re-rounding centered values to FP16/BF16 storage cost more accuracy than it
        # saved in whole-model HVPs.
        k_centered, v_centered, v_mean = k, v, None
        if q.dtype == torch.float32:
            v_mean = v.mean(-2, keepdim=True)
            k_centered, v_centered = k - k.mean(-2, keepdim=True), v - v_mean
        if q_offset is None:
            aux = attention.forward(
                q,
                k_centered,
                v_centered,
                is_causal=is_causal,
                window_size=window_size,
                scale=scale,
            )
            out, lse, meta = aux.out, aux.lse, aux.meta()
        else:
            out, lse = rectangular.rect_forward(
                q,
                k_centered,
                v_centered,
                q_offset=q_offset,
                k_offset=k_offset,
                is_causal=is_causal,
                window_size=window_size,
                scale=scale,
            )
            meta = None
        # originals keep the graph edges; the centered copies are values only
        ctx.save_for_backward(q, k, v, out, lse, k_centered, v_centered)
        ctx.meta = meta
        ctx.q_offset = q_offset
        ctx.k_offset = k_offset
        ctx.is_causal = is_causal
        ctx.window_size = window_size
        ctx.scale = scale
        return out if v_mean is None else out + v_mean

    @staticmethod
    def backward(ctx, dO):
        # BoB returns no cotangent for its saved output. Avoid a first backward
        # on an autograd-materialized zero when no downstream g_O exists.
        if dO is None:
            return (None,) * 8
        q, k, v, out, lse, k_centered, v_centered = ctx.saved_tensors
        if not torch.is_grad_enabled():
            dQ, dK, dV = _first_backward(
                q,
                k_centered,
                v_centered,
                dO,
                out,
                lse,
                ctx.meta,
                q_offset=ctx.q_offset,
                k_offset=ctx.k_offset,
                is_causal=ctx.is_causal,
                window_size=ctx.window_size,
                scale=ctx.scale,
            )[1]
            return dQ, dK, dV, None, None, None, None, None
        dQ, dK, dV = BoBSecondOrder.apply(
            q,
            k,
            v,
            dO,
            out,
            lse,
            ctx.meta,
            ctx.q_offset,
            ctx.k_offset,
            ctx.is_causal,
            ctx.window_size,
            ctx.scale,
            k_centered,
            v_centered,
        )
        return dQ, dK, dV, None, None, None, None, None


def _infer_q_offset(q_len: int, k_len: int, *, q_offset: int | None,
                    k_offset: int, is_causal: bool) -> int:
    if q_offset is not None:
        return q_offset
    if is_causal and q_len != k_len:
        return k_offset + max(0, k_len - q_len)
    return k_offset


def _effective_rect_window(q_len: int, q_offset: int, k_offset: int,
                           window_size: int) -> int:
    if window_size >= q_offset - k_offset + q_len:
        return 0
    return window_size


def sdpa_bob(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
    scale: float | None = None,
    window_size: int = 0,
    q_offset: int | None = None,
    k_offset: int = 0,
) -> torch.Tensor:
    """Compute SDPA with a FlashBoB second backward.

    Tensors use [batch, heads, sequence, head_dim] layout. CUDA supports FP16
    and BF16 with head dimensions 32, 48, 64, or 128, and FP32 for square MHA without
    a window (efficient-attention front end, TF32x3 second backward, reverse mode
    only). Square BF16 attention also
    supports grouped and multi-query heads. Grouped heads cannot be combined
    with rectangular geometry or a sliding window.

    CPU calls PyTorch's differentiable math implementation. It is intended as
    a correctness fallback and accepts any positive head dimension.

    CUDA reverse mode supports derivatives through second order. Building a
    graph for the second derivative raises because third-order differentiation
    is unsupported. D=48 supports first order only, for square FP16/BF16 MHA
    without a window; its second derivative raises NotImplementedError.

    Forward-mode AD dual tensors (`torch.autograd.forward_ad`) are accepted.
    On CUDA they take the `sdpa_jvp` path, so square attention
    without a sliding window is required, and the result is not differentiable
    in reverse mode: call under `torch.no_grad()` when any input requires grad.
    """
    window_size = _validate_inputs(
        q,
        k,
        v,
        is_causal=is_causal,
        scale=scale,
        window_size=window_size,
        q_offset=q_offset,
        k_offset=k_offset,
    )
    # CPU duals need no branch: the math fallback is plain differentiable torch
    dual = q.device.type == "cuda" and any(
        fwAD.unpack_dual(t).tangent is not None for t in (q, k, v)
    )
    k_offset = operator.index(k_offset)
    q_offset = _infer_q_offset(
        q.shape[-2],
        k.shape[-2],
        q_offset=None if q_offset is None else operator.index(q_offset),
        k_offset=k_offset,
        is_causal=is_causal,
    )
    # a query with no visible key has an empty softmax, whose output is NaN
    if is_causal and (
        q_offset < k_offset
        or (window_size and q_offset + q.shape[-2] - window_size >= k_offset + k.shape[-2])
    ):
        raise ValueError(
            "every query must attend to at least one key: got "
            f"q_offset={q_offset}, k_offset={k_offset}, window_size={window_size}"
        )
    is_rectangular = q.shape[-2] != k.shape[-2] or q_offset != k_offset
    is_grouped = q.shape[1] != k.shape[1]

    if q.is_cuda and q.shape[-1] == 48 and not dual and (
        is_rectangular or is_grouped or window_size or q.dtype == torch.float32
    ):
        raise NotImplementedError(
            "head dimension 48 in reverse mode requires square FP16 or BF16 MHA "
            "without a window"
        )

    if is_rectangular:
        if dual:
            raise NotImplementedError(
                "forward-mode AD on CUDA requires equal query and key lengths and offsets"
            )
        if is_grouped:
            raise NotImplementedError(
                "FlashBoB GQA/MQA does not support rectangular attention"
            )
        window_size = _effective_rect_window(
            q.shape[-2], q_offset, k_offset, window_size
        )
        if q.device.type != "cuda":
            return rectangular.sdpa_math_rect(
                q,
                k,
                v,
                q_offset=q_offset,
                k_offset=k_offset,
                is_causal=is_causal,
                window_size=window_size,
                scale=scale,
            )
        return SDPAWithBoB.apply(
            q, k, v, q_offset, k_offset, is_causal, window_size, scale
        )

    window_size = effective_window(
        q.shape[-2], window_size, is_causal=is_causal
    )
    if dual:
        if window_size:
            raise NotImplementedError("forward-mode AD on CUDA does not support sliding windows")
        return fwAD.make_dual(
            *sdpa_jvp(*_dual_operands(q, k, v), is_causal=is_causal, scale=scale)
        )
    if is_grouped:
        _check_gqa_support(q, k, window_size=window_size)
    if q.device.type != "cuda":
        return sdpa_math(
            q,
            k,
            v,
            is_causal=is_causal,
            scale=scale,
            window_size=window_size,
        )
    return SDPAWithBoB.apply(
        q, k, v, None, None, is_causal, window_size, scale
    )


def _dual_operands(q, k, v):
    """Primals then tangents of forward-AD inputs; a missing tangent is zero."""
    primals, tangents = zip(*(fwAD.unpack_dual(t) for t in (q, k, v)))
    # zeros_like keeps a projection view's strides, so no layout copy follows
    tangents = tuple(
        torch.zeros_like(p) if t is None else t for p, t in zip(primals, tangents)
    )
    return (*primals, *tangents)


def sdpa_jvp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u_q: torch.Tensor,
    u_k: torch.Tensor,
    u_v: torch.Tensor,
    *,
    is_causal: bool = False,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Attention output and its forward-mode tangent, $(O, \dot O)$.

    `q, u_q` are $[B,H_Q,N,D]$ and `k, v, u_k, u_v` are $[B,H_{KV},N,D]$ with
    $H_{KV}$ dividing $H_Q$; each tangent matches its primal's shape, dtype
    and device. CUDA computes both outputs with a Triton kernel for FP16 or
    BF16 with $D\in\{32,48,64,128\}$, dense or causal; strided views with unit
    feature stride are read without copies. CPU uses a materialized math
    reference. Equal query and key lengths only, no sliding window.

    D=48 pads features to 64 and slices the outputs, adding linear-size copies.
    The other supported dimensions use one launch without these copies.

    The result is not differentiable in reverse mode. Inputs that require
    grad are rejected unless grad is disabled.
    """
    _validate_inputs(
        q, k, v, is_causal=is_causal, scale=scale, window_size=0, q_offset=None, k_offset=0,
    )
    for name, primal, tangent in (("u_q", q, u_q), ("u_k", k, u_k), ("u_v", v, u_v)):
        if (tangent.shape, tangent.dtype, tangent.device) != (primal.shape, primal.dtype, primal.device):
            raise ValueError(
                f"{name} must match its primal's shape, dtype and device, got "
                f"{tuple(tangent.shape)} {tangent.dtype} {tangent.device} for "
                f"{tuple(primal.shape)} {primal.dtype} {primal.device}"
            )
    operands = (q, k, v, u_q, u_k, u_v)
    if any(fwAD.unpack_dual(t).tangent is not None for t in operands):
        raise NotImplementedError(
            "sdpa_jvp takes explicit tangents; pass dual tensors to sdpa_bob instead"
        )
    if q.shape[-2] != k.shape[-2]:
        raise NotImplementedError("sdpa_jvp requires equal query and key lengths")
    if torch.is_grad_enabled() and any(t.requires_grad for t in operands):
        raise NotImplementedError(
            "the attention JVP is not differentiable in reverse mode; wrap the call in "
            "torch.no_grad()"
        )
    if q.device.type != "cuda":
        return sdpa_jvp_math(*operands, is_causal=is_causal, scale=scale)
    if q.dtype == torch.float32:
        raise NotImplementedError("sdpa_jvp on CUDA requires FP16 or BF16")
    operands = tuple(t if t.stride(-1) == 1 else t.contiguous() for t in operands)
    score_scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    return jvp.attention_jvp(*operands, causal=is_causal, scale=score_scale)
