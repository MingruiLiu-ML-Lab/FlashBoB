"""Attention forward and first backward for equal query and key lengths.

PyTorch supplies the forward and the first backward. This module wraps them and
returns the quantities the FlashBoB second backward consumes: the attention
output `O`, the log-sum-exp `L`, and the first-order gradients `dQ`, `dK`, and
`dV`. It contains no BoB variant selection.

CUDA calls private `torch.ops.aten` entry points. Dense attention uses cuDNN
SDPA or aten FlashAttention, chosen by compute capability; see
`CUDNN_MIN_COMPUTE_CAPABILITY`. FP32 (square MHA, no window) uses ATen's
memory-efficient attention, the only fused SDPA operator that takes FP32.
Sliding-window attention uses
`_efficient_attention_forward`, which accepts a window argument. CPU calls
PyTorch's math SDPA and does not enter the custom autograd bridge.

The `torch.ops.aten` entry points are private and their signatures vary across
PyTorch releases. Every argument is passed by name, so a renamed or removed
argument raises instead of binding to the wrong slot; a changed default or
meaning would not, which is why supported versions stay pinned and
`tests/cuda/test_attention_correctness.py` checks the first backward directly.

Rectangular attention is implemented in `bob.kernels.rectangular`.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import CausalVariant

from bob.kernels.common import normalize_window_size

# aten's window support rides on the "upper left" causal variant
SWA_MASK_TYPE = int(CausalVariant.UPPER_LEFT)

# Which fused operator supplies the dense forward and first backward. cuDNN's
# backward was faster than aten flash on H100 and B200. On SM89, aten flash is
# 15% to 25% faster on the first backward and 5% to 11% faster on the full
# second-order step, so the operator is selected by compute capability.
# `benchmarks.front_end` measures both; docs/support.md has the numbers.
CUDNN_MIN_COMPUTE_CAPABILITY = (9, 0)


@lru_cache(maxsize=None)
def dense_front_end_is_cudnn(device_index: int) -> bool:
    """Whether dense attention on this device should use cuDNN over aten flash."""
    return torch.cuda.get_device_capability(device_index) >= CUDNN_MIN_COMPUTE_CAPABILITY


@dataclass
class FlashAux:
    """Forward outputs and aten state required by the first backward.

    `lse` is the backend's log-sum-exp tensor. cuDNN may return
    `[B, H, M, 1]`; `lse_rows` converts it to the `[B, H, M]` FP32
    natural-log form every FlashBoB kernel consumes.
    """

    out: torch.Tensor
    lse: torch.Tensor
    cum_seq_q: torch.Tensor | None
    cum_seq_k: torch.Tensor | None
    max_q: int
    max_k: int
    philox_seed: torch.Tensor
    philox_offset: torch.Tensor

    def meta(self) -> tuple:
        """The non-output state, as the opaque tuple the autograd bridges carry."""
        return (self.cum_seq_q, self.cum_seq_k, self.max_q, self.max_k,
                self.philox_seed, self.philox_offset)


def lse_rows(lse: torch.Tensor, m: int) -> torch.Tensor:
    """`[B, H, M]` FP32 natural-log statistic from any backend's `lse` tensor."""
    if lse.ndim == 4:
        lse = lse.squeeze(-1)
    return lse[..., :m].contiguous().float()


def aux_from_meta(out, lse, meta) -> FlashAux:
    cum_q, cum_k, max_q, max_k, seed, offset = meta
    return FlashAux(out=out, lse=lse, cum_seq_q=cum_q, cum_seq_k=cum_k, max_q=int(max_q),
                    max_k=int(max_k), philox_seed=seed, philox_offset=offset)


def effective_window(seq_len: int, window_size: int | None, *, is_causal: bool) -> int:
    """Window size reduced to 0 when it covers the whole sequence.

    A causal window at least as wide as the sequence is equivalent to causal
    masking, and 0 selects the dense causal path.
    """
    window_size = normalize_window_size(window_size)
    if is_causal and window_size >= seq_len:
        return 0
    return window_size


def build_swa_mask(
    seq_len: int,
    window_size: int,
    device: torch.device,
    *,
    is_causal: bool = True,
) -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    row, col = idx[:, None], idx[None, :]
    if not is_causal:
        if window_size > 0:
            raise NotImplementedError("window_size is only implemented for causal attention")
        return torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
    mask = row >= col
    if window_size > 0:
        mask = mask & ((row - col) < window_size)
    return mask


def sdpa_math(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
    scale: float | None = None,
    window_size: int = 0,
) -> torch.Tensor:
    """PyTorch math SDPA with the requested square mask."""
    window_size = effective_window(q.shape[-2], window_size, is_causal=is_causal)
    attn_bias = None
    if window_size > 0:
        mask = build_swa_mask(q.shape[-2], window_size, q.device, is_causal=is_causal)
        attn_bias = torch.zeros(mask.shape, device=q.device, dtype=q.dtype)
        attn_bias = attn_bias.masked_fill(~mask, float("-inf"))
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=0.0,
            is_causal=is_causal and window_size == 0,
            scale=scale,
        )


def sdpa_jvp_math(q, k, v, u_q, u_k, u_v, *, is_causal=False, scale=None):
    r"""Materialized square $(O, \dot O)$, the CPU path of `sdpa_jvp`.

    $\dot O = PU_V + (P\circ(F-\alpha))V$ with $F=\tau(U_QK^\top+QU_K^\top)$ and
    $\alpha_i=\sum_jP_{ij}F_{ij}$. Grouped key/value heads are expanded.
    """
    dtype = q.dtype
    if dtype in (torch.float16, torch.bfloat16):
        # a 16-bit dot product overflows for inputs whose attention is finite
        q, k, v, u_q, u_k, u_v = (t.float() for t in (q, k, v, u_q, u_k, u_v))
    group = q.shape[1] // k.shape[1]
    k, v, u_k, u_v = (t.repeat_interleave(group, dim=1) for t in (k, v, u_k, u_v))
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    scores = scale * (q @ k.transpose(-1, -2))
    if is_causal:
        mask = build_swa_mask(q.shape[-2], 0, q.device)
        scores = scores.masked_fill(~mask, float("-inf"))
    p = torch.softmax(scores, dim=-1)
    # masked entries have p = 0 and a finite F, so they drop out of every sum
    f = scale * (u_q @ k.transpose(-1, -2) + q @ u_k.transpose(-1, -2))
    centered = p * (f - (p * f).sum(-1, keepdim=True))
    return (p @ v).to(dtype), (p @ u_v + centered @ v).to(dtype)


def _cudnn_forward(q, k, v, *, is_causal, scale) -> FlashAux:
    """cuDNN fused attention for dense MHA, GQA, and MQA."""
    out, lse, cum_q, cum_k, max_q, max_k, seed, offset, _ = torch.ops.aten._scaled_dot_product_cudnn_attention.default(
        query=q, key=k, value=v, attn_bias=None, compute_log_sumexp=True, dropout_p=0.0,
        is_causal=is_causal, return_debug_mask=False, scale=scale,
    )
    return FlashAux(
        out=out, lse=lse, cum_seq_q=cum_q, cum_seq_k=cum_k, max_q=int(max_q),
        max_k=int(max_k), philox_seed=seed, philox_offset=offset,
    )


def _cudnn_backward(grad_out, q, k, v, aux, *, is_causal, scale):
    return torch.ops.aten._scaled_dot_product_cudnn_attention_backward.default(
        grad_out=grad_out, query=q, key=k, value=v, out=aux.out, logsumexp=aux.lse,
        philox_seed=aux.philox_seed, philox_offset=aux.philox_offset, attn_bias=None,
        cum_seq_q=aux.cum_seq_q, cum_seq_k=aux.cum_seq_k, max_q=aux.max_q, max_k=aux.max_k,
        dropout_p=0.0, is_causal=is_causal, scale=scale,
    )


def _flash_forward(q, k, v, *, is_causal, scale) -> FlashAux:
    """aten's FlashAttention for dense MHA, GQA, and MQA."""
    out, lse, cum_q, cum_k, max_q, max_k, seed, offset, _ = torch.ops.aten._scaled_dot_product_flash_attention.default(
        query=q, key=k, value=v, dropout_p=0.0, is_causal=is_causal, return_debug_mask=False,
        scale=scale,
    )
    return FlashAux(
        out=out, lse=lse, cum_seq_q=cum_q, cum_seq_k=cum_k, max_q=int(max_q),
        max_k=int(max_k), philox_seed=seed, philox_offset=offset,
    )


def _flash_backward(grad_out, q, k, v, aux, *, is_causal, scale):
    return torch.ops.aten._scaled_dot_product_flash_attention_backward.default(
        grad_out=grad_out, query=q, key=k, value=v, out=aux.out, logsumexp=aux.lse,
        cum_seq_q=aux.cum_seq_q, cum_seq_k=aux.cum_seq_k, max_q=aux.max_q, max_k=aux.max_k,
        dropout_p=0.0, is_causal=is_causal, philox_seed=aux.philox_seed,
        philox_offset=aux.philox_offset, scale=scale,
    )[:3]


def _swa_forward(q, k, v, *, window_size, scale) -> FlashAux:
    # sliding windows are causal; `sdpa_bob` rejects the other case
    # this aten op wants [B, N, H, D]. The forward reads strided views (bitwise
    # equal to contiguous copies), so only its output is copied back to the
    # head-major layout the Triton kernels index. It requires unit stride along
    # the features, so a feature-strided view is copied first
    q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
    out, lse, seed, offset, max_q, max_k = torch.ops.aten._efficient_attention_forward(
        query=q.transpose(1, 2),
        key=k.transpose(1, 2),
        value=v.transpose(1, 2),
        bias=None,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        dropout_p=0.0,
        custom_mask_type=SWA_MASK_TYPE,
        compute_log_sumexp=True,
        scale=scale,
        seqlen_k=None,
        window_size=window_size,
    )
    return FlashAux(
        out=out.transpose(1, 2).contiguous(),
        lse=lse,
        cum_seq_q=None,
        cum_seq_k=None,
        max_q=int(max_q),
        max_k=int(max_k),
        philox_seed=seed,
        philox_offset=offset,
    )


def _swa_backward(grad_out, q, k, v, aux, *, window_size, scale):
    # unlike the forward, the backward needs contiguous [B, N, H, D] tensors: a
    # strided `out` returned wrong dQ and dK and read out of bounds (A100, torch 2.9.1)
    g_n, q_n, k_n, v_n, o_n = (t.transpose(1, 2).contiguous() for t in (grad_out, q, k, v, aux.out))
    dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
        grad_out_=g_n,
        query=q_n,
        key=k_n,
        value=v_n,
        bias=None,
        out=o_n,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=aux.max_q,
        max_seqlen_k=aux.max_k,
        logsumexp=aux.lse,
        dropout_p=0.0,
        philox_seed=aux.philox_seed,
        philox_offset=aux.philox_offset,
        custom_mask_type=SWA_MASK_TYPE,
        bias_requires_grad=False,
        scale=scale,
        num_splits_key=None,
        window_size=window_size,
        shared_storage_dqdkdv=False,
    )
    return tuple(t.transpose(1, 2).contiguous() for t in (dq, dk, dv))


def _efficient_forward(q, k, v, *, is_causal, scale) -> FlashAux:
    # the FP32 route: flash and cuDNN SDPA take only FP16/BF16
    out, lse, seed, offset = torch.ops.aten._scaled_dot_product_efficient_attention(
        query=q, key=k, value=v, attn_bias=None, compute_log_sumexp=True, dropout_p=0.0,
        is_causal=is_causal, scale=scale,
    )
    return FlashAux(out=out, lse=lse, cum_seq_q=None, cum_seq_k=None, max_q=q.shape[-2],
                    max_k=k.shape[-2], philox_seed=seed, philox_offset=offset)


def _efficient_backward(grad_out, q, k, v, aux, *, is_causal, scale):
    return torch.ops.aten._scaled_dot_product_efficient_attention_backward(
        grad_out_=grad_out, query=q, key=k, value=v, attn_bias=None, out=aux.out,
        logsumexp=aux.lse, philox_seed=aux.philox_seed, philox_offset=aux.philox_offset,
        dropout_p=0.0, grad_input_mask=[True, True, True, False], is_causal=is_causal,
        scale=scale,
    )[:3]


def forward(q, k, v, *, is_causal, window_size, scale) -> FlashAux:
    """Attention forward for the CUDA custom-autograd path."""
    window_size = normalize_window_size(window_size)
    if q.dtype == torch.float32:
        return _efficient_forward(q, k, v, is_causal=is_causal, scale=scale)
    if window_size > 0:
        return _swa_forward(q, k, v, window_size=window_size, scale=scale)
    if dense_front_end_is_cudnn(q.device.index):
        return _cudnn_forward(q, k, v, is_causal=is_causal, scale=scale)
    return _flash_forward(q, k, v, is_causal=is_causal, scale=scale)


def first_backward(grad_out, q, k, v, aux, *, is_causal, window_size, scale):
    """First-order dQ, dK, and dV corresponding to ``forward``."""
    window_size = normalize_window_size(window_size)
    if q.dtype == torch.float32:
        return _efficient_backward(grad_out, q, k, v, aux, is_causal=is_causal, scale=scale)
    if window_size > 0:
        return _swa_backward(
            grad_out, q, k, v, aux, window_size=window_size, scale=scale
        )
    # must match whichever operator produced aux in forward
    if dense_front_end_is_cudnn(q.device.index):
        return _cudnn_backward(grad_out, q, k, v, aux, is_causal=is_causal, scale=scale)
    return _flash_backward(grad_out, q, k, v, aux, is_causal=is_causal, scale=scale)
