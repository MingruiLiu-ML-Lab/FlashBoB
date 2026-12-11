r"""One-launch attention primal and JVP for square attention.

For tangents $(U_Q, U_K, U_V)$, with $S=\tau QK^\top$, $P=\operatorname{softmax}(S)$,
$F=\tau(U_QK^\top+QU_K^\top)$ and $\alpha_i=\sum_jP_{ij}F_{ij}$,

$$\dot O = PU_V + \big(P\circ(F-\alpha)\big)V .$$

Each CTA streams key tiles once. Every accumulator is linear in the
unnormalized weights $p=\exp(S-m)$, so a running-max update rescales all of
them by the same factor, and the running max needs no tangent of its own: it
cancels in the ratios $A/\ell$. $P U_V$ and the uncentered $(P\circ F)V$ share
one accumulator and $\alpha O$ is subtracted at the end.

Source dots use the storage dtype with FP32 accumulation. Statistics, $F$, and
the output accumulators stay FP32; only $p$ and $p\circ F$ are rounded to the
storage dtype as value-dot operands. No LSE or intermediate tensor is written.

Grouped-query heads use key/value head `h // GROUP`,
which equals `repeat_interleave` and needs no cross-head reduction. At D128,
two CTAs compute separate value-feature halves, repeating the score and
tangent products to reduce each CTA's value-accumulator storage. D64 keeps
the original grid and full-width accumulators.
"""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from bob.kernels.common import LOG2E


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": m, "BLOCK_N": n}, num_warps=w, num_stages=s)
        for m, n, w, s in (
            (64, 32, 4, 2), (64, 64, 4, 2), (64, 64, 4, 3),
            (128, 32, 4, 2), (128, 64, 8, 2), (128, 64, 8, 3),
        )
    ],
    key=["B", "N", "H", "GROUP", "D", "CAUSAL", "STRIDES", "ARCH"],
)
@triton.jit
def jvp_kernel(
    Q, K, V, UQ, UK, UV, O, OD,
    STRIDES: tl.constexpr, H: tl.constexpr, GROUP: tl.constexpr, N: tl.constexpr,
    D: tl.constexpr, scale, CAUSAL: tl.constexpr, B: tl.constexpr, ARCH: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # int32 row control avoids widening the softmax masks and loop bounds;
    # only address products need int64 for arbitrary operand strides.
    # a flat grid also avoids CUDA's 65535 batch-head grid limit
    program = tl.program_id(0)
    # Separate D128 value halves reduce each CTA's accumulator storage.
    VALUE_D: tl.constexpr = D // 2 if D == 128 else D
    value_half = 0
    if D == 128:
        value_half = program % 2
        program = program // 2
    row_blocks = tl.cdiv(N, BLOCK_M)
    row_block, bh = program % row_blocks, program // row_blocks
    bh = bh.to(tl.int64)
    b, h = bh // H, bh % H
    h_kv = h // GROUP
    rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
    if N > 2147483647 - BLOCK_M:
        rows = row_block.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_offsets = rows.to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    features = tl.arange(0, D)
    value_features = value_half * VALUE_D + tl.arange(0, VALUE_D)
    q = tl.load(Q + b * STRIDES[0][0] + h * STRIDES[0][1]
                + row_offsets[:, None] * STRIDES[0][2] + features[None, :],
                mask=rows[:, None] < N, other=0)
    uq = tl.load(UQ + b * STRIDES[3][0] + h * STRIDES[3][1]
                 + row_offsets[:, None] * STRIDES[3][2] + features[None, :],
                 mask=rows[:, None] < N, other=0)
    # finite maxima keep padded query rows well-defined through every tile
    m = tl.full((BLOCK_M,), -3.0e38, tl.float32)
    ell = tl.zeros((BLOCK_M,), tl.float32)
    a = tl.zeros((BLOCK_M,), tl.float32)
    a1 = tl.zeros((BLOCK_M, VALUE_D), tl.float32)
    a23 = tl.zeros((BLOCK_M, VALUE_D), tl.float32)
    end = N
    if CAUSAL:
        end = tl.minimum(N, (row_block + 1) * BLOCK_M)
        if N > 2147483647 - BLOCK_M:
            end = tl.minimum(N, (row_block.to(tl.int64) + 1) * BLOCK_M)
    for start in range(0, end, BLOCK_N):
        keys = start + cols
        if N > 2147483647 - BLOCK_N:
            keys = start.to(tl.int64) + cols
        key_offsets = keys.to(tl.int64)
        k = tl.load(K + b * STRIDES[1][0] + h_kv * STRIDES[1][1]
                    + key_offsets[None, :] * STRIDES[1][2] + features[:, None],
                    mask=keys[None, :] < N, other=0)
        uk = tl.load(UK + b * STRIDES[4][0] + h_kv * STRIDES[4][1]
                     + key_offsets[None, :] * STRIDES[4][2] + features[:, None],
                     mask=keys[None, :] < N, other=0)
        s = tl.dot(q, k) * (scale * LOG2E)
        f = (tl.dot(uq, k) + tl.dot(q, uk)) * scale
        valid = keys[None, :] < N
        if CAUSAL:
            valid = valid & (rows[:, None] >= keys[None, :])
        s = tl.where(valid, s, -3.4e38)
        m_new = tl.maximum(m, tl.max(s, axis=1))
        r = tl.exp2(m - m_new)
        p = tl.exp2(s - m_new[:, None])
        pf = p * f
        ell = ell * r + tl.sum(p, axis=1)
        a = a * r + tl.sum(pf, axis=1)
        a1 = a1 * r[:, None]
        a23 = a23 * r[:, None]
        v = tl.load(V + b * STRIDES[2][0] + h_kv * STRIDES[2][1]
                    + key_offsets[:, None] * STRIDES[2][2] + value_features[None, :],
                    mask=keys[:, None] < N, other=0)
        uv = tl.load(UV + b * STRIDES[5][0] + h_kv * STRIDES[5][1]
                     + key_offsets[:, None] * STRIDES[5][2] + value_features[None, :],
                     mask=keys[:, None] < N, other=0)
        pc, pfc = p.to(q.dtype), pf.to(q.dtype)
        a1 = tl.dot(pc, v, a1)
        a23 = tl.dot(pc, uv, a23)
        a23 = tl.dot(pfc, v, a23)
        m = m_new
    out = a1 / ell[:, None]
    tangent = a23 / ell[:, None] - (a / ell)[:, None] * out
    offsets = bh * N * D + row_offsets[:, None] * D + value_features[None, :]
    tl.store(O + offsets, out, mask=rows[:, None] < N)
    tl.store(OD + offsets, tangent, mask=rows[:, None] < N)


def attention_jvp(q, k, v, u_q, u_k, u_v, *, causal: bool, scale: float):
    r"""Launch the fused kernel and return contiguous $(O, \dot O)$.

    `q, u_q` are $[B,H,N,d]$ and `k, v, u_k, u_v` are $[B,H_{kv},N,d]$ with
    $H_{kv}$ dividing $H$; all six share one CUDA device and an FP16 or BF16
    dtype, and have unit feature stride. Batch, head and sequence strides may
    differ per operand: projection views are read as they lie. The caller
    validates these requirements; `scale` is the resolved score scale.
    """
    if q.shape[-1] == 48:
        # zero-padding the features leaves every score and value product
        # unchanged, so $d=48$ runs on the $d=64$ kernel with the caller's scale
        padded = tuple(
            torch.nn.functional.pad(t, (0, 16)) for t in (q, k, v, u_q, u_k, u_v)
        )
        out, tangent = attention_jvp(*padded, causal=causal, scale=scale)
        return out[..., :48].contiguous(), tangent[..., :48].contiguous()
    b, h, n, d = q.shape
    operands = (q, k, v, u_q, u_k, u_v)
    strides = tuple(t.stride()[:3] for t in operands)
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    tangent = torch.empty_like(out)
    # Triton launches on the current device; switch only for a different one
    device = q.device
    context = nullcontext() if device.index == torch.cuda.current_device() else torch.cuda.device(device)
    with context:
        jvp_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK_M"]) * b * h * (2 if d == 128 else 1),)](
            *operands, out, tangent, strides, h, h // k.shape[1], n, d, scale, causal,
            B=b, ARCH=torch.cuda.get_device_capability(device),
        )
    return out, tangent
