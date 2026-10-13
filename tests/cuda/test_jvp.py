"""CUDA judge for `sdpa_jvp` and the forward-AD path of `sdpa_bob`.

The reference is forward-mode AD through the materialized attention in FP64.
A result passes when its relative L2 error is at most 1.5 times the error of
the same materialized attention run in the input dtype, or one unit of storage
roundoff $u$ when that arm is exact. With one key the softmax is exactly 1 and
the reference tangent is exactly $U_V$, while the kernel rounds $p\circ F$ to
the storage dtype before the value dot and rounds the output once, giving a
relative error up to about $\tfrac{u}{2}(1 + \lVert FV\rVert/\lVert U_V\rVert)$.
"""

import functools

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import triton

from bob import sdpa_bob, sdpa_jvp
from bob.kernels import jvp
from benchmarks.attention import attention_reference


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

BF16, FP16 = torch.bfloat16, torch.float16
UNIT = {BF16: 2.0 ** -8, FP16: 2.0 ** -11}

# a covering design over head dim, length tails, masking, dtype, layout, grouping
# and saturation; the full product would compile hundreds of specializations
CASES = [
    # batch, query heads, key heads, length, head dim, causal, dtype, view, magnitude
    (1, 2, 2, 1, 64, True, BF16, False, 1.0),
    (2, 2, 2, 1, 32, False, FP16, True, 1.0),
    (2, 3, 3, 77, 64, True, BF16, True, 1.0),
    (2, 2, 2, 77, 128, False, FP16, False, 1.0),
    (1, 2, 2, 129, 32, True, FP16, True, 1.0),
    (1, 4, 2, 129, 64, True, BF16, False, 1.0),
    (2, 2, 2, 513, 32, True, BF16, False, 1.0),
    (1, 8, 1, 513, 128, True, BF16, True, 1.0),
    (2, 3, 3, 1000, 64, True, BF16, False, 1.0),
    (1, 2, 2, 1000, 128, False, BF16, False, 1.0),
    (1, 4, 4, 2048, 64, False, FP16, False, 1.0),
    (1, 3, 3, 2048, 128, True, BF16, False, 1.0),
    (1, 8, 4, 2048, 64, True, FP16, True, 1.0),
    (1, 8, 1, 1024, 32, False, BF16, False, 1.0),
    (2, 2, 2, 256, 64, True, BF16, False, 8.0),
    (1, 2, 2, 256, 128, False, FP16, False, 8.0),
    (1, 4, 2, 333, 128, True, FP16, True, 8.0),
]


def _operands(batch, query_heads, key_heads, length, head_dim, dtype, view, magnitude, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def make(heads, scale=1.0):
        # a projection view reads [B, N, heads, D] storage as [B, heads, N, D]
        shape = (batch, length, heads, head_dim) if view else (batch, heads, length, head_dim)
        t = scale * torch.randn(shape, device="cuda", generator=generator)
        return t.to(dtype).transpose(1, 2) if view else t.to(dtype)

    q, k = make(query_heads, magnitude), make(key_heads, magnitude)
    v = make(key_heads)
    return (q, k, v, make(query_heads), make(key_heads), make(key_heads))


def _reference(operands, causal, dtype=None):
    cast = (lambda t: t.to(dtype)) if dtype else (lambda t: t)
    primals, tangents = [cast(t) for t in operands[:3]], [cast(t) for t in operands[3:]]
    reference = functools.partial(attention_reference, is_causal=causal)
    return torch.func.jvp(reference, tuple(primals), tuple(tangents))


def _relative_l2(result, reference):
    error = (result.double() - reference).norm()
    norm = reference.norm()
    return (error / norm).item() if norm > 0 else error.item()


def _check_against_fp64(actual, operands, causal):
    dtype = operands[0].dtype
    with torch.no_grad():
        exact = _reference(operands, causal, torch.float64)
        same_dtype = _reference(operands, causal)
    for name, result, reference, baseline in zip(("O", "O_dot"), actual, exact, same_dtype):
        assert result.shape == reference.shape and result.dtype == dtype
        nonfinite = (~torch.isfinite(result)).sum().item()
        assert nonfinite == 0, f"{name}: {nonfinite} nonfinite values"
        error = _relative_l2(result, reference)
        bound = max(1.5 * _relative_l2(baseline, reference), UNIT[dtype])
        assert error <= bound, f"{name}: relative L2 {error:.3e} > {bound:.3e}"


@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(map(str, c)).replace("torch.", ""))
def test_jvp_matches_fp64_forward_mode(case):
    batch, query_heads, key_heads, length, head_dim, causal, dtype, view, magnitude = case
    operands = _operands(batch, query_heads, key_heads, length, head_dim, dtype, view, magnitude)
    with torch.no_grad():
        actual = sdpa_jvp(*operands, is_causal=causal)
    _check_against_fp64(actual, operands, causal)


def _pinned(operands, causal):
    """One fixed tile, so two launches differ only in the operands they read."""
    q, k = operands[:2]
    b, h, n, d = q.shape
    out, tangent = torch.empty_like(q), torch.empty_like(q)
    strides = tuple(t.stride()[:3] for t in operands)
    jvp.jvp_kernel.fn[(triton.cdiv(n, 64) * b * h,)](
        *operands, out, tangent, strides, h, h // k.shape[1], n, d, d ** -0.5, causal,
        b, torch.cuda.get_device_capability(), BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2,
    )
    return out, tangent


@pytest.mark.parametrize("key_heads", [1, 2])
def test_grouped_heads_equal_expanded_heads_bitwise(key_heads):
    operands = _operands(2, 4, key_heads, 200, 64, BF16, False, 1.0)
    expanded = operands[:1] + tuple(
        t.repeat_interleave(4 // key_heads, dim=1) for t in operands[1:3]
    ) + operands[3:4] + tuple(t.repeat_interleave(4 // key_heads, dim=1) for t in operands[4:])
    for grouped, reference in zip(_pinned(operands, True), _pinned(expanded, True)):
        assert torch.equal(grouped, reference)


def test_flat_grid_serves_more_than_65535_batch_heads():
    operands = _operands(1, 65537, 1, 1, 32, BF16, False, 1.0)
    with torch.no_grad():
        actual = sdpa_jvp(*operands, is_causal=True)
    _check_against_fp64(actual, operands, True)


def test_dual_tensors_take_the_jvp_kernel_bitwise():
    operands = _operands(2, 4, 2, 300, 64, BF16, True, 1.0)
    q, k, v, u_q, u_k, u_v = operands
    with torch.no_grad():
        expected = sdpa_jvp(*operands, is_causal=True)
        zero_kv = sdpa_jvp(q, k, v, u_q, torch.zeros_like(u_k), torch.zeros_like(u_v), is_causal=True)
        with fwAD.dual_level():
            duals = [fwAD.make_dual(t, u) for t, u in ((q, u_q), (k, u_k), (v, u_v))]
            full = fwAD.unpack_dual(sdpa_bob(*duals, is_causal=True))
            query_only = fwAD.unpack_dual(sdpa_bob(duals[0], k, v, is_causal=True))
    for result, reference in zip((*full, *query_only), (*expected, *zero_kv)):
        assert torch.equal(result, reference)


def test_dual_tensors_that_require_grad_are_rejected_with_grad_enabled():
    q, k, v, u_q, u_k, u_v = _operands(1, 2, 2, 64, 64, BF16, False, 1.0)
    q.requires_grad_(True)
    with fwAD.dual_level():
        dual = fwAD.make_dual(q, u_q)
        with pytest.raises(NotImplementedError, match="no_grad"):
            sdpa_bob(dual, k, v, is_causal=True)
        with pytest.raises(NotImplementedError, match="window"):
            with torch.no_grad():
                sdpa_bob(dual, k, v, is_causal=True, window_size=16)
