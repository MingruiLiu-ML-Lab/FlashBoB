import functools

import pytest
import torch
import torch.autograd.forward_ad as fwAD

from bob import sdpa_bob, sdpa_jvp
from benchmarks.attention import attention_reference


def _operands(query_heads=2, key_heads=2, length=5, dim=4, dtype=torch.float32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    q_shape, kv_shape = (2, query_heads, length, dim), (2, key_heads, length, dim)
    shapes = (q_shape, kv_shape, kv_shape) * 2
    return tuple(torch.randn(s, dtype=dtype, generator=generator) for s in shapes)


@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize("key_heads", [2, 1])
def test_cpu_jvp_matches_forward_mode_through_the_reference(is_causal, key_heads):
    q, k, v, u_q, u_k, u_v = _operands(key_heads=key_heads)
    reference = functools.partial(attention_reference, is_causal=is_causal, scale=0.7)
    expected = torch.func.jvp(
        reference, (q.double(), k.double(), v.double()), (u_q.double(), u_k.double(), u_v.double())
    )
    actual = sdpa_jvp(q, k, v, u_q, u_k, u_v, is_causal=is_causal, scale=0.7)
    for result, target in zip(actual, expected):
        torch.testing.assert_close(result.double(), target, rtol=1e-5, atol=1e-5)


def test_cpu_dual_tensors_take_the_differentiable_math_fallback():
    q, k, v, u_q, u_k, u_v = _operands()
    with fwAD.dual_level():
        duals = [fwAD.make_dual(t, u) for t, u in ((q, u_q), (k, u_k), (v, u_v))]
        out, tangent = fwAD.unpack_dual(sdpa_bob(*duals, is_causal=True))
    expected = sdpa_jvp(q, k, v, u_q, u_k, u_v, is_causal=True)
    torch.testing.assert_close(out, expected[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(tangent, expected[1], rtol=1e-5, atol=1e-5)


def test_jvp_rejects_reverse_mode_through_the_tangent():
    q, k, v, u_q, u_k, u_v = _operands()
    q.requires_grad_(True)
    with pytest.raises(NotImplementedError, match="no_grad"):
        sdpa_jvp(q, k, v, u_q, u_k, u_v)
    with torch.no_grad():
        sdpa_jvp(q, k, v, u_q, u_k, u_v)


def test_jvp_rejects_a_tangent_that_does_not_match_its_primal():
    q, k, v, u_q, u_k, u_v = _operands()
    with pytest.raises(ValueError, match="u_k"):
        sdpa_jvp(q, k, v, u_q, u_k.double(), u_v)
    with pytest.raises(ValueError, match="u_v"):
        sdpa_jvp(q, k, v, u_q, u_k, u_v[:, :, :-1])


def test_jvp_rejects_unequal_lengths_and_dual_inputs():
    q, k, v, u_q, u_k, u_v = _operands()
    with pytest.raises(NotImplementedError, match="equal"):
        sdpa_jvp(q[:, :, :-1], k, v, u_q[:, :, :-1], u_k, u_v)
    with fwAD.dual_level():
        dual_q = fwAD.make_dual(q, u_q)
        with pytest.raises(NotImplementedError, match="explicit tangents"):
            sdpa_jvp(dual_q, k, v, u_q, u_k, u_v)
