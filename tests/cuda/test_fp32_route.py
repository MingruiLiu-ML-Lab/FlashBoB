"""FP32 CUDA route: accuracy against FP64, common-mode robustness, and its domain.

The route centers k and v (an exact identity, checked in FP64 below), runs the
efficient-attention forward and first backward in FP32, and the Triton second
backward with TF32x3 dots. Its errors are judged against TF32 math attention,
which is what an FP32 model with TF32 matmuls (the Hessian-spectrum harness)
computes today.
"""

import functools

import pytest
import torch

from bob import sdpa_bob, sdpa_jvp
from benchmarks.attention import attention_reference


def _derivatives(fn, primals, grad_out, bars):
    q, k, v, g = (t.detach().clone().requires_grad_() for t in (*primals, grad_out))
    out = fn(q, k, v)
    first = torch.autograd.grad(out, (q, k, v), g, create_graph=True)
    return (out, *first, *torch.autograd.grad(first, (q, k, v, g), bars))


@pytest.mark.parametrize("causal", [False, True])
def test_fp64_centering_is_an_identity_for_every_derivative(causal):
    generator = torch.Generator().manual_seed(1337)
    q, k, v, g = (torch.randn(1, 2, 17, 8, dtype=torch.float64, generator=generator) for _ in range(4))
    bars = tuple(torch.randn(1, 2, 17, 8, dtype=torch.float64, generator=generator) for _ in range(3))
    fn = functools.partial(attention_reference, is_causal=causal)

    def centered(q, k, v):
        v_mean = v.mean(-2, keepdim=True)
        return fn(q, k - k.mean(-2, keepdim=True), v - v_mean) + v_mean

    for actual, exact in zip(_derivatives(centered, (q, k, v), g, bars), _derivatives(fn, (q, k, v), g, bars)):
        torch.testing.assert_close(actual, exact, rtol=1e-12, atol=1e-12)


def _case(d, seed, common_mode=0.0, view=False):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (2, 129, 2, d) if view else (2, 2, 129, d)

    def make(scale=0.0):
        t = torch.randn(shape, device="cuda", generator=generator)
        t = t.transpose(1, 2) if view else t
        if scale:
            # a per-(batch, head) offset shared by every position: the common mode
            t = t + scale * torch.randn(2, 2, 1, d, device="cuda", generator=generator)
        return t

    q, k, v = make(), make(common_mode), make(common_mode)
    g = torch.randn(q.shape, device="cuda", generator=generator)
    bars = tuple(torch.randn(q.shape, device="cuda", generator=generator) for _ in range(3))
    return (q, k, v), g, bars


def _errors(fn, primals, g, bars, causal):
    exact = _derivatives(functools.partial(attention_reference, is_causal=causal),
                         tuple(t.double() for t in primals), g.double(), tuple(b.double() for b in bars))
    actual = _derivatives(fn, primals, g, bars)
    errors = []
    for value, reference in zip(actual, exact):
        assert int((~torch.isfinite(value)).sum()) == 0
        errors.append(((value.double() - reference).norm() / reference.norm()).item())
    return errors


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@cuda
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_fp32_route_is_at_least_as_accurate_as_tf32_math(d, causal):
    primals, g, bars = _case(d, seed=d + causal)
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        tf32 = _errors(functools.partial(attention_reference, is_causal=causal), primals, g, bars, causal)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    bob = _errors(functools.partial(sdpa_bob, is_causal=causal), primals, g, bars, causal)
    names = ("O", "dQ", "dK", "dV", "Qbar", "Kbar", "Vbar", "dObar")
    for name, mine, math in zip(names, bob, tf32):
        assert mine <= max(2 * math, 1e-6), f"{name}: {mine:.3e} vs TF32 math {math:.3e}"


@cuda
@pytest.mark.parametrize("causal", [False, True])
def test_fp32_route_does_not_amplify_a_common_mode(causal):
    fn = functools.partial(sdpa_bob, is_causal=causal)
    plain = _errors(fn, *_case(64, seed=7), causal)
    shifted = _errors(fn, *_case(64, seed=7, common_mode=4.0), causal)
    for clean, common in zip(plain, shifted):
        assert common <= 1.5 * clean + 1e-7, f"{common:.3e} with a common mode vs {clean:.3e} without"


@cuda
def test_fp32_projection_views_keep_their_graph_edges():
    primals, g, bars = _case(64, seed=3, view=True)
    assert not primals[0].is_contiguous()
    errors = _errors(functools.partial(sdpa_bob, is_causal=True), primals, g, bars, True)
    assert max(errors) < 1e-3


@cuda
def test_fp32_outside_the_route_is_rejected():
    q = torch.randn(1, 4, 64, 64, device="cuda")
    kv = torch.randn(1, 2, 64, 64, device="cuda")
    with pytest.raises(NotImplementedError, match="FP32"):
        sdpa_bob(q, kv, kv, is_causal=True)
    with pytest.raises(NotImplementedError, match="FP32"):
        sdpa_bob(q, q, q, is_causal=True, window_size=16)
    with pytest.raises(NotImplementedError, match="FP32"):
        sdpa_bob(q[:, :, :32], q, q, is_causal=True)
    with torch.no_grad(), pytest.raises(NotImplementedError, match="FP16 or BF16"):
        sdpa_jvp(q, q, q, q, q, q, is_causal=True)
