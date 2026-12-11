"""FP64 checks of each transformer rule against native autograd."""

import pytest
import torch
from torch.nn import functional as F

from benchmarks.models.rotary import apply_rotary
from benchmarks.hessian.ops import transformer as ops


def sample(shape, generator):
    return torch.randn(shape, generator=generator, dtype=torch.float64).requires_grad_()


def case(name):
    generator = torch.Generator().manual_seed(418)
    x = sample((2, 3), generator)
    if name in ("layer_norm", "rms_norm"):
        w = sample((3,), generator)
        if name == "layer_norm":
            b = sample((3,), generator)
            return (
                (x, w, b),
                lambda x, w, b: ops.LayerNorm.apply(x, w, b, 1e-5),
                lambda x, w, b: F.layer_norm(x, (3,), w, b, 1e-5),
            )
        return (
            (x, w),
            lambda x, w: ops.RMSNorm.apply(x, w, 1e-6),
            lambda x, w: (
                w * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6))
            ),
        )
    if name == "gelu":
        return (x,), ops.GELU.apply, lambda x: F.gelu(x, approximate="none")
    if name == "swiglu":
        b = sample((2, 3), generator)
        return (x, b), ops.SwiGLU.apply, lambda a, b: F.silu(a) * b
    if name == "cross_entropy":
        labels = torch.tensor([2, -1])
        return (
            (x,),
            lambda x: ops.CrossEntropy.apply(x, labels, -1),
            lambda x: F.cross_entropy(x, labels, ignore_index=-1),
        )
    if name == "rotary":
        x = sample((1, 2, 3, 6), generator)
        # tables with unequal halves, for which the backward must be the
        # transpose and the inverse rotation gives a different result
        c = torch.randn((3, 4), generator=generator, dtype=torch.float64)
        s = torch.randn((3, 4), generator=generator, dtype=torch.float64)
        return (
            (x,),
            lambda x: ops.Rotary.apply(x, c, s, 4),
            lambda x: apply_rotary(x, c, s, 4),
        )
    if name == "linear":
        w, b = sample((4, 3), generator), sample((4,), generator)
        return (x, w, b), ops.Linear.apply, F.linear
    raise AssertionError(name)


@pytest.mark.parametrize(
    "name",
    ["layer_norm", "rms_norm", "gelu", "swiglu", "cross_entropy", "rotary", "linear"],
)
def test_first_and_second_derivatives_match_native_autograd(name):
    inputs, candidate, original = case(name)
    generator = torch.Generator().manual_seed(97)
    expected, actual = original(*inputs), candidate(*inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)
    g = torch.randn(
        expected.shape, generator=generator, dtype=torch.float64
    ).requires_grad_()
    bars = tuple(
        torch.randn(x.shape, generator=generator, dtype=torch.float64) for x in inputs
    )
    first = [
        torch.autograd.grad(output, inputs, g, create_graph=True)
        for output in (expected, actual)
    ]
    second = [
        torch.autograd.grad(grads, (*inputs, g), bars, allow_unused=True)
        for grads in first
    ]
    for refs, results in ((first[0], first[1]), (second[0], second[1])):
        for ref, result in zip(refs, results):
            if ref is None:
                ref = (
                    torch.zeros_like(result)
                    if result is not None
                    else torch.tensor(0.0)
                )
            if result is None:
                result = torch.zeros_like(ref)
            assert torch.isfinite(ref).all() and torch.isfinite(result).all()
            error = (ref - result).norm() / ref.norm().clamp_min(1e-30)
            assert error <= 1e-10


@pytest.mark.parametrize(
    "name",
    ["layer_norm", "rms_norm", "gelu", "swiglu", "cross_entropy", "rotary", "linear"],
)
def test_gradcheck_and_gradgradcheck(name):
    inputs, candidate, _ = case(name)
    assert torch.autograd.gradcheck(candidate, inputs, fast_mode=True)
    assert torch.autograd.gradgradcheck(candidate, inputs, fast_mode=True)


def test_layer_norm_without_bias_and_noncontiguous_input():
    generator = torch.Generator().manual_seed(13)
    x = sample((3, 2), generator).T
    w = sample((3,), generator)

    def candidate(x, w):
        return ops.LayerNorm.apply(x, w, None, 1e-5)

    assert torch.autograd.gradcheck(candidate, (x, w), fast_mode=True)
    assert torch.autograd.gradgradcheck(candidate, (x, w), fast_mode=True)


def test_rotary_cache_gradients_are_explicitly_unsupported():
    with pytest.raises(NotImplementedError, match="constants"):
        ops.Rotary.apply(
            torch.ones(1, 1, 2, 4),
            torch.ones(2, 4, requires_grad=True),
            torch.zeros(2, 4),
            4,
        )
