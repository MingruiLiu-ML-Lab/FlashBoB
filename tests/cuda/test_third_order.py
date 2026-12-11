"""Unsupported third-order graphs must fail before returning partial gradients."""

import pytest
import torch

from bob import sdpa_bob


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.mark.parametrize("projection_view", [False, True])
@pytest.mark.parametrize("query_only", [False, True])
def test_third_order_graph_request_raises(projection_view, query_only):
    generator = torch.Generator(device="cuda").manual_seed(137)
    shape = (1, 2, 64, 64)
    if projection_view:
        packed = torch.randn(
            (1, 64, 3, 2, 64), device="cuda", dtype=torch.bfloat16,
            generator=generator,
        )
        q, k, v = (
            packed[:, :, index].transpose(1, 2).detach().requires_grad_()
            for index in range(3)
        )
    else:
        q, k, v = (
            torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                        generator=generator).requires_grad_()
            for _ in range(3)
        )
    grad_out = torch.randn(
        shape, device="cuda", dtype=torch.bfloat16, generator=generator,
        requires_grad=True,
    )
    out = sdpa_bob(q, k, v, is_causal=True)
    first = torch.autograd.grad(out, (q, k, v), grad_out, create_graph=True)
    selected = first[:1] if query_only else first
    scalar = sum(gradient.square().sum() for gradient in selected)

    # A graph for the second derivative would claim third-order support.
    # The Triton second backward has no derivative rule, so reject it here.
    with pytest.raises(RuntimeError, match="third-order differentiation"):
        torch.autograd.grad(scalar, (q, k, v, grad_out), create_graph=True)
