import importlib.util

import pytest
import torch

from bob import sdpa_bob
from benchmarks.attention import attention_reference


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


# Per-output relative L2 against an FP64 materialized reference. The lengths
# span several tiles of every autotune configuration and are not multiples of a
# tile, so the tile loops and their masked tails run. Correct BF16 tiles measure
# near 3e-3; the miscompiled SM100 tiles this tolerance rejects measured 0.7 to 1.4.
SECOND_ORDER_REL_L2 = 2e-2
FIRST_ORDER_REL_L2 = {torch.bfloat16: 1e-2, torch.float16: 1e-2, torch.float32: 1e-4}
OUTPUT_NAMES = ("out", "dQ", "dK", "dV", "Qbar", "Kbar", "Vbar", "dObar")


def _derivatives(operator, tensors, bars, kwargs, *, second):
    q, k, v, grad_out = tensors
    out = operator(q, k, v, **kwargs)
    first = torch.autograd.grad(out, (q, k, v), grad_out, create_graph=second)
    if not second:
        return (out, *first)
    return (out, *first, *torch.autograd.grad(first, (q, k, v, grad_out), bars))


def _relative_l2_errors(shape, dtype, kwargs, *, second):
    batch, query_heads, key_heads, query_length, key_length, head_dim = shape
    generator = torch.Generator(device="cuda").manual_seed(0)
    q_shape = (batch, query_heads, query_length, head_dim)
    kv_shape = (batch, key_heads, key_length, head_dim)
    rand = lambda s: torch.randn(s, device="cuda", dtype=dtype, generator=generator)
    values = [rand(s) for s in (q_shape, kv_shape, kv_shape, q_shape, q_shape, kv_shape, kv_shape)]
    tensors = tuple(value.clone().requires_grad_(True) for value in values[:4])
    exact = tuple(value.double().requires_grad_(True) for value in values[:4])
    actual = _derivatives(sdpa_bob, tensors, tuple(values[4:]), kwargs, second=second)
    expected = _derivatives(
        attention_reference, exact, tuple(value.double() for value in values[4:]), kwargs,
        second=second,
    )
    errors = {
        name: ((result.double() - reference).norm() / reference.norm()).item()
        for name, result, reference in zip(OUTPUT_NAMES, actual, expected)
    }
    return errors


@pytest.mark.parametrize(
    ("shape", "dtype", "kwargs"),
    [
        pytest.param((2, 2, 2, 1000, 1000, 64), torch.bfloat16, {"is_causal": True},
                     id="bf16-causal-n1000-d64"),
        pytest.param((1, 2, 2, 137, 137, 128), torch.bfloat16, {"is_causal": False},
                     id="bf16-dense-n137-d128"),
        pytest.param((1, 2, 2, 513, 513, 64), torch.float16, {"is_causal": True},
                     id="fp16-causal-n513-d64"),
        pytest.param((1, 2, 2, 200, 200, 32), torch.float16, {"is_causal": False, "scale": 0.3},
                     id="fp16-dense-n200-d32-scale"),
        pytest.param((1, 1, 1, 2051, 2051, 32), torch.bfloat16, {"is_causal": True, "scale": 0.25},
                     id="bf16-causal-n2051-d32-scale"),
        pytest.param((1, 2, 2, 1000, 1000, 64), torch.bfloat16,
                     {"is_causal": True, "window_size": 100}, id="bf16-window100-n1000-d64"),
        pytest.param((1, 4, 2, 777, 777, 64), torch.bfloat16, {"is_causal": True},
                     id="bf16-gqa-n777-d64"),
        pytest.param((1, 2, 2, 300, 517, 64), torch.bfloat16, {"is_causal": False},
                     id="bf16-rect-dense-300x517-d64"),
        pytest.param((1, 2, 2, 32, 64, 64), torch.bfloat16,
                     {"is_causal": True, "window_size": 32, "q_offset": 32, "k_offset": 0},
                     id="bf16-rect-window32-offset32-32x64-d64",
                     # a rectangular window runs its forward through flash-attn
                     marks=pytest.mark.skipif(importlib.util.find_spec("flash_attn") is None,
                                              reason="flash-attn is required")),
        pytest.param((1, 8, 1, 64, 64, 64), torch.bfloat16, {"is_causal": True},
                     id="bf16-mqa-n64-d64"),
        pytest.param((1, 2, 2, 48, 48, 128), torch.bfloat16, {"is_causal": False},
                     id="bf16-dense-n48-d128"),
        pytest.param((1, 2, 2, 64, 64, 64), torch.bfloat16,
                     {"is_causal": True, "window_size": 16}, id="bf16-window16-n64-d64"),
    ],
)
def test_second_order_relative_error_against_fp64(shape, dtype, kwargs):
    errors = _relative_l2_errors(shape, dtype, kwargs, second=True)
    # a NaN error fails this comparison; max() would hide it
    assert all(e <= SECOND_ORDER_REL_L2 for e in errors.values()), errors


@pytest.mark.parametrize(
    ("shape", "dtype", "kwargs"),
    [
        pytest.param((2, 2, 2, 1000, 1000, 64), torch.bfloat16, {"is_causal": True},
                     id="bf16-causal"),
        pytest.param((2, 2, 2, 513, 513, 128), torch.float16, {"is_causal": False},
                     id="fp16-dense"),
        pytest.param((2, 2, 2, 1000, 1000, 64), torch.bfloat16,
                     {"is_causal": True, "window_size": 100}, id="bf16-window100"),
        pytest.param((2, 4, 2, 777, 777, 64), torch.bfloat16, {"is_causal": True},
                     id="bf16-gqa"),
        pytest.param((2, 2, 2, 1000, 1000, 64), torch.float32, {"is_causal": True},
                     id="fp32-causal"),
    ],
)
def test_forward_and_first_backward_match_fp64(shape, dtype, kwargs):
    """Guards the private ATen calls: a misbound argument shows up here first."""
    errors = _relative_l2_errors(shape, dtype, kwargs, second=False)
    assert all(e <= FIRST_ORDER_REL_L2[dtype] for e in errors.values()), errors


def test_query_only_tangent_matches_fp64():
    """Autograd passes no K and V tangents when only dQ is differentiated."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    values = [
        torch.randn((1, 2, 64, 64), device="cuda", dtype=torch.bfloat16, generator=generator)
        for _ in range(5)
    ]

    def query_tangent_gradients(operator, q, k, v, grad_out, bar):
        inputs = tuple(t.requires_grad_(True) for t in (q, k, v, grad_out))
        out = operator(*inputs[:3], is_causal=True)
        (d_q,) = torch.autograd.grad(out, inputs[0], inputs[3], create_graph=True)
        return torch.autograd.grad((d_q * bar).sum(), inputs)

    actual = query_tangent_gradients(sdpa_bob, *(t.clone() for t in values))
    expected = query_tangent_gradients(attention_reference, *(t.double() for t in values))

    errors = {
        name: ((result.double() - reference).norm() / reference.norm()).item()
        for name, result, reference in zip(OUTPUT_NAMES[4:], actual, expected)
    }
    # a NaN error fails this comparison; max() would hide it
    assert all(e <= SECOND_ORDER_REL_L2 for e in errors.values()), errors
