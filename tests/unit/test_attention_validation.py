import pytest
import torch

from bob import sdpa_bob, sdpa_jvp


def _inputs():
    return tuple(torch.randn(1, 2, 4, 8) for _ in range(3))


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"scale": 0.0}, ValueError, "scale must be a finite positive number"),
        ({"scale": float("nan")}, ValueError, "scale must be a finite positive number"),
        ({"window_size": -1}, ValueError, "window_size must be >= 0"),
        ({"window_size": 1.5}, TypeError, "window_size must be an integer"),
        ({"window_size": True}, TypeError, "window_size must be an integer"),
        (
            {"is_causal": False, "window_size": 2},
            NotImplementedError,
            "window_size>0 requires is_causal=True",
        ),
        ({"q_offset": -1}, ValueError, "q_offset must be >= 0"),
        ({"q_offset": 1.5}, TypeError, "q_offset must be an integer"),
        ({"k_offset": True}, TypeError, "k_offset must be an integer"),
        ({"is_causal": "False"}, TypeError, "is_causal must be bool"),
        ({"scale": True}, TypeError, "scale must be a finite positive number"),
        (
            {"scale": torch.tensor(1.0)},
            TypeError,
            "scale must be a finite positive number",
        ),
        (
            {"is_causal": True, "q_offset": 0, "k_offset": 1},
            ValueError,
            "every query must attend to at least one key",
        ),
    ],
)
def test_invalid_scalar_arguments_fail_at_the_public_boundary(kwargs, error, message):
    with pytest.raises(error, match=message):
        sdpa_bob(*_inputs(), **kwargs)


def test_mismatched_key_and_value_shapes_are_rejected():
    q, k, _ = _inputs()
    v = torch.randn(1, 2, 5, 8)
    with pytest.raises(ValueError, match="shape"):
        sdpa_bob(q, k, v)


def test_mixed_input_dtypes_are_rejected():
    q, k, v = _inputs()
    with pytest.raises(ValueError, match="dtype"):
        sdpa_bob(q, k.double(), v)


def test_query_heads_must_be_divisible_by_key_heads():
    q = torch.randn(1, 3, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn_like(k)
    with pytest.raises(ValueError, match="divisible"):
        sdpa_bob(q, k, v)


def test_cpu_gqa_reports_the_unsupported_route():
    q = torch.randn(1, 4, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn_like(k)
    with pytest.raises(NotImplementedError, match="CUDA"):
        sdpa_bob(q, k, v, is_causal=True)


def test_fp16_jvp_is_finite_where_a_16_bit_dot_product_overflows():
    q = torch.full((1, 1, 2, 64), 100.0, dtype=torch.float16)
    ones, zeros = torch.ones_like(q), torch.zeros_like(q)
    out, tangent = sdpa_jvp(q, q, ones, zeros, zeros, ones)
    # equal scores give uniform attention over values and tangents of ones
    torch.testing.assert_close(out, ones)
    torch.testing.assert_close(tangent, ones)
