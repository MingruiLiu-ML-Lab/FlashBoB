"""FP64 checks of the eval-mode BatchNorm rule against native BatchNorm2d."""

import copy
import types

import pytest
import torch
from torch import nn

from benchmarks.hessian.ops.cnn import eval_batchnorm_forward, patch


def batchnorm(affine=True):
    module = nn.BatchNorm2d(3, eps=0.013, affine=affine).double().eval()
    with torch.no_grad():
        module.running_mean.copy_(torch.tensor([0.4, -0.8, 1.3]))
        module.running_var.copy_(torch.tensor([0.7, 1.6, 2.4]))
        if affine:
            module.weight.copy_(torch.tensor([0.8, -1.2, 1.7]))
            module.bias.copy_(torch.tensor([0.2, 0.6, -0.3]))
    return module


def assert_relative_equal(actual, expected):
    error = (actual - expected).norm()
    assert error <= 1e-10 * expected.norm().clamp_min(1e-12), (
        error.item(),
        expected.norm().item(),
    )


@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("channels_last", [False, True])
def test_eval_batchnorm_output_and_two_derivatives_match_native(affine, channels_last):
    torch.manual_seed(71)
    native = batchnorm(affine)
    candidate = copy.deepcopy(native)
    candidate.forward = types.MethodType(eval_batchnorm_forward, candidate)
    x = torch.randn(2, 3, 2, 2, dtype=torch.float64)
    if channels_last:
        x = x.to(memory_format=torch.channels_last)
    inputs = [x.detach().requires_grad_(), x.detach().requires_grad_()]
    targets = torch.randn_like(x)
    direction = [torch.randn_like(x)] + [
        torch.randn_like(p) for p in native.parameters()
    ]
    results = []
    for module, value in zip((native, candidate), inputs):
        variables = (value, *module.parameters())
        output = module(value)
        # a nonlinear loss exercises the input, weight and bias cross derivatives
        loss = ((output - targets).sin() + output.square()).sum()
        grads = torch.autograd.grad(loss, variables, create_graph=True)
        product = sum((g * d).sum() for g, d in zip(grads, direction))
        second = torch.autograd.grad(product, variables)
        results.append((output, grads, second))
    for actual, expected in zip(results[1], results[0]):
        if isinstance(actual, tuple):
            for a, e in zip(actual, expected):
                assert_relative_equal(a, e)
        else:
            assert_relative_equal(actual, expected)
    for name, value in native.state_dict().items():
        torch.testing.assert_close(candidate.state_dict()[name], value, rtol=0, atol=0)


def test_eval_batchnorm_gradcheck_and_gradgradcheck_input_and_parameters():
    torch.manual_seed(81)
    module = batchnorm()
    module.forward = types.MethodType(eval_batchnorm_forward, module)
    x = torch.randn(1, 3, 1, 2, dtype=torch.float64, requires_grad=True)

    def forward(value, weight, bias):
        return torch.func.functional_call(
            module, {"weight": weight, "bias": bias}, (value,)
        )

    variables = (x, module.weight, module.bias)
    assert torch.autograd.gradcheck(forward, variables)
    assert torch.autograd.gradgradcheck(forward, variables)


def test_patched_modules_keep_training_and_batch_statistics_native():
    training = batchnorm().train()
    batch_stats = nn.BatchNorm2d(3, track_running_stats=False).double().eval()
    eval_module = batchnorm()
    model = nn.ModuleList([training, batch_stats, eval_module])
    assert patch(model) == 3
    assert patch(model) == 0  # a second call swaps nothing
    x = torch.randn(2, 3, 2, 2, dtype=torch.float64)
    for module in (training, batch_stats):
        reference = copy.deepcopy(module)
        reference.forward = types.MethodType(nn.BatchNorm2d.forward, reference)
        torch.testing.assert_close(module(x), reference(x), rtol=0, atol=0)
    reference = batchnorm().train()
    eval_module.train()
    torch.testing.assert_close(eval_module(x), reference(x), rtol=0, atol=0)
    torch.testing.assert_close(
        eval_module.running_mean, reference.running_mean, rtol=0, atol=0
    )
    torch.testing.assert_close(
        eval_module.running_var, reference.running_var, rtol=0, atol=0
    )


def test_candidate_rejects_broadcastable_wrong_channel_count():
    module = batchnorm()
    x = torch.randn(2, 1, 2, 2, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="running_mean"):
        eval_batchnorm_forward(module, x)
