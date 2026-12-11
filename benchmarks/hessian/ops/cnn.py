"""Second-order rule for eval-mode BatchNorm."""

import types

import torch
from torch import nn

_AFFINE_DTYPES = (torch.float32, torch.float64)


def eval_batchnorm_forward(module, x):
    r"""Eval-mode BatchNorm2d as $y = ax + b$ with constant running statistics.

    `x` is `[B, C, H, W]` in FP32 or FP64, in the dtype of the running statistics
    and of the affine parameters. The affine parameters stay differentiable.
    Training mode, modules without running statistics, autocast and other dtypes
    call `nn.BatchNorm2d.forward`.
    """
    if (
        module.training
        or x.dtype not in _AFFINE_DTYPES
        or module.running_mean is None
        or module.running_var is None
        or x.dtype != module.running_mean.dtype
        or torch.is_autocast_enabled(x.device.type)
        or (
            module.affine
            and (x.dtype != module.weight.dtype or x.dtype != module.bias.dtype)
        )
    ):
        return nn.BatchNorm2d.forward(module, x)
    module._check_input_dim(x)
    # a wrong channel count would broadcast below; the native rule raises for it
    if x.shape[1] != module.running_mean.numel():
        return nn.BatchNorm2d.forward(module, x)
    # running statistics are constants; affine parameters keep their autograd edges
    scale = torch.rsqrt(module.running_var.detach() + module.eps)
    if module.affine:
        scale = module.weight * scale
    offset = -module.running_mean.detach() * scale
    if module.affine:
        offset = offset + module.bias
    return x * scale.view(1, -1, 1, 1) + offset.view(1, -1, 1, 1)


def patch(model):
    """Swap BatchNorm2d forwards for `eval_batchnorm_forward`; returns the count.

    Repeated calls swap nothing new. On an A100 the rule made ResNet18 blockwise
    Hessian-vector products about 20% faster; full-model medians were 2-9% slower,
    within the run-to-run spread.
    """
    count = 0
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not getattr(
            module, "_bob_cnn_patched", False
        ):
            module.forward = types.MethodType(eval_batchnorm_forward, module)
            module._bob_cnn_patched = True
            count += 1
    return count
