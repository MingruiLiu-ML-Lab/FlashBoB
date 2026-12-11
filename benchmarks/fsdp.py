r"""FSDP2 sharding for second-order objectives, with a gradient parity check.

A reverse-over-reverse objective is an inner `torch.autograd.grad(...,
create_graph=True)` followed by an outer `.backward()`. Under FSDP2
(`torch.distributed.fsdp.fully_shard`) it needs two changes:

- FSDP2 frees the unsharded parameters after a backward, and the graph of the
  inner backward still needs them, which raises an error.
  `second_order_backward` keeps them until the outer backward.
- With `fully_shard` applied at the root only, on CUDA, a parameter whose only
  route to the objective is the backward of its own matmul (a trailing linear
  head) receives no gradient and nothing raises: the gradient lands on FSDP2's
  unsharded copy after its post-backward hook has reduce-scattered.
  `fully_shard_per_module` wraps each child separately, which avoids this.

The check computes the gradient of a mixed-derivative objective on one global
batch, unsharded and sharded under both wrappings, in a two-block transformer
(hidden 256, 4 heads, length 256, batch 2 per rank). It prints one JSON record
with, per wrapping, the parameters that received no gradient and the relative
L2 of the rest against the unsharded gradient. It exits 0 when per-module
wrapping loses no gradient and its relative L2 is within the backend's
tolerance.

Run: torchrun --standalone --nproc-per-node=2 -m benchmarks.fsdp --backend bob
"""

import argparse
import json
import os
import sys

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from benchmarks.paper_probes import Block, sdpa_math
from bob import sdpa_bob

# attention, dtype, and relative L2 tolerance of the sharded gradient against
# the unsharded one: summation order differs in FP64, storage rounding in BF16
BACKENDS = {
    "math": (sdpa_math, torch.float64, 1e-9),
    "bob": (sdpa_bob, torch.bfloat16, 2e-2),
}
LAYERS, HEADS, DIM, SEQ_LEN, BATCH_PER_RANK = 2, 4, 256, 256, 2


def fully_shard_per_module(model: nn.Module, mesh) -> nn.Module:
    """`fully_shard` every child that holds parameters, then the root.

    Members of a `ModuleList` child are wrapped individually, so each block is
    its own parameter group. Returns the sharded root.
    """
    for child in model.children():
        for module in child if isinstance(child, nn.ModuleList) else (child,):
            if next(module.parameters(), None) is not None:
                fully_shard(module, mesh=mesh, reshard_after_forward=False)
    return fully_shard(model, mesh=mesh, reshard_after_forward=False)


def second_order_backward(model: nn.Module, objective_fn) -> torch.Tensor:
    """Backpropagate `objective_fn()`, which may call `grad(..., create_graph=True)`.

    `model` is an FSDP2 root. Its unsharded parameters are kept through
    `objective_fn` and released by the outer backward. Returns the objective.
    """
    model.set_reshard_after_backward(False)
    try:
        objective = objective_fn()
    finally:
        model.set_reshard_after_backward(True)
    objective.backward()
    return objective


class Stack(nn.Module):
    """Transformer blocks on a continuous input, ending in a linear head.

    The input requires grad and nothing follows the head, so the head's only
    route to `mixed_objective` is the backward of its own matmul.
    """

    def __init__(self, attention):
        super().__init__()
        self.blocks = nn.ModuleList(
            Block(DIM, HEADS, 4 * DIM, False, attention) for _ in range(LAYERS)
        )
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, DIM, bias=False)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def mixed_objective(model, x, d_out, u):
    r"""$\langle u, \partial_x \langle d_O, O(x)\rangle\rangle / \mathrm{numel}(x)$.

    `x`, `d_out` and `u` are `[B, N, DIM]`; the result is an FP64 scalar.
    """
    x = x.detach().requires_grad_(True)
    (g_x,) = torch.autograd.grad(model(x), x, d_out, create_graph=True)
    return (g_x.double() * u.double()).mean()


def make_model(attention, device, dtype):
    """A `Stack` with the same seeded initialization on every call."""
    torch.manual_seed(0)
    return Stack(attention).to(device, dtype)


def sharded_gradients(wrap, attention, batch, device, dtype, mesh):
    """Full gradients by parameter name after one sharded backward.

    `wrap` is `"per_module"` or `"root"`. Each rank takes a disjoint slice of
    `batch`. A parameter that received no gradient maps to `None`.
    """
    model = make_model(attention, device, dtype)
    if wrap == "per_module":
        model = fully_shard_per_module(model, mesh)
    else:
        model = fully_shard(model, mesh=mesh, reshard_after_forward=False)
    # disjoint equal slices: the mean of the rank objectives is the global one
    local = tuple(t[dist.get_rank() :: dist.get_world_size()] for t in batch)
    second_order_backward(model, lambda: mixed_objective(model, *local))
    return {
        name: None if p.grad is None else p.grad.full_tensor()
        for name, p in model.named_parameters()
    }


def compare(sharded, reference):
    """Parameters that lost a gradient, and the relative L2 over the rest."""
    lost = sorted(
        name
        for name, grad in sharded.items()
        if grad is None and reference[name] is not None
    )
    kept = [name for name, grad in sharded.items() if grad is not None]
    error = sum(
        (sharded[n].double() - reference[n].double()).square().sum() for n in kept
    )
    norm = sum(reference[n].double().square().sum() for n in kept)
    return lost, (error / norm).sqrt().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--backend",
        choices=tuple(BACKENDS),
        default="bob",
        help="math: PyTorch SDPA math backend in FP64; bob: sdpa_bob in BF16",
    )
    args = parser.parse_args()
    attention, dtype, tolerance = BACKENDS[args.backend]

    cuda = torch.cuda.is_available()
    dist.init_process_group(backend="nccl" if cuda else "gloo")
    device = (
        torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        if cuda
        else torch.device("cpu")
    )
    if cuda:
        torch.cuda.set_device(device)
    world = dist.get_world_size()
    mesh = init_device_mesh(device.type, (world,))

    generator = torch.Generator(device=device).manual_seed(1)
    shape = (BATCH_PER_RANK * world, SEQ_LEN, DIM)
    batch = tuple(
        torch.randn(shape, device=device, dtype=dtype, generator=generator)
        for _ in range(3)
    )

    unsharded = make_model(attention, device, dtype)
    mixed_objective(unsharded, *batch).backward()
    reference = {name: p.grad for name, p in unsharded.named_parameters()}

    report = {
        "backend": args.backend,
        "device": device.type,
        "world_size": world,
        "torch": torch.__version__,
        "tolerance": tolerance,
        "structurally_zero": sorted(n for n, g in reference.items() if g is None),
    }
    for wrap in ("root", "per_module"):
        lost, error = compare(
            sharded_gradients(wrap, attention, batch, device, dtype, mesh), reference
        )
        report[wrap] = {"lost_gradients": lost, "relative_l2": error}
    per_module = report["per_module"]
    report["passed"] = (
        not per_module["lost_gradients"] and per_module["relative_l2"] <= tolerance
    )

    if dist.get_rank() == 0:
        print(json.dumps(report), flush=True)
    dist.destroy_process_group()
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
