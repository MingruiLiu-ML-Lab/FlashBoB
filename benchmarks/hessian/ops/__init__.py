"""Operator rules with hand-written second derivatives.

`patch_model` swaps the forwards of supported submodules in place, so a whole-model
Hessian-vector product runs these rules instead of PyTorch's generic double-backward
formulas. Each rule computes the same function as the operator it replaces; only the
derivative graphs differ. The package is experimental and lives with the benchmark
that uses it.
"""

from benchmarks.hessian.ops import cnn, transformer


def patch_model(model):
    """Swap the supported operators of `model` in place; returns the number swapped."""
    return transformer.patch(model) + cnn.patch(model)
