# Whole-model Hessian-vector products

`benchmarks.hessian` measures Hessian-vector products (HVPs) of whole-model
training losses, with attention computed by PyTorch or by `bob.sdpa_bob`. It
is built around the code of Zhang et al., *Why Transformers Need Adam: A
Hessian Perspective* (arXiv 2402.16788), whose models and Hessian routines are
copied unmodified under `vendor/` ([vendor/SOURCE.md](vendor/SOURCE.md)).

## Run

From the repository root, the CPU commands run without a GPU and without
installing `bob`:

```bash
python3 -m benchmarks.hessian --model gpt2 --tiny --mode accuracy
python3 -m benchmarks.hessian --model resnet18 --tiny --mode accuracy
python3 -m benchmarks.hessian --model gpt2 --tiny --mode slq \
  --backends fp64 --slq-steps 3 --json runs/hessian/slq.json
```

On CUDA, check accuracy before timing:

```bash
python -m benchmarks.hessian --model gpt2 --device cuda --mode accuracy \
  --json runs/hessian/gpt2-accuracy.json
python -m benchmarks.hessian --model gpt2 --device cuda --mode timing \
  --harnesses pruned --repeats 9 --json runs/hessian/gpt2-timing.json
```

`--json` records the settings, seeds, provenance, and one row per backend,
harness and routine, rewritten after every row. The first call of a `bob`
backend autotunes its Triton kernels ([docs/support.md](../../docs/support.md));
`--cold-cache` starts from an empty Triton cache.

## Models

| `--model` | Architecture | Default input |
|---|---|---|
| `gpt2` | vendored GPT, 12 layers, width 768, 12 heads, vocabulary 50304, no biases or dropout | batch 4, 1024 tokens |
| `gpt2-medium`, `gpt2-large`, `gpt2-xl` | the same GPT at 24, 36 and 48 layers | batch 4, 1024 tokens |
| `gpt2-nano` | the same GPT, 6 layers, width 384, 6 heads, vocabulary 65 | batch 4, 256 tokens |
| `bert` | masked language model, 8 layers, width 512, 8 heads, 15% of positions predicted | batch 4, 128 tokens |
| `llama-small` | `benchmarks.models.gqa.Llama`, 4 layers, width 256, 4 query and 2 key/value heads, vocabulary 4096 | batch 4, 256 tokens |
| `vit-base`, `vit-large` | vendored torchvision ViT-B/16 and ViT-L/16 | batch 32, 224x224 |
| `resnet18`, `vgg16` | vendored CNNs (need `torchvision`) | batch 32, 224x224 |

Weights are randomly initialized and inputs are random tokens or Gaussian
images, both from fixed seeds. `--weights openai` loads the pretrained GPT-2
weights into `gpt2` (needs `transformers`); the vendored exact GELU stays in
place of GPT-2's tanh approximation. `--tiny` selects a CPU-sized model:
batch 2, 128 tokens, and for GPT 2 layers, width 128, 2 heads and vocabulary
256; ResNet-18 and ViT take 32x32 images. The paper's GPT-2 Hessian code uses
batch 8 at 1024 tokens (`--batch 8`).

## Backends, harnesses and routines

A backend (`--backends`) sets how attention is computed:

- `math_tf32`: materialized attention in FP32, the PyTorch baseline. TF32
  matrix products are enabled on CUDA.
- `math_bf16`: materialized attention on BF16 inputs with an FP32 softmax.
- `bob`: `sdpa_bob` on BF16 inputs. `bob_fp32`: `sdpa_bob` on FP32 inputs.
- `fp64`: the whole model in FP64, used as the accuracy reference.

Outside attention every backend but `fp64` runs in FP32. The `bob` backends
need CUDA. The default is `math_tf32 math_bf16 bob fp64` for attention models
on CUDA and `math_tf32 fp64` otherwise.

A harness (`--harnesses`) is the code that computes the HVP: `upstream` calls
the vendored routine, which promotes gradients to FP64 and copies outputs to
the CPU; `pruned` is the same double backward in the parameter dtype with
outputs left on the device; `fwd_over_rev` is `torch.func.jvp` of
`torch.func.grad`, and `compiled` wraps it in `torch.compile`. The last two
run on `math_tf32` only, and `compiled` on the full routine only.

A routine (`--routines`) is the product computed. `blockwise` computes
$H_{bb} d_b$ independently for each sampled parameter block $b$; `full`
computes $H d$ over all parameters, including cross-block terms.
Directions are seeded, normalized per block or over all parameters, and moved
to the device before the measured call.

## Modes

`--mode accuracy` compares each backend and harness with the FP64 `pruned`
HVP. A row reports the relative L2 error per block and overall, counts of
nonfinite values, the symmetry residual of $u^\top H d$ against $d^\top H u$
for a second direction, and the difference between `pruned` and `upstream`.
The FP64 `pruned` and `upstream` results must agree to relative L2 1e-6.

`--mode timing` reports the first call and the median, 10th and 90th
percentile of `--repeats` later calls (at least five). A timed call is one
whole HVP between device synchronizations. For `upstream` it includes the
vendored routine's own host transfers: the image upload and the CPU copies of
the outputs. Model construction and the transfer of the model and directions
are outside it. Backends and harnesses alternate in a rotated order within one
process, with one model on the device at a time.

Timing mode checks accuracy only for the `fwd_over_rev` and `compiled`
harnesses: each is compared with the FP64 `pruned` HVP at its first call and
timed only if the relative L2 error is at most 1e-2 (`--validation-batch` and
`--validation-sequence` shrink that comparison when FP64 does not fit). Any
other pair stops at its first nonfinite output, so run `--mode accuracy` with
the same settings before timing.

`--mode profile` profiles one call per pair with `torch.profiler`, writes a
Chrome trace next to `--json`, and reports device time by phase (forward,
first backward, second backward) and operator category, with an Amdahl bound
per category. [profile.py](profile.py) lists the attribution rules. Memory is
the sum of positive allocations in each phase.

`--mode slq` runs the Lanczos recurrence of stochastic Lanczos quadrature with
one Gaussian start vector per `--slq-seeds` entry and `--slq-steps` steps
(default 20), without reorthogonalization. A row holds the tridiagonal
matrices, their eigenvalues and quadrature weights, wall time and peak memory.
`pruned` runs the same recurrence as the vendored code on FP64 vectors kept on
the device. The paper's spectra use 100 steps and ten start vectors.

## Operator rules

`--ops bob` calls `patch_model` from [ops/](ops/) on each model, which gives
LayerNorm, exact GELU, RMSNorm and eval-mode BatchNorm hand-written
second-derivative rules in place of PyTorch's generic double backward. The
benchmark also routes the language-model loss and, for the `bob` backend, the
Llama rotary embedding through their `ops` rules. The operators compute the
same functions; FP32
results can differ in rounding. The FP64 reference keeps the original
operators. The rules are reverse-mode only, so use `--ops none` with the
`fwd_over_rev` and `compiled` harnesses.

Median seconds per `pruned` HVP on an A100-SXM4-80GB with the `bob` backend
(BF16 attention, FP32 with TF32 elsewhere), random initialization, no CUDA
graph, and nine paired repeats:

| Model | Routine | `--ops none` | `--ops bob` | Wall-time reduction |
|---|---|---:|---:|---:|
| GPT-2, batch 4, 1024 tokens | blockwise | 1.2848 | 0.8194 | 36.2% |
| GPT-2, batch 4, 1024 tokens | full | 0.2822 | 0.2574 | 8.8% |
| Llama-small, batch 4, 256 tokens | blockwise | 0.3663 | 0.2933 | 19.9% |
| Llama-small, batch 4, 256 tokens | full | 0.08448 | 0.07070 | 16.3% |

Across blocks, the per-block error against the FP64 reference with `--ops bob`
was at most 1.035 times the error with `--ops none`. The full-HVP timings have
wider spreads than the blockwise timings.

## Second derivatives through PyTorch normalization layers

PyTorch 2.9.1 returns wrong second derivatives through `F.layer_norm` and
training-mode `F.batch_norm` when the inner derivative is forward mode. First
derivatives in both modes, double backward, and forward over reverse are
correct. Every harness here differentiates a reverse-mode gradient
(`upstream` and `pruned` by double backward, `fwd_over_rev` and `compiled` by
forward over reverse), so none of them is affected. A Hessian-vector product
computed as `grad` of `jvp` through `nn.LayerNorm` is.

Relative error of $Hv$ (for forward over forward, of $v^\top H v$) against
double backward, for $f(x) = \sum \mathrm{norm}(x)^3$ in FP64 on the CPU.
Double backward agrees with a central difference of the gradient to 1e-9:

| Layer | Forward over reverse | Reverse over forward | Forward over forward |
|---|---:|---:|---:|
| `F.layer_norm` | 2e-16 | 0.28 | 2.9 |
| `F.batch_norm`, training | 2e-16 | 0.046 | 0.0089 |
| `F.batch_norm`, eval | 1e-16 | 0 | 2e-16 |
| `F.group_norm` | 2e-16 | 2e-16 | 1e-15 |
| LayerNorm from elementary operations | 2e-16 | 2e-16 | 1e-16 |
| RMSNorm from elementary operations | 2e-16 | 1e-16 | 1e-16 |

The following check, with a central difference of the gradient as the
reference and no affine parameters, prints 4e-10 and 0.30:

```python
import torch
import torch.nn.functional as F
from torch.func import grad, jvp

torch.manual_seed(0)
x, v = torch.randn(2, 4, 6, 16, dtype=torch.float64)


def f(y):
    return F.layer_norm(y, (16,)).pow(3).sum()


def relative_error(hv):
    return ((hv - reference).norm() / reference.norm()).item()


reference = (grad(f)(x + 1e-5 * v) - grad(f)(x - 1e-5 * v)) / 2e-5
print(relative_error(jvp(grad(f), (x,), (v,))[1]))  # forward over reverse
print(relative_error(grad(lambda y: jvp(f, (y,), (v,))[1])(x)))  # reverse over forward
```

## Implementation notes

- BERT and GPT-2 nano use the sizes in the models table; the vendored
  repository has no configuration files for them. The ViT classification head
  is zero-initialized.
- `llama-small` computes RMSNorm out of place, because the in-place version
  in `benchmarks.models.gqa` fails under double backward, and repeats the
  key/value heads explicitly in every backend.
- `--graph` replays the `pruned` HVP as a CUDA graph, with capture outside
  the timed call. In `--mode slq` it requires `--harnesses pruned`.
