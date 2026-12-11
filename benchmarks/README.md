# Experiments

All experiments use the installed `bob.sdpa_bob` interface. The `minimal` and
`full` profiles change run size only.

## Setup

```bash
pip install -e '.[benchmarks,native,test]'
```

Install the additional dependencies before running FlashBack or Modal:

```bash
pip install -e '.[benchmarks,native,test,flashback]'
pip install -e '.[modal]'
```

Run commands from the repository root. Outputs go to `runs/` unless `OUT_DIR`
is set.

## Run the standard suite

The standard suite has a bounded `minimal` profile and a `full` profile with
the configured sweeps:

```bash
./benchmarks/reproduce.sh --profile minimal all
./benchmarks/reproduce.sh --profile full all
```

`all` covers `check`, `attention`, `models`, and `swa`. To run every local
target, including the expensive or optional experiments, use:

```bash
./benchmarks/reproduce.sh --profile minimal all front-end flashback sophia
./benchmarks/reproduce.sh --profile full all front-end flashback sophia
```

The full Sophia-H target launches eight-process training jobs. FlashBack needs
the `flashback` optional dependencies. Modal runs remotely and therefore has a
separate command below.

## Run one experiment group

Each target can be launched independently. These commands use the bounded
profile:

```bash
./benchmarks/reproduce.sh --profile minimal check
./benchmarks/reproduce.sh --profile minimal attention
./benchmarks/reproduce.sh --profile minimal models
./benchmarks/reproduce.sh --profile minimal swa
./benchmarks/reproduce.sh --profile minimal front-end
./benchmarks/reproduce.sh --profile minimal flashback
./benchmarks/reproduce.sh --profile minimal sophia
```

These commands run the complete sweeps and training runs:

```bash
./benchmarks/reproduce.sh --profile full check
./benchmarks/reproduce.sh --profile full attention
./benchmarks/reproduce.sh --profile full models
./benchmarks/reproduce.sh --profile full swa
./benchmarks/reproduce.sh --profile full front-end
./benchmarks/reproduce.sh --profile full flashback
./benchmarks/reproduce.sh --profile full sophia
```

The maintained targets are:

| Target | Coverage |
|---|---|
| `check` | CPU tests, CUDA tests, and MHA/GQA/MQA/rectangular correctness checks |
| `attention` | D32/D64/D128 MHA, GQA, MQA, rectangular attention, and HVP baselines |
| `flashback` | Preserved FlashBack D64 and D128 runs |
| `models` | GPT-2, Pythia, Llama, SmolLM2, Qwen2.5, and Granite 3.1 |
| `swa` | GPT-2 sliding-window model benchmark |
| `sophia` | Sophia-H routing checks or the full FineWeb training runs |
| `front-end` | cuDNN against aten flash for the dense forward and first backward |

Each row records runtime and source provenance; correctness failures stop the
run. Keep the raw output with every reported timing.

## Correctness checks

Run the unit, benchmark, CUDA, and bounded operator correctness checks with:

```bash
./benchmarks/reproduce.sh --profile minimal check
```

## Attention

One CLI covers all geometries and baselines:

```bash
python -m benchmarks.attention --mode square --n 1024 --d 64
python -m benchmarks.attention --mode gqa --h 24 --h-kv 8 --n 1024 --d 128
python -m benchmarks.attention --mode gqa --h 8 --h-kv 1 --n 1024 --d 64
python -m benchmarks.attention --mode rect --m 128 --n-kv 512 --window 256
python -m benchmarks.attention --mode square --n 1024 \
  --backends math hvp-manual hvp-semi-manual bob
```

`--check`, on by default, compares each backend with the materialized
reference before timing. `--no-check` skips the comparison at lengths where
that reference does not fit in memory.

## Models

```bash
python -m benchmarks.models \
  --preset granite-3.1-1b-a400m \
  --seq-lens 512,1024,2048 \
  --candidate-backend bob --refs math \
  --device cuda --csv runs/granite.csv
```

The Llama, SmolLM2, Pythia, Qwen, and Granite presets reproduce the published
architectures with random initialization. Granite 3.1 1B-A400M uses 24 layers, hidden size 1024, 16 query heads,
8 key/value heads, head dimension 64, and 1,334,625,280 parameters.

## Sliding-window attention

Run the maintained GPT-2 sliding-window sweep with:

```bash
./benchmarks/reproduce.sh --profile full swa
```

To run one custom sliding-window case directly:

```bash
python -m benchmarks.models.swa \
  --preset gpt2 --seq-lens 2048 4096 --window-ratio 4 \
  --candidate-backend bob --refs math --device cuda \
  --csv runs/swa.csv
```

## Sophia-H

The full FineWeb training runs use eight processes each:

```bash
./benchmarks/reproduce.sh --profile full sophia
```

The suites are `fineweb`, `pythia`, `pythia-d128`, `llama`, and `all`.
Together they cover the five-point AdamW sweep, matched GPT-2 Sophia-H runs,
Pythia D64/D128 Hessian intervals 10/5/2, and the six-step Llama 3.2 1B
systems check. Pass ordinary trainer arguments after the script name to reduce
the token budget or alter logging. Set `WANDB=1` to enable Weights & Biases.

To launch one Sophia-H suite directly, set its name explicitly:

```bash
SOPHIA_SUITE=pythia SOPHIA_OUT_DIR=runs/sophia-pythia \
  ./benchmarks/models/sophia/run.sh
```

## Dense front end

`bob.attention.CUDNN_MIN_COMPUTE_CAPABILITY` decides whether dense attention
runs on cuDNN or on aten FlashAttention. Re-measure it on any architecture the
threshold has not been checked on:

```bash
python -m benchmarks.front_end --seq-lens 512 2048 8192 --csv runs/front-end.csv
```

The two measurements differ only in the fused operator. The command also
reports the relative L2 difference between their second-order outputs, which
confirms that both compute the same result to BF16 rounding.
[docs/support.md](../docs/support.md) records the current threshold and its
basis.

## Comparison implementations

The FlashBack and Hessian-vector-product (HVP) comparison sources under
`benchmarks/baselines/flashback/` and `benchmarks/baselines/hvp_baselines/`
are unmodified copies. Adapters in `benchmarks/baselines/__init__.py` convert
their call interfaces.

```bash
./benchmarks/reproduce.sh --profile full flashback
```

## Modal

Invoke the Modal file as a module. File-mode invocation would shadow the
installed `modal` package.

```bash
modal run -w runs/modal-validation.json -m benchmarks.modal::validate
```

The command runs a bounded set of H100 checks and records source and runtime
provenance with each row.

## Whole-model second-order products

`benchmarks.paper_probes` times two products over all parameters of a language
model, on PyTorch SDPA and on `sdpa_bob`, and reports latency and peak
allocated memory:

```bash
# Hessian-vector product of a GPT-2 loss (Zhang et al., arXiv 2402.16788)
python -m benchmarks.paper_probes --probe hvp --batch 4
# Gauss-Newton vector product of a LLaMA-style 45M model (Abreu et al., arXiv 2510.09378)
python -m benchmarks.paper_probes --probe gnvp --batch 32
# both backends against an FP64 reference on a small model
python -m benchmarks.paper_probes --probe gnvp --check
```

`--model` selects a larger model (`gpt2-medium` to `gpt2-xl`, `llama-150m`,
`llama-1b`, `llama-3b`). `--profile` adds the time and peak memory of each
phase and the GPU kernels with the largest share of device time.

[benchmarks/hessian/README.md](hessian/README.md) describes the same
Hessian-vector product inside the code of Zhang et al.

## Gauss-Newton training step

`benchmarks.gauss_newton` is a PyTorch port of the Gauss-Newton step and
LLaMA-style model of Abreu et al. (arXiv 2510.09378), whose code is JAX. One
step computes a Jacobian-vector product through the model, the derivatives of
the loss in the logits, and a vector-Jacobian product. The port runs the step
on PyTorch SDPA and on `sdpa_bob`, with FP32 parameters and BF16 compute as in
the authors' code:

```bash
python -m benchmarks.gauss_newton --model 45m --batch 32
python -m benchmarks.gauss_newton --model 150m --batch 4 --seq-len 4096 --profile
# both backends against an FP64 reference on a small model
python -m benchmarks.gauss_newton --check
```

The tables below use `--rounds 1 --iters 20` at three values of `--seed`.
`45m` and `150m` are the authors' models; `150m` has 12 layers and 16 heads of
dimension 48. `--profile` reports the time and peak memory of each of the three
phases.

The port reproduces the authors' step. In FP32 on their 45M model, the logits
agree to 3e-7 and the gradient to 9e-8 in relative L2, with equal loss. In
BF16, the gradient agrees to 4.4e-3 and the logits tangent to 4.3e-3. Against
an FP64 reference, `--check` measures 5e-3 for both on either backend.

Time and peak memory of one step on an A100-SXM4-80GB, batch 32, 1024 tokens,
median over three seeds of 20 calls each:

| Model | Authors' JAX, FP32 | Authors' JAX, BF16 | Port, PyTorch SDPA | Port, `sdpa_bob` |
|---|---:|---:|---:|---:|
| 45M | 248 ms, 16.7 GiB | 180 ms, 10.7 GiB | 300 ms, 8.5 GiB | 143 ms, 8.5 GiB |
| 150M | 1103 ms, 19.0 GiB | 839 ms, 12.5 GiB | 1440 ms, 14.8 GiB | 549 ms, 14.8 GiB |

`sdpa_bob` makes the step 2.1x faster than PyTorch SDPA at 45M and 2.6x faster
at 150M. The Jacobian-vector product accounts for the gain: at 150M it takes
1198 ms with PyTorch SDPA and 297 ms with `sdpa_bob`.

At longer sequences PyTorch's forward-mode attention materializes the
attention matrix, so its memory grows quadratically. The table adds PyTorch
SDPA evaluated in chunks of 512 queries (`--backends torch-chunked`), which
has the memory of `sdpa_bob`. Batch 4, one seed, 20 calls:

| Model, tokens | Authors' JAX, BF16 | PyTorch SDPA | PyTorch SDPA, chunked | `sdpa_bob` |
|---|---:|---:|---:|---:|
| 150M, 4096 | 1315 ms, 20.7 GiB | 2155 ms, 22.3 GiB | 1481 ms, 8.1 GiB | 343 ms, 8.1 GiB |
| 150M, 8192 | 4935 ms, 67.4 GiB | out of memory | 5031 ms, 14.8 GiB | 773 ms, 14.8 GiB |
| 45M, 8192 | 881 ms, 33.5 GiB | 1456 ms, 41.7 GiB | 1013 ms, 8.5 GiB | 182 ms, 8.5 GiB |
| 45M, 16384 | failed during compilation | out of memory | 3620 ms, 16.3 GiB | 427 ms, 16.3 GiB |

JAX memory is the peak of its allocator and PyTorch memory is the peak
allocated after warmup. The JAX step at 150M and 8192 tokens ran with the
allocator limit raised from 75% to 95% of GPU memory.

`benchmarks/gauss_newton_jax.py` runs FlashBoB's forward-mode kernel inside the
authors' JAX model through jax-triton:

```bash
python benchmarks/gauss_newton_jax.py <path to full-gauss-newton> check
python benchmarks/gauss_newton_jax.py <path to full-gauss-newton> time --iters 20
```

It needs JAX 0.6.2, Flax 0.10.6, Triton 3.4.0, and jax-triton at commit
`d0cfcec`.

## Long-context forward mode and curvature

`benchmarks.long_context` times three computations on PyTorch math attention
and on FlashBoB at lengths where the math backend's attention matrix stops
fitting on an 80 GiB GPU. Each probe compares both backends with an FP64
reference at 257 tokens before timing:

```bash
python -m benchmarks.long_context --probe jvp
python -m benchmarks.long_context --probe lanczos
python -m benchmarks.long_context --probe hutchinson --calls 5
```

All numbers are BF16 on an A100-SXM4-80GB.

`jvp` computes the causal attention output and its Jacobian-vector product at
batch 1 with eight heads. Median over three seeds of 16 calls each:

| Tokens | PyTorch math, D64 | `sdpa_jvp`, D64 | PyTorch math, D48 | `sdpa_jvp`, D48 |
|---:|---:|---:|---:|---:|
| 1024 | 1.94 ms, 0.19 GiB | 0.19 ms, 0.02 GiB | 1.89 ms, 0.18 GiB | 0.35 ms, 0.02 GiB |
| 2048 | 6.42 ms, 0.69 GiB | 0.26 ms, 0.02 GiB | 6.25 ms, 0.68 GiB | 0.40 ms, 0.04 GiB |
| 4096 | 22.3 ms, 2.66 GiB | 0.50 ms, 0.04 GiB | 21.6 ms, 2.64 GiB | 0.64 ms, 0.06 GiB |
| 8192 | 83.2 ms, 10.4 GiB | 1.39 ms, 0.07 GiB | 80.4 ms, 10.4 GiB | 1.57 ms, 0.12 GiB |
| 16384 | 325 ms, 41.4 GiB | 4.60 ms, 0.13 GiB | 314 ms, 41.3 GiB | 4.84 ms, 0.23 GiB |
| 32768 | out of memory | 17.2 ms, 0.26 GiB | out of memory | 17.4 ms, 0.45 GiB |

At 16,384 tokens and head dimension 64, `sdpa_jvp` is 71x faster and uses 311x
less memory (41.35 GiB against 0.133 GiB).

`lanczos` estimates the largest Hessian eigenvalue of a GPT-2 loss at batch 1
from 12 Lanczos steps with full reorthogonalization. Median of two start
vectors:

| Tokens | Backend | Eigenvalue | Time | Peak memory |
|---:|---|---:|---:|---:|
| 4096 | PyTorch math | 1.559 | 14.0 s | 45.2 GiB |
| 4096 | `sdpa_bob` | 1.559 | 2.7 s | 15.2 GiB |
| 8192 | PyTorch math | | out of memory | |
| 8192 | `sdpa_bob` | 1.095 | 5.5 s | 23.1 GiB |

The eigenvalue residual $\lVert Hx - \theta x\rVert / \lvert\theta\rvert$ after
12 steps is 5% to 6% on both backends.

`hutchinson` estimates the Hessian diagonal of a one-layer model (eight heads,
width 512) at batch 1 from 1, 8 and 32 probe vectors. Median of five calls:

| Tokens | Backend | 1 probe | 8 probes | 32 probes | Peak memory |
|---:|---|---:|---:|---:|---:|
| 8192 | PyTorch math | 0.210 s | 1.67 s | 6.67 s | 22.5 GiB |
| 8192 | `sdpa_bob` | 0.022 s | 0.152 s | 0.601 s | 0.67 GiB |
| 16384 | PyTorch math | out of memory | | | |
| 16384 | `sdpa_bob` | 0.048 s | 0.376 s | 1.50 s | 1.27 GiB |

## FSDP2 with second-order objectives

A second-order objective takes a gradient with `create_graph=True` and then
calls `backward` on a function of that gradient. Under
`torch.distributed.fsdp.fully_shard` this needs two changes, which
`benchmarks.fsdp` provides:

- `second_order_backward` keeps the unsharded parameters until the outer
  backward. FSDP2 otherwise frees them after the inner one, and the outer
  backward raises.
- `fully_shard_per_module` wraps each child module separately. With
  `fully_shard` applied only at the root, the weight of a final linear layer
  receives no gradient on CUDA and no error is raised.

The module also checks the sharded gradient against the unsharded one:

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.fsdp --backend bob
```

On two A100s with per-module wrapping, no parameter loses its gradient. The
sharded gradient matches the unsharded one to 3.4e-3 in relative L2 with
`sdpa_bob` in BF16 and to 1.2e-15 with math attention in FP64.
