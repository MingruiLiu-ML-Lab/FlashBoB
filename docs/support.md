# Supported configurations

`bob` has two public functions: `sdpa_bob`, scaled dot-product attention that
supports reverse-mode differentiation through second order, and `sdpa_jvp`,
its forward-mode Jacobian-vector product.

```python
sdpa_bob(
    q,
    k,
    v,
    *,
    is_causal=False,
    scale=None,
    window_size=0,
    q_offset=None,
    k_offset=0,
)
```

The query has shape `[B, H_Q, N_Q, D]`; the key and value have shape
`[B, H_KV, N_KV, D]` and must match each other. All three inputs share one
batch size, head dimension `D`, dtype, and device.

Three attention geometries are supported:

- Multi-head attention (MHA): `H_Q == H_KV` and `N_Q == N_KV`.
- Rectangular attention: `N_Q != N_KV`, with `H_Q == H_KV`.
- Grouped-query and multi-query attention (GQA, MQA): `H_Q > H_KV`, with
  `N_Q == N_KV`.

## CUDA

| Geometry | Dtype | Head dimension | Masking | Differentiation |
|---|---|---|---|---|
| MHA | FP16, BF16 | 32, 64, 128 | Causal, noncausal, or causal sliding window | Second order |
| MHA | FP16, BF16 | 48 | Causal or noncausal | First order |
| MHA | FP32 | 32, 64, 128 | Causal or noncausal | Second order |
| Rectangular | FP16, BF16 | 32, 64, 128 | Causal, noncausal, or causal sliding window | Second order |
| GQA, MQA | BF16 | 32, 64, 128 | Causal or noncausal; `H_Q / H_KV <= 32` | Second order |

A double backward at head dimension 48 raises `NotImplementedError`.

The forward and first backward call fused ATen operators, and the second
backward runs the Triton kernels in this package:

| Call | Forward and first backward |
|---|---|
| No sliding window, FP16 or BF16 | cuDNN or FlashAttention, chosen by GPU (next section) |
| No sliding window, FP32 | `_scaled_dot_product_efficient_attention` |
| Sliding window | `_efficient_attention_forward` and its backward |
| Rectangular | `flash-attn` for eligible causal calls, which require that package; otherwise PyTorch math attention |

### Fused operator by GPU

For FP16 and BF16 calls without a sliding window, the forward and first
backward run on one of two fused operators, chosen by compute capability:

| Compute capability | Operator |
|---|---|
| 9.0 and above | `_scaled_dot_product_cudnn_attention` |
| Below 9.0 | `_scaled_dot_product_flash_attention` |

On compute capability 8.9, cuDNN is 15% to 25% slower on the first backward
and 5% to 11% slower on the whole second-order step. The two operators give
second-order outputs within a relative L2 difference of `1.3e-03` from 512 to
16384 tokens. On H100 and B200, cuDNN is the faster operator.

`python -m benchmarks.front_end` measures both operators on the current GPU
with the Triton second backward, inputs, and timing order held fixed. Run it to
choose the threshold `bob.attention.CUDNN_MIN_COMPUTE_CAPABILITY` on a new
architecture.

### FP32

FP32 inputs stay in FP32 storage. The second backward computes its dot
products in TF32x3, Triton's emulation of an FP32 product with three TF32
products.

Keys and values are centered by their per-head mean over the sequence before
any kernel runs, and the value mean is added back to the output. Every
derivative of attention is invariant to this shift, so the gradients are those
of the uncentered inputs. Centering matters because activations of trained
transformers develop a large vector common to all keys and values of a head,
and rounding error on that vector enters the query-side derivatives.

On the Hessian-vector products of a pretrained GPT-2 with FP32 weights, every
parameter block's error against FP64 stayed within 2x of the error of TF32 math
attention. With plain TF32 dot products in the second backward, the error was
up to 790x larger.

FP16 and BF16 inputs are used as given, because rounding centered values back
to 16-bit storage loses more accuracy than centering recovers. For trained
models whose keys and values share a large common vector, FP32 inputs give the
most accurate query-side second derivatives.

## CPU

MHA and rectangular calls run PyTorch math attention on CPU. GQA and MQA are
not supported on CPU.

## Masks and offsets

`window_size=0` selects full attention. A positive window includes the current
key and the preceding `window_size - 1` positions, and requires
`is_causal=True`.

Offsets assign absolute positions:

```text
query position = local query index + q_offset
key position   = local key index + k_offset
```

When `q_offset` is omitted for rectangular causal attention, the operator uses
`k_offset + max(0, N_KV - N_Q)`, which right-aligns the query block. Offsets and
windows are nonnegative integers. `scale`, when given, is finite and positive.

## Differentiation

### Reverse mode

Reverse-mode differentiation is supported through second order. Call the first
`torch.autograd.grad` with `create_graph=True` and the second with
`create_graph=False`, the default. The second backward records no graph, so a
request for a third derivative raises.

Dropout, a user-provided attention bias, and `torch.func` transforms are not
supported.

### Forward mode

`sdpa_jvp` returns the attention output and its tangent from explicit input
tangents:

```python
sdpa_jvp(q, k, v, u_q, u_k, u_v, *, is_causal=False, scale=None) -> (out, out_dot)
```

Each tangent has the shape, dtype, and device of its primal. `sdpa_bob` also
accepts `torch.autograd.forward_ad` dual tensors; an input without a tangent
contributes a zero tangent.

| Device | Entry point | Dtype | Head dimension | Geometry |
|---|---|---|---|---|
| CUDA | `sdpa_jvp`, dual `sdpa_bob` | FP16, BF16 | 32, 48, 64, 128 | MHA, GQA, or MQA with any group size; causal or noncausal |
| CPU | `sdpa_jvp` | FP16, BF16, FP32 | Any | MHA, GQA, or MQA; causal or noncausal |
| CPU | dual `sdpa_bob` | FP16, BF16, FP32 | Any | MHA or rectangular, with any mask `sdpa_bob` supports |

On CUDA, one Triton kernel launch computes both outputs and reads strided
projection views without copying them. At head dimension 48 the six inputs are
zero-padded to 64 features and the outputs are sliced back, which adds copies
linear in the sequence length.

The output of `sdpa_jvp` agrees with the `sdpa_bob` forward to storage
rounding. The result of `sdpa_jvp` carries no reverse-mode graph: pass inputs
that require grad under `torch.no_grad()`. Under `torch.inference_mode()`
PyTorch disables forward-mode AD, so dual inputs lose their tangents and the
call computes the forward only.

## Layout

Inputs may be noncontiguous. Outputs and gradients are contiguous and keep the
input dtype and device.

## Software versions

The supported pairs are PyTorch 2.8 with Triton 3.4 and PyTorch 2.9 with
Triton 3.5. The CUDA forward and first backward call private ATen operators,
whose signatures can change between PyTorch releases. Every argument is passed
by name, so a renamed or removed argument raises. To add a PyTorch release,
run the CUDA test suite, which checks the forward and first backward against
an FP64 reference.

## First-call cost

The second-backward kernels are autotuned on first use: Triton compiles and
times each candidate tile configuration and keeps the fastest. Tuning one
configuration key takes 150 to 210 s on an A100.

The key contains the sequence length rounded up to a power of two (at most
32768) and the window width rounded up to a power of two (at most 1024). A new
length or width that rounds to a tuned key costs at most one compilation, 0 to
1.5 s. Its latency is within 2.2% of the latency obtained by tuning at the
exact length.

With Triton 3.5, `TRITON_CACHE_AUTOTUNING=1` stores the selected configurations
on disk, so later processes skip tuning.
