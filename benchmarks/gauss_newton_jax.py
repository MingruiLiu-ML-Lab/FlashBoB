r"""FlashBoB's attention JVP inside the JAX Gauss-Newton step of Abreu et al.

Runs the 45M LLaMA model and the Gauss-Newton step of Abreu et al. (arXiv
2510.09378) from a checkout of the authors' repository
(github.com/natalieabreu/full-gauss-newton) on three backends:

- `authors-fp32`, `authors-bf16`: the authors' model, differentiated by JAX.
- `flashbob-bf16`: the BF16 model with the forward-mode pass of every attention
  layer computed by `bob.kernels.jvp.jvp_kernel`, launched through jax-triton.
  The reverse pass is JAX's.

`check` compares `flashbob-bf16` with FP32 at batch 2, length 256 and batch 4,
length 1000: the attention output and tangent on random operands (relative L2
at most 5e-3), then the loss and gradient of one step (relative error at most
1e-3 and 1e-2). `time` runs each backend and shape in a fresh process, so the
peak memory is per case, and reports wall-clock time of one jit-compiled step
including `jax.block_until_ready`, after 3 warmup calls. Every record is one
JSON line; the first holds the GPU name and package versions.

Requires one visible CUDA GPU, JAX 0.6.2, Flax 0.10.6, Triton 3.4.0 and
jax-triton commit d0cfcec6f4f582530a9e36df51477f468f2df78c. The kernel tile is
fixed at 64x64 with 4 warps and 2 stages and is not autotuned.

Run: python benchmarks/gauss_newton_jax.py /path/to/full-gauss-newton check
     python benchmarks/gauss_newton_jax.py /path/to/full-gauss-newton time --iters 20
"""

import argparse
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

# jax, flax, jax-triton, the authors' EasyLM package and bob are imported inside
# the functions that use them: they are optional, and main() sets JAX_PLATFORMS
# and extends sys.path before the first import

# batch, length
CHECK_SHAPES = ((2, 256), (4, 1000))
TIME_SHAPES = ((32, 1024), (4, 4096))
BACKENDS = ("authors-fp32", "authors-bf16", "flashbob-bf16")
# relative tolerances of flashbob-bf16 against the authors' FP32 model
ATTENTION_RTOL = 5e-3
GRADIENT_RTOL = 1e-2
LOSS_RTOL = 1e-3
BLOCK_M, BLOCK_N, NUM_WARPS, NUM_STAGES = 64, 64, 4, 2
WARMUP_CALLS = 3
# the value contraction in the authors' attention: weights [B, H, N, N] with
# values [B, N, H, D]
ATTENTION_EINSUM = "...hqk,...khd->...qhd"


def emit(**record):
    """Print one JSON record per line."""
    print(json.dumps(record, allow_nan=False), flush=True)


def make_step(model, rngs, *, attention_jvp=None, weight_decay=0.0):
    r"""The jit-compiled Gauss-Newton step `(params0, params, batch) -> (loss, grad)`.

    With $J$ the Jacobian of the logits at `params0`, $v = J(\theta - \theta_0)$,
    and $g_0$, $H$ the gradient and Hessian of the loss in the logits $y_0$:
    `grad` is $J^\top (g_0 + Hv)$ and `loss` is
    $L(y_0) + \langle g_0, v\rangle + \tfrac12 \langle v, Hv\rangle$.
    `attention_jvp(logits_at, params0, direction)`, if given, computes
    $(y_0, v)$ in place of `jax.linearize`.
    """
    import jax
    import jax.numpy as jnp
    from EasyLM.jax_utils import cross_entropy_loss_and_accuracy_with_weight_decay

    @jax.jit
    def step(params0, params, batch):
        def logits_at(p):
            return model.apply(
                p, batch["input_tokens"], deterministic=False, rngs=rngs
            ).logits

        def loss_at(logits):
            loss, _ = cross_entropy_loss_and_accuracy_with_weight_decay(
                logits,
                batch["target_tokens"],
                params,
                params0,
                batch["loss_masks"],
                weight_decay,
            )
            return loss

        direction = jax.tree.map(lambda p, p0: p - p0, params, params0)
        if attention_jvp is None:
            logits0, pushforward = jax.linearize(logits_at, params0)
            v = pushforward(direction)
            pullback = jax.linear_transpose(pushforward, params0)
        else:
            logits0, v = attention_jvp(logits_at, params0, direction)
            # the stock VJP evaluates $J(p_0)^T$ without transposing the custom call
            _, pullback = jax.vjp(logits_at, params0)

        loss_grad = jax.grad(loss_at)
        g0 = loss_grad(logits0)
        _, hv = jax.jvp(loss_grad, (logits0,), (v,))
        (grad,) = pullback(g0 + hv)
        loss = loss_at(logits0) + jnp.sum(g0 * v) + 0.5 * jnp.sum(v * hv)
        return loss, grad

    return step


def make_attention_jvp(llama_model):
    """Route the attention JVP of the authors' `llama_model` to FlashBoB's kernel.

    Returns `(model_jvp, causal_attention, stock_attention)`:
    `model_jvp(logits_at, params0, direction)` is `jax.jvp` of the model with
    every attention layer replaced by `causal_attention`, whose primal is the
    authors' attention `stock_attention(q, k, v)` and whose JVP is one kernel
    launch. `q`, `k`, `v` are BF16 `[B, N, H, D]` with `D` in (32, 64, 128); the
    outputs are FP32.
    """
    import jax
    import jax.numpy as jnp
    import jax_triton
    import triton
    from flax.linen import make_causal_mask
    from bob.kernels.jvp import jvp_kernel

    if jax.__version__ in {"0.6.0", "0.6.2"} and triton.__version__ == "3.5.1":
        raise RuntimeError(
            "This JAX/Triton pair has incompatible CUDA launch ABIs. Use Triton 3.4.0."
        )

    # bound before model_jvp replaces the module attribute, so stock_attention
    # calls the original Flax function when traced inside the replaced model
    stock_weights = llama_model.dot_product_attention_weights

    def stock_attention(q, k, v):
        mask = make_causal_mask(jnp.ones((1, q.shape[1]), dtype=bool))
        bias = jnp.where(mask, 0, jnp.finfo(q.dtype).min)
        return jnp.einsum(
            ATTENTION_EINSUM,
            stock_weights(q, k, bias=bias, dtype=jnp.float32),
            v,
        )

    @jax.custom_jvp
    def causal_attention(q, k, v):
        return stock_attention(q, k, v)

    @causal_attention.defjvp
    def causal_attention_jvp(primals, tangents):
        q, k, v = primals
        batch, length, heads, dim = q.shape
        if q.dtype != jnp.bfloat16 or any(
            x.shape != q.shape or x.dtype != q.dtype for x in (*primals, *tangents)
        ):
            raise ValueError("FlashBoB requires square, equal-head BF16 attention")
        if dim not in (32, 64, 128):
            raise ValueError(f"Unsupported FlashBoB head dimension {dim}")
        operands = tuple(x.swapaxes(1, 2) for x in (*primals, *tangents))
        # the authors' value einsum returns FP32 for BF16 model compute
        shape = jax.ShapeDtypeStruct((batch, heads, length, dim), jnp.float32)
        strides = (heads * length * dim, length * dim, dim)
        # jax-triton appends the two output pointers after the six input pointers;
        # scale is passed as a constant so no runtime scalar precedes the outputs
        outputs = jax_triton.triton_call(
            *operands,
            kernel=jvp_kernel.fn,
            out_shape=(shape, shape),
            grid=(
                triton.cdiv(length, BLOCK_M) * batch * heads * (2 if dim == 128 else 1),
            ),
            name="flashbob_attention_jvp",
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
            STRIDES=(strides,) * len(operands),
            H=heads,
            GROUP=1,
            N=length,
            D=dim,
            scale=dim**-0.5,
            CAUSAL=True,
            B=batch,
            # the kernel body does not read ARCH; bob uses it as an autotuning key
            ARCH=(8, 0),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return tuple(x.swapaxes(1, 2) for x in outputs)

    class AttentionEinsum:
        """`jax.numpy` with the attention value contraction sent to the kernel."""

        def __getattr__(self, name):
            return getattr(jnp, name)

        def einsum(self, equation, weights, value, **kwargs):
            if equation == ATTENTION_EINSUM and isinstance(weights, tuple):
                return causal_attention(*weights, value)
            return jnp.einsum(equation, weights, value, **kwargs)

    def attention_inputs(query, key, *, dropout_rate, **kwargs):
        """Stand-in for the weights function: passes `(query, key)` to the einsum."""
        if dropout_rate:
            raise ValueError("FlashBoB requires zero attention dropout")
        return query, key

    def model_jvp(logits_at, params0, direction):
        # the weights function returns (q, k) and the value einsum then calls the
        # kernel, so the authors' module keeps its projections, normalization,
        # position encoding and output projection. the kernel applies only the
        # causal mask: the benchmark has unpadded batches and no sharding mesh
        with patch.object(
            llama_model, "dot_product_attention_weights", attention_inputs
        ):
            with patch.object(llama_model, "jnp", AttentionEinsum()):
                return jax.jvp(logits_at, (params0,), (direction,))

    return model_jvp, causal_attention, stock_attention


def make_case(batch_size, length):
    """The authors' 45M model in FP32 and BF16 compute, with seeded step inputs.

    Returns `(models, rngs, (params0, params, batch))`. Parameters are FP32 in
    both models; `params` adds Gaussian noise of scale
    `0.01 * (std(leaf) + 1e-3)` to each leaf of `params0`. Tokens and targets
    are uniform random `[batch_size, length]` and the loss mask is all ones.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    from EasyLM.models.llama import llama_model
    from transformers.configuration_utils import PretrainedConfig

    settings = llama_model.LLaMAConfigurator.get_standard_llama_config("45M")
    settings["max_position_embeddings"] = max(
        length, settings["max_position_embeddings"]
    )
    config = PretrainedConfig.from_dict(settings)
    models = {
        "fp32": llama_model.FlaxLLaMAForCausalLMModule(
            config, dtype=jnp.float32, param_dtype=jnp.float32
        ),
        "bf16": llama_model.FlaxLLaMAForCausalLMModule(
            config, dtype=jnp.bfloat16, param_dtype=jnp.float32
        ),
    }
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    rngs = dict(zip(llama_model.LLaMAConfigurator.rng_keys(), keys, strict=True))
    # parameter shapes and initializer keys are independent of the token shape
    ids = jnp.zeros((1, 1), dtype=jnp.int32)
    params0 = models["fp32"].init(
        input_ids=ids, position_ids=ids, attention_mask=jnp.ones_like(ids), rngs=rngs
    )
    rng = np.random.default_rng(1)
    params = jax.tree.map(
        lambda p0: (
            p0
            + 0.01
            * (np.std(p0) + 1e-3)
            * rng.standard_normal(p0.shape).astype(np.float32)
        ),
        params0,
    )
    shape = (batch_size, length)
    batch = {
        "input_tokens": jnp.asarray(
            rng.integers(0, config.vocab_size, shape), jnp.int32
        ),
        "target_tokens": jnp.asarray(
            rng.integers(0, config.vocab_size, shape), jnp.int32
        ),
        "loss_masks": jnp.ones(shape, jnp.float32),
    }
    return models, rngs, (params0, params, batch)


def relative_l2(actual, reference):
    """Relative L2 error over all leaves of two PyTrees, accumulated in FP64."""
    import jax
    import numpy as np

    actual_leaves, actual_tree = jax.tree.flatten(jax.device_get(actual))
    ref_leaves, ref_tree = jax.tree.flatten(jax.device_get(reference))
    if actual_tree != ref_tree:
        raise ValueError("Compared outputs have different PyTree structures")
    error_sq = ref_sq = 0.0
    for value, expected in zip(actual_leaves, ref_leaves, strict=True):
        if value.shape != expected.shape:
            raise ValueError(
                f"Compared leaves have shapes {value.shape} and {expected.shape}"
            )
        expected = np.asarray(expected, dtype=np.float64).ravel()
        diff = np.asarray(value, dtype=np.float64).ravel() - expected
        error_sq += np.dot(diff, diff)
        ref_sq += np.dot(expected, expected)
    if not np.isfinite(error_sq) or not np.isfinite(ref_sq) or ref_sq == 0:
        raise ValueError("Relative L2 requires finite outputs and a nonzero reference")
    return float(np.sqrt(error_sq / ref_sq))


def check_case(batch_size, length):
    """Compare `flashbob-bf16` with FP32 at one shape; returns whether both checks pass.

    Emits `attention-parity` (the kernel's output and tangent against the FP32
    JVP of the authors' attention on random operands) and `step-parity` (loss
    and gradient of one step against the authors' FP32 step). If the step check
    fails, `bf16-parity-control` also compares both with the authors' BF16 step.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    from EasyLM.models.llama import llama_model

    model_jvp, causal_attention, stock_attention = make_attention_jvp(llama_model)
    config = llama_model.LLaMAConfigurator.get_standard_llama_config("45M")
    heads = config["num_attention_heads"]
    shape = (batch_size, length, heads, config["hidden_size"] // heads)
    rng = np.random.default_rng(2)
    operands = tuple(
        jnp.asarray(rng.standard_normal(shape, dtype=np.float32), jnp.bfloat16)
        for _ in range(6)
    )

    @jax.jit
    def attention_pair(*args):
        return jax.jvp(causal_attention, args[:3], args[3:])

    @jax.jit
    def attention_reference(*args):
        fp32 = tuple(x.astype(jnp.float32) for x in args)
        return jax.jvp(stock_attention, fp32[:3], fp32[3:])

    actual = attention_pair(*operands)
    expected = attention_reference(*operands)
    o_error, tangent_error = (
        relative_l2(a, r) for a, r in zip(actual, expected, strict=True)
    )
    attention_pass = max(o_error, tangent_error) <= ATTENTION_RTOL
    emit(
        probe="attention-parity",
        batch=batch_size,
        seq_len=length,
        o_rel_l2=o_error,
        tangent_rel_l2=tangent_error,
        passed=attention_pass,
    )

    models, rngs, args = make_case(batch_size, length)
    reference = make_step(models["fp32"], rngs)
    candidate = make_step(models["bf16"], rngs, attention_jvp=model_jvp)
    lowered = candidate.lower(*args)
    calls = str(lowered.compiler_ir(dialect="stablehlo")).count(
        "custom_call @triton_kernel_call"
    )
    layers = config["num_hidden_layers"]
    if calls != layers:
        raise RuntimeError(
            f"Expected {layers} FlashBoB custom calls in the step, found {calls}"
        )
    ref_loss, ref_grad = reference(*args)
    loss, grad = lowered.compile()(*args)
    gradient_error = relative_l2(grad, ref_grad)
    loss_error = relative_l2(loss, ref_loss)
    step_pass = gradient_error <= GRADIENT_RTOL and loss_error <= LOSS_RTOL
    emit(
        probe="step-parity",
        batch=batch_size,
        seq_len=length,
        triton_calls=calls,
        grad_rel_l2=gradient_error,
        loss_rel_error=loss_error,
        loss=float(loss),
        ref_loss=float(ref_loss),
        passed=step_pass,
    )
    if not step_pass:
        bf16_loss, bf16_grad = make_step(models["bf16"], rngs)(*args)
        emit(
            probe="bf16-parity-control",
            batch=batch_size,
            seq_len=length,
            authors_grad_rel_l2=relative_l2(bf16_grad, ref_grad),
            authors_loss_rel_error=relative_l2(bf16_loss, ref_loss),
            flashbob_grad_rel_l2=relative_l2(grad, bf16_grad),
            flashbob_loss_rel_error=relative_l2(loss, bf16_loss),
        )
    return attention_pass and step_pass


def time_case(backend, batch_size, length, iterations, device):
    """Time one backend at one shape and emit a `step-timing` record.

    Each sample is the wall-clock time of one jit-compiled step including
    `jax.block_until_ready`, after `WARMUP_CALLS` untimed calls. `peak_mib` is
    the JAX allocator's peak bytes in use for the process.
    """
    import jax
    import numpy as np
    from EasyLM.models.llama import llama_model

    models, rngs, args = make_case(batch_size, length)
    model_jvp = (
        make_attention_jvp(llama_model)[0] if backend == "flashbob-bf16" else None
    )
    step = make_step(models[backend.rsplit("-", 1)[-1]], rngs, attention_jvp=model_jvp)
    for _ in range(WARMUP_CALLS):
        jax.block_until_ready(step(*args))
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        loss, _ = jax.block_until_ready(step(*args))
        samples.append((time.perf_counter() - start) * 1e3)
    peak = (device.memory_stats() or {}).get("peak_bytes_in_use")
    if peak is None:
        raise RuntimeError("JAX did not provide GPU allocator peak bytes in use")
    p10, median, p90 = np.percentile(samples, (10, 50, 90))
    emit(
        probe="step-timing",
        backend=backend,
        batch=batch_size,
        seq_len=length,
        samples=iterations,
        median_ms=float(median),
        p10_ms=float(p10),
        p90_ms=float(p90),
        peak_mib=peak / 2**20,
        loss=float(loss),
        samples_ms=samples,
    )


def parse_arguments():
    """Parse and validate the command line; returns `(args, repo)`."""
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="Requires one visible CUDA GPU, JAX 0.6.2, Flax 0.10.6, Triton 3.4.0 "
        "and jax-triton commit d0cfcec6f4f582530a9e36df51477f468f2df78c. The "
        "kernel tile is fixed at 64x64 with 4 warps and 2 stages. The GPU name is "
        "written to the environment record. Examples: "
        "%(prog)s /path/to/full-gauss-newton check | "
        "%(prog)s /path/to/full-gauss-newton time --iters 20.",
    )
    parser.add_argument(
        "authors_repo",
        type=Path,
        help="path to the authors' full-gauss-newton checkout",
    )
    parser.add_argument(
        "mode",
        choices=("check", "time"),
        help="check FlashBoB BF16 against authors FP32, or time all three backends",
    )
    parser.add_argument(
        "--backend",
        choices=("all", *BACKENDS),
        default="all",
        help="backend to time; all runs each backend in a fresh process so peak "
        "memory is per case",
    )
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        metavar=("B", "N"),
        help="one batch size and length instead of the default shapes",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=20,
        help=f"number of timed calls after {WARMUP_CALLS} warmups (at least 10)",
    )
    args = parser.parse_args()
    repo = args.authors_repo.resolve()
    if not (repo / "EasyLM/models/llama/llama_model.py").is_file():
        parser.error(f"Cannot find the authors' model under {repo}")
    if args.shape and min(args.shape) < 1:
        parser.error("B and N must be positive")
    if args.mode == "time" and args.iters < 10:
        parser.error("--iters must be at least 10")
    if args.mode == "check" and args.backend != "all":
        parser.error("--backend only applies to timing")
    return args, repo


def time_in_subprocesses(repo, backends, shapes, iterations):
    """Time each backend at each shape in its own process; returns the exit code."""
    ok = True
    for batch_size, length in shapes:
        for backend in backends:
            result = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    str(repo),
                    "time",
                    "--backend",
                    backend,
                    "--shape",
                    str(batch_size),
                    str(length),
                    "--iters",
                    str(iterations),
                ],
                check=False,
            )
            ok &= result.returncode == 0
    return 0 if ok else 1


def main():
    args, repo = parse_arguments()
    if args.mode == "time" and (args.backend == "all" or args.shape is None):
        return time_in_subprocesses(
            repo,
            BACKENDS if args.backend == "all" else (args.backend,),
            (tuple(args.shape),) if args.shape else TIME_SHAPES,
            args.iters,
        )

    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("JAX_THREEFRY_PARTITIONABLE", "false")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.path.insert(0, str(repo))
    import jax
    from EasyLM.models.llama import llama_model

    if not Path(llama_model.__file__).resolve().is_relative_to(repo):
        raise RuntimeError(
            f"Imported the model outside the requested checkout: {llama_model.__file__}"
        )
    (device,) = jax.devices()
    # the kernel launch and the allocator's peak-memory statistic need CUDA
    if device.platform != "gpu":
        raise RuntimeError(f"Expected one CUDA GPU, found {device.device_kind}")
    packages = ["jax", "jaxlib", "flax", "transformers"]
    if args.mode == "check" or args.backend == "flashbob-bf16":
        packages += ["jax-triton", "triton"]
    emit(
        probe="environment",
        mode=args.mode,
        backend=args.backend,
        gpu=device.device_kind,
        authors_model=llama_model.__file__,
        versions={p: version(p) for p in packages},
    )
    if args.mode == "check":
        results = [
            check_case(b, n)
            for b, n in ((tuple(args.shape),) if args.shape else CHECK_SHAPES)
        ]
        return 0 if all(results) else 1

    time_case(args.backend, *args.shape, args.iters, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
