r"""The Gauss-Newton training step of Abreu et al. (arXiv 2510.09378), in PyTorch.

A port of `train_step_gauss_newton` and of the LLaMA variant it trains, from
the authors' JAX code (github.com/natalieabreu/full-gauss-newton,
`EasyLM/models/llama/`, commit 0c14e7e). Their code cannot call a PyTorch
kernel, so the port is what lets the same step run on `bob.sdpa_bob`.

The model: pre-RMSNorm blocks, bias-free projections, a LayerNorm on the
query and key projections before the head split, rotary embeddings, a
tanh-GELU MLP, and an untied output head. One step linearizes the model at
`start` ($\theta_0$) and differentiates the quadratic model of the loss at the
current parameters $\theta$:

$$v = J(\theta_0)(\theta - \theta_0), \quad
\nabla = J(\theta_0)^\top (g_0 + H_y v), \quad
\ell = L(y_0) + \langle g_0, v\rangle + \tfrac12 \langle v, H_y v\rangle$$

with $g_0$ and $H_y$ the gradient and Hessian of the masked cross-entropy in
the logits $y_0$. As in the authors' step, the weight-decay term enters the
loss value and not the gradient, parameters are stored in FP32, and the model
computes in BF16. Every position attends causally, as in their training batches.

Backends, timed interval, and backend rotation are those of
`benchmarks.paper_probes`.
`45m` and `150m` are the authors' presets. `150m-h12` is a modified model with
12 heads of dimension 64 instead of the paper's 16 heads of dimension 48.

Run: python -m benchmarks.gauss_newton --model 45m --batch 32
     python -m benchmarks.gauss_newton --check
"""

import argparse
import json

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
import triton
import triton.language as tl

from benchmarks.paper_probes import (
    RMSNorm,
    measure,
    no_mark,
    relative_l2,
    sdpa_chunked,
    sdpa_fused_unless_dual,
    sdpa_math,
)
from bob import sdpa_bob

# layers, heads, hidden, MLP hidden, vocabulary
PRESETS = {
    "45m": (4, 8, 512, 2048, 32000),
    "150m": (12, 16, 768, 3072, 32000),
    "150m-h12": (12, 12, 768, 3072, 32000),
}
ROPE_THETA = 1e4
INITIALIZER_RANGE = 0.02
# the --check model: small enough for a materialized FP64 reference
CHECK_SHAPE = (2, 4, 256, 512, 1000)
# relative L2 tolerances of --check against FP64; BF16 compute measures about 5e-3
GRADIENT_RTOL = 1e-2
TANGENT_RTOL = 1e-2


def rotary(x, cos, sin):
    """Rotate consecutive pairs of the last dimension.

    x: [B, N, H, D]; cos, sin: [N, 1, D/2].
    """
    even, odd = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_dim, attention):
        super().__init__()
        self.heads, self.attention = heads, attention
        self.attention_norm, self.ffn_norm = RMSNorm(dim), RMSNorm(dim)
        self.wq, self.wk, self.wv, self.wo = (
            nn.Linear(dim, dim, bias=False) for _ in range(4)
        )
        self.q_layer_norm, self.k_layer_norm = (
            nn.LayerNorm(dim, eps=1e-6) for _ in range(2)
        )
        self.w1 = nn.Linear(dim, mlp_dim, bias=False)
        self.w2 = nn.Linear(mlp_dim, dim, bias=False)

    def forward(self, x, cos, sin):
        B, N, C = x.shape
        h = self.attention_norm(x)
        q, k, v = (
            t.view(B, N, self.heads, C // self.heads)
            for t in (
                self.q_layer_norm(self.wq(h)),
                self.k_layer_norm(self.wk(h)),
                self.wv(h),
            )
        )
        # the rotation runs in at least FP32, as in the reference
        wide = torch.promote_types(x.dtype, torch.float32)
        q, k = (rotary(t.to(wide), cos, sin).to(x.dtype) for t in (q, k))
        y = self.attention(*(t.transpose(1, 2) for t in (q, k, v)), is_causal=True)
        x = x + self.wo(y.transpose(1, 2).reshape(B, N, C))
        return x + self.w2(F.gelu(self.w1(self.ffn_norm(x)), approximate="tanh"))


class GaussNewtonLM(nn.Module):
    """The authors' `FlaxLLaMAForCausalLM`, with their parameter names."""

    def __init__(
        self, layers, heads, dim, mlp_dim, vocab, *, attention, compute_dtype=None
    ):
        super().__init__()
        self.compute_dtype = compute_dtype
        self.head_dim = dim // heads
        self.wte = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            Block(dim, heads, mlp_dim, attention) for _ in range(layers)
        )
        self.ln_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        nn.init.normal_(self.wte.weight, std=INITIALIZER_RANGE)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(
                    module.weight, std=INITIALIZER_RANGE / module.in_features**0.5
                )

    def forward(self, tokens, head=True):
        """Logits [B, N, V], or the normalized hidden state [B, N, C] without `head`."""
        x = self.wte(tokens)
        positions = torch.arange(
            tokens.shape[1], device=tokens.device, dtype=torch.float32
        )
        exponents = (
            torch.arange(0, self.head_dim, 2, device=tokens.device) / self.head_dim
        )
        angles = torch.outer(positions, ROPE_THETA**-exponents)[:, None]
        if x.dtype == torch.float64:
            angles = angles.double()
        cos, sin = angles.cos(), angles.sin()
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.ln_f(x)
        return self.lm_head(x) if head else x


@triton.jit
def _cross_entropy_quadratic_kernel(
    logits,
    j_v,
    targets,
    weight,
    cotangent,
    losses,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # one token per program avoids explicit FP32 vocabulary-sized temporaries
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    offsets = row.to(tl.int64) * V + cols
    x = tl.load(logits + offsets, cols < V, other=-float("inf")).to(tl.float32)
    t = tl.load(j_v + offsets, cols < V, other=0).to(tl.float32)
    shifted = x - tl.max(x, 0)
    log_p = shifted - tl.log(tl.sum(tl.exp(shifted), 0))
    p = tl.exp(log_p)
    target = tl.load(targets + row)
    w = tl.load(weight + row)
    g = (p - (cols == target).to(tl.float32)) * w
    h_t = p * (t - tl.sum(p * t, 0)) * w
    tl.store(cotangent + offsets, g + h_t, cols < V)
    target_log_p = tl.sum(tl.where(cols == target, log_p, 0.0), 0)
    loss = tl.sum(g * t, 0) + 0.5 * tl.sum(t * h_t, 0) - target_log_p * w
    tl.store(losses + row, loss)


def cross_entropy_quadratic(logits, j_v, targets, valid):
    r"""The cotangent $g_0 + H_y\,Jv$ and the value of the quadratic model.

    The value is
    $L(y_0) + \langle g_0, Jv\rangle + \tfrac12\langle Jv, H_y Jv\rangle$; the
    cotangent has the logits' dtype. $L$ is the mean over sequences of the mean
    negative log-likelihood of each sequence's valid tokens. logits, j_v:
    [B, N, V]; targets: [B, N]; valid: [B, N] of zeros and ones. The CUDA path fuses each token's FP32 math;
    the differentiable and FP64 paths process one sequence at a time.
    """
    wide = torch.promote_types(logits.dtype, torch.float32)
    weight = (
        valid.to(wide) / valid.sum(-1, keepdim=True).clamp_min(1e-10) / logits.shape[0]
    )
    cotangent = torch.empty_like(j_v)
    if (
        logits.is_cuda
        and not torch.is_grad_enabled()
        and logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and j_v.dtype == logits.dtype
        and weight.dtype == wide
        and 0 < logits.shape[-1] <= 32768
        and all(t.is_contiguous() for t in (logits, j_v, targets, weight))
    ):
        vocab = logits.shape[-1]
        losses = torch.empty(logits.shape[:-1], device=logits.device, dtype=wide)
        _cross_entropy_quadratic_kernel[(losses.numel(),)](
            logits,
            j_v,
            targets,
            weight,
            cotangent,
            losses,
            vocab,
            triton.next_power_of_2(vocab),
            num_warps=32 if vocab > 8192 else 8,
            enable_fp_fusion=False,
        )
        # the final loss sum is regrouped across tokens; logit math stays FP32
        return cotangent, losses.sum()
    loss = torch.zeros((), device=logits.device, dtype=wide)
    for row in range(logits.shape[0]):
        log_p, t, w = (
            F.log_softmax(logits[row].to(wide), dim=-1),
            j_v[row].to(wide),
            weight[row],
        )
        target = targets[row, :, None]
        p = log_p.exp()
        g = (p - torch.zeros_like(p).scatter_(-1, target, 1.0)) * w[:, None]
        h_t = p * (t - (p * t).sum(-1, keepdim=True)) * w[:, None]
        loss += (
            (g * t).sum()
            + 0.5 * (t * h_t).sum()
            - (log_p.gather(-1, target)[:, 0] * w).sum()
        )
        cotangent[row] = g + h_t
    return cotangent, loss


@torch.no_grad()
def logits_and_jvp(model, start, tokens):
    r"""Logits $y_0 = f(\theta_0)$ and their tangent $J(\theta_0)(\theta - \theta_0)$.

    Both are [B, N, V] in the model's compute dtype.
    """
    with fwAD.dual_level():
        duals = {}
        for name, p in model.named_parameters():
            primal = start[name]
            dtype = model.compute_dtype or primal.dtype
            # subtract before casting: BF16 rounding of $\theta$ and $\theta_0$ is as
            # large as a small step $\theta - \theta_0$
            duals[name] = fwAD.make_dual(primal.to(dtype), (p - primal).to(dtype))
        return fwAD.unpack_dual(functional_call(model, duals, (tokens,)))


def gauss_newton_step(model, start, tokens, targets, valid, weight_decay, mark=no_mark):
    r"""Gradient and value of the Gauss-Newton quadratic model at $\theta$.

    `start` maps parameter names to $\theta_0$, leaf tensors that require grad;
    the model holds $\theta$. Returns the gradients in parameter order followed
    by the scalar loss.
    """
    params = dict(model.named_parameters())
    logits, j_v = logits_and_jvp(model, start, tokens)
    mark("jvp")
    with torch.no_grad():
        cotangent, loss = cross_entropy_quadratic(logits, j_v, targets, valid)
        for name, p in params.items():
            loss += weight_decay * (p - start[name]).float().square().mean()
    del logits, j_v
    mark("logit_derivatives")
    # the head is linear, so its pullback needs no logits: $\partial W = c^\top h$ and
    # $\partial h = c\,W$. Skipping them keeps one [B, N, V] tensor out of the peak.
    compute_start = {
        name: p.to(model.compute_dtype or p.dtype) for name, p in start.items()
    }
    hidden = functional_call(model, compute_start, (tokens,), {"head": False})
    head = compute_start["lm_head.weight"]
    body = [name for name in params if name != "lm_head.weight"]
    with torch.no_grad():
        flat = cotangent.flatten(0, 1)
        head_grad = (flat.T @ hidden.flatten(0, 1)).to(start["lm_head.weight"].dtype)
        hidden_cotangent = (flat @ head).view_as(hidden)
    del cotangent, flat
    grads = dict(
        zip(
            body,
            torch.autograd.grad(
                hidden, [start[name] for name in body], hidden_cotangent
            ),
        )
    )
    grads["lm_head.weight"] = head_grad
    mark("vjp")
    return (*(grads[name] for name in params), loss)


def make_case(
    shape, attention, *, batch, seq_len, device, dtype, seed=0, displacement=1e-2
):
    r"""A seeded model at $\theta$, a start $\theta_0$, and a batch.

    $\theta_0$ is $\theta$ plus Gaussian noise of `displacement` times each
    parameter's standard deviation. Parameters are stored in at least FP32;
    `dtype` is the compute dtype.
    """
    torch.manual_seed(seed)
    parameter_dtype = torch.promote_types(dtype, torch.float32)
    model = GaussNewtonLM(
        *shape,
        attention=attention,
        compute_dtype=dtype if dtype != parameter_dtype else None,
    ).to(device, parameter_dtype)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    start = {
        name: (
            p
            + displacement
            * p.float().std().nan_to_num()
            * torch.randn(
                p.shape, device=device, dtype=parameter_dtype, generator=generator
            )
        )
        .detach()
        .requires_grad_(True)
        for name, p in model.named_parameters()
    }
    tokens, targets = (
        torch.randint(shape[4], (batch, seq_len), device=device, generator=generator)
        for _ in range(2)
    )
    valid = torch.ones(batch, seq_len, device=device)
    return model, start, tokens, targets, valid, 0.0


def run_check(*, device, seq_len=200, model_name="45m"):
    r"""Relative L2 error of each backend's gradient and logits tangent against FP64.

    The FP64 reference uses the same FP32 parameter values and math attention.
    At a random initialization $g_0$ outweighs $H_y v$ by three or more orders
    of magnitude, so the gradient error says little about the tangent and the
    tangent is checked separately.
    """
    report = {}
    head_dim = PRESETS[model_name][2] // PRESETS[model_name][1]
    shape = CHECK_SHAPE if head_dim == 64 else (2, 4, 4 * head_dim, 8 * head_dim, 1000)
    for backend, attention in (("torch", sdpa_fused_unless_dual), ("bob", sdpa_bob)):
        model, start, *batch = make_case(
            shape,
            attention,
            batch=2,
            seq_len=seq_len,
            device=device,
            dtype=torch.bfloat16,
        )
        exact = GaussNewtonLM(*shape, attention=sdpa_math).to(device)
        exact.load_state_dict(model.state_dict())
        exact_start = {
            name: p.detach().double().requires_grad_(True) for name, p in start.items()
        }
        exact.double()
        *reference, reference_loss = gauss_newton_step(exact, exact_start, *batch)
        *grads, loss = gauss_newton_step(model, start, *batch)
        tangent = logits_and_jvp(model, start, batch[0])[1]
        reference_tangent = logits_and_jvp(exact, exact_start, batch[0])[1]
        gradient_error = relative_l2(grads, reference)
        tangent_error = relative_l2((tangent,), (reference_tangent,))
        report[backend] = {
            "gradient_relative_l2_vs_fp64": gradient_error,
            "logits_jvp_relative_l2_vs_fp64": tangent_error,
            "loss": loss.item(),
            "loss_fp64": reference_loss.item(),
        }
        # written so that a NaN error or loss fails
        if not (torch.isfinite(loss) and gradient_error <= GRADIENT_RTOL):
            raise AssertionError(
                f"{backend}: gradient error {gradient_error:.3g} exceeds {GRADIENT_RTOL}"
            )
        if not tangent_error <= TANGENT_RTOL:
            raise AssertionError(
                f"{backend}: logits JVP error {tangent_error:.3g} exceeds {TANGENT_RTOL}"
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=tuple(PRESETS), default="45m")
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=("torch", "torch-chunked", "bob"),
        default=["torch", "bob"],
        help="torch-chunked: PyTorch SDPA with the JVP evaluated 512 queries at a time",
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="report per-phase time and memory and the top GPU kernels",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare both backends with an FP64 reference on a small model",
    )
    parser.add_argument("--device", default="cuda", help="device for --check")
    args = parser.parse_args()
    if args.check:
        report = {
            "probe": "gn-step",
            "model": args.model,
            "check": run_check(device=args.device, model_name=args.model),
        }
    else:
        attentions = {
            "torch": sdpa_fused_unless_dual,
            "torch-chunked": sdpa_chunked,
            "bob": sdpa_bob,
        }

        def build_case(backend):
            return make_case(
                PRESETS[args.model],
                attentions[backend],
                batch=args.batch,
                seq_len=args.seq_len,
                device="cuda",
                dtype=torch.bfloat16,
                seed=args.seed,
            )

        report = {
            "probe": "gn-step",
            "model": args.model,
            "batch": args.batch,
            "seq_len": args.seq_len,
            "dtype": "bf16",
            "seed": args.seed,
            **measure(
                gauss_newton_step,
                build_case,
                args.backends,
                rounds=1 if args.profile else args.rounds,
                warmup=args.warmup,
                iters=args.iters,
                profile=args.profile,
            ),
        }
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
