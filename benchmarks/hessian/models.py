"""Benchmark models and their attention backends.

`make_template` builds one seeded CPU model. `backend_model` copies it to the
device and selects how its attention is computed:

- `math_tf32`, `math_fp32`: materialized attention in FP32.
- `math_bf16`: materialized attention with BF16 inputs and an FP32 softmax.
- `bob`: `bob.sdpa_bob` with BF16 inputs.
- `bob_fp32`: `bob.sdpa_bob` with FP32 inputs.
- `fp64`: the whole model in FP64, the accuracy reference.

The GPT, ViT and CNN architectures come from the unmodified files under
`vendor/`; their forwards are replaced per instance, never edited.
"""

import ast
import copy
import hashlib
import importlib
import importlib.util
import io
import math
import sys
import types
from collections import OrderedDict  # noqa: F401, used by the vendored ViT
from contextlib import redirect_stdout
from functools import partial  # noqa: F401, used by the vendored ViT
from pathlib import Path
from typing import Callable, List, NamedTuple, Optional  # noqa: F401, as above
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import record_function

from bob import sdpa_bob
from benchmarks.hessian.ops.transformer import CrossEntropy, Rotary
from benchmarks.models.gqa import Llama, llama_config
from benchmarks.models.rotary import apply_rotary

INIT_SEED = 1337
VENDOR = Path(__file__).parent / "vendor"

# layers, heads, width, vocabulary
GPT_SIZES = {
    "gpt2": (12, 12, 768, 50304),
    "gpt2-nano": (6, 6, 384, 65),
    "gpt2-medium": (24, 16, 1024, 50304),
    "gpt2-large": (36, 20, 1280, 50304),
    "gpt2-xl": (48, 25, 1600, 50304),
}
LANGUAGE_MODELS = (*GPT_SIZES, "bert", "llama-small")
CNN_MODELS = ("resnet18", "vgg16")
MODEL_NAMES = (*LANGUAGE_MODELS, "vit-base", "vit-large", *CNN_MODELS)
BACKENDS = ("math_tf32", "math_bf16", "bob", "bob_fp32", "fp64")


def vendored(kind):
    """Load the vendored `language` or `vision` modules, stubbing unused imports."""
    sys.modules.setdefault("algorithms", types.ModuleType("algorithms"))
    if (
        "matplotlib" not in sys.modules
        and importlib.util.find_spec("matplotlib") is None
    ):
        plotting = types.ModuleType("matplotlib")
        plotting.pyplot = types.ModuleType("matplotlib.pyplot")
        sys.modules.setdefault("matplotlib", plotting)
        sys.modules.setdefault("matplotlib.pyplot", plotting.pyplot)
    modules = []
    files = (
        ("model", "hessian_spectrum") if kind == "language" else ("hessian_spectrum",)
    )
    for filename in files:
        name = f"_zhang_{kind}_{filename}"
        if name not in sys.modules:
            path = VENDOR / f"{kind}_models" / f"{filename}.py"
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        modules.append(sys.modules[name])
    return tuple(modules)


def math_attention(q, k, v, causal=True):
    """Materialized attention; the softmax runs in FP32, or FP64 for FP64 inputs."""
    n = q.shape[-2]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if causal:
        mask = torch.full((1, 1, n, n), -float("inf"), device=q.device, dtype=q.dtype)
        scores = scores + torch.triu(mask, diagonal=1)
    with record_function("hvp_op::softmax/cross-entropy"):
        probs = F.softmax(
            scores if q.dtype == torch.float64 else scores.float(), dim=-1
        ).to(q.dtype)
    return probs @ v


def attention(q, k, v, backend, causal=True):
    """Attention on `[batch, heads, length, head_dim]` inputs, in the input dtype."""
    dtype = q.dtype
    if backend in ("math_bf16", "bob"):
        q, k, v = [x.to(torch.bfloat16).contiguous() for x in (q, k, v)]
    if backend in ("bob", "bob_fp32"):
        with record_function("hvp_op::attention"):
            out = sdpa_bob(q, k, v, is_causal=causal)
    else:
        out = math_attention(q, k, v, causal)
    return out.to(dtype)


def gpt_attention_forward(module, x):
    b, n, _ = x.shape
    q, k, v = [
        proj(x).view(b, n, module.n_head, module.head_dim).transpose(1, 2)
        for proj in (module.wq, module.wk, module.wv)
    ]
    out = attention(q, k, v, module._hessian_backend)
    return module.wo(out.transpose(1, 2).contiguous().view(b, n, -1))


def vit_attention_forward(module, query, key, value, **kwargs):
    """`nn.MultiheadAttention.forward` with only its SDPA call replaced."""
    original = F.scaled_dot_product_attention

    def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **options):
        if attn_mask is not None or dropout_p or options:
            raise NotImplementedError(
                "ViT adapter supports unmasked eval SDPA with default scale"
            )
        with record_function("hvp_op::attention"):
            if module._hessian_backend in ("math_tf32", "math_fp32", "fp64"):
                return original(q, k, v, is_causal=is_causal)
            return attention(q, k, v, module._hessian_backend, causal=is_causal)

    with (
        sdpa_kernel(SDPBackend.MATH),
        patch.object(F, "scaled_dot_product_attention", sdpa),
    ):
        return torch.nn.MultiheadAttention.forward(module, query, key, value, **kwargs)


def llama_heads(module, x):
    """Query, key and value heads of a `LlamaAttention` before RoPE."""
    b, n, _ = x.shape
    q = (
        module.q_proj(x)
        .view(b, n, module.n_head, module.head_dim)
        .transpose(1, 2)
        .contiguous()
    )
    k = (
        module.k_proj(x)
        .view(b, n, module.n_kv_head, module.head_dim)
        .transpose(1, 2)
        .contiguous()
    )
    v = (
        module.v_proj(x)
        .view(b, n, module.n_kv_head, module.head_dim)
        .transpose(1, 2)
        .contiguous()
    )
    return q, k, v


def llama_attention_forward(module, x, cosine, sine):
    b, n, _ = x.shape
    q, k, v = llama_heads(module, x)
    with record_function("hvp_op::RoPE elementwise"):
        q, k = apply_rotary(q, cosine, sine), apply_rotary(k, cosine, sine)
    # every backend repeats the key/value heads, so they differ only in attention
    group = module.n_head // module.n_kv_head
    k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
    out = attention(q, k, v, module._hessian_backend)
    return module.o_proj(out.transpose(1, 2).contiguous().view(b, n, -1))


def rmsnorm_forward(module, x):
    # the RMSNorm of benchmarks.models.gqa scales in place, which autograd rejects
    # under double backward; this is its expression out of place, kept in FP64
    # for the FP64 reference
    with record_function("hvp_op::RMSNorm"):
        norm = x if x.dtype == torch.float64 else x.float()
        norm = norm * torch.rsqrt(norm.square().mean(-1, keepdim=True) + module.eps)
        return module.weight * norm.to(x.dtype)


def swiglu_forward(module, x):
    activated = module.gate_proj(x)
    with record_function("hvp_op::SiLU/SwiGLU"):
        activated = F.silu(activated)
    up = module.up_proj(x)
    with record_function("hvp_op::SiLU/SwiGLU"):
        product = activated * up
    return module.down_proj(product)


def llama_forward(module, x, targets=None):
    """Logits, and the mean cross-entropy loss when `targets` is given."""
    if module.embed_tokens.weight.dtype == torch.float64:
        # the RoPE cache of benchmarks.models.gqa holds FP32 angles; the FP64
        # reference computes the same unscaled angles in FP64
        if module.cfg.use_llama3_rope_scaling:
            raise NotImplementedError(
                "FP64 reference supports this benchmark's unscaled RoPE only"
            )
        exponent = (
            torch.arange(
                0, module.cfg.head_dim, 2, device=x.device, dtype=torch.float64
            )
            / module.cfg.head_dim
        )
        positions = torch.arange(x.shape[1], device=x.device, dtype=torch.float64)
        angles = torch.outer(positions, 1.0 / module.cfg.rope_theta**exponent)
        angles = torch.cat((angles, angles), -1)
        hidden = module.embed_tokens(x)
        for layer in module.layers:
            hidden = layer(hidden, angles.cos(), angles.sin())
        logits = module.lm_head(module.norm(hidden))
    else:
        logits = Llama.forward(module, x)
    if targets is None:
        return logits
    with record_function("hvp_op::softmax/cross-entropy"):
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
        )
    return logits, loss


# `ops.patch_model` swaps module forwards. The GPT and Llama losses and the
# Llama RoPE are computed inside model forwards, so the forwards below replace
# them to reach the `ops` cross-entropy and RoPE rules.
def gpt_ops_forward(module, tokens, targets=None):
    # the vendored forward calls dropout and discards its output; with dropout 0
    # in eval mode this forward is the same function
    if tokens.shape[1] > module.config.block_size:
        raise AssertionError("Cannot forward sequence longer than block size")
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    hidden = module.transformer.wte(tokens) + module.transformer.wpe(positions)
    for block in module.transformer.h:
        hidden = block(hidden)
    hidden = module.transformer.ln_f(hidden)
    if targets is None:
        return module.lm_head(hidden[:, [-1]]), None
    logits = module.lm_head(hidden)
    loss = CrossEntropy.apply(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), -1
    )
    return logits, loss


def llama_ops_forward(module, tokens, targets=None):
    # the logits come from the forward this one replaces, which keeps its FP64 RoPE
    logits = module._bob_logits_forward(tokens)
    if targets is None:
        return logits
    return logits, CrossEntropy.apply(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), -100
    )


def llama_ops_attention_forward(module, x, cosine, sine):
    """`llama_attention_forward` for the `bob` backend with the `ops` RoPE rule."""
    b, n, _ = x.shape
    q, k, v = llama_heads(module, x)
    q = Rotary.apply(q, cosine, sine, module.head_dim)
    k = Rotary.apply(k, cosine, sine, module.head_dim)
    group = module.n_head // module.n_kv_head
    k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
    q, k, v = (t.to(torch.bfloat16).contiguous() for t in (q, k, v))
    out = sdpa_bob(q, k, v, is_causal=True).to(x.dtype)
    return module.o_proj(out.transpose(1, 2).contiguous().view(b, n, -1))


def patch_loss_and_rope(model):
    """Route the model losses, and the `bob` backend's Llama RoPE, through `ops`."""
    for module in model.modules():
        if getattr(module, "_bob_workload_patched", False):
            continue
        kind = type(module).__name__
        forward = None
        if (
            kind == "LlamaAttention"
            and getattr(module, "_hessian_backend", None) == "bob"
        ):
            forward = llama_ops_attention_forward
        elif kind == "Bert":
            module._bob_loss = True
        elif kind == "GPT" and not module.training:
            forward = gpt_ops_forward
        elif kind == "Llama":
            module._bob_logits_forward = module.forward
            forward = llama_ops_forward
        if forward is not None:
            module.forward = types.MethodType(forward, module)
            module._bob_workload_patched = True


class MLP(nn.Sequential):
    """The `torchvision.ops.MLP` that the vendored ViT expects, for its GELU case."""

    def __init__(
        self, in_channels, hidden_channels, activation_layer, inplace, dropout
    ):
        layers = []
        for width in hidden_channels[:-1]:
            layers.extend(
                (nn.Linear(in_channels, width), activation_layer(), nn.Dropout(dropout))
            )
            in_channels = width
        layers.extend(
            (nn.Linear(in_channels, hidden_channels[-1]), nn.Dropout(dropout))
        )
        super().__init__(*layers)


def vendored_vit(image_size, tiny=False, large=False):
    """The vendored ViT-B/16 or ViT-L/16, its sampled parameter names and config."""
    # the vendored file imports torchvision internals that are not vendored, so
    # only its architecture classes are executed, and they resolve their names
    # (OrderedDict, partial, the typing names, MLP) in this module
    path = VENDOR / "vision_models/models/vision_transformer.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    names = {
        "ConvStemConfig",
        "MLPBlock",
        "EncoderBlock",
        "Encoder",
        "VisionTransformer",
    }
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in names
    ]
    namespace = dict(globals(), _log_api_usage_once=lambda _: None)
    exec(compile(tree, str(path), "exec"), namespace)
    depth, heads, width, intermediate = (
        (24, 16, 1024, 4096) if large else (12, 12, 768, 3072)
    )
    if tiny:
        depth, heads, width, intermediate = 2, 2, 128, 256
    model = namespace["VisionTransformer"](
        image_size=image_size,
        patch_size=16,
        num_layers=depth,
        num_heads=heads,
        hidden_dim=width,
        mlp_dim=intermediate,
    )
    layers = (0, 1) if tiny else (0, 11, 23) if large else (0, 5, 11)
    selected = ["conv_proj.weight", "heads.head.weight"]
    for i in layers:
        prefix = f"encoder.layers.encoder_layer_{i}."
        selected.extend(
            prefix + suffix
            for suffix in (
                "self_attention.in_proj_weight",
                "self_attention.out_proj.weight",
                "mlp.0.weight",
                "mlp.3.weight",
            )
        )
    return (
        model,
        selected,
        dict(
            layers=depth,
            heads=heads,
            width=width,
            intermediate=intermediate,
            patch_size=16,
            image_size=image_size,
            sequence=(image_size // 16) ** 2 + 1,
            classes=1000,
            zero_classifier=True,
            adapter="vendored torchvision architecture; math SDPA",
        ),
    )


class BertAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.n_head, self.head_dim = heads, width // heads
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(width, width) for _ in range(4))
        self._hessian_backend = "math_tf32"

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = (
            layer(x).view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
            for layer in (self.wq, self.wk, self.wv)
        )
        out = attention(q, k, v, self._hessian_backend, causal=False)
        return self.wo(out.transpose(1, 2).reshape(batch, length, width))


class BertBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attn = BertAttention(width, heads)
        self.attention_norm = nn.LayerNorm(width, eps=1e-12)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.output_norm = nn.LayerNorm(width, eps=1e-12)

    def forward(self, x):
        x = self.attention_norm(x + self.attn(x))
        return self.output_norm(x + self.mlp(x))


class Bert(nn.Module):
    """BERT-medium-sized masked language model on unpadded fixed-length inputs.

    The paper's BERT configuration is not in the vendored repository; this model
    assumes 8 layers, width 512 and 8 heads.
    """

    def __init__(self, sequence, tiny=False):
        super().__init__()
        width, heads, depth, vocab = (128, 2, 2, 256) if tiny else (512, 8, 8, 30522)
        self.vocab_size = vocab
        self.token_embedding = nn.Embedding(vocab, width)
        self.position_embedding = nn.Embedding(sequence, width)
        self.segment_embedding = nn.Embedding(2, width)
        self.embedding_norm = nn.LayerNorm(width, eps=1e-12)
        self.blocks = nn.ModuleList(BertBlock(width, heads) for _ in range(depth))
        self.transform = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width, eps=1e-12)
        )
        self.decoder = nn.Linear(width, vocab)
        self.decoder.weight = self.token_embedding.weight
        self._bob_loss = False
        self.apply(self._initialize)
        self.config_dict = dict(
            layers=depth,
            heads=heads,
            width=width,
            intermediate=4 * width,
            vocab_size=vocab,
            sequence=sequence,
            assumed_proxy=True,
            objective="15% deterministic masked LM, no NSP",
        )

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens, targets=None):
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        # the first three of every twenty positions are masked and predicted
        selected = positions.remainder(20) < 3
        masked = torch.where(selected[None], 1, tokens)
        x = self.token_embedding(masked) + self.position_embedding(positions)
        x = self.embedding_norm(x + self.segment_embedding(torch.zeros_like(tokens)))
        for block in self.blocks:
            x = block(x)
        logits = self.decoder(self.transform(x))
        if targets is None:
            return logits, None
        # a masked position is trained to recover its own token
        labels = torch.where(selected[None], tokens, -100).reshape(-1)
        if self._bob_loss:
            loss = CrossEntropy.apply(logits.reshape(-1, self.vocab_size), labels, -100)
        else:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), labels)
        return logits, loss


def bert(sequence, tiny=False):
    model = Bert(sequence, tiny)
    norms = {
        id(p)
        for m in model.modules()
        if isinstance(m, nn.LayerNorm)
        for p in m.parameters()
    }
    selected = [name for name, p in model.named_parameters() if id(p) not in norms]
    return model, selected, model.config_dict


def load_openai_gpt2(model):
    """Load the pretrained GPT-2 weights, biases included, into the vendored GPT."""
    # transformers is needed for --weights openai only
    from transformers import GPT2LMHeadModel

    pretrained = GPT2LMHeadModel.from_pretrained("gpt2")
    source = pretrained.state_dict()
    state = {}
    embedding = torch.zeros_like(model.transformer.wte.weight)
    embedding[:50257].copy_(source["transformer.wte.weight"])
    state["transformer.wte.weight"] = state["lm_head.weight"] = embedding
    state["transformer.wpe.weight"] = source["transformer.wpe.weight"][
        : model.config.block_size
    ]
    for i, block in enumerate(model.transformer.h):
        prefix = f"transformer.h.{i}."
        for norm in ("ln_1", "ln_2"):
            for part in ("weight", "bias"):
                state[prefix + norm + "." + part] = source[prefix + norm + "." + part]
        for j, projection in enumerate(("wq", "wk", "wv")):
            # the vendored attention has no biases, whatever config.bias says
            getattr(block.attn, projection).bias = torch.nn.Parameter(
                torch.zeros(model.config.n_embd)
            )
            state[prefix + "attn." + projection + ".weight"] = (
                source[prefix + "attn.c_attn.weight"].chunk(3, dim=1)[j].t()
            )
            state[prefix + "attn." + projection + ".bias"] = source[
                prefix + "attn.c_attn.bias"
            ].chunk(3)[j]
        block.attn.wo.bias = torch.nn.Parameter(torch.zeros(model.config.n_embd))
        for target, origin in (
            ("attn.wo", "attn.c_proj"),
            ("mlp.c_fc", "mlp.c_fc"),
            ("mlp.c_proj", "mlp.c_proj"),
        ):
            state[prefix + target + ".weight"] = source[prefix + origin + ".weight"].t()
            state[prefix + target + ".bias"] = source[prefix + origin + ".bias"]
    for part in ("weight", "bias"):
        state["transformer.ln_f." + part] = source["transformer.ln_f." + part]
    model.load_state_dict(state, strict=True)
    return dict(
        source='GPT2LMHeadModel.from_pretrained("gpt2")',
        revision=getattr(pretrained.config, "_commit_hash", None),
        biases="all loaded",
        vocabulary="50257 rows plus 47 zero rows, tied",
        activation="vendor exact GELU; Hugging Face GPT-2 uses gelu_new",
    )


def make_gpt(args):
    language_model, _ = vendored("language")
    depth, heads, width, vocab = GPT_SIZES[args.model]
    cfg = language_model.GPTConfig(
        n_layer=2 if args.tiny else depth,
        n_head=2 if args.tiny else heads,
        n_embd=128 if args.tiny else width,
        vocab_size=256 if args.tiny else vocab,
        block_size=args.sequence,
        dropout=0.0,
        bias=False,
        flash_attn=False,
        device="cpu",
    )
    if args.weights == "openai":
        cfg.bias = True
    with redirect_stdout(io.StringIO()):
        model = language_model.GPT(cfg)
    layers = (
        (0, 1)
        if args.tiny
        else (0, 3, 7, 11)
        if depth == 12
        else (0, depth // 3 - 1, 2 * depth // 3 - 1, depth - 1)
    )
    names = ["transformer.wte.weight"] + [
        f"transformer.h.{i}.{w}.weight"
        for i in layers
        for w in (
            "attn.wq",
            "attn.wk",
            "attn.wv",
            "attn.wo",
            "mlp.c_fc",
            "mlp.c_proj",
        )
    ]
    if args.model == "gpt2-nano":
        names = [
            n
            for i, (n, p) in enumerate(model.named_parameters())
            if i % 2 == 0 and "ln_" not in n
        ]
    config = vars(cfg)
    if args.weights == "openai":
        config["pretrained"] = load_openai_gpt2(model)
    return model, names, config


def make_llama(args):
    cfg = llama_config("smollm2-135m")
    cfg.n_layer, cfg.n_head, cfg.n_kv_head = (2 if args.tiny else 4), 4, 2
    cfg.n_embd, cfg.intermediate_size, cfg.vocab_size = (
        (128, 384, 256) if args.tiny else (256, 768, 4096)
    )
    cfg.block_size = args.sequence
    model = Llama(cfg, "math")
    model.forward = types.MethodType(llama_forward, model)
    for m in model.modules():
        if type(m).__name__ == "RMSNorm":
            m.forward = types.MethodType(rmsnorm_forward, m)
        elif type(m).__name__ == "LlamaMLP":
            m.forward = types.MethodType(swiglu_forward, m)
    names = ["embed_tokens.weight"] + [
        n
        for n, p in model.named_parameters()
        if n.startswith("layers.") and p.ndim == 2
    ]
    return model, names, vars(cfg)


def make_cnn(args):
    # the vendored CNN files import torchvision, which the other models do not need
    cnn_models = importlib.import_module(
        "benchmarks.hessian.vendor.vision_models.models"
    )
    model = getattr(cnn_models, args.model)(pretrained=False)
    if args.tiny and args.model == "resnet18":
        # 32x32 inputs reach the vendored AvgPool2d(7) as 1x1 activations
        model.avgpool = torch.nn.AdaptiveAvgPool2d((1, 1))
    # blockwise HVPs sample every weight and bias outside BatchNorm; the full
    # HVP includes the BatchNorm parameters
    norms = {
        id(p)
        for m in model.modules()
        if isinstance(m, torch.nn.BatchNorm2d)
        for p in m.parameters()
    }
    names = [n for n, p in model.named_parameters() if id(p) not in norms]
    config = dict(classes=1000, eval=True, sampled="all parameters except BatchNorm")
    return model, names, config


def make_template(args):
    """Seeded CPU model in eval mode, its sampled parameter names and its config."""
    torch.manual_seed(INIT_SEED)
    if args.model in GPT_SIZES:
        model, names, config = make_gpt(args)
    elif args.model in ("vit-base", "vit-large"):
        model, names, config = vendored_vit(
            args.image_size, args.tiny, args.model == "vit-large"
        )
    elif args.model == "bert":
        model, names, config = bert(args.sequence, args.tiny)
    elif args.model == "llama-small":
        model, names, config = make_llama(args)
    else:
        model, names, config = make_cnn(args)
    return model.eval(), names, dict(config)


def backend_model(template, backend, device):
    """Copy of `template` on `device` whose attention runs on `backend`."""
    model = copy.deepcopy(template)
    model.to(device=device, dtype=torch.float64 if backend == "fp64" else torch.float32)
    if hasattr(model, "transformer"):
        for block in model.transformer.h:
            block.attn.device = str(device)
            if backend not in ("math_tf32", "math_fp32"):
                block.attn._hessian_backend = backend
                block.attn.forward = types.MethodType(gpt_attention_forward, block.attn)
    elif type(model).__name__ == "VisionTransformer":
        for module in model.modules():
            if isinstance(module, torch.nn.MultiheadAttention):
                module._hessian_backend = backend
                module.forward = types.MethodType(vit_attention_forward, module)
    elif type(model).__name__ == "Bert":
        for block in model.blocks:
            block.attn._hessian_backend = backend
    elif hasattr(model, "layers"):
        for layer in model.layers:
            layer.attn._hessian_backend = backend
            layer.attn.forward = types.MethodType(llama_attention_forward, layer.attn)
    return model.eval()


def weight_digest(model):
    """SHA-256 over the names and values of the model state."""
    digest = hashlib.sha256()
    for name, p in model.state_dict().items():
        digest.update(name.encode())
        digest.update(p.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
