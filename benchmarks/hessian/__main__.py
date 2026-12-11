"""Whole-model Hessian-vector products on PyTorch attention and on FlashBoB.

Modes: accuracy (relative L2 against an FP64 reference), timing (paired wall
time per HVP), profile (device time per phase and operator) and slq (Lanczos
tridiagonalization). See benchmarks/hessian/README.md.
"""

import argparse
import copy
import os
import statistics
import sys
import tempfile
from pathlib import Path

import torch

# lets `python -m benchmarks.hessian` run from a checkout without installing bob
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from benchmarks.harness import (
    cleanup_device,
    percentile,
    runtime_provenance,
    source_provenance,
)
from benchmarks.hessian import slq
from benchmarks.hessian.hvp import (
    DATA_SEED,
    DIRECTION_SEED,
    FUNCTIONAL_HARNESSES,
    cleanup,
    directions,
    make_call,
    make_data,
    measured_call,
    nonfinite,
    relative_l2,
    save,
    status_error,
)
from benchmarks.hessian.models import (
    BACKENDS,
    CNN_MODELS,
    GPT_SIZES,
    INIT_SEED,
    LANGUAGE_MODELS,
    MODEL_NAMES,
    make_template,
    weight_digest,
)
from benchmarks.hessian.profile import profile_call

# relative L2 against the FP64 reference that a functional harness must meet
FUNCTIONAL_TOLERANCE = 1e-2
# relative L2 between the FP64 upstream and pruned harnesses
FP64_PARITY_TOLERANCE = 1e-6


def is_run(backend, harness, full):
    """Functional harnesses run on `math_tf32` only, `compiled` on full HVPs only."""
    if harness in FUNCTIONAL_HARNESSES and backend != "math_tf32":
        return False
    return harness != "compiled" or full


def row_base(args, backend, harness, full):
    language = args.model in LANGUAGE_MODELS
    return dict(
        model=args.model,
        batch=args.batch,
        sequence=args.sequence if language else None,
        image_size=None if language else args.image_size,
        backend=backend,
        harness=harness,
        routine="full" if full else "blockwise",
        ops=args.ops,
        graph=args.graph,
        weights=args.weights,
    )


def hvp_on_cpu(args, template, data, names, direction, backend, harness, full, device):
    """One measured HVP: CPU outputs, seconds and peak bytes; the model is released."""
    model, call = make_call(
        args, template, data, names, direction, backend, harness, full, device
    )
    try:
        out, seconds, peak = measured_call(call, device)
        return {n: v.detach().cpu() for n, v in out.items()}, seconds, peak
    finally:
        del call
        cleanup(model, device)


def reference_hvp(args, template, data, names, direction, full, device, result):
    """FP64 pruned HVP with original operators, or None after recording a failure."""
    reference_args = copy.copy(args)
    reference_args.ops = "none"
    model, call = make_call(
        reference_args, template, data, names, direction, "fp64", "pruned", full, device
    )
    reference = None
    try:
        reference, _, _ = measured_call(call, device)
        reference = {n: v.cpu() for n, v in reference.items()}
    except (RuntimeError, NotImplementedError) as exc:
        result["rows"].append(
            dict(
                row_base(args, "fp64", "pruned", full),
                mode="accuracy",
                status=status_error(exc),
                error=str(exc),
            )
        )
        save(result, args.json)
    cleanup(model, device)
    return reference


def record_parity(row, out, upstream_out, backend):
    """Compare the pruned harness with the upstream harness on the same backend."""
    row["harness_parity"] = relative_l2(out, upstream_out)
    row["harness_parity_status"] = (
        "identical"
        if all(torch.equal(out[n], upstream_out[n]) for n in upstream_out)
        else "differs"
    )
    if (
        backend == "fp64"
        and row["harness_parity"]["relative_l2"] > FP64_PARITY_TOLERANCE
    ):
        raise FloatingPointError("FP64 upstream/pruned parity exceeds 1e-6")


def accuracy(args, template, data, names, backends, harnesses, device, result):
    r"""Compare every backend and harness with the FP64 pruned HVP.

    Each row holds the relative L2 error per block and overall, the symmetry
    residual $|u^\top H d - d^\top H u| / (|u^\top H d| + |d^\top H u|)$ for a
    second direction $u$, and for the pruned harness its difference from the
    upstream harness.
    """
    for full in (r == "full" for r in args.routines):
        d = directions(template, None if full else names, full=full)
        u = directions(
            template, None if full else names, seed=DIRECTION_SEED + 1, full=full
        )
        reference = reference_hvp(args, template, data, names, d, full, device, result)
        if reference is None:
            continue
        for backend in ("fp64", *[b for b in backends if b != "fp64"]):
            upstream_out = None
            # upstream first, so the pruned row can be compared with it
            for harness in sorted(harnesses, key=lambda h: h != "upstream"):
                if not is_run(backend, harness, full):
                    continue
                row = dict(row_base(args, backend, harness, full), mode="accuracy")
                try:
                    out, seconds, peak = hvp_on_cpu(
                        args, template, data, names, d, backend, harness, full, device
                    )
                    row.update(
                        status="measured",
                        seconds=seconds,
                        peak_bytes=peak,
                        **relative_l2(out, reference),
                    )
                    if row["relative_l2"] is None:
                        raise FloatingPointError("nonfinite HVP before reduction")
                    if harness == "upstream":
                        upstream_out = out
                    if harness == "pruned" and upstream_out is not None:
                        record_parity(row, out, upstream_out, backend)
                    hu, _, _ = hvp_on_cpu(
                        args, template, data, names, u, backend, harness, full, device
                    )
                    row["symmetry_nonfinite"] = nonfinite(hu)
                    if any(row["symmetry_nonfinite"].values()):
                        raise FloatingPointError("nonfinite symmetry HVP")
                    a = sum(float((u[n] * out[n].double()).sum()) for n in out)
                    b = sum(float((d[n] * hu[n].double()).sum()) for n in hu)
                    row["symmetry"] = abs(a - b) / max(abs(a) + abs(b), 1e-30)
                    if harness in FUNCTIONAL_HARNESSES:
                        row["functional_check"] = (
                            row["relative_l2"] <= FUNCTIONAL_TOLERANCE
                        )
                        row["functional_check_definition"] = (
                            "relative L2 <= 1e-2 vs FP64 double backward"
                        )
                except (RuntimeError, NotImplementedError, FloatingPointError) as exc:
                    row.update(status=status_error(exc), error=str(exc))
                cleanup_device(device)
                result["rows"].append(row)
                print(
                    f"accuracy {backend}/{harness} {row['routine']} {row['status']} "
                    f"rel={row.get('relative_l2')} symmetry={row.get('symmetry')}",
                    flush=True,
                )
                save(result, args.json)


def validate_functional(
    args, template, data, names, direction, backend, harness, full, device, row
):
    """Check a functional harness against the FP64 pruned HVP before it is timed.

    `--validation-batch` and `--validation-sequence` shrink the checked input
    when the FP64 reference does not fit at the timed shape.
    """
    check_args = copy.copy(args)
    check_args.batch = args.validation_batch or args.batch
    check_args.sequence = args.validation_sequence or args.sequence
    vx = data[0][: check_args.batch]
    vy = data[1][: check_args.batch]
    if args.model in LANGUAGE_MODELS:
        vx, vy = vx[:, : check_args.sequence], vy[:, : check_args.sequence]
    check_data = (vx, vy, data[2], data[3])
    ref_model, ref_call = make_call(
        check_args,
        template,
        check_data,
        names,
        direction,
        "fp64",
        "pruned",
        full,
        device,
    )
    ref = ref_call()
    ref = {n: v.cpu() for n, v in ref.items()}
    cleanup(ref_model, device)
    del ref_call, ref_model
    check_model, check_call = make_call(
        check_args,
        template,
        check_data,
        names,
        direction,
        backend,
        harness,
        full,
        device,
    )
    out, check_seconds, _ = measured_call(check_call, device)
    errors = relative_l2(out, ref)
    row["validation"] = errors
    row["validation_shape"] = list(vx.shape)
    row["validation_first_call_s"] = check_seconds
    cleanup(check_model, device)
    if errors["relative_l2"] is None or errors["relative_l2"] > FUNCTIONAL_TOLERANCE:
        raise FloatingPointError(
            "functional HVP exceeds relative L2 1e-2 against the FP64 reference"
        )


def record_sample(row, repeat, seconds, peak, repeats, device):
    """Store the first call separately; later calls update the timing statistics."""
    row["peak_bytes"] = (
        max(row.get("peak_bytes") or 0, peak or 0) if device.type == "cuda" else None
    )
    if repeat == 0:
        row["first_call_s"] = seconds
        row["status"] = "warmed"
        return
    row["samples_s"].append(seconds)
    row.update(
        median_s=statistics.median(row["samples_s"]),
        p10_s=percentile(row["samples_s"], 0.1),
        p90_s=percentile(row["samples_s"], 0.9),
        repeats=len(row["samples_s"]),
    )
    row["status"] = (
        "measured" if len(row["samples_s"]) >= repeats else "incomplete_repeats"
    )


def timing_profile(args, template, data, names, backends, harnesses, device, result):
    """Time, or profile once, every backend and harness in rotated order.

    One model is on the device at a time and is rebuilt from the CPU template
    outside the measured call. The first round is the first call of each pair
    and is reported separately from the repeats.
    """
    for full in (r == "full" for r in args.routines):
        d = directions(template, None if full else names, full=full)
        pairs = [(b, h) for b in backends for h in harnesses if is_run(b, h, full)]
        if not pairs:
            continue
        rows, failed = {}, set()
        for backend, harness in pairs:
            row = dict(
                row_base(args, backend, harness, full),
                mode=args.mode,
                status="pending",
                samples_s=[],
            )
            rows[backend, harness] = row
            result["rows"].append(row)
        rounds = 1 if args.mode == "profile" else args.repeats + 1
        for repeat in range(rounds):
            order = pairs[repeat % len(pairs) :] + pairs[: repeat % len(pairs)]
            result["orders"].append(
                dict(
                    routine="full" if full else "blockwise", repeat=repeat, order=order
                )
            )
            for backend, harness in order:
                if (backend, harness) in failed:
                    continue
                row = rows[backend, harness]
                functional = harness in FUNCTIONAL_HARNESSES
                model = call = None
                try:
                    model, call = make_call(
                        args, template, data, names, d, backend, harness, full, device
                    )
                    if functional and repeat == 0:
                        validate_functional(
                            args,
                            template,
                            data,
                            names,
                            d,
                            backend,
                            harness,
                            full,
                            device,
                            row,
                        )
                    out, seconds, peak = measured_call(call, device)
                    counts = {} if functional else nonfinite(out)
                    del out
                    if any(counts.values()):
                        raise FloatingPointError("nonfinite HVP")
                    record_sample(row, repeat, seconds, peak, args.repeats, device)
                    if args.mode == "profile":
                        row.update(
                            profile_call(
                                call, device, args.json, backend, harness, full
                            )
                        )
                        row["status"] = "measured"
                    print(
                        f"{args.mode} {backend}/{harness} {row['routine']} "
                        f"round={repeat} {seconds:.4f}s",
                        flush=True,
                    )
                except (RuntimeError, NotImplementedError, FloatingPointError) as exc:
                    row.update(status=status_error(exc), error=str(exc))
                    if device.type == "cuda":
                        row["peak_bytes"] = torch.cuda.max_memory_allocated(device)
                    failed.add((backend, harness))
                    print(
                        f"{args.mode} {backend}/{harness} {row['routine']} "
                        f"{row['status']}: {str(exc)[:400]}",
                        flush=True,
                    )
                finally:
                    if model is not None:
                        cleanup(model, device)
                    del call, model
                    cleanup_device(device)
                save(result, args.json)


def parse_args():
    p = argparse.ArgumentParser(
        prog="python -m benchmarks.hessian", description=__doc__.splitlines()[0]
    )
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument(
        "--mode", choices=["timing", "accuracy", "profile", "slq"], required=True
    )
    p.add_argument("--tiny", action="store_true", help="small model for CPU runs")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--backends", nargs="+", choices=BACKENDS)
    p.add_argument(
        "--harnesses",
        nargs="+",
        choices=["upstream", "pruned", *FUNCTIONAL_HARNESSES],
        default=["upstream", "pruned"],
    )
    p.add_argument(
        "--routines",
        nargs="+",
        choices=["blockwise", "full"],
        default=["blockwise", "full"],
    )
    p.add_argument("--batch", type=int)
    p.add_argument("--sequence", type=int)
    p.add_argument("--image-size", type=int)
    p.add_argument("--weights", choices=["random", "openai"], default="random")
    p.add_argument(
        "--ops",
        choices=["none", "bob"],
        default="none",
        help="bob: replace supported operators with the ops second-order rules",
    )
    p.add_argument(
        "--graph",
        action="store_true",
        help="replay the pruned HVP as a CUDA graph (fixed shapes)",
    )
    p.add_argument("--repeats", type=int, default=5, help="timed calls, at least 5")
    p.add_argument(
        "--validation-batch",
        type=int,
        help="smaller batch for the FP64 check of a functional harness",
    )
    p.add_argument(
        "--validation-sequence",
        type=int,
        help="shorter sequence for the FP64 check of a functional harness",
    )
    p.add_argument(
        "--slq-steps", type=int, default=20, help="Lanczos steps for --mode slq"
    )
    p.add_argument(
        "--slq-seeds",
        type=int,
        nargs="+",
        default=[20261008],
        help="one Gaussian start vector per seed",
    )
    p.add_argument(
        "--cold-cache",
        action="store_true",
        help="use a new empty Triton cache for this run",
    )
    p.add_argument("--json", type=Path, help="record file, rewritten after every row")
    args = p.parse_args()

    if args.slq_steps < 1:
        p.error("--slq-steps must be positive")
    if args.repeats < 5:
        p.error("--repeats must be >=5")
    for name in (
        "batch",
        "sequence",
        "image_size",
        "validation_batch",
        "validation_sequence",
    ):
        value = getattr(args, name)
        if value is not None and value <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    language = args.model in LANGUAGE_MODELS
    args.batch = args.batch or (2 if args.tiny else 4 if language else 32)
    args.sequence = args.sequence or (
        128
        if args.tiny
        else 1024
        if args.model in GPT_SIZES and args.model != "gpt2-nano"
        else 128
        if args.model == "bert"
        else 256
    )
    if args.weights == "openai" and (
        args.model != "gpt2" or args.tiny or args.sequence > 1024
    ):
        p.error("--weights openai requires full GPT-2 and sequence <=1024")
    if args.model in GPT_SIZES and (args.sequence < 2 or args.validation_sequence == 1):
        p.error("vendored GPT-2 math attention requires at least 2 tokens")
    args.image_size = args.image_size or (
        32 if args.tiny and args.model in ("resnet18", "vit-base", "vit-large") else 224
    )
    if args.mode == "profile" and args.json is None:
        p.error("--mode profile requires --json; traces are written next to it")

    if args.backends is None:
        args.backends = (
            ["math_tf32", "fp64"]
            if args.device == "cpu" or args.model in CNN_MODELS
            else ["math_tf32", "math_bf16", "bob", "fp64"]
        )
    if args.device == "cpu" and any(b in ("bob", "bob_fp32") for b in args.backends):
        p.error("the bob and bob_fp32 backends require CUDA")
    if args.model in CNN_MODELS and any(
        b in ("bob", "bob_fp32", "math_bf16") for b in args.backends
    ):
        p.error("resnet18 and vgg16 have no attention; use math_tf32 or fp64")
    if (
        all(h in FUNCTIONAL_HARNESSES for h in args.harnesses)
        and "math_tf32" not in args.backends
    ):
        p.error("the fwd_over_rev and compiled harnesses require the math_tf32 backend")
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and args.cold_cache:
        os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="triton-cold-")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    template, names, config = make_template(args)
    data = make_data(args, template)
    result = dict(
        runtime=runtime_provenance(device),
        source=source_provenance(ROOT),
        settings={
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        config=config,
        weights_sha256=weight_digest(template),
        data_sha256=data[-1],
        sampled_parameters=names,
        seeds=dict(init=INIT_SEED, data=DATA_SEED, direction=DIRECTION_SEED),
        timing_boundary="synchronized wall time per whole HVP, includes upstream host copies; excludes model setup/transfers",
        tf32=dict(matmul=True, cudnn=True),
        cold_cache=args.cold_cache,
        triton_cache_dir=os.environ.get("TRITON_CACHE_DIR"),
        orders=[],
        rows=[],
    )
    save(result, args.json)
    if args.mode == "slq":
        run = slq.run_all
    elif args.mode == "accuracy":
        run = accuracy
    else:
        run = timing_profile
    run(args, template, data, names, args.backends, args.harnesses, device, result)
    print("\nbackend / harness | routine | status | median s / relative L2 | peak GiB")
    for row in result["rows"]:
        value = row.get("median_s", row.get("relative_l2", "-"))
        peak_gib = (row.get("peak_bytes") or 0) / 2**30
        print(
            f"{row['backend']} / {row['harness']} | {row['routine']} | {row['status']} "
            f"| {value} | {peak_gib:.3f}"
        )
    save(result, args.json)
    if args.mode == "accuracy" and any(row["status"] == "failed" for row in result["rows"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
