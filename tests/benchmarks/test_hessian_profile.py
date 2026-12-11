"""Attribution of device time in a profiler trace to phases and operators."""

import json

import pytest

from benchmarks.hessian.profile import analyze_trace


def trace_event(name, start, duration, thread, args=None, category="cpu_op"):
    """One complete event of a Chrome trace, as `torch.profiler` exports it."""
    return dict(
        name=name,
        ts=start,
        dur=duration,
        tid=thread,
        pid=1,
        ph="X",
        cat=category,
        args=args or {},
    )


def sequence(number, forward_thread=0):
    return {"Sequence number": number, "Fwd thread id": forward_thread}


def write_trace(path, events):
    path.write_text(json.dumps({"traceEvents": events}))
    return path


@pytest.mark.parametrize("worker_offset", [0, 1000])
def test_profiler_semantics_ignore_sequence_overlap_between_threads(
    tmp_path, worker_offset
):
    # the forward thread's RMSNorm mul and the backward thread's SiLU mul can
    # share a sequence number; shifting either counter must preserve the
    # attributed operator and time
    annotation = "user_annotation"
    events = [
        trace_event("hvp_phase::forward", 0, 30, 10, category=annotation),
        trace_event("aten::embedding", 1, 1, 10, sequence(0)),
        trace_event("hvp_op::RMSNorm", 3, 6, 10, category=annotation),
        trace_event("aten::mul", 4, 1, 10, sequence(1)),
        trace_event("aten::silu", 20, 1, 10, sequence(2)),
        trace_event("hvp_phase::first_backward", 100, 50, 10, category=annotation),
        trace_event("EmbeddingBackward0", 101, 1, 20, sequence(0, 1)),
        trace_event("SiluBackward0", 110, 20, 20, sequence(2, 1)),
        trace_event("aten::sigmoid", 111, 1, 20, sequence(worker_offset)),
        trace_event("aten::mul", 113, 1, 20, sequence(worker_offset + 1)),
        trace_event("MulBackward0", 140, 1, 20, sequence(1, 1)),
        trace_event("hvp_phase::second_backward", 200, 50, 10, category=annotation),
        trace_event("SigmoidBackward0", 201, 1, 20, sequence(worker_offset, 2)),
        trace_event("MulBackward0", 210, 20, 20, sequence(worker_offset + 1, 2)),
        trace_event("cudaLaunchKernel", 215, 1, 20, {"correlation": 9}, "cuda_runtime"),
        trace_event(
            "vectorized_elementwise_kernel", 216, 2000, 7, {"correlation": 9}, "kernel"
        ),
    ]
    result = analyze_trace(write_trace(tmp_path / "trace.json", events))
    assert result["creator_thread_ids"] == {10: 1, 20: 2}
    assert result["kernel_count"] == 1 and result["total_device_ms"] == 2
    assert [
        (r["phase"], r["category"], r["device_ms"]) for r in result["categories"]
    ] == [("second_backward", "SiLU/SwiGLU", 2)]


def test_math_attention_attribution_includes_second_backward_but_excludes_projections(
    tmp_path,
):
    annotation = "user_annotation"
    events = [
        trace_event("hvp_phase::forward", 0, 50, 10, category=annotation),
        trace_event("aten::mm", 1, 2, 10, {"Sequence number": 0}),
        trace_event("hvp_op::attention", 10, 20, 10, category=annotation),
        trace_event("aten::bmm", 12, 2, 10, {"Sequence number": 1}),
        trace_event("hvp_phase::first_backward", 100, 60, 10, category=annotation),
        trace_event("BmmBackward0", 101, 20, 20, sequence(1, 1)),
        trace_event("aten::bmm", 103, 2, 20, {"Sequence number": 7}),
        trace_event("MmBackward0", 140, 10, 20, sequence(0, 1)),
        trace_event("cudaLaunchKernel", 142, 1, 20, {"correlation": 1}, "cuda_runtime"),
        trace_event("hvp_phase::second_backward", 200, 50, 10, category=annotation),
        trace_event("BmmBackward0", 201, 20, 20, sequence(7, 2)),
        trace_event("cudaLaunchKernel", 205, 1, 20, {"correlation": 2}, "cuda_runtime"),
        trace_event("gemm", 150, 1000, 7, {"correlation": 1}, "kernel"),
        trace_event("gemm", 1200, 2000, 7, {"correlation": 2}, "kernel"),
    ]
    result = analyze_trace(write_trace(tmp_path / "attention.json", events))
    assert result["total_device_ms"] == 3
    totals = {r["category"]: r["device_ms"] for r in result["categories"]}
    assert totals == {"attention": 2, "GEMM": 1}
