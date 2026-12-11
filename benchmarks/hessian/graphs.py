"""CUDA graph capture for a pruned HVP with fixed model, data and shapes."""

from functools import wraps

import torch


def graphed(call):
    """Capture `call() -> dict[str, CUDA tensor]` in a CUDA graph; return its replay.

    `call` runs three times on a side stream before capture, which completes
    Triton autotuning and library initialization. Replay returns clones of the
    captured outputs, so a measured replay includes the clones and excludes
    warmup and capture.

    `call` must keep the same inputs, shapes, device and control flow, and must
    not synchronize with the host (`.item()`, `.cpu()`). To replay on a new
    direction, copy it into the tensors `call` already reads.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("graphed requires CUDA")
    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            outputs = call()
            if not isinstance(outputs, dict) or any(
                not isinstance(value, torch.Tensor) or value.device != current.device
                for value in outputs.values()
            ):
                raise ValueError(
                    "graphed requires a dict of tensors on the current CUDA device"
                )
            del outputs
    current.wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = call()
    current.wait_stream(stream)

    # wraps keeps a reference to `call`, and with it the tensors the graph reads
    @wraps(call)
    def replay():
        graph.replay()
        return {name: value.clone() for name, value in outputs.items()}

    return replay
