"""Run the same inference operation in Eager mode or replay a CUDA Graph."""

import torch
from torch import nn

if __package__:
    from ._cuda.launch_plan import graph_warmup
else:
    from _cuda.launch_plan import graph_warmup


EXECUTIONS = ("eager", "graph", "both")
REFRESH = ("graph", "none", "both")


# Sec. 4.3 and Appendix H.4 include a device-to-device input refresh
# in Graph timing. Select refresh="graph" for that policy. The "none"
# and "both" controls change which timings include the copy.
def input_copy(mode, refresh):
    if refresh not in REFRESH or mode not in ("eager", "graph"):
        raise ValueError("Invalid mode or input refresh")
    return refresh == "both" or (refresh == "graph" and mode == "graph")


class _EagerCopy(nn.Module):
    def __init__(self, operation, example):
        super().__init__()
        self.operation = operation
        self.buffer = torch.empty_like(example)

    def forward(self, x):
        self.buffer.copy_(x)
        return self.operation(self.buffer)


def prepare_execution(operation, x, mode, refresh="graph"):
    copy = input_copy(mode, refresh)
    if mode == "eager":
        return _EagerCopy(operation, x) if copy else operation
    return MeasuredOp(operation, x, fixed_input=True, direct=not copy)


def execution_modes(execution):
    return EXECUTIONS[:2] if execution == "both" else (execution,)


class GraphExecutionError(RuntimeError):
    """The selected backend could not capture or replay a valid graph."""


def _output_sample(output):
    if isinstance(output, torch.Tensor):
        # Index a small corner without flattening a potentially huge view.
        corner = tuple(slice(0, min(size, 4)) for size in output.shape)
        return output[corner].detach().clone()
    if isinstance(output, dict):
        return {key: _output_sample(value) for key, value in output.items()}
    if isinstance(output, (tuple, list)):
        return tuple(_output_sample(value) for value in output)
    return output


class MeasuredOp(nn.Module):
    """Use fixed_input only for a benchmark that owns a stable source tensor.

    With direct=True the captured kernels consume the source buffer itself.
    Otherwise the copy is the first graph node. A normal MeasuredOp accepts
    different sources and performs a copy before replay. Do not replace the
    underlying storage of a fixed input. Update its contents in place.
    """
    def __init__(self, operation, example=None, *, fixed_input=False, direct=False):
        super().__init__()
        self.operation = operation
        self.graph = None
        if direct and (not fixed_input or example is None):
            raise ValueError("Direct replay requires a fixed source tensor")
        self.direct = direct
        self.source = example if fixed_input else None
        if example is not None:
            try:
                with torch.cuda.device(example.device), graph_warmup():
                    self._capture(example)
            except (RuntimeError, ValueError, AssertionError) as error:
                raise GraphExecutionError(f"CUDA Graph setup or replay check failed: {error}") from error

    @torch.no_grad()
    def _capture(self, example):
        # Sec. 4.3, fixed-shape inference. Warm up the same shape and storage
        # before capture so replay can reuse the allocated buffers and kernels.
        self.static = example if self.direct else example.clone()
        current_stream = torch.cuda.current_stream(example.device)
        capture_stream = torch.cuda.Stream(device=example.device)
        capture_stream.wait_stream(current_stream)
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                self.operation(self.static)
        current_stream.wait_stream(capture_stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=capture_stream):
            # Capture the refresh as the first operation for a fixed source.
            # Direct replay instead reads the fixed source in place.
            if self.source is not None and not self.direct:
                self.static.copy_(self.source)
            self.output = self.operation(self.static)

        # Check replay on a changed input. An extension can capture a graph
        # yet launch its work on a different stream and leave stale output.
        probe = self.static if self.source is None else self.source
        try:
            with torch.cuda.stream(capture_stream):
                probe.neg_()
                try:
                    expected = _output_sample(self.operation(probe))
                    self.graph.replay()
                    actual = _output_sample(self.output)
                finally:
                    probe.neg_()
                low_precision = example.dtype in (torch.float16, torch.bfloat16) or torch.is_autocast_enabled()
                rtol, atol = (0.015, 0.01) if low_precision else (1e-4, 2e-4)
                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        finally:
            current_stream.wait_stream(capture_stream)

    def timed_call(self, x):
        """Bind once outside timing. Keep the same number of graph replays."""
        if self.source is None:
            return lambda: self(x)
        if x is not self.source:
            raise ValueError("fixed-input replay requires the captured source tensor")
        return self.graph.replay

    def forward(self, x):
        if self.graph is None:
            return self.operation(x)
        if self.source is None:
            self.static.copy_(x)
        elif x is not self.source:
            raise ValueError("fixed-input replay requires the captured source tensor")
        self.graph.replay()
        return self.output
