"""Fail at non-finite evaluation tensors, retaining their stream position."""

from contextlib import contextmanager

import torch


class NonFiniteTensorError(AssertionError):
    def __init__(self, name, node, index, value):
        self.window = index[0]
        super().__init__(f"Non-finite tensor={name}; node={node}; index={index}; value={value}")


def assert_finite(values, name, nodes):
    """Check [window, node, ...] values and report the first invalid entry."""
    values = torch.as_tensor(values)
    assert values.ndim >= 2 and values.shape[1] == len(nodes), (name, values.shape, nodes)
    finite = torch.isfinite(values)
    if not bool(finite.all()):
        index = tuple((~finite).nonzero()[0].tolist())
        raise NonFiniteTensorError(name, nodes[index[1]], index, values[index].item())


@contextmanager
def numerical_context(file_path, window_offset):
    """Attach file-global, zero-based window indices without changing errors."""
    try:
        yield
    except NonFiniteTensorError as error:
        error.add_note(f"file={file_path}; window={window_offset + error.window} (zero-based)")
        raise
