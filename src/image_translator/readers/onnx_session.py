"""Create ONNX Runtime sessions with the app's shared settings."""

from pathlib import Path

import onnxruntime

INTRA_OP_THREADS = 6
# ONNX Runtime severity levels; errors only, so nothing chatty reaches the terminal.
_LOG_ERRORS_ONLY = 3
# A CUDA failure is reported by the app, with its own reason.
_LOG_FATAL_ONLY = 4


def create_session(path: Path, providers: list[str] | None = None) -> onnxruntime.InferenceSession:
    """Load a model, on CPU unless other providers are listed."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = INTRA_OP_THREADS
    providers = providers or ["CPUExecutionProvider"]
    uses_cuda = "CUDAExecutionProvider" in providers
    options.log_severity_level = _LOG_FATAL_ONLY if uses_cuda else _LOG_ERRORS_ONLY
    return onnxruntime.InferenceSession(str(path), sess_options=options, providers=providers)
