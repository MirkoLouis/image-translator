"""Tests for the shared ONNX Runtime session settings."""

from pathlib import Path

import pytest

from image_translator.readers import onnx_session


@pytest.mark.parametrize(
    ("providers", "expected"),
    [
        (None, ["CPUExecutionProvider"]),
        (["CUDAExecutionProvider", "CPUExecutionProvider"],) * 2,
    ],
)
def test_session_settings(monkeypatch, providers, expected):
    """Sessions run six threads, log errors only and default to the CPU."""
    monkeypatch.setattr(
        onnx_session.onnxruntime,
        "InferenceSession",
        lambda path, sess_options, providers: (path, sess_options, providers),
    )
    path, options, used = onnx_session.create_session(Path("/models/a.onnx"), providers)
    assert path == "/models/a.onnx"
    assert (options.intra_op_num_threads, options.log_severity_level) == (6, 3)
    assert used == expected
