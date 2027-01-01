"""Tests for the GPU option and its fallback to the CPU."""

import logging
import sys
import weakref
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime
import pytest

from image_translator import gpu
from image_translator.blocks import Box, ImageType, TextBlock
from image_translator.image_loading import load_image_file
from image_translator.model_store import ModelError, ModelStore
from image_translator.options import (
    READERS_BY_TYPE,
    Device,
    PipelineOptions,
    ReaderModel,
    TranslatorModel,
)
from image_translator.pipeline import Pipeline, create_default_pipeline

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_CASES = [
    (ImageType.SCREENSHOT, "screenshot_two_lines.png"),
    (ImageType.MANGA, "manga_vertical.png"),
]
CPU_ONLY = ["CPUExecutionProvider"]
ON_CPU = PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V4, TranslatorModel.OPUS)
ON_GPU = replace(ON_CPU, device=Device.GPU)
SECRET = "秘密の文章"


def image() -> np.ndarray:
    """A small white image."""
    return np.full((100, 200, 3), 255, np.uint8)


class FakeReader:
    """Reads one block on the device it was made for, or fails as scripted."""

    def __init__(self, providers, error=None, providers_after_read=None):
        """Keep the script."""
        self.providers = providers
        self.error = error
        self.providers_after_read = providers_after_read
        self.calls = 0

    def read(self, pixels):
        """Return a block or raise."""
        self.calls += 1
        if self.error:
            # A new instance, as libraries raise; a stored one would keep the reader alive.
            raise type(self.error)(*self.error.args)
        if self.providers_after_read:
            self.providers = self.providers_after_read
        box = Box(10, 10, 190, 40)
        return [TextBlock(box, box, "こんにちは", 0.9)]

    def session_providers(self):
        """The providers of its one session."""
        return [list(self.providers)]


class FakeTranslator:
    """Answers every text with one word."""

    def translate(self, texts):
        """Return one reply per text."""
        return ["hello"] * len(texts)


class Fakes:
    """A pipeline whose GPU and CPU readers follow separate scripts."""

    def __init__(self, gpu_reader=None, cpu_error=None, gpu_load_error=None):
        """Prepare the factories."""
        self.gpu_script = gpu_reader or {"providers": gpu.CUDA_PROVIDERS}
        self.cpu_error = cpu_error
        self.gpu_load_error = gpu_load_error
        self.loads = []
        self.readers = []
        self.earlier_released = []
        self.pipeline = Pipeline(self._create_reader, lambda model: FakeTranslator())

    def _create_reader(self, model, device):
        """Build a reader, noting whether every earlier one is already gone."""
        self.earlier_released.append(all(reader() is None for reader in self.readers))
        self.loads.append(device)
        if device is Device.GPU:
            if self.gpu_load_error:
                raise self.gpu_load_error
            reader = FakeReader(**self.gpu_script)
        else:
            reader = FakeReader(CPU_ONLY, self.cpu_error)
        self.readers.append(weakref.ref(reader))
        return reader


@pytest.fixture
def unprepared(monkeypatch):
    """Forget an earlier successful preparation and offer CUDA."""
    monkeypatch.setattr(gpu, "_ready", False)
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: gpu.CUDA_PROVIDERS)


@pytest.fixture
def driver(monkeypatch, unprepared):
    """Record driver loading; every location works and preloading does nothing."""
    loaded = []
    monkeypatch.setattr(gpu.ctypes, "CDLL", lambda name, mode: loaded.append(name))
    monkeypatch.setattr(onnxruntime, "preload_dlls", lambda: None, raising=False)
    return loaded


@pytest.fixture
def working_gpu(monkeypatch):
    """Pretend that CUDA is ready."""
    monkeypatch.setattr(gpu, "prepare_gpu", lambda: None)


def refuse_driver(name, mode):
    """Fail as a missing library does."""
    raise OSError(name)


def test_cpu_only_package_gives_a_reason(monkeypatch, driver):
    """Without the CUDA build the driver is not even looked for."""
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: CPU_ONLY)
    assert gpu.prepare_gpu() == "the GPU version of ONNX Runtime is not installed"
    assert driver == []


def test_packaged_copy_names_the_way_to_use_the_gpu(monkeypatch, driver):
    """The download has no CUDA build, and installing one into it is impossible."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: CPU_ONLY)
    assert gpu.prepare_gpu() == (
        "this download supports only the CPU; run the app from source to use the GPU"
    )
    assert driver == []


def test_missing_driver_gives_a_reason(monkeypatch, unprepared):
    """Every known location is tried before giving up."""
    tried = []

    def refuse(name, mode):
        """Record the attempt and fail."""
        tried.append(name)
        refuse_driver(name, mode)

    monkeypatch.setattr(gpu.ctypes, "CDLL", refuse)
    assert gpu.prepare_gpu() == "the NVIDIA driver was not found"
    assert tried == [
        "libcuda.so.1",
        "/run/host/run/opengl-driver/lib/libcuda.so.1",
        "/run/opengl-driver/lib/libcuda.so.1",
    ]


def test_preparation_happens_once_after_it_succeeds(driver):
    """Later calls cost nothing."""
    assert gpu.prepare_gpu() is None
    assert gpu.prepare_gpu() is None
    assert driver == ["libcuda.so.1"]


def test_failed_preparation_is_tried_again(monkeypatch, driver):
    """A driver that appears later is found."""
    working = gpu.ctypes.CDLL
    monkeypatch.setattr(gpu.ctypes, "CDLL", refuse_driver)
    assert gpu.prepare_gpu() is not None
    monkeypatch.setattr(gpu.ctypes, "CDLL", working)
    assert gpu.prepare_gpu() is None


def test_preparation_silences_onnxruntime(monkeypatch, driver, capfd):
    """What preloading prints is not shown."""
    monkeypatch.setattr(onnxruntime, "preload_dlls", lambda: print("Failed to load x"))
    assert gpu.prepare_gpu() is None
    assert capfd.readouterr() == ("", "")


def test_unavailable_gpu_reads_on_the_cpu_and_says_why(monkeypatch, caplog):
    """The reason reaches the result and the log, and no GPU reader is built."""
    monkeypatch.setattr(gpu, "prepare_gpu", lambda: "the NVIDIA driver was not found")
    fakes = Fakes()
    with caplog.at_level(logging.DEBUG, logger="image_translator"):
        result = fakes.pipeline.run(image(), ON_GPU)
    assert result.device is Device.CPU
    assert result.device_note == "GPU not used: the NVIDIA driver was not found."
    assert fakes.loads == [Device.CPU]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [result.device_note]


def test_working_gpu_reads_without_a_note(working_gpu):
    """The chosen device is used and there is nothing to explain."""
    fakes = Fakes()
    result = fakes.pipeline.run(image(), ON_GPU)
    assert (result.device, result.device_note) == (Device.GPU, "")
    assert fakes.loads == [Device.GPU]


def test_silent_cpu_fallback_is_detected_and_noted(working_gpu):
    """A session without CUDA is replaced by a CPU reader, after it is released."""
    fakes = Fakes({"providers": CPU_ONLY})
    result = fakes.pipeline.run(image(), ON_GPU)
    assert result.device is Device.CPU
    assert result.device_note == "GPU not used: CUDA could not start."
    assert fakes.loads == [Device.GPU, Device.CPU]
    assert fakes.earlier_released == [True, True]
    assert result.translated_count == 1


def test_gpu_load_error_falls_back_to_cpu(working_gpu, caplog):
    """A reader that cannot be built on the GPU is built on the CPU."""
    fakes = Fakes(gpu_load_error=RuntimeError(SECRET))
    with caplog.at_level(logging.DEBUG, logger="image_translator"):
        result = fakes.pipeline.run(image(), ON_GPU)
    assert result.device_note == "GPU not used: the reader could not be loaded on it."
    assert fakes.loads == [Device.GPU, Device.CPU]
    assert SECRET not in caplog.text and "RuntimeError at " in caplog.text


def test_missing_model_is_not_blamed_on_the_gpu(working_gpu):
    """The model store's own message reaches the caller."""
    fakes = Fakes(gpu_load_error=ModelError("missing"))
    with pytest.raises(ModelError, match="missing"):
        fakes.pipeline.run(image(), ON_GPU)
    assert fakes.loads == [Device.GPU]


def test_gpu_failure_while_reading_falls_back_to_cpu(working_gpu, caplog):
    """Out of memory: the GPU reader is released and the image is read once on the CPU."""
    error = RuntimeError(f"out of memory near {SECRET}")
    fakes = Fakes({"providers": gpu.CUDA_PROVIDERS, "error": error})
    with caplog.at_level(logging.DEBUG, logger="image_translator"):
        result = fakes.pipeline.run(image(), ON_GPU)
    assert result.device is Device.CPU
    assert result.device_note == (
        "GPU not used: reading on it failed, possibly because its memory ran out."
    )
    assert fakes.loads == [Device.GPU, Device.CPU]
    assert fakes.earlier_released == [True, True]
    assert fakes.readers[-1]().calls == 1
    assert result.translated_count == 1
    assert SECRET not in caplog.text and result.device_note in caplog.messages


def test_session_dropping_to_cpu_during_a_read_reads_again(working_gpu):
    """ONNX Runtime can move to the CPU while running; that reading is not called a GPU one."""
    fakes = Fakes({"providers": gpu.CUDA_PROVIDERS, "providers_after_read": CPU_ONLY})
    result = fakes.pipeline.run(image(), ON_GPU)
    assert result.device is Device.CPU and result.device_note
    assert fakes.loads == [Device.GPU, Device.CPU]


def test_cpu_failure_after_gpu_failure_surfaces(working_gpu):
    """The CPU's own error reaches the caller."""
    fakes = Fakes(
        {"providers": gpu.CUDA_PROVIDERS, "error": RuntimeError("gpu")},
        cpu_error=ValueError("cpu"),
    )
    with pytest.raises(ValueError, match="cpu"):
        fakes.pipeline.run(image(), ON_GPU)
    assert fakes.loads == [Device.GPU, Device.CPU]


def test_fallback_is_kept_until_the_choice_changes(working_gpu):
    """Later images do not retry; choosing the CPU and then the GPU again does."""
    fakes = Fakes({"providers": gpu.CUDA_PROVIDERS, "error": RuntimeError("memory")})
    first = fakes.pipeline.run(image(), ON_GPU)
    second = fakes.pipeline.run(image(), ON_GPU)
    assert second.device_note == first.device_note != ""
    assert fakes.loads == [Device.GPU, Device.CPU]
    assert fakes.pipeline.run(image(), ON_CPU).device_note == ""
    fakes.pipeline.run(image(), ON_GPU)
    assert fakes.loads == [Device.GPU, Device.CPU, Device.CPU, Device.GPU, Device.CPU]


def test_reused_reading_keeps_its_device_and_note(working_gpu):
    """Changing the translator does not lose why the CPU read the image."""
    fakes = Fakes({"providers": CPU_ONLY})
    pixels = image()
    first = fakes.pipeline.run(pixels, ON_GPU)
    other = PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V4, TranslatorModel.LFM2, Device.GPU)
    second = fakes.pipeline.run(pixels, other)
    assert (second.device, second.device_note) == (Device.CPU, first.device_note)
    assert fakes.readers[-1]().calls == 1


def test_cpu_never_touches_the_gpu_code(monkeypatch):
    """Neither preparation nor the provider check runs for the CPU."""

    def forbidden(*arguments):
        """Fail on any use."""
        raise AssertionError("GPU code used")

    for name in ("prepare_gpu", "quiet_onnxruntime", "runs_on_gpu"):
        monkeypatch.setattr(gpu, name, forbidden)
    fakes = Fakes()
    result = fakes.pipeline.run(image(), ON_CPU)
    assert (result.device, result.device_note) == (Device.CPU, "")


@pytest.mark.gpu
def test_real_gpu_is_ready():
    """The driver and the CUDA libraries load; this fails, not skips, without a GPU."""
    assert gpu.prepare_gpu() is None


@pytest.mark.gpu
@pytest.mark.parametrize(("image_type", "name"), FIXTURE_CASES)
def test_real_gpu_reads_like_the_cpu(qapp, image_type, name):
    """Every session runs on CUDA and finds the same text as on the CPU."""
    pipeline = create_default_pipeline(ModelStore(allow_download=False))
    pixels = load_image_file(FIXTURES / name)
    reader = READERS_BY_TYPE[image_type][0]
    on_gpu = pipeline.run(pixels, PipelineOptions(image_type, reader, device=Device.GPU))
    assert (on_gpu.device, on_gpu.device_note) == (Device.GPU, "")
    on_cpu = pipeline.run(pixels, PipelineOptions(image_type, reader))
    assert [block.source_text for block in on_gpu.blocks] == [
        block.source_text for block in on_cpu.blocks
    ]
    assert on_gpu.translated_count >= 1
