"""Tests for the speech bubble and text detector."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_translator import model_catalog
from image_translator.blocks import Box
from image_translator.model_store import ModelStore
from image_translator.readers import bubble_detector
from image_translator.readers.bubble_detector import BubbleDetector, Detection

FIXTURE = Path(__file__).parents[1] / "fixtures" / "manga_vertical.png"


class _FakeStore:
    """Answers ensure with the catalog name and records nothing on disk."""

    def ensure(self, file):
        """Return a made-up path for the file."""
        return Path("/models") / file.name


class _FakeSession:
    """Returns fixed detections and keeps the feeds it was given."""

    def __init__(self, path, providers, rows):
        """Remember what the detector asked for."""
        self.path = path
        self.providers = providers
        self.rows = rows
        self.feeds = None

    def get_providers(self):
        """The providers asked for."""
        return self.providers

    def run(self, output_names, feeds):
        """Return the fixed rows as one batch of model outputs."""
        self.feeds = feeds
        outputs = {
            "labels": np.array([[label for label, _, _ in self.rows]], np.int64),
            "boxes": np.array([[box for _, box, _ in self.rows]], np.float32),
            "scores": np.array([[score for _, _, score in self.rows]], np.float32),
        }
        return [outputs[name] for name in output_names]


@pytest.fixture
def sessions(monkeypatch):
    """Replace the ONNX session and collect every one created."""
    created = []
    rows = [
        (0, (-5.0, 10.4, 50.2, 90.0), 0.9),
        (1, (10.0, 20.0, 30.0, 40.0), 0.4),
        (2, (50.0, 20.0, 500.0, 40.0), 0.8),
        (2, (10.0, 50.0, 30.0, 60.0), 0.39),
        (1, (300.0, 20.0, 400.0, 40.0), 0.9),
    ]

    def build(path, providers=None):
        """Create and remember a fake session."""
        created.append(_FakeSession(path, providers, rows))
        return created[-1]

    monkeypatch.setattr(bubble_detector, "create_session", build)
    return created


@pytest.mark.parametrize(
    ("size", "file"),
    [("large", model_catalog.BUBBLE_LARGE), ("small", model_catalog.BUBBLE_SMALL)],
)
def test_size_selects_model_file(sessions, size, file):
    """Each size loads its own file, at construction, with the given providers."""
    BubbleDetector(_FakeStore(), size, providers=["CPUExecutionProvider"])
    (session,) = sessions
    assert session.path == Path("/models") / file.name
    assert session.providers == ["CPUExecutionProvider"]


def test_model_gets_resized_unit_pixels_and_width_height(sessions):
    """The image is stretched to 640x640 in 0-1, and the size is (width, height)."""
    detector = BubbleDetector(_FakeStore())
    detector.detect(np.full((100, 200, 3), 255, np.uint8))
    feeds = sessions[0].feeds
    assert feeds["images"].shape == (1, 3, 640, 640)
    assert feeds["images"].dtype == np.float32
    assert feeds["images"].min() == feeds["images"].max() == 1.0
    assert feeds["orig_target_sizes"].tolist() == [[200, 100]]
    assert feeds["orig_target_sizes"].dtype == np.int64


def test_detections_are_filtered_named_and_clamped(sessions):
    """Low scores and boxes outside the image are dropped, the rest are clamped."""
    found = BubbleDetector(_FakeStore()).detect(np.zeros((100, 200, 3), np.uint8))
    assert [(d.kind, d.box) for d in found] == [
        ("bubble", Box(0, 10, 51, 90)),
        ("bubble_text", Box(10, 20, 30, 40)),
        ("free_text", Box(50, 20, 200, 40)),
    ]
    assert [round(d.score, 2) for d in found] == [0.9, 0.4, 0.8]
    assert all(isinstance(d, Detection) for d in found)


def test_small_model_gets_imagenet_normalized_pixels(sessions):
    """The small model boxes text much more tightly with ImageNet normalization."""
    BubbleDetector(_FakeStore(), "small").detect(np.full((100, 200, 3), 255, np.uint8))
    images = sessions[0].feeds["images"]
    assert images.dtype == np.float32
    expected = [(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225]
    assert images[0, :, 0, 0].tolist() == pytest.approx(expected, rel=1e-5)


@pytest.mark.models
@pytest.mark.parametrize("size", ["large", "small"])
def test_finds_fixture_text(size):
    """Both detectors find the bubble and text covering the two columns."""
    with Image.open(FIXTURE) as image:
        pixels = np.array(image.convert("RGB"))
    found = BubbleDetector(ModelStore(allow_download=False), size).detect(pixels)
    assert any(d.kind == "bubble" for d in found)
    texts = [d.box for d in found if d.kind != "bubble"]
    ink = [Box(285, 300, 325, 516), Box(375, 300, 415, 472)]
    for column in ink:
        assert any(_covers(box, column) for box in texts)


def _covers(box: Box, column: Box, slack: int = 8) -> bool:
    """Whether a box holds a column, give or take the blank edges of its glyphs."""
    return (
        box.left <= column.left + slack
        and box.top <= column.top + slack
        and box.right >= column.right - slack
        and box.bottom >= column.bottom - slack
    )


def test_session_providers_reports_the_session(sessions):
    """The one session's active providers are listed."""
    detector = BubbleDetector(_FakeStore(), providers=["CPUExecutionProvider"])
    assert detector.session_providers() == [["CPUExecutionProvider"]]
