"""Tests for the manga reader."""

from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from PIL import Image

from image_translator.blocks import BlockStatus, Box
from image_translator.model_store import ModelStore
from image_translator.readers import manga
from image_translator.readers.bubble_detector import Detection
from image_translator.readers.manga import MangaReader, pair_text_with_bubbles

FIXTURE = Path(__file__).parents[1] / "fixtures" / "manga_vertical.png"


def test_text_uses_containing_bubble_for_layout():
    """The layout box is the bubble inset by 10% per side."""
    pairs = pair_text_with_bubbles(
        [
            Detection("bubble", Box(100, 100, 300, 400), 0.9),
            Detection("bubble_text", Box(150, 150, 250, 350), 0.9),
        ]
    )
    assert pairs == [(Box(150, 150, 250, 350), Box(120, 130, 280, 370))]


def test_free_text_uses_its_own_box():
    """Text outside every bubble, or only partly inside one, is laid out in place."""
    pairs = pair_text_with_bubbles(
        [
            Detection("bubble", Box(100, 100, 300, 400), 0.9),
            Detection("free_text", Box(400, 100, 450, 300), 0.9),
            Detection("free_text", Box(250, 150, 350, 350), 0.8),
        ]
    )
    assert pairs == [
        (Box(400, 100, 450, 300), Box(400, 100, 450, 300)),
        (Box(250, 150, 350, 350), Box(250, 150, 350, 350)),
    ]


def test_a_bubble_smaller_than_the_text_does_not_contain_it():
    """A small bubble inside a large text box is not that text's bubble."""
    text = Box(100, 100, 300, 400)
    pairs = pair_text_with_bubbles(
        [
            Detection("bubble", Box(150, 150, 250, 250), 0.9),
            Detection("free_text", text, 0.9),
        ]
    )
    assert pairs == [(text, text)]


def test_smallest_containing_bubble_wins():
    """Of two bubbles around one text, the tighter one gives the layout."""
    pairs = pair_text_with_bubbles(
        [
            Detection("bubble", Box(0, 0, 600, 600), 0.9),
            Detection("bubble", Box(100, 100, 300, 400), 0.8),
            Detection("bubble_text", Box(150, 150, 250, 350), 0.9),
        ]
    )
    assert pairs == [(Box(150, 150, 250, 350), Box(120, 130, 280, 370))]


def test_duplicate_text_boxes_are_merged():
    """Boxes overlapping more than 0.7 keep only the higher score."""
    pairs = pair_text_with_bubbles(
        [
            Detection("free_text", Box(0, 0, 100, 100), 0.5),
            Detection("bubble_text", Box(20, 0, 120, 100), 0.9),
            Detection("free_text", Box(90, 0, 190, 100), 0.6),
        ]
    )
    assert [text for text, _ in pairs] == [Box(20, 0, 120, 100), Box(90, 0, 190, 100)]


def test_two_texts_in_one_bubble_keep_their_own_boxes():
    """Sharing a layout box would draw the two translations on top of each other."""
    first, second = Box(130, 130, 180, 300), Box(220, 130, 270, 300)
    pairs = pair_text_with_bubbles(
        [
            Detection("bubble", Box(100, 100, 300, 400), 0.9),
            Detection("bubble_text", first, 0.9),
            Detection("bubble_text", second, 0.8),
        ]
    )
    assert pairs == [(first, first), (second, second)]


def test_inset_bubble_overlapping_other_text_is_not_used():
    """Text partly inside the bubble would be drawn over, so the contained text stays put."""
    inside, partly = Box(130, 130, 200, 350), Box(250, 150, 350, 350)
    pairs = pair_text_with_bubbles(
        [
            Detection("bubble", Box(100, 100, 300, 400), 0.9),
            Detection("bubble_text", inside, 0.9),
            Detection("free_text", partly, 0.8),
        ]
    )
    assert pairs == [(inside, inside), (partly, partly)]


class _FakeDetector:
    """Returns the detections set on the class."""

    detections: ClassVar[list[Detection]] = []

    def __init__(self, store, size, providers):
        """Keep the settings."""
        self.settings = (size, providers)

    def session_providers(self):
        """One session."""
        return [["detector"]]

    def detect(self, image):
        """Return the fixed detections."""
        return self.detections


class _FakeOcr:
    """Names each crop by its size and reads a 5-pixel-wide crop as nothing."""

    def __init__(self, store, providers):
        """Keep the providers."""
        self.providers = providers

    def session_providers(self):
        """Two sessions."""
        return [["encoder"], ["decoder"]]

    def recognize(self, crops):
        """Return one reading per crop."""
        assert all(crop.size for crop in crops)
        return [
            ("" if crop.shape[1] == 5 else f"{crop.shape[1]}x{crop.shape[0]}", 0.5)
            for crop in crops
        ]


@pytest.fixture
def fake_models(monkeypatch):
    """Replace both models."""
    monkeypatch.setattr(manga, "BubbleDetector", _FakeDetector)
    monkeypatch.setattr(manga, "MangaOcr", _FakeOcr)


def test_session_providers_covers_both_models(fake_models):
    """The detector's session and the recognizer's two are listed."""
    reader = MangaReader(None)
    assert reader.session_providers() == [["detector"], ["encoder"], ["decoder"]]


def test_reader_crops_drops_empty_and_orders_blocks(fake_models, monkeypatch):
    """Blocks run top to bottom then right to left, without empty crops or readings."""
    boxes = [
        Box(0, 50, 10, 60),
        Box(0, 0, 20, 10),
        Box(60, 0, 90, 10),
        Box(40, 70, 45, 80),
        Box(200, 0, 300, 10),
    ]
    monkeypatch.setattr(
        _FakeDetector, "detections", [Detection("free_text", box, 0.9) for box in boxes]
    )
    reader = MangaReader(None, "small", ["CPUExecutionProvider"])
    blocks = reader.read(np.zeros((100, 100, 3), np.uint8))
    assert [(b.source_text, b.text_box) for b in blocks] == [
        ("30x10", Box(60, 0, 90, 10)),
        ("20x10", Box(0, 0, 20, 10)),
        ("10x10", Box(0, 50, 10, 60)),
    ]
    assert all(b.confidence == 0.5 and b.status is BlockStatus.PENDING for b in blocks)
    assert reader._detector.settings == ("small", ["CPUExecutionProvider"])
    assert reader._ocr.providers == ["CPUExecutionProvider"]


@pytest.fixture(scope="module")
def reader() -> MangaReader:
    """The default reader with the real models."""
    return MangaReader(ModelStore(allow_download=False))


@pytest.mark.models
def test_reads_vertical_fixture(reader):
    """Both vertical columns are read, the right one first."""
    with Image.open(FIXTURE) as image:
        pixels = np.array(image.convert("RGB"))
    text = "".join(b.source_text for b in reader.read(pixels))
    assert "もう遅い" in text and "逃げろ" in text
    assert text.index("もう遅い") < text.index("逃げろ")


@pytest.mark.models
def test_blank_page_returns_no_blocks(reader):
    """A page without text is not an error."""
    assert reader.read(np.full((1000, 700, 3), 255, np.uint8)) == []


@pytest.mark.models
def test_reading_prints_nothing(capfd):
    """Neither loading nor reading writes recognized text or chatter."""
    with Image.open(FIXTURE) as image:
        pixels = np.array(image.convert("RGB"))
    MangaReader(ModelStore(allow_download=False)).read(pixels)
    assert capfd.readouterr() == ("", "")
