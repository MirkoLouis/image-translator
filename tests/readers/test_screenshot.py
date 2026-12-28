"""Tests for the screenshot reader."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from rapidocr.utils.typings import ModelType, OCRVersion

from image_translator import model_catalog
from image_translator.blocks import Box
from image_translator.model_store import ModelStore
from image_translator.readers import screenshot
from image_translator.readers.grouping import TextLine
from image_translator.readers.screenshot import ScreenshotReader

FIXTURE = Path(__file__).parents[1] / "fixtures" / "screenshot_two_lines.png"


class _FakeStore:
    """Answers ensure with the catalog name and records nothing on disk."""

    def ensure(self, file):
        """Return a made-up path for the file."""
        return Path("/models") / file.name


class _FakeEngine:
    """Stands in for RapidOCR, keeping its settings and last input."""

    def __init__(self, params):
        """Remember the settings."""
        self.params = params
        self.loads = []
        self.image = None

    def _load_det_model(self):
        """Record that the detector was loaded."""
        self.loads.append("det")

    def _load_rec_model(self):
        """Record that the recognizer was loaded."""
        self.loads.append("rec")

    def __call__(self, image):
        """Keep the image and find nothing."""
        self.image = image
        return type("Result", (), {"boxes": None, "txts": None, "scores": None})()


@pytest.fixture
def engines(monkeypatch):
    """Replace RapidOCR and collect every engine created."""
    created = []

    def build(params):
        """Create and remember a fake engine."""
        created.append(_FakeEngine(params))
        return created[-1]

    monkeypatch.setattr(screenshot, "RapidOCR", build)
    return created


@pytest.mark.parametrize(
    ("recognizer", "version", "language", "model_type", "file"),
    [
        ("v4", OCRVersion.PPOCRV4, "japan", ModelType.MOBILE, model_catalog.OCR_REC_V4),
        ("v5", OCRVersion.PPOCRV5, "ch", ModelType.MOBILE, model_catalog.OCR_REC_V5),
        ("v6", OCRVersion.PPOCRV6, "japan", ModelType.SMALL, model_catalog.OCR_REC_V6),
    ],
)
def test_engine_settings(engines, recognizer, version, language, model_type, file):
    """Each recognizer gets its own settings and explicit model paths."""
    ScreenshotReader(_FakeStore(), recognizer)
    (engine,) = engines
    assert engine.loads == ["det", "rec"]
    assert engine.params == {
        "Global.use_cls": False,
        "Global.text_score": 0.0,
        "Global.log_level": "error",
        "EngineConfig.onnxruntime.intra_op_num_threads": 6,
        "EngineConfig.onnxruntime.use_cuda": False,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_type": ModelType.SMALL,
        "Det.model_path": f"/models/{model_catalog.OCR_DET_V6.name}",
        "Rec.ocr_version": version,
        "Rec.lang_type": language,
        "Rec.model_type": model_type,
        "Rec.model_path": f"/models/{file.name}",
    }


def test_default_recognizer_is_v4(engines):
    """Without a choice the Japanese v4 recognizer is used."""
    ScreenshotReader(_FakeStore())
    assert engines[0].params["Rec.ocr_version"] is OCRVersion.PPOCRV4


@pytest.mark.parametrize(
    ("providers", "use_cuda"),
    [
        (None, False),
        (["CPUExecutionProvider"], False),
        (["CUDAExecutionProvider", "CPUExecutionProvider"], True),
    ],
)
def test_providers_select_cuda(engines, providers, use_cuda):
    """CUDA is requested only when its provider is listed."""
    ScreenshotReader(_FakeStore(), providers=providers)
    assert engines[0].params["EngineConfig.onnxruntime.use_cuda"] is use_cuda


def test_session_providers_lists_detector_and_recognizer(engines):
    """Both of RapidOCR's sessions are reported."""
    reader = ScreenshotReader(_FakeStore())
    for name, provider in (("text_det", "a"), ("text_rec", "b")):
        session = SimpleNamespace(get_providers=lambda provider=provider: [provider])
        setattr(engines[0], name, SimpleNamespace(session=SimpleNamespace(session=session)))
    assert reader.session_providers() == [["a"], ["b"]]


def test_engine_receives_bgr_once_loaded(engines):
    """The RGB image is reversed for RapidOCR and the engine is reused."""
    reader = ScreenshotReader(_FakeStore())
    image = np.zeros((4, 4, 3), np.uint8)
    image[..., 0] = 200
    assert reader.read(image) == []
    assert reader.read(image) == []
    (engine,) = engines
    assert engine.image[0, 0].tolist() == [0, 0, 200]


@pytest.mark.parametrize(
    ("shape", "padded"),
    [
        ((40, 5000), (80, 5000)),
        ((5000, 40), (5000, 80)),
        ((100, 20000), (320, 20000)),
        ((40, 2000), (40, 2000)),
        ((10, 2000), (10, 2000)),
        ((80, 5000), (80, 5000)),
    ],
)
def test_thin_images_are_padded_to_survive_the_shrink(engines, shape, padded):
    """The short side is padded on the far edge, only as far as the engine's shrink needs."""
    image = np.zeros((*shape, 3), np.uint8)
    image[-1, :, 1] = 90
    image[:, -1, 2] = 70
    ScreenshotReader(_FakeStore()).read(image)
    passed = engines[0].image[:, :, ::-1]
    assert passed.shape == (*padded, 3)
    height, width = shape
    assert np.array_equal(passed[:height, :width], image)
    assert (passed[height:, :width] == image[-1:, :]).all()
    assert (passed[:height, width:] == image[:, -1:]).all()


def test_boxes_are_clamped_to_the_size_before_padding(engines, monkeypatch):
    """A box reaching into the padding is cut back to the real image."""
    polygons = np.array([[[10, 5], [200, 5], [200, 70], [10, 70]]], dtype=float)
    found = SimpleNamespace(boxes=polygons, txts=("一",), scores=(0.9,))
    monkeypatch.setattr(_FakeEngine, "__call__", lambda self, image: found)
    (block,) = ScreenshotReader(_FakeStore()).read(np.zeros((40, 5000, 3), np.uint8))
    assert block.text_box == Box(10, 5, 200, 40)


def test_max_detection_side_limits_the_detector(engines):
    """A set limit shrinks large images for the detector; nothing else changes."""
    ScreenshotReader(_FakeStore())
    ScreenshotReader(_FakeStore(), max_detection_side=1280)
    default, limited = (engine.params for engine in engines)
    assert limited == {**default, "Det.limit_type": "max", "Det.limit_side_len": 1280}
    assert "Det.limit_type" not in default


def test_polygons_become_enclosing_clamped_boxes():
    """Corners are rounded outward and limited to the image."""
    polygons = np.array(
        [
            [[10.6, 20.2], [50.1, 18.7], [50.9, 40.3], [11.0, 41.8]],
            [[-3.5, -1.0], [120.0, 0.0], [120.0, 90.0], [-2.0, 90.0]],
        ]
    )
    lines = screenshot._to_lines(polygons, ("一", "二"), (0.9, 0.5), width=100, height=80)
    assert lines == [
        TextLine(Box(10, 18, 51, 42), "一", 0.9),
        TextLine(Box(0, 0, 100, 80), "二", 0.5),
    ]


def test_blank_text_and_empty_boxes_are_skipped():
    """Whitespace readings and boxes outside the image give no line."""
    inside = [[1, 1], [9, 1], [9, 9], [1, 9]]
    outside = [[200, 1], [300, 1], [300, 9], [200, 9]]
    polygons = np.array([inside, inside, outside], dtype=float)
    lines = screenshot._to_lines(polygons, ("", " \u3000", "外"), (0.9, 0.9, 0.9), 100, 80)
    assert lines == []


def _fixture_image() -> np.ndarray:
    """The committed two-line screenshot as RGB."""
    with Image.open(FIXTURE) as image:
        return np.array(image.convert("RGB"))


@pytest.fixture(scope="module")
def reader() -> ScreenshotReader:
    """The default reader with the real models."""
    return ScreenshotReader(ModelStore(allow_download=False))


@pytest.mark.models
def test_reads_fixture(reader):
    """Both lines are read into one paragraph."""
    (block,) = reader.read(_fixture_image())
    assert "見つかりません" in block.source_text and "やり直してください" in block.source_text


@pytest.mark.models
@pytest.mark.parametrize("recognizer", ["v5", "v6"])
def test_other_recognizers_read_fixture(recognizer):
    """The other recognizers run too; v6 may read り as リ, so those are not asserted."""
    reader = ScreenshotReader(ModelStore(allow_download=False), recognizer)
    (block,) = reader.read(_fixture_image())
    assert "セーブデータ" in block.source_text and "直してください" in block.source_text


@pytest.mark.models
def test_blank_image_returns_no_blocks(reader):
    """A page without text is not an error."""
    assert reader.read(np.full((200, 300, 3), 255, np.uint8)) == []


@pytest.mark.models
@pytest.mark.parametrize("shape", [(40, 5000), (5000, 40), (100, 20000)])
def test_very_thin_blank_image_returns_no_blocks(reader, shape):
    """Strips whose short side the engine would shrink to nothing still read."""
    assert reader.read(np.full((*shape, 3), 255, np.uint8)) == []


@pytest.mark.models
def test_limited_detector_reads_fixture():
    """The faster setting reads both lines; it drops the last full stop, so that is not asserted."""
    reader = ScreenshotReader(ModelStore(allow_download=False), max_detection_side=1280)
    text = "".join(block.source_text for block in reader.read(_fixture_image()))
    assert "見つかりません" in text and "直してください" in text
    assert reader._engine.text_det.limit_type == "max"
    assert reader._engine.text_det.limit_side_len == 1280


@pytest.mark.models
def test_reading_prints_nothing(capfd):
    """Neither loading nor reading writes recognized text or chatter."""
    reader = ScreenshotReader(ModelStore(allow_download=False))
    reader.read(_fixture_image())
    reader.read(np.full((200, 300, 3), 255, np.uint8))
    assert capfd.readouterr() == ("", "")
