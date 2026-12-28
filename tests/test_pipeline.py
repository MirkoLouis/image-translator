"""Tests for the pipeline."""

import logging
import re
import socket
import weakref
from pathlib import Path

import numpy as np
import pytest

from image_translator.blocks import BlockStatus, Box, ImageType, TextBlock
from image_translator.image_loading import load_image_file
from image_translator.model_store import ModelError, ModelStore
from image_translator.options import (
    READERS_BY_TYPE,
    Device,
    PipelineOptions,
    ReaderModel,
    TranslatorModel,
)
from image_translator.overlay import render_overlay
from image_translator.pipeline import (
    Pipeline,
    PipelineCancelled,
    contains_japanese,
    create_default_pipeline,
)

FIXTURES = Path(__file__).parent / "fixtures"
SECRET_SOURCE = "秘密の文章"
SECRET_ENGLISH = "classified sentence"
SCREENSHOT = PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V4)


def block(text: str = "こんにちは", confidence: float = 0.9, top: int = 10) -> TextBlock:
    """An unprocessed block as a reader returns it."""
    box = Box(10, top, 190, top + 30)
    return TextBlock(box, box, text, confidence)


def image() -> np.ndarray:
    """A small white image."""
    return np.full((100, 200, 3), 255, np.uint8)


class FakeReader:
    """Returns the scripted blocks and counts its calls."""

    def __init__(self, blocks):
        """Keep the blocks to return."""
        self.blocks = blocks
        self.calls = 0

    def read(self, pixels):
        """Return the blocks, or raise the scripted error."""
        self.calls += 1
        if isinstance(self.blocks, Exception):
            raise self.blocks
        return list(self.blocks)


class FakeTranslator:
    """Translates by script and records what it was asked."""

    def __init__(self, replies=None, error=None):
        """Keep the replies by source text, or the error to raise."""
        self.replies = replies or {}
        self.error = error
        self.requests = []

    def translate(self, texts):
        """Return the replies, defaulting to a fixed word."""
        self.requests.append(list(texts))
        if self.error:
            raise self.error
        return [self.replies.get(text, "hello") for text in texts]


class Fakes:
    """A pipeline over fake factories that records every load."""

    def __init__(self, blocks=None, translator=None):
        """Prepare the pipeline."""
        self.reader = FakeReader([block()] if blocks is None else blocks)
        self.translator = translator or FakeTranslator()
        self.loads = []
        self.pipeline = Pipeline(self._create_reader, self._create_translator)

    def _create_reader(self, model, device):
        """Record the load and return the fake reader."""
        self.loads.append((model, device))
        return self.reader

    def _create_translator(self, model):
        """Record the load and return the fake translator."""
        self.loads.append(model)
        return self.translator


def test_translated_blocks_carry_their_english():
    """A confident Japanese block is translated and counted."""
    fakes = Fakes()
    result = fakes.pipeline.run(image(), SCREENSHOT)
    (only,) = result.blocks
    assert (only.status, only.translation) == (BlockStatus.TRANSLATED, "hello")
    assert (result.translated_count, result.skipped_count) == (1, 0)
    assert result.elapsed_seconds > 0
    assert fakes.loads == [(ReaderModel.V4, Device.CPU), TranslatorModel.OPUS]


def test_low_confidence_blocks_are_not_translated():
    """0.59 is skipped as LOW_CONFIDENCE and 0.60 is translated."""
    fakes = Fakes([block("低い", 0.59), block("高い", 0.60, top=50)])
    result = fakes.pipeline.run(image(), SCREENSHOT)
    assert [b.status for b in result.blocks] == [
        BlockStatus.LOW_CONFIDENCE,
        BlockStatus.TRANSLATED,
    ]
    assert fakes.translator.requests == [["高い"]]
    assert (result.translated_count, result.skipped_count) == (1, 1)


@pytest.mark.parametrize("confidence", [0.1, 0.9])
@pytest.mark.parametrize("text", ["HP 120", "OK", "!?", "12:30"])
def test_text_without_japanese_is_left_alone(text, confidence):
    """It is NOT_JAPANESE at any confidence, never sent on and not counted as skipped."""
    fakes = Fakes([block(text, confidence)])
    result = fakes.pipeline.run(image(), SCREENSHOT)
    assert result.blocks[0].status is BlockStatus.NOT_JAPANESE
    assert result.blocks[0].translation == ""
    assert fakes.translator.requests == []
    assert result.skipped_count == 0


@pytest.mark.parametrize(
    "text", ["あ", "ア", "ゝ", "漢", "㐀", "々", "ｱ", "ｯ", "HP回復", "ㇰ", "ラー"]
)
def test_japanese_characters_are_recognized(text):
    """Hiragana, katakana of either width and kanji count."""
    assert contains_japanese(text)


@pytest.mark.parametrize("text", ["", "ー", "ーー！", "ｰ", "・", "。、", "ﾞﾟ", "ＨＰ１２０", "゛"])
def test_marks_and_punctuation_alone_are_not_japanese(text):
    """A long vowel mark, punctuation or full-width Latin text does not count."""
    assert not contains_japanese(text)


@pytest.mark.parametrize("reply", [None, "", "  "])
def test_failed_translation_marks_only_that_block(reply):
    """The other blocks keep their translations."""
    translator = FakeTranslator({"二": reply})
    fakes = Fakes([block("一"), block("二", top=40), block("三", top=70)], translator)
    result = fakes.pipeline.run(image(), SCREENSHOT)
    assert [b.status for b in result.blocks] == [
        BlockStatus.TRANSLATED,
        BlockStatus.FAILED,
        BlockStatus.TRANSLATED,
    ]
    assert result.blocks[1].translation == ""
    assert (result.translated_count, result.skipped_count) == (2, 1)


@pytest.mark.parametrize(
    "translator",
    [FakeTranslator(error=RuntimeError("broke")), FakeTranslator({"一": "a"}, None)],
    ids=["raises", "wrong count"],
)
def test_translator_exception_marks_blocks_failed(translator, monkeypatch):
    """Every candidate fails; blocks that were never sent keep their status."""
    if translator.error is None:
        monkeypatch.setattr(translator, "translate", lambda texts: ["only one"])
    fakes = Fakes([block("一"), block("二", top=40), block("OK", top=70)], translator)
    result = fakes.pipeline.run(image(), SCREENSHOT)
    assert [b.status for b in result.blocks] == [
        BlockStatus.FAILED,
        BlockStatus.FAILED,
        BlockStatus.NOT_JAPANESE,
    ]


def test_no_text_returns_empty_result():
    """The translator is neither loaded nor called."""
    fakes = Fakes([])
    result = fakes.pipeline.run(image(), SCREENSHOT)
    assert result.blocks == [] and result.translated_count == 0
    assert fakes.loads == [(ReaderModel.V4, Device.CPU)]
    assert fakes.translator.requests == []


def test_models_load_once_across_runs():
    """A second image reuses both loaded models."""
    fakes = Fakes()
    fakes.pipeline.run(image(), SCREENSHOT)
    fakes.pipeline.run(image(), SCREENSHOT)
    assert fakes.loads == [(ReaderModel.V4, Device.CPU), TranslatorModel.OPUS]
    assert fakes.reader.calls == 2


def test_changing_translator_reuses_the_reading():
    """The reader is called once for two runs on the same array."""
    fakes = Fakes()
    pixels = image()
    fakes.pipeline.run(pixels, SCREENSHOT)
    other = PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V4, TranslatorModel.LFM2)
    result = fakes.pipeline.run(pixels, other)
    assert fakes.reader.calls == 1
    assert fakes.loads[-1] is TranslatorModel.LFM2
    assert result.translated_count == 1


@pytest.mark.parametrize(
    "second",
    [
        PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V5),
        PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V4, device=Device.GPU),
        PipelineOptions(ImageType.MANGA, ReaderModel.MANGA_LARGE),
        None,
    ],
    ids=["reader", "device", "type", "image"],
)
def test_changing_image_or_reader_reads_again(second):
    """A same-sized but different array is read again too."""
    fakes = Fakes()
    pixels = image()
    fakes.pipeline.run(pixels, SCREENSHOT)
    if second is None:
        fakes.pipeline.run(pixels.copy(), SCREENSHOT)
    else:
        fakes.pipeline.run(pixels, second)
    assert fakes.reader.calls == 2


@pytest.mark.parametrize("kind", ["reader", "translator"])
def test_only_current_models_stay_loaded(kind):
    """The old model is released, and closed if it can be, before the new one loads."""
    events = []
    released = []

    class Closable(FakeReader, FakeTranslator):
        """Serves as either model and records being closed."""

        def __init__(self):
            """Behave like both fakes."""
            FakeReader.__init__(self, [block()])
            FakeTranslator.__init__(self)

        def close(self):
            """Record the close."""
            events.append("close")

    def create(*choice):
        """Note whether every earlier model is gone, then build one."""
        events.append(all(reference() is None for reference in released))
        model = Closable()
        released.append(weakref.ref(model))
        return model

    fakes = Fakes()
    if kind == "reader":
        pipeline = Pipeline(create, lambda model: fakes.translator)
        second = PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V5)
    else:
        pipeline = Pipeline(lambda model, device: fakes.reader, create)
        second = PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V4, TranslatorModel.LFM2)
    pipeline.run(image(), SCREENSHOT)
    pipeline.run(image(), second)
    assert events == [True, "close", True]


@pytest.mark.parametrize("stage", ["create_reader", "read", "create_translator"])
def test_failed_load_does_not_poison_the_next_run(stage):
    """The error reaches the caller and the same pipeline then works."""
    fakes = Fakes()
    failures = [ModelError("missing")]

    def fail_once(name, function):
        """Raise on the first call of the chosen stage."""

        def call(*arguments):
            if name == stage and failures:
                raise failures.pop()
            return function(*arguments)

        return call

    fakes.reader.read = fail_once("read", fakes.reader.read)
    pipeline = Pipeline(
        fail_once("create_reader", fakes._create_reader),
        fail_once("create_translator", fakes._create_translator),
    )
    pixels = image()
    with pytest.raises(ModelError, match="missing"):
        pipeline.run(pixels, SCREENSHOT)
    assert pipeline.run(pixels, SCREENSHOT).translated_count == 1


@pytest.mark.parametrize("checks_before_cancel", [0, 1, 2, 3, 4])
def test_cancelled_run_stops_before_translation(checks_before_cancel):
    """Cancelling between any two stages stops there, and the next run works."""
    fakes = Fakes()
    pixels = image()
    checks = iter([False] * checks_before_cancel)
    with pytest.raises(PipelineCancelled):
        fakes.pipeline.run(pixels, SCREENSHOT, lambda: next(checks, True))
    translated_before_cancel = len(fakes.translator.requests)
    assert translated_before_cancel == (1 if checks_before_cancel == 4 else 0)
    assert fakes.pipeline.run(pixels, SCREENSHOT).translated_count == 1
    assert fakes.reader.calls == 1


def test_every_stage_is_logged_with_its_time(caplog):
    """One INFO line per stage with seconds, and one DEBUG line per block."""
    fakes = Fakes([block(), block("OK", top=50)])
    with caplog.at_level(logging.DEBUG, logger="image_translator"):
        fakes.pipeline.run(image(), SCREENSHOT)
    stages = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    for start in (
        "Loaded reader",
        "Read 2 blocks",
        "Loaded translator",
        "Translated 1 of 1",
        "Run",
    ):
        line = next(line for line in stages if line.startswith(start) and " s" in line)
        assert re.search(r"\d+\.\d\d s", line)
    details = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert (
        "Block 1: box 10,10 to 190,40, confidence 0.90, 5 characters, translated, "
        "5 characters of English"
    ) in details
    assert "Block 2: box 10,50 to 190,80, confidence 0.90, 2 characters, not japanese" in details


def test_reused_reading_is_logged(caplog):
    """The log says why no reading time appears."""
    fakes = Fakes()
    pixels = image()
    fakes.pipeline.run(pixels, SCREENSHOT)
    with caplog.at_level(logging.DEBUG, logger="image_translator"):
        fakes.pipeline.run(pixels, SCREENSHOT)
    assert "Reused the previous reading: 1 blocks." in caplog.messages


def test_log_never_contains_text(qapp, caplog):
    """Neither text appears, even when errors quote both."""
    error = RuntimeError(f"could not handle {SECRET_SOURCE} as {SECRET_ENGLISH}")
    translator = FakeTranslator({SECRET_SOURCE: SECRET_ENGLISH})
    fakes = Fakes([block(SECRET_SOURCE)], translator)
    with caplog.at_level(logging.DEBUG):
        result = fakes.pipeline.run(image(), SCREENSHOT)
        render_overlay(image(), result.blocks)
        translator.error = error
        failed = fakes.pipeline.run(image(), SCREENSHOT)
        fakes.reader.blocks = error
        with pytest.raises(RuntimeError):
            fakes.pipeline.run(image(), SCREENSHOT)
    assert failed.blocks[0].status is BlockStatus.FAILED
    assert caplog.text.count("RuntimeError at ") == 2
    assert SECRET_SOURCE not in caplog.text and SECRET_ENGLISH not in caplog.text


def test_cancellation_is_logged(caplog):
    """A cancelled run does not look like a failure."""
    log_level = caplog.at_level(logging.DEBUG, logger="image_translator")
    with log_level, pytest.raises(PipelineCancelled):
        Fakes().pipeline.run(image(), SCREENSHOT, lambda: True)
    assert any(message.startswith("Run cancelled") for message in caplog.messages)
    assert not any("failed" in message for message in caplog.messages)


def test_default_gpu_reader_is_not_available_yet(tmp_path):
    """Until GPU support lands the choice gives a clear error."""
    pipeline = create_default_pipeline(ModelStore(tmp_path, allow_download=False))
    options = PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V4, device=Device.GPU)
    with pytest.raises(ModelError, match="The GPU option is not available yet."):
        pipeline.run(image(), options)


@pytest.mark.models
@pytest.mark.parametrize(
    ("image_type", "name"),
    [(ImageType.SCREENSHOT, "screenshot_two_lines.png"), (ImageType.MANGA, "manga_vertical.png")],
)
def test_fixture_runs_end_to_end_without_network(qapp, caplog, monkeypatch, image_type, name):
    """With sockets blocked a fixture is translated and drawn, and no text is logged."""

    def refuse(*arguments, **options):
        """Fail on any attempt to reach the network."""
        raise AssertionError("network access")

    for attribute in ("socket", "create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, attribute, refuse)
    pipeline = create_default_pipeline(ModelStore(allow_download=False))
    pixels = load_image_file(FIXTURES / name)
    options = PipelineOptions(image_type, READERS_BY_TYPE[image_type][0])
    with caplog.at_level(logging.DEBUG, logger="image_translator"):
        result = pipeline.run(pixels, options)
        rendered = render_overlay(pixels, result.blocks)
    assert result.translated_count >= 1
    assert not np.array_equal(rendered, pixels)
    for found in result.blocks:
        assert found.source_text not in caplog.text
        assert not found.translation or found.translation not in caplog.text
