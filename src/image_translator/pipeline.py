"""Run reading and translation in order, keeping the chosen models loaded."""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from image_translator.blocks import BlockStatus, ImageType, TextBlock
from image_translator.log import describe_error, get_logger
from image_translator.model_store import ModelError, ModelStore
from image_translator.options import (
    FAST_DETECTION_SIDE,
    Device,
    PipelineOptions,
    ReaderModel,
    TranslatorModel,
)
from image_translator.readers.base import Reader
from image_translator.translators.base import Translator

MIN_CONFIDENCE = 0.60

# Hiragana, katakana of both widths and kanji. Marks such as the long vowel mark are left
# out, because they also appear alone as decoration.
_JAPANESE = re.compile(
    "[\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fd-\u30ff\u31f0-\u31ff"
    "\uff66-\uff6f\uff71-\uff9d\u3005\u3400-\u4dbf\u4e00-\u9fff]"
)

_logger = get_logger(__name__)


class PipelineCancelled(Exception):
    """The caller no longer wants the result."""


@dataclass(frozen=True)
class PipelineResult:
    """Every block found in an image, with its outcome."""

    blocks: list[TextBlock]
    elapsed_seconds: float

    @property
    def translated_count(self) -> int:
        """Blocks that have English."""
        return sum(block.status is BlockStatus.TRANSLATED for block in self.blocks)

    @property
    def skipped_count(self) -> int:
        """Japanese blocks left without English."""
        skipped = (BlockStatus.LOW_CONFIDENCE, BlockStatus.FAILED)
        return sum(block.status in skipped for block in self.blocks)


@dataclass(frozen=True)
class _Reading:
    """The blocks read last, and everything that would make them stale."""

    image: np.ndarray
    image_type: ImageType
    reader: ReaderModel
    device: Device
    blocks: tuple[TextBlock, ...]

    def matches(self, image: np.ndarray, options: PipelineOptions) -> bool:
        """Whether these blocks are what reading again would give."""
        read_with = (self.image_type, self.reader, self.device)
        asked_for = (options.image_type, options.reader, options.device)
        return self.image is image and read_with == asked_for


class Pipeline:
    """Reads and translates images with one reader and one translator loaded at a time.

    Not safe to run from two threads at once. The last reading is reused while the same
    array object comes back, so callers must not change an array they have passed in.
    """

    def __init__(
        self,
        create_reader: Callable[[ReaderModel, Device], Reader],
        create_translator: Callable[[TranslatorModel], Translator],
    ) -> None:
        """Keep the factories; nothing is loaded before it is needed."""
        self._create_reader = create_reader
        self._create_translator = create_translator
        self._reader: Reader | None = None
        self._reader_choice: tuple[ReaderModel, Device] | None = None
        self._translator: Translator | None = None
        self._translator_choice: TranslatorModel | None = None
        self._reading: _Reading | None = None

    def run(
        self,
        image: np.ndarray,
        options: PipelineOptions,
        is_cancelled: Callable[[], bool] = lambda: False,
    ) -> PipelineResult:
        """Return the image's blocks, translated where possible."""
        start = time.perf_counter()
        _logger.debug(
            "Run started: %dx%d image, type %s, reader %s, translator %s, device %s.",
            image.shape[1],
            image.shape[0],
            options.image_type,
            options.reader.label,
            options.translator.label,
            options.device.label,
        )

        def check() -> None:
            """Stop between stages if the result is no longer wanted."""
            if is_cancelled():
                raise PipelineCancelled

        try:
            blocks = self._read(image, options, check)
            blocks = self._translate(blocks, options.translator, check)
        except PipelineCancelled:
            _logger.info("Run cancelled after %.2f s.", time.perf_counter() - start)
            raise
        except Exception as error:
            _logger.error(
                "Run failed after %.2f s: %s", time.perf_counter() - start, describe_error(error)
            )
            raise
        for number, block in enumerate(blocks, 1):
            _log_block(number, block)
        result = PipelineResult(blocks, time.perf_counter() - start)
        _logger.info("Run finished in %.2f s.", result.elapsed_seconds)
        return result

    def _read(
        self, image: np.ndarray, options: PipelineOptions, check: Callable[[], None]
    ) -> list[TextBlock]:
        """Return the unprocessed blocks, from the last reading if nothing changed."""
        check()
        if self._reading is not None and self._reading.matches(image, options):
            _logger.info("Reused the previous reading: %d blocks.", len(self._reading.blocks))
            check()
            return list(self._reading.blocks)
        # Dropped before loading, so the old image does not stay in memory meanwhile.
        self._reading = None
        reader = self._load_reader(options.reader, options.device)
        check()
        start = time.perf_counter()
        blocks = tuple(reader.read(image))
        _logger.info("Read %d blocks in %.2f s.", len(blocks), time.perf_counter() - start)
        self._reading = _Reading(image, options.image_type, options.reader, options.device, blocks)
        check()
        return list(blocks)

    def _translate(
        self, blocks: list[TextBlock], choice: TranslatorModel, check: Callable[[], None]
    ) -> list[TextBlock]:
        """Give every block its status, translating the confident Japanese ones."""
        blocks = [replace(block, status=_initial_status(block)) for block in blocks]
        wanted = [i for i, block in enumerate(blocks) if block.status is BlockStatus.PENDING]
        if not wanted:
            _logger.info("Nothing to translate.")
            return blocks
        translator = self._load_translator(choice)
        check()
        start = time.perf_counter()
        translations = _translations(translator, [blocks[i].source_text for i in wanted])
        for i, english in zip(wanted, translations, strict=True):
            blocks[i] = _with_translation(blocks[i], english)
        _logger.info(
            "Translated %d of %d blocks in %.2f s.",
            sum(blocks[i].status is BlockStatus.TRANSLATED for i in wanted),
            len(wanted),
            time.perf_counter() - start,
        )
        check()
        return blocks

    def _load_reader(self, model: ReaderModel, device: Device) -> Reader:
        """Return the chosen reader, releasing any other one first."""
        if self._reader is not None and self._reader_choice == (model, device):
            return self._reader
        _release(self._reader)
        self._reader = None
        start = time.perf_counter()
        self._reader = self._create_reader(model, device)
        self._reader_choice = (model, device)
        _logger.info(
            "Loaded reader %s on %s in %.2f s.",
            model.label,
            device.label,
            time.perf_counter() - start,
        )
        return self._reader

    def _load_translator(self, model: TranslatorModel) -> Translator:
        """Return the chosen translator, releasing any other one first."""
        if self._translator is not None and self._translator_choice == model:
            return self._translator
        _release(self._translator)
        self._translator = None
        start = time.perf_counter()
        self._translator = self._create_translator(model)
        self._translator_choice = model
        _logger.info("Loaded translator %s in %.2f s.", model.label, time.perf_counter() - start)
        return self._translator


def contains_japanese(text: str) -> bool:
    """Whether the text has at least one hiragana, katakana or kanji character."""
    return _JAPANESE.search(text) is not None


def create_default_pipeline(store: ModelStore) -> Pipeline:
    """A pipeline over the real models in a store."""
    return Pipeline(partial(_create_reader, store), partial(_create_translator, store))


def _create_reader(store: ModelStore, model: ReaderModel, device: Device) -> Reader:
    """Load the reader that a choice stands for."""
    if device is Device.GPU:
        raise ModelError("The GPU option is not available yet.")
    # Imported on first use, as these libraries are slow to load.
    if model in (ReaderModel.MANGA_LARGE, ReaderModel.MANGA_SMALL):
        from image_translator.readers.manga import MangaReader

        return MangaReader(store, "large" if model is ReaderModel.MANGA_LARGE else "small")
    from image_translator.readers.screenshot import ScreenshotReader

    if model is ReaderModel.V4_FAST:
        return ScreenshotReader(store, "v4", max_detection_side=FAST_DETECTION_SIDE)
    return ScreenshotReader(store, model.value)


def _create_translator(store: ModelStore, model: TranslatorModel) -> Translator:
    """Load the translator that a choice stands for."""
    if model is TranslatorModel.LFM2:
        from image_translator.translators.lfm2 import Lfm2Translator

        return Lfm2Translator(store)
    from image_translator.translators.opus import OpusTranslator

    return OpusTranslator(store)


def _release(model: object) -> None:
    """Close a model that holds memory Python does not manage, if it offers that."""
    close = getattr(model, "close", None)
    if callable(close):
        close()


def _initial_status(block: TextBlock) -> BlockStatus:
    """Decide whether a block is worth translating."""
    if not contains_japanese(block.source_text):
        return BlockStatus.NOT_JAPANESE
    if block.confidence < MIN_CONFIDENCE:
        return BlockStatus.LOW_CONFIDENCE
    return BlockStatus.PENDING


def _translations(translator: Translator, texts: list[str]) -> list[str | None]:
    """One result per text; a translator that breaks fails them all."""
    try:
        translations = translator.translate(texts)
    # One bad batch must not lose the reading; the blocks are outlined instead.
    except Exception as error:  # noqa: BLE001
        _logger.error("Translation failed: %s", describe_error(error))
        return [None] * len(texts)
    if len(translations) != len(texts):
        _logger.error("Translation failed: %d results for %d texts.", len(translations), len(texts))
        return [None] * len(texts)
    return translations


def _with_translation(block: TextBlock, english: str | None) -> TextBlock:
    """Record a translation, or that there is none."""
    if not english or not english.strip():
        return replace(block, status=BlockStatus.FAILED)
    return replace(block, translation=english, status=BlockStatus.TRANSLATED)


def _log_block(number: int, block: TextBlock) -> None:
    """Describe one block by position and lengths, never by its text."""
    box = block.text_box
    translated = ""
    if block.translation:
        translated = f", {len(block.translation)} characters of English"
    _logger.debug(
        "Block %d: box %d,%d to %d,%d, confidence %.2f, %d characters, %s%s",
        number,
        box.left,
        box.top,
        box.right,
        box.bottom,
        block.confidence,
        len(block.source_text),
        block.status.replace("_", " "),
        translated,
    )
