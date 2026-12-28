"""Read screenshots with RapidOCR and group the lines into paragraphs."""

import math
from typing import Literal

import numpy as np
from rapidocr import RapidOCR
from rapidocr.utils.typings import ModelType, OCRVersion

from image_translator import model_catalog
from image_translator.blocks import Box, TextBlock
from image_translator.model_store import ModelStore
from image_translator.readers.grouping import TextLine, group_lines

INTRA_OP_THREADS = 6

# Version, language, size and file; the v5 "ch" model also covers Japanese.
_RECOGNIZERS = {
    "v4": (OCRVersion.PPOCRV4, "japan", ModelType.MOBILE, model_catalog.OCR_REC_V4),
    "v5": (OCRVersion.PPOCRV5, "ch", ModelType.MOBILE, model_catalog.OCR_REC_V5),
    "v6": (OCRVersion.PPOCRV6, "japan", ModelType.SMALL, model_catalog.OCR_REC_V6),
}


class ScreenshotReader:
    """Reader for horizontal text in screenshots."""

    def __init__(
        self,
        store: ModelStore,
        recognizer: Literal["v4", "v5", "v6"] = "v4",
        providers: list[str] | None = None,
    ) -> None:
        """Load the detector and the chosen recognizer, on CPU unless CUDA is listed."""
        version, language, model_type, recognizer_file = _RECOGNIZERS[recognizer]
        self._engine = RapidOCR(
            params={
                "Global.use_cls": False,
                # The default of 0.5 would drop lines that should be outlined instead.
                "Global.text_score": 0.0,
                # Anything chattier could end up printing what was read.
                "Global.log_level": "error",
                "EngineConfig.onnxruntime.intra_op_num_threads": INTRA_OP_THREADS,
                "EngineConfig.onnxruntime.use_cuda": "CUDAExecutionProvider" in (providers or []),
                "Det.ocr_version": OCRVersion.PPOCRV6,
                "Det.model_type": ModelType.SMALL,
                "Det.model_path": str(store.ensure(model_catalog.OCR_DET_V6)),
                "Rec.ocr_version": version,
                "Rec.lang_type": language,
                "Rec.model_type": model_type,
                "Rec.model_path": str(store.ensure(recognizer_file)),
            }
        )
        # RapidOCR 3.10.1 has no public way to load before the first image.
        self._engine._load_det_model()
        self._engine._load_rec_model()

    def read(self, image: np.ndarray) -> list[TextBlock]:
        """Return the paragraphs of text in an RGB image."""
        result = self._engine(np.ascontiguousarray(image[:, :, ::-1]))
        if result.boxes is None:
            return []
        height, width = image.shape[:2]
        lines = _to_lines(result.boxes, result.txts, result.scores, width, height)
        return group_lines(lines)


def _to_lines(
    polygons: np.ndarray,
    texts: tuple[str, ...],
    scores: tuple[float, ...],
    width: int,
    height: int,
) -> list[TextLine]:
    """Turn four-point polygons into lines, skipping blank text and empty boxes."""
    lines = []
    for polygon, text, score in zip(polygons, texts, scores, strict=True):
        left, top = polygon.min(axis=0)
        right, bottom = polygon.max(axis=0)
        box = Box(math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)).clamped(
            width, height
        )
        if not text.strip() or box.width <= 0 or box.height <= 0:
            continue
        lines.append(TextLine(box, text, float(score)))
    return lines
