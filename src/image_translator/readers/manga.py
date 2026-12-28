"""Read manga pages: find bubbles and text, then recognize each text crop."""

from typing import Literal

import numpy as np

from image_translator.blocks import Box, TextBlock
from image_translator.model_store import ModelStore
from image_translator.readers.bubble_detector import BubbleDetector, Detection
from image_translator.readers.manga_ocr import MangaOcr

DUPLICATE_OVERLAP_RATIO = 0.7
MIN_CONTAINED_RATIO = 0.9
# Share of the bubble left free on each side, to stay clear of its outline.
BUBBLE_INSET_RATIO = 0.1


class MangaReader:
    """Reader for vertical and horizontal text on manga pages."""

    def __init__(
        self,
        store: ModelStore,
        detector_size: Literal["large", "small"] = "large",
        providers: list[str] | None = None,
    ) -> None:
        """Load the detector and the recognizer."""
        self._detector = BubbleDetector(store, detector_size, providers)
        self._ocr = MangaOcr(store, providers)

    def session_providers(self) -> list[list[str]]:
        """The active providers of the detector's and the recognizer's sessions."""
        return [*self._detector.session_providers(), *self._ocr.session_providers()]

    def read(self, image: np.ndarray) -> list[TextBlock]:
        """Return the page's text blocks, top to bottom then right to left."""
        pairs = pair_text_with_bubbles(self._detector.detect(image))
        crops = [image[text.top : text.bottom, text.left : text.right] for text, _ in pairs]
        filled = [(pair, crop) for pair, crop in zip(pairs, crops, strict=True) if crop.size]
        readings = self._ocr.recognize([crop for _, crop in filled])
        blocks = [
            TextBlock(text_box, layout_box, text, confidence)
            for ((text_box, layout_box), _), (text, confidence) in zip(
                filled, readings, strict=True
            )
            if text.strip()
        ]
        return sorted(blocks, key=lambda block: (block.text_box.top, -block.text_box.right))


def pair_text_with_bubbles(detections: list[Detection]) -> list[tuple[Box, Box]]:
    """Return each distinct text box with the box its translation should fill."""
    bubbles = [found.box for found in detections if found.kind == "bubble"]
    texts = _without_duplicates([found for found in detections if found.kind != "bubble"])
    containing = [_smallest_containing(text, bubbles) for text in texts]
    return [
        # A shared bubble would put the translations on top of each other.
        (text, _layout_box(text, None if containing.count(bubble) > 1 else bubble, texts))
        for text, bubble in zip(texts, containing, strict=True)
    ]


def _layout_box(text: Box, bubble: Box | None, texts: list[Box]) -> Box:
    """The inset bubble, or the text's own box if there is none or it would cover other text."""
    if bubble is None:
        return text
    inset = _inset(bubble)
    if any(other != text and inset.overlap_ratio(other) > 0 for other in texts):
        return text
    return inset


def _without_duplicates(texts: list[Detection]) -> list[Box]:
    """Keep the higher-scored box of any two that mostly overlap."""
    kept: list[Box] = []
    for found in sorted(texts, key=lambda found: found.score, reverse=True):
        if all(found.box.overlap_ratio(box) <= DUPLICATE_OVERLAP_RATIO for box in kept):
            kept.append(found.box)
    return kept


def _smallest_containing(text: Box, bubbles: list[Box]) -> Box | None:
    """The tightest bubble holding nearly all of the text, if any."""
    containing = [
        bubble
        for bubble in bubbles
        # overlap_ratio divides by the smaller area, which must be the text's.
        if _area(bubble) >= _area(text) and text.overlap_ratio(bubble) >= MIN_CONTAINED_RATIO
    ]
    return min(containing, key=_area, default=None)


def _area(box: Box) -> int:
    """Pixels inside a box."""
    return box.width * box.height


def _inset(box: Box) -> Box:
    """Shrink a box by the bubble margin on every side."""
    horizontal = round(box.width * BUBBLE_INSET_RATIO)
    vertical = round(box.height * BUBBLE_INSET_RATIO)
    return Box(
        box.left + horizontal, box.top + vertical, box.right - horizontal, box.bottom - vertical
    )
