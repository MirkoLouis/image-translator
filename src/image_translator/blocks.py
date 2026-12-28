"""Types shared by the readers, translators, pipeline and renderer."""

import math
from dataclasses import dataclass
from enum import StrEnum, auto


class ImageType(StrEnum):
    """Kind of image, which selects the reader."""

    SCREENSHOT = auto()
    MANGA = auto()


class BlockStatus(StrEnum):
    """Outcome of processing one text block."""

    PENDING = auto()
    TRANSLATED = auto()
    LOW_CONFIDENCE = auto()
    FAILED = auto()
    NOT_JAPANESE = auto()


@dataclass(frozen=True)
class Box:
    """Axis-aligned pixel rectangle; right and bottom are exclusive."""

    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def enclosing(cls, left: float, top: float, right: float, bottom: float) -> Box:
        """Return the smallest pixel box holding fractional corners."""
        return cls(math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom))

    @property
    def width(self) -> int:
        """Horizontal size in pixels."""
        return self.right - self.left

    @property
    def height(self) -> int:
        """Vertical size in pixels."""
        return self.bottom - self.top

    def clamped(self, width: int, height: int) -> Box:
        """Return this box limited to an image of the given size."""
        return Box(
            min(max(self.left, 0), width),
            min(max(self.top, 0), height),
            min(max(self.right, 0), width),
            min(max(self.bottom, 0), height),
        )

    def overlap_ratio(self, other: Box) -> float:
        """Return the shared area divided by the smaller box's area."""
        shared_width = min(self.right, other.right) - max(self.left, other.left)
        shared_height = min(self.bottom, other.bottom) - max(self.top, other.top)
        if shared_width <= 0 or shared_height <= 0:
            return 0.0
        smaller_area = min(self.width * self.height, other.width * other.height)
        return shared_width * shared_height / smaller_area


@dataclass(frozen=True)
class TextBlock:
    """One piece of source text: text_box is covered, English goes in layout_box."""

    text_box: Box
    layout_box: Box
    source_text: str
    confidence: float
    translation: str = ""
    status: BlockStatus = BlockStatus.PENDING
