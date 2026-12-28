"""The choices that decide how an image is processed."""

from dataclasses import dataclass
from enum import StrEnum

from image_translator.blocks import ImageType

# Long side given to the detector by the fast screenshot reader.
FAST_DETECTION_SIDE = 1280


class ReaderModel(StrEnum):
    """Models that find and read the text."""

    V4 = "v4"
    V4_FAST = "v4-fast"
    V5 = "v5"
    V6 = "v6"
    MANGA_LARGE = "manga-large"
    MANGA_SMALL = "manga-small"

    @property
    def label(self) -> str:
        """Name shown to the user."""
        return _LABELS[self]


class TranslatorModel(StrEnum):
    """Models that translate the text."""

    LFM2 = "lfm2"
    OPUS = "opus"

    @property
    def label(self) -> str:
        """Name shown to the user."""
        return _LABELS[self]


class Device(StrEnum):
    """Hardware that reads the image."""

    CPU = "cpu"
    GPU = "gpu"

    @property
    def label(self) -> str:
        """Name shown to the user."""
        return _LABELS[self]


# Keys of different enums never collide, because their values differ.
_LABELS: dict[StrEnum, str] = {
    ReaderModel.V4: "PP-OCRv4",
    ReaderModel.V4_FAST: f"PP-OCRv4 fast ({FAST_DETECTION_SIDE} px)",
    ReaderModel.V5: "PP-OCRv5",
    ReaderModel.V6: "PP-OCRv6",
    ReaderModel.MANGA_LARGE: "Large detector",
    ReaderModel.MANGA_SMALL: "Small detector",
    TranslatorModel.LFM2: "LFM2 (recommended)",
    TranslatorModel.OPUS: "OPUS-MT (faster, for short text)",
    Device.CPU: "CPU (recommended)",
    Device.GPU: "GPU",
}

# The first reader of each type is its default.
READERS_BY_TYPE: dict[ImageType, tuple[ReaderModel, ...]] = {
    ImageType.SCREENSHOT: (ReaderModel.V6, ReaderModel.V4, ReaderModel.V4_FAST, ReaderModel.V5),
    ImageType.MANGA: (ReaderModel.MANGA_LARGE, ReaderModel.MANGA_SMALL),
}


@dataclass(frozen=True)
class PipelineOptions:
    """One set of choices for a run."""

    image_type: ImageType
    reader: ReaderModel
    translator: TranslatorModel = TranslatorModel.LFM2
    device: Device = Device.CPU

    def __post_init__(self) -> None:
        """Refuse a reader made for the other image type."""
        if self.reader not in READERS_BY_TYPE[self.image_type]:
            raise ValueError(f"The {self.reader} reader cannot read {self.image_type} images.")
