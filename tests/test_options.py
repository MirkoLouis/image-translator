"""Tests for the processing options."""

import pytest

from image_translator.blocks import ImageType
from image_translator.options import (
    FAST_DETECTION_SIDE,
    READERS_BY_TYPE,
    Device,
    PipelineOptions,
    ReaderModel,
    TranslatorModel,
)


def test_every_reader_belongs_to_one_type_with_the_default_first():
    """The lists cover each reader once and start with the provisional defaults."""
    listed = [model for models in READERS_BY_TYPE.values() for model in models]
    assert sorted(listed) == sorted(ReaderModel)
    assert READERS_BY_TYPE[ImageType.SCREENSHOT][0] is ReaderModel.V4
    assert READERS_BY_TYPE[ImageType.MANGA][0] is ReaderModel.MANGA_LARGE


def test_every_choice_has_its_label():
    """The window shows these names in its dropdowns."""
    assert [model.label for model in ReaderModel] == [
        "PP-OCRv4",
        "PP-OCRv4 fast (1280 px)",
        "PP-OCRv5",
        "PP-OCRv6",
        "Large detector",
        "Small detector",
    ]
    assert [model.label for model in TranslatorModel] == ["OPUS-MT (fast)", "LFM2 (slower)"]
    assert [device.label for device in Device] == ["CPU (recommended)", "GPU"]
    assert FAST_DETECTION_SIDE == 1280


def test_options_default_to_opus_on_the_cpu():
    """Only the type and reader have to be chosen."""
    options = PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V5)
    assert (options.translator, options.device) == (TranslatorModel.OPUS, Device.CPU)


@pytest.mark.parametrize(
    ("image_type", "reader"),
    [(ImageType.SCREENSHOT, ReaderModel.MANGA_LARGE), (ImageType.MANGA, ReaderModel.V4)],
)
def test_options_reject_a_reader_of_the_other_type(image_type, reader):
    """A reader cannot be paired with images it was not made for."""
    with pytest.raises(ValueError, match="reader"):
        PipelineOptions(image_type, reader)
