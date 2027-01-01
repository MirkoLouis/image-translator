"""Tests for the sample images shown in the README."""

import pytest

from image_translator.blocks import BlockStatus, ImageType
from image_translator.image_loading import load_image_file
from image_translator.model_store import ModelStore
from image_translator.options import READERS_BY_TYPE, PipelineOptions
from image_translator.pipeline import create_default_pipeline
from image_translator.samples import SAMPLES

EXPECTED_LINES = {
    ImageType.SCREENSHOT: (
        "旅人",
        "この先の森には、古い塔があるそうです。",
        "明日の朝、一緒に行きませんか？",
        "はい",
        "いいえ",
    ),
    ImageType.MANGA: ("雨が降ってきた", "傘を忘れたの？", "一緒に帰ろう"),
}


def distance_inside(line, text):
    """Return the fewest edits that turn the line into some part of the text."""
    previous = [0] * (len(text) + 1)
    for row, expected in enumerate(line, start=1):
        current = [row]
        for column, found in enumerate(text, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (expected != found),
                )
            )
        previous = current
    return min(previous)


@pytest.mark.parametrize(
    ("line", "text", "distance"),
    [("はい", "「はい」", 0), ("いいえ", "いえ", 1), ("旅人", "森", 2)],
)
def test_distance_inside(line, text, distance):
    """The line may sit anywhere in the text, and each wrong character counts once."""
    assert distance_inside(line, text) == distance


@pytest.mark.models
@pytest.mark.parametrize("image_type", list(ImageType))
def test_sample_is_read_and_translated(image_type):
    """Every line of a sample is found and every block is translated."""
    pipeline = create_default_pipeline(ModelStore(allow_download=False))
    options = PipelineOptions(image_type, READERS_BY_TYPE[image_type][0])
    result = pipeline.run(load_image_file(SAMPLES[image_type]), options)
    for block in result.blocks:
        print(block.status, block.source_text, "->", block.translation)
    texts = [block.source_text for block in result.blocks]
    for line in EXPECTED_LINES[image_type]:
        assert min(distance_inside(line, text) for text in texts) <= 1, line
    assert {block.status for block in result.blocks} == {BlockStatus.TRANSLATED}
