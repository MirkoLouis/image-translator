"""Tests for the block types."""

from dataclasses import FrozenInstanceError

import pytest

from image_translator.blocks import BlockStatus, Box, ImageType, TextBlock


def test_clamped_box_stays_inside_image():
    """Edges outside the image move to the image border."""
    assert Box(-5, 10, 120, 90).clamped(100, 80) == Box(0, 10, 100, 80)


def test_box_fully_outside_image_clamps_to_empty():
    """A box beyond the image keeps no area."""
    clamped = Box(150, 90, 200, 120).clamped(100, 80)
    assert (clamped.width, clamped.height) == (0, 0)


def test_width_and_height():
    """Size is the distance between opposite edges."""
    box = Box(10, 20, 40, 25)
    assert (box.width, box.height) == (30, 5)


def test_overlap_ratio_is_relative_to_smaller_box():
    """A small box inside a large one overlaps fully, from either side."""
    large, small = Box(0, 0, 100, 100), Box(10, 10, 20, 20)
    assert large.overlap_ratio(small) == 1.0
    assert small.overlap_ratio(large) == 1.0


def test_overlap_ratio_of_partial_overlap():
    """Intersection is divided by the smaller area."""
    assert Box(0, 0, 10, 10).overlap_ratio(Box(5, 0, 25, 10)) == 0.5


@pytest.mark.parametrize("other", [Box(10, 0, 20, 10), Box(30, 30, 40, 40), Box(5, 5, 5, 9)])
def test_overlap_ratio_without_shared_area_is_zero(other):
    """Touching, distant and empty boxes do not overlap."""
    assert Box(0, 0, 10, 10).overlap_ratio(other) == 0.0


def test_box_is_frozen():
    """Boxes cannot be changed after creation."""
    with pytest.raises(FrozenInstanceError):
        Box(0, 0, 1, 1).left = 5


def test_text_block_defaults_to_pending_without_translation():
    """A new block is untranslated and frozen."""
    block = TextBlock(Box(0, 0, 1, 1), Box(0, 0, 2, 2), "はい", 0.9)
    assert (block.translation, block.status) == ("", BlockStatus.PENDING)
    with pytest.raises(FrozenInstanceError):
        block.translation = "yes"


def test_enum_members():
    """The image types and statuses are exactly the planned ones."""
    assert [member.name for member in ImageType] == ["SCREENSHOT", "MANGA"]
    assert [member.name for member in BlockStatus] == [
        "PENDING",
        "TRANSLATED",
        "LOW_CONFIDENCE",
        "FAILED",
        "NOT_JAPANESE",
    ]


def test_enclosing_box_rounds_outward():
    """Fractional corners grow to whole pixels."""
    assert Box.enclosing(10.6, 20.2, 50.1, 40.0) == Box(10, 20, 51, 40)
