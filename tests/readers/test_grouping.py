"""Tests for merging recognized lines into paragraphs."""

from itertools import permutations

from image_translator.blocks import BlockStatus, Box
from image_translator.readers.grouping import TextLine, group_lines


def test_close_aligned_lines_become_one_block():
    """Lines join without spaces and keep the lowest confidence."""
    (block,) = group_lines(
        [
            TextLine(Box(30, 40, 500, 72), "一行目", 0.9),
            TextLine(Box(30, 90, 480, 122), "二行目", 0.7),
        ]
    )
    assert (block.source_text, block.confidence, block.text_box) == (
        "一行目二行目",
        0.7,
        Box(30, 40, 500, 122),
    )
    assert block.layout_box == block.text_box
    assert block.status is BlockStatus.PENDING


def test_distant_lines_stay_separate():
    """A gap larger than one line height splits paragraphs."""
    blocks = group_lines(
        [
            TextLine(Box(30, 40, 500, 72), "上", 0.9),
            TextLine(Box(30, 110, 500, 142), "下", 0.9),
        ]
    )
    assert [block.source_text for block in blocks] == ["上", "下"]


def test_side_by_side_columns_stay_separate():
    """Lines without horizontal overlap are different blocks."""
    blocks = group_lines(
        [
            TextLine(Box(30, 40, 200, 72), "左", 0.9),
            TextLine(Box(300, 40, 500, 72), "右", 0.9),
        ]
    )
    assert [block.source_text for block in blocks] == ["左", "右"]


def test_different_text_sizes_stay_separate():
    """A heading is not merged with much smaller body text."""
    blocks = group_lines(
        [
            TextLine(Box(30, 40, 500, 100), "見出し", 0.9),
            TextLine(Box(30, 104, 500, 128), "本文", 0.9),
        ]
    )
    assert [block.source_text for block in blocks] == ["見出し", "本文"]


def test_no_lines_gives_no_blocks():
    """Nothing recognized means nothing to translate."""
    assert group_lines([]) == []


def test_paragraph_merges_transitively_in_any_order():
    """The first and last lines join through the middle one, whatever the input order."""
    lines = [
        TextLine(Box(30, 40, 500, 72), "一", 0.9),
        TextLine(Box(30, 80, 500, 112), "二", 0.6),
        TextLine(Box(30, 120, 500, 152), "三", 0.8),
        TextLine(Box(600, 40, 800, 72), "別", 0.5),
    ]
    expected = group_lines(lines)
    assert [block.source_text for block in expected] == ["一二三", "別"]
    assert expected[0].text_box == Box(30, 40, 500, 152)
    assert expected[0].confidence == 0.6
    for order in permutations(lines):
        assert group_lines(list(order)) == expected


def test_fragments_on_one_row_read_left_to_right():
    """A few pixels of detector jitter does not reorder a split row."""
    (block,) = group_lines(
        [
            TextLine(Box(260, 79, 500, 111), "右", 0.9),
            TextLine(Box(30, 81, 240, 113), "左", 0.9),
            TextLine(Box(30, 40, 500, 72), "上", 0.9),
        ]
    )
    assert block.source_text == "上左右"


def test_zero_height_line_stays_alone():
    """A degenerate box neither merges nor breaks the grouping."""
    blocks = group_lines(
        [
            TextLine(Box(30, 40, 500, 72), "文", 0.9),
            TextLine(Box(30, 72, 500, 72), "線", 0.9),
        ]
    )
    assert [block.source_text for block in blocks] == ["文", "線"]


def _assert_blocks(lines, expected):
    """Every input order must give exactly these block texts."""
    for order in permutations(lines):
        assert [block.source_text for block in group_lines(list(order))] == expected


def _columns(top):
    """Two columns of two lines each, 200 pixels apart, starting at the given height."""
    return [
        TextLine(Box(0, top, 200, top + 30), "a1", 0.9),
        TextLine(Box(0, top + 40, 200, top + 70), "a2", 0.9),
        TextLine(Box(400, top, 600, top + 30), "b1", 0.9),
        TextLine(Box(400, top + 40, 600, top + 70), "b2", 0.9),
    ]


def test_a_wide_header_does_not_bridge_two_columns():
    """The header and each column are separate blocks."""
    header = TextLine(Box(0, 0, 600, 30), "H", 0.9)
    _assert_blocks([header, *_columns(40)], ["H", "a1a2", "b1b2"])


def test_a_wide_footer_does_not_bridge_two_columns():
    """The mirrored layout splits the same way."""
    footer = TextLine(Box(0, 80, 600, 110), "F", 0.9)
    _assert_blocks([footer, *_columns(0)], ["a1a2", "b1b2", "F"])


def test_header_still_joins_a_row_split_into_close_fragments():
    """Fragments no further apart than a line height are one row, not two columns."""
    lines = [
        TextLine(Box(0, 0, 600, 30), "H", 0.9),
        TextLine(Box(0, 40, 290, 70), "a", 0.9),
        TextLine(Box(320, 40, 600, 70), "b", 0.9),
    ]
    _assert_blocks(lines, ["Hab"])
