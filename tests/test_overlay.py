"""Tests for the overlay renderer."""

import logging
import subprocess
import sys
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from image_translator import overlay
from image_translator.blocks import BlockStatus, Box, TextBlock
from image_translator.overlay import (
    ELLIPSIS,
    MIN_FONT_PX,
    _fits,
    _text_color,
    fit_text,
    render_overlay,
    sample_background,
)
from image_translator.text_font import text_font

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
NAVY = (0, 0, 128)
YELLOW = (255, 220, 0)
LONG_TEXT = "The quick brown fox jumps over the lazy dog and keeps running until nightfall " * 4


def solid(width: int, height: int, color: tuple[int, int, int] = WHITE) -> np.ndarray:
    """Build a one-color RGB image."""
    return np.full((height, width, 3), color, dtype=np.uint8)


def block(
    box: Box,
    translation: str = "Hello",
    status: BlockStatus = BlockStatus.TRANSLATED,
    layout_box: Box | None = None,
) -> TextBlock:
    """Build a processed block; the English goes in box unless layout_box is given."""
    return TextBlock(box, layout_box or box, "こんにちは", 0.9, translation, status)


def drawn_image(image: np.ndarray, blocks: list[TextBlock]) -> np.ndarray:
    """Render and return only the image."""
    return render_overlay(image, blocks).image


def region(image: np.ndarray, box: Box) -> np.ndarray:
    """Return the pixels inside a box."""
    return image[box.top : box.bottom, box.left : box.right]


def outside_unchanged(before: np.ndarray, after: np.ndarray, box: Box) -> bool:
    """Report whether every pixel outside the box is the same in both images."""
    difference = np.any(before != after, axis=2)
    difference[box.top : box.bottom, box.left : box.right] = False
    return not difference.any()


def test_input_image_is_not_modified():
    """Rendering returns a new array and leaves the source as it was."""
    image = solid(200, 80)
    original = image.copy()
    result = drawn_image(image, [block(Box(20, 20, 180, 60))])
    assert np.array_equal(image, original)
    assert not np.shares_memory(result, image)
    assert result.shape == image.shape and result.dtype == np.uint8
    assert not np.array_equal(result, original)


def test_background_ignores_text_color():
    """Black text on a yellow box gives yellow."""
    image = solid(100, 60, YELLOW)
    image[20:40, 20:80] = BLACK
    assert sample_background(image, Box(20, 20, 80, 40)) == YELLOW


def test_background_at_image_corner():
    """A ring clipped by the image edge still gives the surrounding color."""
    image = solid(100, 60, YELLOW)
    image[0:20, 0:30] = BLACK
    assert sample_background(image, Box(0, 0, 30, 20)) == YELLOW


def test_background_of_whole_image_box_samples_the_box():
    """With no ring inside the image, the box itself is sampled."""
    assert sample_background(solid(40, 20, NAVY), Box(0, 0, 40, 20)) == NAVY


def test_only_translated_blocks_change_pixels():
    """Low-confidence, failed, non-Japanese and pending blocks are left alone."""
    image = solid(200, 100, YELLOW)
    image[20:40, 20:80] = BLACK
    skipped = [
        block(Box(20, 20, 80, 40), status=status)
        for status in BlockStatus
        if status is not BlockStatus.TRANSLATED
    ]
    assert np.array_equal(drawn_image(image, skipped), image)
    translated = drawn_image(image, [block(Box(20, 20, 80, 40))])
    assert not np.array_equal(translated, image)
    assert outside_unchanged(image, translated, Box(20, 20, 80, 40))


@pytest.mark.parametrize("translation", ["", "  \n "])
def test_blank_translation_is_skipped(translation):
    """A block with nothing to write keeps its original text."""
    image = solid(100, 60)
    image[20:40, 20:80] = BLACK
    result = drawn_image(image, [block(Box(20, 20, 80, 40), translation)])
    assert np.array_equal(result, image)


@pytest.mark.parametrize("box", [Box(20, 20, 20, 40), Box(20, 20, 80, 20), Box(200, 0, 260, 20)])
def test_box_without_area_is_skipped(box):
    """Empty and fully outside boxes draw nothing."""
    image = solid(100, 60)
    assert np.array_equal(drawn_image(image, [block(box)]), image)


@pytest.mark.parametrize(("background", "ink"), [(NAVY, WHITE), (WHITE, BLACK)])
def test_text_color_contrasts(background, ink):
    """Dark backgrounds get white text and light ones black text."""
    box = Box(20, 20, 180, 60)
    result = region(drawn_image(solid(200, 80, background), [block(box)]), box)
    assert np.all(result == ink, axis=2).any()
    # Antialiased edges are blends, so no channel may leave the background-to-ink range.
    low, high = np.minimum(background, ink), np.maximum(background, ink)
    assert np.all((result >= low) & (result <= high))


def test_text_is_centered():
    """Ink sits in the middle of the box on both axes."""
    box = Box(20, 20, 320, 120)
    result = drawn_image(solid(340, 140), [block(box, "HOME")])
    rows, columns = np.nonzero(np.any(result != 255, axis=2))
    assert abs((columns.min() + columns.max() + 1) / 2 - 170) <= 3
    assert abs((rows.min() + rows.max() + 1) / 2 - 70) <= 4


def test_later_cover_does_not_erase_earlier_translation():
    """Every box is covered before any text is drawn."""
    first = block(Box(10, 10, 110, 40))
    second = block(Box(10, 10, 110, 40), layout_box=Box(10, 60, 110, 90))
    image = solid(120, 100)
    alone = drawn_image(image, [first])
    together = drawn_image(image, [first, second])
    assert np.array_equal(region(together, first.layout_box), region(alone, first.layout_box))


def test_short_text_is_not_elided():
    """Text that fits is kept whole in the given box."""
    box = Box(10, 10, 110, 50)
    fitted = fit_text("OK", box, 200, 100)
    assert (fitted.text, fitted.box, fitted.elided) == ("OK", box, False)


def test_one_line_fits_small_screenshot_box():
    """A one-line sentence in a 300x24 box stays readable and whole."""
    box = Box(10, 10, 310, 34)
    text = "Do you want to save your game?"
    fitted = fit_text(text, box, 400, 100)
    assert (fitted.text, fitted.box, fitted.elided) == (text, box, False)
    assert fitted.font_px >= 14
    result = drawn_image(solid(400, 100), [block(box, text)])
    rows = np.nonzero(np.any(result != 255, axis=2))[0]
    assert box.top < rows.min() and rows.max() < box.bottom - 1


def test_font_shrinks_before_box_grows():
    """A smaller font is preferred over a larger box."""
    box = Box(50, 50, 250, 150)
    text = "Press the button to continue your adventure through the old forest."
    fitted = fit_text(text, box, 400, 300)
    assert 10 < fitted.font_px < 48
    assert (fitted.box, fitted.elided) == (box, False)


def test_long_word_wraps_inside_narrow_box():
    """A word wider than the box is broken, and no ink leaves the box."""
    box = Box(80, 30, 120, 230)
    fitted = fit_text("Congratulations", box, 200, 260)
    assert (fitted.text, fitted.box, fitted.elided) == ("Congratulations", box, False)
    image = solid(200, 260)
    result = drawn_image(image, [block(box, "Congratulations")])
    assert outside_unchanged(image, result, box)
    rows = np.nonzero(np.any(result != 255, axis=2))[0]
    assert rows.max() - rows.min() > fitted.font_px  # more than one line


def test_broken_word_uses_the_largest_size_that_fits():
    """Once a word has to be broken, the font is not dropped to the minimum."""
    box = Box(80, 30, 120, 230)
    fitted = fit_text("Congratulations", box, 200, 260)
    assert fitted.font_px > 10
    assert _fits("Congratulations", box, fitted.font_px, break_words=True)
    assert not _fits("Congratulations", box, fitted.font_px + 1, break_words=True)


def test_word_that_fits_at_a_smaller_size_is_not_broken():
    """The font shrinks to keep a word whole even when the box is tall."""
    box = Box(0, 0, 100, 300)
    result = drawn_image(solid(100, 300), [block(box, "Congratulations")])
    rows = np.nonzero(np.any(result != 255, axis=2))[0]
    fitted = fit_text("Congratulations", box, 100, 300)
    assert 10 <= fitted.font_px < 20
    assert rows.max() - rows.min() < 2 * fitted.font_px


def test_overlong_text_is_elided_at_minimum_size():
    """Text too long even for the grown box ends with an ellipsis."""
    fitted = fit_text(LONG_TEXT, Box(20, 20, 80, 40), 200, 100)
    assert fitted.elided and fitted.font_px == 10 and fitted.text.endswith("…")


def test_eliding_cuts_at_a_word_boundary():
    """The kept text is a run of whole words from the start."""
    fitted = fit_text(LONG_TEXT, Box(20, 20, 140, 60), 300, 100)
    kept = fitted.text.removesuffix("…").split()
    assert len(kept) > 1
    assert kept == LONG_TEXT.split()[: len(kept)]


def test_eliding_a_single_huge_word_cuts_inside_it():
    """With no word boundary available, the word itself is shortened."""
    word = "a" * 500
    fitted = fit_text(word, Box(20, 20, 80, 40), 200, 100)
    assert fitted.elided and fitted.text.endswith("…")
    assert 1 < len(fitted.text) < len(word)


def test_grown_box_stays_inside_image():
    """Growth is at most 1.5x per side and never leaves the image."""
    box = Box(0, 0, 60, 20)
    fitted = fit_text(LONG_TEXT, box, 100, 40)
    assert fitted.box != box
    assert fitted.box.left >= 0 and fitted.box.top >= 0
    assert fitted.box.right <= 100 and fitted.box.bottom <= 40
    assert fitted.box.width <= 90 and fitted.box.height <= 30


def test_area_gained_by_growing_is_not_covered():
    """Only text_box is filled; the grown area keeps its pixels unless text lands there."""
    image = solid(200, 100)
    image[36:38, 70:130] = BLACK
    box = Box(70, 40, 130, 60)
    fitted = fit_text(LONG_TEXT, box, 200, 100)
    assert fitted.box.top <= 36
    result = drawn_image(image, [block(box, LONG_TEXT)])
    assert np.all(result[36, 70:130] == BLACK)


def test_renders_on_a_worker_thread():
    """The renderer gives the same image off the GUI thread."""
    image = solid(200, 80, NAVY)
    blocks = [block(Box(20, 20, 180, 60))]
    with ThreadPoolExecutor(max_workers=1) as pool:
        threaded = pool.submit(drawn_image, image, blocks).result()
    assert np.array_equal(threaded, drawn_image(image, blocks))


DRAW_ONE_BLOCK = """
import sys
import numpy as np
import image_translator.cli
from image_translator.blocks import BlockStatus, Box, TextBlock
from image_translator.overlay import render_overlay

image = np.full((60, 200, 3), 255, dtype=np.uint8)
box = Box(10, 10, 190, 50)
block = TextBlock(box, box, "x", 1.0, "Hello", BlockStatus.TRANSLATED)
assert (render_overlay(image, [block]).image != image).any()
print(*sorted({"PySide6", "gi"} & set(sys.modules)))
"""


def test_drawing_needs_no_toolkit():
    """The command line draws text without loading Qt or GTK."""
    # A new process, because other tests in this one load Qt.
    finished = subprocess.run(
        [sys.executable, "-c", DRAW_ONE_BLOCK], capture_output=True, text=True, check=False
    )
    assert (finished.returncode, finished.stdout.strip()) == (0, ""), finished.stderr


def test_text_never_leaves_its_box():
    """Text wider than the box it is drawn in is cut off at the edges."""
    image = solid(200, 80)
    # Even after growing, the box is narrower than the ellipsis that replaces the text.
    rendered = render_overlay(image, [block(Box(20, 20, 24, 60), "Wide")])
    (drawn_box,) = rendered.drawn_boxes
    assert drawn_box.width < text_font(MIN_FONT_PX).width(ELLIPSIS)
    assert outside_unchanged(image, rendered.image, drawn_box)
    assert not np.array_equal(rendered.image, image)


def test_separate_accents_are_drawn_as_one_letter():
    """A letter followed by a combining accent looks like the accented letter."""
    image = solid(200, 80)
    box = Box(20, 20, 180, 60)
    combined = drawn_image(image, [block(box, "caf\u00e9")])
    assert np.array_equal(drawn_image(image, [block(box, "cafe\u0301")]), combined)


@pytest.mark.parametrize(
    ("background", "ink"), [((150, 150, 150), BLACK), (NAVY, WHITE), ((100, 100, 100), WHITE)]
)
def test_text_color_has_the_higher_contrast(background, ink):
    """Mid grays take whichever of black and white stands out more."""
    assert _text_color(background) == ink


def test_background_sampling_allocates_only_around_the_box():
    """A small box on a large page does not cost a page-sized mask."""
    image = solid(4000, 4000, YELLOW)
    tracemalloc.start()
    try:
        assert sample_background(image, Box(100, 100, 200, 130)) == YELLOW
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000


def test_drawing_details_are_logged_by_block_number(caplog):
    """Font size, growth and eliding are given for each block, without its text."""
    blocks = [
        block(Box(10, 10, 110, 40), status=BlockStatus.NOT_JAPANESE),
        block(Box(10, 50, 70, 70), LONG_TEXT),
    ]
    with caplog.at_level(logging.DEBUG, logger="image_translator"):
        drawn_image(solid(200, 100), blocks)
    (line,) = [m for m in caplog.messages if m.startswith("Block ")]
    assert line == "Block 2: font 10 px, box grown, text elided"
    assert any(m.startswith("Drew 1 translations in ") for m in caplog.messages)
    assert "quick" not in caplog.text


ASKING = Box(100, 100, 200, 120)
BESIDE = Box(205, 100, 260, 120)
ROOMY = (400, 220)


def drawn_boxes(monkeypatch, image: np.ndarray, blocks: list[TextBlock]) -> list[Box]:
    """Render and return the box that each translation was drawn in."""
    boxes = []
    draw = overlay._draw_text

    def record(painter, fitted, color):
        """Note the box, then draw as usual."""
        boxes.append(fitted.box)
        draw(painter, fitted, color)

    monkeypatch.setattr(overlay, "_draw_text", record)
    drawn_image(image, blocks)
    return boxes


def apart(first: Box, second: Box, gap: int = 2) -> bool:
    """Report whether at least a gap of pixels separates two boxes on one axis."""
    return (
        first.right + gap <= second.left
        or second.right + gap <= first.left
        or first.bottom + gap <= second.top
        or second.bottom + gap <= first.top
    )


def contains(outer: Box, inner: Box) -> bool:
    """Report whether one box holds all of another."""
    return (
        outer.left <= inner.left
        and outer.top <= inner.top
        and outer.right >= inner.right
        and outer.bottom >= inner.bottom
    )


@pytest.mark.parametrize(
    "status",
    [BlockStatus.LOW_CONFIDENCE, BlockStatus.FAILED, BlockStatus.NOT_JAPANESE],
)
def test_grown_box_leaves_an_untranslated_neighbour_untouched(status):
    """Long English never changes the pixels of a block that keeps its original."""
    image = solid(*ROOMY)
    image[108:112, 210:255] = BLACK
    result = drawn_image(image, [block(ASKING, LONG_TEXT), block(BESIDE, status=status)])
    gap_and_neighbour = Box(ASKING.right + 3, BESIDE.top, BESIDE.right, BESIDE.bottom)
    assert np.array_equal(region(result, gap_and_neighbour), region(image, gap_and_neighbour))
    assert not np.array_equal(result, image)


def test_two_grown_neighbours_do_not_overlap(monkeypatch):
    """Translated neighbours both grow, but not into each other."""
    second = Box(205, 100, 305, 120)
    blocks = [block(ASKING, LONG_TEXT), block(second, LONG_TEXT)]
    first_box, second_box = drawn_boxes(monkeypatch, solid(*ROOMY), blocks)
    assert first_box != ASKING and second_box != second
    assert apart(first_box, second_box)
    assert apart(first_box, second)
    assert apart(second_box, ASKING)


def test_growth_stops_at_an_earlier_grown_box(monkeypatch):
    """A later translation keeps clear of what an earlier one grew into."""
    # Close enough that both want the rows between them.
    lower = Box(100, 128, 200, 148)
    blocks = [block(ASKING, LONG_TEXT), block(lower, LONG_TEXT)]
    first_box, second_box = drawn_boxes(monkeypatch, solid(*ROOMY), blocks)
    assert first_box.bottom > ASKING.bottom
    assert apart(first_box, second_box)


def test_growth_stops_at_a_translated_neighbours_layout_box(monkeypatch):
    """A translated block's layout box counts, even where its text box is far away."""
    other = block(Box(300, 180, 340, 200), layout_box=Box(205, 100, 260, 120))
    first_box, _ = drawn_boxes(monkeypatch, solid(*ROOMY), [block(ASKING, LONG_TEXT), other])
    assert first_box.right == 203


@pytest.mark.parametrize(
    ("neighbour", "held", "free"),
    [
        (Box(100, 75, 200, 97), ("top", 99), ("bottom", 125)),
        (Box(100, 123, 200, 145), ("bottom", 121), ("top", 95)),
        (Box(205, 100, 260, 120), ("right", 203), ("left", 75)),
        (Box(40, 100, 90, 120), ("left", 92), ("right", 225)),
    ],
)
def test_each_side_is_limited_on_its_own(neighbour, held, free):
    """A neighbour stops growth towards it 2 px short and leaves the other sides free."""
    fitted = fit_text(LONG_TEXT, ASKING, *ROOMY, obstacles=[neighbour])
    assert getattr(fitted.box, held[0]) == held[1]
    assert getattr(fitted.box, free[0]) == free[1]


def test_growth_keeps_clear_of_a_diagonal_neighbour():
    """Growing on two sides does not cover a block that sits off a corner."""
    corner = Box(205, 123, 260, 145)
    fitted = fit_text(LONG_TEXT, ASKING, *ROOMY, obstacles=[corner])
    assert apart(fitted.box, corner)


def test_overlapped_side_does_not_grow_or_shrink():
    """A neighbour already over the box holds that side where it was."""
    overlapping = Box(180, 105, 260, 118)
    fitted = fit_text(LONG_TEXT, ASKING, *ROOMY, obstacles=[overlapping])
    assert contains(fitted.box, ASKING)
    assert fitted.box.right == ASKING.right
    assert fitted.box.left < ASKING.left


def test_already_overlapping_pair_keeps_its_layout_boxes(monkeypatch):
    """Two boxes that start out overlapping grow only away from each other."""
    second = Box(180, 100, 280, 120)
    blocks = [block(ASKING, LONG_TEXT), block(second, LONG_TEXT)]
    first_box, second_box = drawn_boxes(monkeypatch, solid(*ROOMY), blocks)
    assert contains(first_box, ASKING) and first_box.right == ASKING.right
    assert contains(second_box, second) and second_box.left == second.left


def test_text_without_room_to_grow_is_elided():
    """Boxed in on every side, the text is shortened in its own box."""
    walls = [
        Box(100, 80, 200, 99),
        Box(100, 121, 200, 140),
        Box(60, 100, 99, 120),
        Box(201, 100, 240, 120),
    ]
    fitted = fit_text(LONG_TEXT, ASKING, *ROOMY, obstacles=walls)
    assert fitted.box == ASKING
    assert fitted.elided and fitted.text.endswith("…")


def test_drawn_boxes_are_returned_for_each_block_in_order(monkeypatch):
    """One entry per block given: the box its English was drawn in, or None."""
    blocks = [
        block(BESIDE, status=BlockStatus.FAILED),
        block(ASKING, LONG_TEXT),
        block(Box(20, 20, 80, 40), "   "),
        block(Box(20, 160, 60, 180), layout_box=Box(20, 160, 140, 200)),
    ]
    used = drawn_boxes(monkeypatch, solid(*ROOMY), blocks)
    result = render_overlay(solid(*ROOMY), blocks)
    assert result.drawn_boxes == (None, used[0], None, used[1])
    assert used[0] != ASKING and used[1] == Box(20, 160, 140, 200)
