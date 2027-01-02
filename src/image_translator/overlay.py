"""Cover source text and draw its translation in place, without a GUI toolkit."""

import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from image_translator.blocks import BlockStatus, Box, TextBlock
from image_translator.log import get_logger
from image_translator.text_font import Color, TextFont, text_font

MAX_FONT_PX = 48
MIN_FONT_PX = 10
RING_PX = 3
MAX_GROWTH = 1.5
# Pixels a grown box leaves between itself and another block.
GAP_PX = 2
ELLIPSIS = "…"
BLACK: Color = (0, 0, 0)
WHITE: Color = (255, 255, 255)

_logger = get_logger(__name__)


@dataclass(frozen=True)
class FittedText:
    """Text, box and font size chosen to draw one translation."""

    text: str
    box: Box
    font_px: int
    elided: bool


# Compared by identity, as arrays have no single truth value.
@dataclass(frozen=True, eq=False)
class RenderedOverlay:
    """The drawn image and, for each block given, the box holding its English or None."""

    image: np.ndarray
    drawn_boxes: tuple[Box | None, ...]


def sample_background(image: np.ndarray, box: Box) -> Color:
    """Return the median color of the ring around a box, or of the box if it has no ring."""
    height, width = image.shape[:2]
    inner = box.clamped(width, height)
    outer = Box(
        box.left - RING_PX, box.top - RING_PX, box.right + RING_PX, box.bottom + RING_PX
    ).clamped(width, height)
    # The mask covers only the crop, so its cost does not grow with the image.
    crop = image[outer.top : outer.bottom, outer.left : outer.right]
    ring = np.ones(crop.shape[:2], dtype=bool)
    ring[
        inner.top - outer.top : inner.bottom - outer.top,
        inner.left - outer.left : inner.right - outer.left,
    ] = False
    pixels = crop[ring]
    if not pixels.size:
        pixels = image[inner.top : inner.bottom, inner.left : inner.right].reshape(-1, 3)
    red, green, blue = np.median(pixels, axis=0)
    return int(red), int(green), int(blue)


def fit_text(
    text: str,
    box: Box,
    image_width: int,
    image_height: int,
    obstacles: Sequence[Box] = (),
) -> FittedText:
    """Choose a font size for text in a box, growing the box or eliding only if needed.

    The box grows toward an obstacle only as far as GAP_PX short of it.
    """
    # Pillow does not join a letter and a separate accent, so they become one character here.
    text = unicodedata.normalize("NFC", text)
    box = box.clamped(image_width, image_height)
    size = _largest_size(text, box, break_words=False)
    if size is not None:
        return FittedText(text, box, size, elided=False)
    # Words are broken only here, where a word is too wide even at the minimum size.
    size = _largest_size(text, box, break_words=True)
    if size is not None:
        return FittedText(text, box, size, elided=False)
    grown = _grown(box, image_width, image_height, obstacles)
    if _fits(text, grown, MIN_FONT_PX, break_words=True):
        return FittedText(text, grown, MIN_FONT_PX, elided=False)
    return FittedText(_elide(text, grown), grown, MIN_FONT_PX, elided=True)


def render_overlay(image: np.ndarray, blocks: list[TextBlock]) -> RenderedOverlay:
    """Draw each translated block's English over a copy of the image."""
    start = time.perf_counter()
    height, width = image.shape[:2]
    # Numbered as in the list given, which is how the pipeline's log names them.
    numbered = [
        (number, block)
        for number, block in enumerate(blocks, 1)
        if _is_drawable(block, width, height)
    ]
    drawable = [block for _, block in numbered]
    canvas = Image.fromarray(image)
    backgrounds = [_cover(canvas, image, block.text_box) for block in drawable]
    drawn_boxes: list[Box | None] = [None] * len(blocks)
    # A second pass, so that no cover can erase an earlier translation.
    for (number, block), background in zip(numbered, backgrounds, strict=True):
        obstacles = _other_boxes(blocks, number) + [box for box in drawn_boxes if box]
        fitted = fit_text(block.translation, block.layout_box, width, height, obstacles)
        drawn_boxes[number - 1] = fitted.box
        _log_fit(number, fitted, block.layout_box.clamped(width, height))
        _draw_text(canvas, fitted, _text_color(background))
    rendered = np.array(canvas)
    _logger.info("Drew %d translations in %.2f s.", len(drawable), time.perf_counter() - start)
    return RenderedOverlay(rendered, tuple(drawn_boxes))


def _log_fit(number: int, fitted: FittedText, layout_box: Box) -> None:
    """Describe how one block's English was fitted, without the English."""
    grown = ", box grown" if fitted.box != layout_box else ""
    elided = ", text elided" if fitted.elided else ""
    _logger.debug("Block %d: font %d px%s%s", number, fitted.font_px, grown, elided)


def _is_drawable(block: TextBlock, image_width: int, image_height: int) -> bool:
    """Report whether a block has a translation and somewhere to put it."""
    if block.status is not BlockStatus.TRANSLATED or not block.translation.strip():
        return False
    boxes = (block.text_box, block.layout_box)
    clamped = [box.clamped(image_width, image_height) for box in boxes]
    return all(box.width > 0 and box.height > 0 for box in clamped)


def _other_boxes(blocks: list[TextBlock], number: int) -> list[Box]:
    """The areas of every other block that a translation must not grow into."""
    others = [block for other, block in enumerate(blocks, 1) if other != number]
    translated = [block for block in others if block.status is BlockStatus.TRANSLATED]
    return [block.text_box for block in others] + [block.layout_box for block in translated]


def _wrap_lines(text: str, font: TextFont, width: int, break_words: bool) -> list[str] | None:
    """Wrap text greedily; None means a word is too wide and may not be broken."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}" if current else word
        if font.width(candidate) <= width:
            current = candidate
            continue
        if current:
            lines.append(current)
        if font.width(word) <= width:
            current = word
            continue
        if not break_words:
            return None
        *full_lines, current = _split_word(word, font, width)
        lines.extend(full_lines)
    if current:
        lines.append(current)
    return lines


def _split_word(word: str, font: TextFont, width: int) -> list[str]:
    """Cut a word into pieces that fit the width, with at least one character each."""
    pieces = [word[0]]
    for character in word[1:]:
        if font.width(pieces[-1] + character) <= width:
            pieces[-1] += character
        else:
            pieces.append(character)
    return pieces


def _text_height(line_count: int, font: TextFont) -> int:
    """Return the height of a block of lines."""
    return line_count * font.line_height


def _fits(text: str, box: Box, size: int, break_words: bool) -> bool:
    """Report whether text fits inside a box at a font size."""
    font = text_font(size)
    lines = _wrap_lines(text, font, box.width, break_words)
    if not lines:
        return lines == []
    widest = max(font.width(line) for line in lines)
    return widest <= box.width and _text_height(len(lines), font) <= box.height


def _largest_passing(low: int, high: int, passes: Callable[[int], bool]) -> int | None:
    """Binary search for the largest value that passes, given that smaller ones pass too."""
    best = None
    while low <= high:
        middle = (low + high) // 2
        if passes(middle):
            best, low = middle, middle + 1
        else:
            high = middle - 1
    return best


def _largest_size(text: str, box: Box, break_words: bool) -> int | None:
    """Return the largest font size at which text fits, or None if not even the smallest."""
    return _largest_passing(
        MIN_FONT_PX, MAX_FONT_PX, lambda size: _fits(text, box, size, break_words)
    )


def _grown(box: Box, image_width: int, image_height: int, obstacles: Sequence[Box]) -> Box:
    """Enlarge a box around its center by up to MAX_GROWTH, within the image and obstacles."""
    extra_x = int(box.width * (MAX_GROWTH - 1) / 2)
    extra_y = int(box.height * (MAX_GROWTH - 1) / 2)
    wanted = Box(
        box.left - extra_x, box.top - extra_y, box.right + extra_x, box.bottom + extra_y
    ).clamped(image_width, image_height)
    widened = _widened(box, wanted, obstacles)
    # Height comes second and checks the new width, so no corner is grown into.
    turned = [_transposed(obstacle) for obstacle in obstacles]
    return _transposed(_widened(_transposed(widened), _transposed(wanted), turned))


def _widened(box: Box, wanted: Box, obstacles: Sequence[Box]) -> Box:
    """Move left and right toward the wanted box, each stopping short of what is beside it."""
    left, right = wanted.left, wanted.right
    for obstacle in obstacles:
        if obstacle.bottom + GAP_PX <= box.top or obstacle.top - GAP_PX >= box.bottom:
            continue
        if obstacle.left - GAP_PX < box.left:
            left = max(left, obstacle.right + GAP_PX)
        if obstacle.right + GAP_PX > box.right:
            right = min(right, obstacle.left - GAP_PX)
    # An obstacle already on a side holds it where it was; the box never shrinks.
    return Box(min(left, box.left), box.top, max(right, box.right), box.bottom)


def _transposed(box: Box) -> Box:
    """Swap the axes, so that widening can also change a height."""
    return Box(box.top, box.left, box.bottom, box.right)


def _elide(text: str, box: Box) -> str:
    """Shorten text to fit the box at the minimum size, preferably at a word boundary."""
    words = text.split()

    def passes(candidate: str) -> bool:
        """Report whether a shortened text fits."""
        return _fits(candidate + ELLIPSIS, box, MIN_FONT_PX, break_words=True)

    word_count = _largest_passing(1, len(words), lambda count: passes(" ".join(words[:count])))
    if word_count is not None:
        return " ".join(words[:word_count]) + ELLIPSIS
    first = words[0]
    length = _largest_passing(1, len(first), lambda count: passes(first[:count]))
    # A box too small for even one character keeps the ellipsis, clipped when drawn.
    return first[: length or 0] + ELLIPSIS


def _luminance(color: Color) -> float:
    """Return the relative luminance of an sRGB color, from 0 (black) to 1 (white)."""
    channels = [value / 255 for value in color]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _text_color(background: Color) -> Color:
    """Return black or white, whichever has the higher contrast ratio with the background."""
    lightness = _luminance(background) + 0.05
    return WHITE if 1.05 / lightness > lightness / 0.05 else BLACK


def _cover(canvas: Image.Image, image: np.ndarray, box: Box) -> Color:
    """Fill a text box with its surrounding color and return that color."""
    background = sample_background(image, box)
    height, width = image.shape[:2]
    canvas.paste(background, _corners(box.clamped(width, height)))
    return background


def _draw_text(canvas: Image.Image, fitted: FittedText, color: Color) -> None:
    """Draw fitted text as plain centered lines, clipped to its box."""
    font = text_font(fitted.font_px)
    box = fitted.box
    lines = _wrap_lines(fitted.text, font, box.width, break_words=True)
    # A box shorter than one line keeps the top of the text rather than its middle.
    spare_height = max(box.height - _text_height(len(lines), font), 0)
    # Whole pixels keep the letters sharp.
    baseline = spare_height // 2 + font.ascent
    # Pillow cannot clip, so the text is drawn on a copy of the box alone.
    area = canvas.crop(_corners(box))
    drawing = ImageDraw.Draw(area)
    for line in lines:
        left = round((box.width - font.width(line)) / 2)
        font.draw(drawing, (left, baseline), line, color)
        baseline += font.line_height
    canvas.paste(area, _corners(box))


def _corners(box: Box) -> tuple[int, int, int, int]:
    """Convert a box to the form Pillow takes."""
    return box.left, box.top, box.right, box.bottom
