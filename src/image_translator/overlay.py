"""Cover source text and draw its translation in place, with Qt painting."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRect
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QGuiApplication, QImage, QPainter

from image_translator.blocks import BlockStatus, Box, TextBlock

FONT_FAMILY = "Noto Sans"
MAX_FONT_PX = 48
MIN_FONT_PX = 10
RING_PX = 3
MAX_GROWTH = 1.5
ELLIPSIS = "…"

Color = tuple[int, int, int]


@dataclass(frozen=True)
class FittedText:
    """Text, box and font size chosen to draw one translation."""

    text: str
    box: Box
    font_px: int
    elided: bool


def sample_background(image: np.ndarray, box: Box) -> Color:
    """Return the median color of the ring around a box, or of the box if it has no ring."""
    height, width = image.shape[:2]
    inner = box.clamped(width, height)
    outer = Box(
        box.left - RING_PX, box.top - RING_PX, box.right + RING_PX, box.bottom + RING_PX
    ).clamped(width, height)
    ring = np.zeros((height, width), dtype=bool)
    ring[outer.top : outer.bottom, outer.left : outer.right] = True
    ring[inner.top : inner.bottom, inner.left : inner.right] = False
    pixels = image[ring]
    if not pixels.size:
        pixels = image[inner.top : inner.bottom, inner.left : inner.right].reshape(-1, 3)
    red, green, blue = np.median(pixels, axis=0)
    return int(red), int(green), int(blue)


def fit_text(text: str, box: Box, image_width: int, image_height: int) -> FittedText:
    """Choose a font size for text in a box, growing the box or eliding only if needed."""
    _require_gui_application()
    box = box.clamped(image_width, image_height)
    size = _largest_whole_word_size(text, box)
    if size is not None:
        return FittedText(text, box, size, elided=False)
    # Words are broken only here, where a word is too wide even at the minimum size.
    if _fits(text, box, MIN_FONT_PX, break_words=True):
        return FittedText(text, box, MIN_FONT_PX, elided=False)
    grown = _grown(box, image_width, image_height)
    if _fits(text, grown, MIN_FONT_PX, break_words=True):
        return FittedText(text, grown, MIN_FONT_PX, elided=False)
    return FittedText(_elide(text, grown), grown, MIN_FONT_PX, elided=True)


def render_overlay(image: np.ndarray, blocks: list[TextBlock]) -> np.ndarray:
    """Return a copy of the image with each translated block's English drawn over it."""
    _require_gui_application()
    height, width = image.shape[:2]
    drawable = [block for block in blocks if _is_drawable(block, width, height)]
    canvas = _to_canvas(image)
    painter = QPainter(canvas)
    backgrounds = [_cover(painter, image, block.text_box) for block in drawable]
    # A second pass, so that no cover can erase an earlier translation.
    for block, background in zip(drawable, backgrounds, strict=True):
        fitted = fit_text(block.translation, block.layout_box, width, height)
        _draw_text(painter, fitted, _text_color(background))
    painter.end()
    return _to_array(canvas)


def _require_gui_application() -> None:
    """Raise if Qt cannot measure or draw text, which would otherwise crash the process."""
    if isinstance(QGuiApplication.instance(), QGuiApplication):
        return
    raise RuntimeError("Drawing text needs a QGuiApplication; create one first.")


def _is_drawable(block: TextBlock, image_width: int, image_height: int) -> bool:
    """Report whether a block has a translation and somewhere to put it."""
    if block.status is not BlockStatus.TRANSLATED or not block.translation.strip():
        return False
    boxes = (block.text_box, block.layout_box)
    clamped = [box.clamped(image_width, image_height) for box in boxes]
    return all(box.width > 0 and box.height > 0 for box in clamped)


def _font(size: int) -> QFont:
    """Return the overlay font at a pixel size."""
    font = QFont(FONT_FAMILY)
    font.setPixelSize(size)
    font.setStyleStrategy(QFont.StyleStrategy.NoSubpixelAntialias)
    return font


def _wrap_lines(
    text: str, metrics: QFontMetricsF, width: int, break_words: bool
) -> list[str] | None:
    """Wrap text greedily; None means a word is too wide and may not be broken."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}" if current else word
        if metrics.horizontalAdvance(candidate) <= width:
            current = candidate
            continue
        if current:
            lines.append(current)
        if metrics.horizontalAdvance(word) <= width:
            current = word
            continue
        if not break_words:
            return None
        *full_lines, current = _split_word(word, metrics, width)
        lines.extend(full_lines)
    if current:
        lines.append(current)
    return lines


def _split_word(word: str, metrics: QFontMetricsF, width: int) -> list[str]:
    """Cut a word into pieces that fit the width, with at least one character each."""
    pieces = [word[0]]
    for character in word[1:]:
        if metrics.horizontalAdvance(pieces[-1] + character) <= width:
            pieces[-1] += character
        else:
            pieces.append(character)
    return pieces


def _text_height(line_count: int, metrics: QFontMetricsF) -> float:
    """Return the height of a block of lines."""
    return metrics.height() + (line_count - 1) * metrics.lineSpacing()


def _fits(text: str, box: Box, size: int, break_words: bool) -> bool:
    """Report whether text fits inside a box at a font size."""
    metrics = QFontMetricsF(_font(size))
    lines = _wrap_lines(text, metrics, box.width, break_words)
    if not lines:
        return lines == []
    widest = max(metrics.horizontalAdvance(line) for line in lines)
    return widest <= box.width and _text_height(len(lines), metrics) <= box.height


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


def _largest_whole_word_size(text: str, box: Box) -> int | None:
    """Return the largest font size at which text fits without breaking a word."""
    return _largest_passing(
        MIN_FONT_PX, MAX_FONT_PX, lambda size: _fits(text, box, size, break_words=False)
    )


def _grown(box: Box, image_width: int, image_height: int) -> Box:
    """Enlarge a box around its center by up to MAX_GROWTH per side, within the image."""
    extra_x = int(box.width * (MAX_GROWTH - 1) / 2)
    extra_y = int(box.height * (MAX_GROWTH - 1) / 2)
    return Box(
        box.left - extra_x, box.top - extra_y, box.right + extra_x, box.bottom + extra_y
    ).clamped(image_width, image_height)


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


def _text_color(background: Color) -> QColor:
    """Return white for dark backgrounds and black for light ones."""
    return QColor("white") if _luminance(background) < 0.5 else QColor("black")


def _qt_rect(box: Box) -> QRect:
    """Convert a box to a Qt rectangle."""
    return QRect(box.left, box.top, box.width, box.height)


def _cover(painter: QPainter, image: np.ndarray, box: Box) -> Color:
    """Fill a text box with its surrounding color and return that color."""
    background = sample_background(image, box)
    height, width = image.shape[:2]
    painter.fillRect(_qt_rect(box.clamped(width, height)), QColor(*background))
    return background


def _draw_text(painter: QPainter, fitted: FittedText, color: QColor) -> None:
    """Draw fitted text as plain centered lines, clipped to its box."""
    font = _font(fitted.font_px)
    metrics = QFontMetricsF(font)
    box = fitted.box
    lines = _wrap_lines(fitted.text, metrics, box.width, break_words=True)
    # A box shorter than one line keeps the top of the text rather than its middle.
    spare_height = max(box.height - _text_height(len(lines), metrics), 0)
    baseline = box.top + spare_height / 2 + metrics.ascent()
    painter.save()
    painter.setClipRect(_qt_rect(box))
    painter.setFont(font)
    painter.setPen(color)
    for line in lines:
        left = box.left + (box.width - metrics.horizontalAdvance(line)) / 2
        painter.drawText(QPointF(left, baseline), line)
        baseline += metrics.lineSpacing()
    painter.restore()


def _to_canvas(image: np.ndarray) -> QImage:
    """Copy an RGB array into a paintable QImage that shares no memory with it."""
    pixels = np.ascontiguousarray(image)
    height, width = pixels.shape[:2]
    view = QImage(pixels.data, width, height, 3 * width, QImage.Format.Format_RGB888)
    return view.convertToFormat(QImage.Format.Format_RGB32)


def _to_array(canvas: QImage) -> np.ndarray:
    """Copy a QImage out to a new RGB array."""
    rgb = canvas.convertToFormat(QImage.Format.Format_RGB888)
    # Qt pads each row to a multiple of four bytes.
    rows = np.frombuffer(rgb.constBits(), np.uint8).reshape(rgb.height(), rgb.bytesPerLine())
    return rows[:, : 3 * rgb.width()].reshape(rgb.height(), rgb.width(), 3).copy()
