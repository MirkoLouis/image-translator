"""Measure and draw single lines of text with the bundled Noto fonts."""

import unicodedata
from collections.abc import Iterator
from functools import cache
from itertools import groupby
from pathlib import Path

from PIL import ImageDraw, ImageFont

Color = tuple[int, int, int]

FONT_FOLDER = Path(__file__).with_name("fonts")
MAIN_FONT = "NotoSans-Regular.ttf"
# Tried in this order for a character that the main font lacks.
FALLBACK_FONTS = ("NotoSansSymbols2-Regular.ttf", "NotoSansJP-Regular.otf")

# Large enough that no real character looks like a font's missing-glyph box.
_PROBE_PX = 40
# A noncharacter, which no font has, so its picture is the missing-glyph box.
_MISSING_CHARACTER = "\U0010fffe"


class TextFont:
    """The bundled fonts at one pixel size, used as if they were a single font."""

    def __init__(self, size: int) -> None:
        """Take the line metrics from the main font, so that all lines are spaced alike."""
        self._size = size
        ascent, descent = _load(MAIN_FONT, size).getmetrics()
        self.ascent: int = ascent
        self.line_height: int = ascent + descent

    def width(self, text: str) -> float:
        """Return how far a line of text advances, in pixels."""
        # Without kerning a line is as wide as its characters, and looking those up is far faster.
        return sum(_advance(character, self._size) for character in text)

    def draw(
        self,
        canvas: ImageDraw.ImageDraw,
        position: tuple[float, float],
        text: str,
        color: Color,
    ) -> None:
        """Draw one line of text, starting at the left end of its baseline."""
        left, baseline = position
        for font, part in self._parts(text):
            canvas.text((left, baseline), part, fill=color, font=font, anchor="ls")
            left += font.getlength(part)

    def _parts(self, text: str) -> Iterator[tuple[ImageFont.FreeTypeFont, str]]:
        """Split the visible characters into runs that one font file can draw."""
        visible = (character for character in text if not _is_invisible(character))
        for file, characters in groupby(visible, key=font_file_for):
            yield _load(file, self._size), "".join(characters)


@cache
def text_font(size: int) -> TextFont:
    """Return the bundled fonts at a pixel size."""
    return TextFont(size)


@cache
def font_file_for(character: str) -> str:
    """Name the first font file that has a character, or the main one if none has it."""
    for file in (MAIN_FONT, *FALLBACK_FONTS):
        if _picture(file, character) != _picture(file, _MISSING_CHARACTER):
            return file
    return MAIN_FONT


@cache
def _advance(character: str, size: int) -> float:
    """Return how far one character moves the next one, in pixels."""
    if _is_invisible(character):
        return 0.0
    return _load(font_file_for(character), size).getlength(character)


@cache
def _load(file: str, size: int) -> ImageFont.FreeTypeFont:
    """Open a bundled font at a pixel size."""
    # Raqm would use the system's FriBidi, and lay text out differently where it is missing.
    return ImageFont.truetype(FONT_FOLDER / file, size, layout_engine=ImageFont.Layout.BASIC)


def _picture(file: str, character: str) -> tuple[tuple[int, int], bytes]:
    """Draw one character, to tell it from the missing-glyph box; Pillow lists no characters."""
    mask = _load(file, _PROBE_PX).getmask(character)
    return mask.size, bytes(mask)


def _is_invisible(character: str) -> bool:
    """Report whether a character only controls others and must not show as a missing one."""
    return unicodedata.category(character) == "Cf" or "\ufe00" <= character <= "\ufe0f"
