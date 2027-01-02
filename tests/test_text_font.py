"""Tests for the bundled fonts and for measuring and drawing text with them."""

import hashlib
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from image_translator import text_font as text_font_module
from image_translator.text_font import font_file_for, text_font

FONTS = Path(text_font_module.__file__).with_name("fonts")
REVIEWED_FONTS = {
    "NotoSans-Regular.ttf": "478c558ea716033cd60c03438f628dfa75694dcf6b5f6d505a2f05fd2b4f3823",
    "NotoSansSymbols2-Regular.ttf": (
        "c4a0a80f0041ce4be81e2478faad22776d23edb98ae3f0d19bd37044820ecf9d"
    ),
    "NotoSansJP-Regular.otf": "dff723ba59d57d136764a04b9b2d03205544f7cd785a711442d6d2d085ac5073",
}


def ink(text: str) -> bytes:
    """Draw text in black on white and return the pixels."""
    image = Image.new("RGB", (200, 40), "white")
    text_font(20).draw(ImageDraw.Draw(image), (5, 30), text, (0, 0, 0))
    return image.tobytes()


@pytest.mark.parametrize(
    ("character", "file"),
    [
        ("A", "NotoSans-Regular.ttf"),
        ("…", "NotoSans-Regular.ttf"),
        (" ", "NotoSans-Regular.ttf"),
        ("♥", "NotoSansSymbols2-Regular.ttf"),
        ("★", "NotoSansSymbols2-Regular.ttf"),
        ("♪", "NotoSansJP-Regular.otf"),
        ("あ", "NotoSansJP-Regular.otf"),
        ("😀", "NotoSans-Regular.ttf"),
    ],
)
def test_character_comes_from_the_first_font_that_has_it(character, file):
    """Noto Sans comes first, then symbols, then Japanese; unknown characters use Noto Sans."""
    assert font_file_for(character) == file


def test_width_of_mixed_text_is_the_sum_of_its_parts():
    """Text that needs two fonts is as wide as its pieces."""
    font = text_font(20)
    assert font.width("Hi♪") == pytest.approx(font.width("Hi") + font.width("♪"))


@pytest.mark.parametrize("size", [10, 17, 48])
def test_width_is_what_pillow_measures_for_the_whole_line(size):
    """Adding up characters is exact, which a font with kerning would break."""
    line = "AVATAR To. Wa, fi ffl \u201cYes\u201d caf\u00e9\u2026"
    font = ImageFont.truetype(
        text_font_module.FONT_FOLDER / text_font_module.MAIN_FONT,
        size,
        layout_engine=ImageFont.Layout.BASIC,
    )
    assert text_font(size).width(line) == font.getlength(line)


def test_invisible_characters_take_no_space():
    """Variation selectors and format characters are left out."""
    assert text_font(20).width("❤\ufe0f\u200b") == text_font(20).width("❤")


def test_invisible_characters_draw_nothing():
    """They leave no placeholder box behind either."""
    assert ink("❤\ufe0f\u200b!") == ink("❤!")


def test_emoji_leaves_a_placeholder_and_the_rest_of_the_text():
    """A character in none of the fonts shows a box, and the sentence goes on."""
    assert ink("Hi 😀") != ink("Hi ")
    assert text_font(20).width("Hi 😀 there") > text_font(20).width("Hi  there")


def test_text_stands_on_the_given_baseline():
    """The position is the left end of the baseline, also for the fallback fonts."""
    for text in ("H", "あ"):
        image = Image.new("RGB", (60, 60), "white")
        text_font(20).draw(ImageDraw.Draw(image), (10, 40), text, (0, 0, 0))
        left, top, _, bottom = Image.eval(image.convert("L"), lambda value: 255 - value).getbbox()
        assert 10 <= left <= 13
        assert 20 <= top < 30
        assert 39 <= bottom <= 43


def test_line_height_covers_ascent_and_descent():
    """Letters that reach below the baseline stay inside the line."""
    font = text_font(20)
    assert 20 <= font.ascent < font.line_height <= 30


def test_font_files_are_the_reviewed_ones():
    """The fonts are the files whose license and contents were checked."""
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in FONTS.iterdir()
        if path.suffix in (".ttf", ".otf")
    }
    assert hashes == REVIEWED_FONTS
