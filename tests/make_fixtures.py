"""Regenerate the committed test images: python tests/make_fixtures.py FONT."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FIXTURES = Path(__file__).parent / "fixtures"
NAVY = (0, 0, 128)
WHITE = (255, 255, 255)
SCREENSHOT_SIZE = (900, 200)
SCREENSHOT_TEXT_SIZE = 32
SCREENSHOT_LINES = (
    ((30, 40), "セーブデータが見つかりません。"),
    ((30, 90), "もう一度やり直してください。"),
)


def make_screenshot(font_path: Path, output: Path) -> None:
    """Draw two lines of white Japanese text on navy, like a game dialog."""
    image = Image.new("RGB", SCREENSHOT_SIZE, NAVY)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path, SCREENSHOT_TEXT_SIZE)
    for position, text in SCREENSHOT_LINES:
        draw.text(position, text, font=font, fill=WHITE)
    image.save(output)


def main() -> None:
    """Write every fixture with the font named on the command line."""
    parser = argparse.ArgumentParser(description="Regenerate the test images.")
    parser.add_argument("font", type=Path, help="a font with Japanese glyphs")
    arguments = parser.parse_args()
    FIXTURES.mkdir(exist_ok=True)
    make_screenshot(arguments.font, FIXTURES / "screenshot_two_lines.png")


if __name__ == "__main__":
    main()
