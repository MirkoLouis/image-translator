"""Regenerate the committed test images: python tests/make_fixtures.py FONT."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FIXTURES = Path(__file__).parent / "fixtures"
NAVY = (0, 0, 128)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
SCREENSHOT_SIZE = (900, 200)
SCREENSHOT_TEXT_SIZE = 32
SCREENSHOT_LINES = (
    ((30, 40), "セーブデータが見つかりません。"),
    ((30, 90), "もう一度やり直してください。"),
)
MANGA_SIZE = (700, 1000)
MANGA_TEXT_SIZE = 40
MANGA_BUBBLE = (180, 200, 520, 620)
MANGA_LINE_HEIGHT = 44
MANGA_TOP = 320
# Centre of each vertical column; Japanese reads the right one first.
MANGA_COLUMNS = ((395, "もう遅い"), (305, "早く逃げろ"))


def make_screenshot(font_path: Path, output: Path) -> None:
    """Draw two lines of white Japanese text on navy, like a game dialog."""
    image = Image.new("RGB", SCREENSHOT_SIZE, NAVY)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path, SCREENSHOT_TEXT_SIZE)
    for position, text in SCREENSHOT_LINES:
        draw.text(position, text, font=font, fill=WHITE)
    image.save(output)


def make_manga(font_path: Path, output: Path) -> None:
    """Draw a speech bubble holding two vertical columns of black Japanese text."""
    image = Image.new("RGB", MANGA_SIZE, WHITE)
    draw = ImageDraw.Draw(image)
    draw.ellipse(MANGA_BUBBLE, outline=BLACK, width=4)
    font = ImageFont.truetype(font_path, MANGA_TEXT_SIZE)
    # One character at a time, because Pillow needs libraqm for vertical layout.
    for x, column in MANGA_COLUMNS:
        for row, character in enumerate(column):
            y = MANGA_TOP + row * MANGA_LINE_HEIGHT
            draw.text((x, y), character, font=font, fill=BLACK, anchor="mm")
    image.save(output)


def main() -> None:
    """Write every fixture with the font named on the command line."""
    parser = argparse.ArgumentParser(description="Regenerate the test images.")
    parser.add_argument("font", type=Path, help="a font with Japanese glyphs")
    arguments = parser.parse_args()
    FIXTURES.mkdir(exist_ok=True)
    make_screenshot(arguments.font, FIXTURES / "screenshot_two_lines.png")
    make_manga(arguments.font, FIXTURES / "manga_vertical.png")


if __name__ == "__main__":
    main()
