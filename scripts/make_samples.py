"""Regenerate the sample images: uv run python scripts/make_samples.py REGULAR BOLD."""

import argparse
import math
import random
from pathlib import Path

from heroine import draw_heroine
from make_fixtures import BLACK, WHITE, draw_vertical_text
from PIL import Image, ImageDraw, ImageFont

from image_translator.blocks import ImageType
from image_translator.samples import SAMPLES

# Shapes are drawn larger and scaled down, which smooths their edges.
SMOOTHING = 3
DIALOGUE_SIZE = (1280, 720)
SKY_TOP = (38, 32, 84)
SKY_BOTTOM = (238, 140, 104)
SUN = (255, 214, 150)
FAR_HILLS = (112, 70, 112)
NEAR_HILLS = (58, 42, 82)
FOREST = (30, 26, 56)
PANEL = (26, 24, 54, 225)
PANEL_BORDER = (255, 206, 190)
NAME_PLATE = (176, 70, 92, 255)
MANGA_SIZE = (900, 1280)
LIGHT_GRAY = (222, 222, 222)
MIDDLE_GRAY = (168, 168, 168)
DARK_GRAY = (70, 70, 70)
MANGA_PANELS = ((30, 30, 870, 430), (30, 450, 870, 840), (30, 860, 870, 1250))


def scaled(values):
    """Return coordinates enlarged for smooth drawing, keeping nested pairs."""
    return [scaled(v) if isinstance(v, tuple) else v * SMOOTHING for v in values]


def evening_sky() -> Image.Image:
    """Return the enlarged background of the game scene, a vertical gradient."""
    column = Image.new("RGB", (1, DIALOGUE_SIZE[1]))
    for y in range(DIALOGUE_SIZE[1]):
        part = min(y / 460, 1)
        color = tuple(round(a + (b - a) * part) for a, b in zip(SKY_TOP, SKY_BOTTOM, strict=True))
        column.putpixel((0, y), color)
    return column.resize(scaled(DIALOGUE_SIZE))


def draw_scenery(draw: ImageDraw.ImageDraw) -> None:
    """Draw the sun, hills and a row of trees."""
    draw.ellipse(scaled((210, 215, 330, 335)), fill=SUN)
    far = ((0, 400), (180, 290), (380, 390), (590, 270), (820, 400), (1060, 300), (1280, 390))
    draw.polygon(scaled((*far, (1280, 720), (0, 720))), fill=FAR_HILLS)
    near = ((0, 440), (260, 370), (540, 430), (800, 380), (1280, 450))
    draw.polygon(scaled((*near, (1280, 720), (0, 720))), fill=NEAR_HILLS)
    for x in range(-20, 1300, 46):
        height = 70 + (x * 37) % 50
        tree = ((x - 30, 560), (x, 500 - height), (x + 30, 560))
        draw.polygon(scaled(tree), fill=FOREST)


def add_game_panels(image: Image.Image) -> Image.Image:
    """Return the scene with a see-through text box, a name plate and two choices."""
    panels = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(panels)
    for box, color in (
        ((40, 500, 1240, 700), PANEL),
        ((80, 440, 260, 504), NAME_PLATE),
        ((900, 170, 1220, 240), PANEL),
        ((900, 290, 1220, 360), PANEL),
    ):
        draw.rounded_rectangle(
            scaled(box),
            radius=18 * SMOOTHING,
            fill=color,
            outline=PANEL_BORDER,
            width=3 * SMOOTHING,
        )
    return Image.alpha_composite(image.convert("RGBA"), panels).convert("RGB")


def make_dialogue(regular: Path, bold: Path, output: Path) -> None:
    """Draw a visual novel scene with a heroine, her words and two choices."""
    image = evening_sky()
    draw_scenery(ImageDraw.Draw(image))
    draw_heroine(image, (560 * SMOOTHING, 190 * SMOOTHING), 1.25 * SMOOTHING)
    image = add_game_panels(image).resize(DIALOGUE_SIZE, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    text_font = ImageFont.truetype(regular, 34)
    draw.text((170, 471), "美咲", font=ImageFont.truetype(bold, 32), fill=WHITE, anchor="mm")
    draw.text((90, 548), "今日は夕日がとてもきれいですね。", font=text_font, fill=WHITE)
    draw.text((90, 618), "もう少し一緒に歩きませんか？", font=text_font, fill=WHITE)
    draw.text((1060, 204), "はい", font=text_font, fill=WHITE, anchor="mm")
    draw.text((1060, 324), "いいえ", font=text_font, fill=WHITE, anchor="mm")
    image.save(output, optimize=True)


def draw_person(draw: ImageDraw.ImageDraw, x: int, ground: int, hair: tuple) -> None:
    """Draw a simple standing figure whose feet are at the ground."""
    outline = {"outline": BLACK, "width": 4 * SMOOTHING}
    draw.polygon(
        scaled(
            ((x - 55, ground), (x - 36, ground - 130), (x + 36, ground - 130), (x + 55, ground))
        ),
        fill=WHITE,
        **outline,
    )
    draw.ellipse(scaled((x - 44, ground - 220, x + 44, ground - 124)), fill=WHITE, **outline)
    draw.pieslice(
        scaled((x - 48, ground - 228, x + 48, ground - 126)), 180, 360, fill=hair, **outline
    )
    for eye in (x - 16, x + 16):
        draw.ellipse(scaled((eye - 4, ground - 172, eye + 4, ground - 158)), fill=BLACK)


def draw_umbrella(draw: ImageDraw.ImageDraw, x: int, top: int, radius: int, ground: int) -> None:
    """Draw an open umbrella with its handle."""
    line = 5 * SMOOTHING
    height = radius * 3 // 5
    draw.line(scaled((x, top, x, ground - 60)), fill=BLACK, width=line)
    draw.pieslice(
        scaled((x - radius, top, x + radius, top + 2 * height)),
        180,
        360,
        fill=MIDDLE_GRAY,
        outline=BLACK,
        width=line,
    )


def draw_rain(draw: ImageDraw.ImageDraw, panel: tuple[int, int, int, int]) -> None:
    """Draw slanted rain over one panel, the same way every time."""
    places = random.Random(1)
    for _ in range(70):
        x = places.randint(panel[0] + 20, panel[2] - 12)
        y = places.randint(panel[1] + 8, panel[3] - 50)
        draw.line(scaled((x, y, x - 10, y + 36)), fill=MIDDLE_GRAY, width=2 * SMOOTHING)


def draw_bubble(draw: ImageDraw.ImageDraw, box: tuple, tip: tuple[int, int]) -> None:
    """Draw a speech bubble whose tail ends at the tip."""
    line = 4 * SMOOTHING
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    length = math.hypot(tip[0] - x, tip[1] - y)
    side_x, side_y = 24 * (y - tip[1]) / length, 24 * (tip[0] - x) / length
    tail = ((x - side_x, y - side_y), tip, (x + side_x, y + side_y))
    draw.ellipse(scaled(box), fill=WHITE, outline=BLACK, width=line)
    # The tail starts at the centre, so its filling opens the bubble's outline.
    draw.polygon(scaled(tail), fill=WHITE, outline=BLACK, width=line)
    inside = (box[0] + 4, box[1] + 4, box[2] - 4, box[3] - 4)
    draw.ellipse(scaled(inside), fill=WHITE)


def make_manga(regular: Path, output: Path) -> None:
    """Draw a three-panel page about two friends caught in the rain."""
    image = Image.new("RGB", scaled(MANGA_SIZE), WHITE)
    draw = ImageDraw.Draw(image)
    first, second, third = MANGA_PANELS
    draw.rectangle(scaled(first), fill=LIGHT_GRAY)
    draw.rectangle(scaled((30, 380, 870, 430)), fill=MIDDLE_GRAY)
    # Few details: the detector takes a grid of windows for writing.
    for left, top, right in ((60, 260, 210), (290, 230, 450)):
        middle = (left + right) // 2
        draw.rectangle(scaled((left, top, right, 380)), fill=MIDDLE_GRAY)
        roof = ((left - 20, top), (middle, top - 80), (right + 20, top))
        draw.polygon(scaled(roof), fill=DARK_GRAY)
        draw.rectangle(scaled((middle - 18, 310, middle + 18, 380)), fill=DARK_GRAY)
    draw_rain(draw, first)
    draw_person(draw, 560, 415, BLACK)
    draw_bubble(draw, (650, 50, 830, 390), (612, 300))
    draw_rain(draw, second)
    draw_person(draw, 360, 825, BLACK)
    draw_umbrella(draw, 655, 500, 130, 825)
    draw_person(draw, 590, 825, MIDDLE_GRAY)
    draw_bubble(draw, (70, 465, 250, 805), (300, 700))
    draw.rectangle(scaled((30, 1190, 870, 1250)), fill=LIGHT_GRAY)
    draw_rain(draw, third)
    draw_umbrella(draw, 300, 882, 190, 1235)
    draw_person(draw, 235, 1235, BLACK)
    draw_person(draw, 365, 1235, MIDDLE_GRAY)
    draw_bubble(draw, (600, 880, 780, 1210), (500, 1120))
    for panel in MANGA_PANELS:
        draw.rectangle(scaled(panel), outline=BLACK, width=6 * SMOOTHING)
    image = image.resize(MANGA_SIZE, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(regular, 34)
    draw_vertical_text(draw, (740, 106), "雨が降ってきた", font, 38)
    draw_vertical_text(draw, (160, 521), "傘を忘れたの？", font, 38)
    draw_vertical_text(draw, (690, 950), "一緒に帰ろう", font, 38)
    image.save(output, optimize=True)


def main() -> None:
    """Write both samples with the fonts named on the command line."""
    parser = argparse.ArgumentParser(description="Regenerate the sample images.")
    parser.add_argument("regular", type=Path, help="a regular font with Japanese glyphs")
    parser.add_argument("bold", type=Path, help="a bold font with Japanese glyphs")
    arguments = parser.parse_args()
    make_dialogue(arguments.regular, arguments.bold, SAMPLES[ImageType.SCREENSHOT])
    make_manga(arguments.regular, SAMPLES[ImageType.MANGA])


if __name__ == "__main__":
    main()
