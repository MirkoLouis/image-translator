"""Draw the heroine of the visual novel sample from smooth curves."""

from itertools import pairwise

from PIL import Image, ImageDraw

Point = tuple[float, float]

CURVE_STEPS = 12
LINE = (74, 44, 58)
HAIR = (108, 62, 72)
HAIR_SHADE = (84, 46, 60)
HAIR_SHINE = (164, 104, 104)
SKIN = (255, 228, 212)
SKIN_SHADE = (240, 190, 176)
BLUSH = (250, 184, 176)
COAT = (70, 84, 128)
COAT_SHADE = (54, 64, 104)
SWEATER = (246, 236, 222)
SCARF = (198, 74, 84)
SCARF_SHADE = (162, 54, 70)
IRIS = (76, 128, 140)
IRIS_LIGHT = (140, 200, 196)
PUPIL = (34, 44, 66)
EYE_WHITE = (255, 252, 248)
MOUTH = (186, 78, 84)
HAIRPIN = (255, 214, 130)


def curve(points: list[Point], closed: bool = True) -> list[Point]:
    """Return a smooth line through the points (Catmull-Rom spline)."""
    if closed:
        around = [points[-1], *points, points[0], points[1]]
    else:
        around = [points[0], *points, points[-1]]
    result = []
    for before, start, end, after in zip(around, around[1:], around[2:], around[3:], strict=False):
        for step in range(CURVE_STEPS):
            t = step / CURVE_STEPS
            result.append(
                tuple(
                    0.5
                    * (
                        2 * b
                        + (c - a) * t
                        + (2 * a - 5 * b + 4 * c - d) * t**2
                        + (3 * b - a - 3 * c + d) * t**3
                    )
                    for a, b, c, d in zip(before, start, end, after, strict=True)
                )
            )
    return result if closed else [*result, points[-1]]


def mirrored(half: list[Point]) -> list[Point]:
    """Return a symmetric outline from its right half, listed from top to bottom."""
    return half + [(-x, y) for x, y in reversed(half) if x != 0]


class Figure:
    """Draws shapes given relative to the middle of the face."""

    def __init__(self, image: Image.Image, center: Point, scale: float) -> None:
        """Remember where the face is and how large one unit is in pixels."""
        self.draw = ImageDraw.Draw(image)
        self.center = center
        self.scale = scale

    def place(self, points: list[Point]) -> list[Point]:
        """Return the points as pixels of the image."""
        x, y = self.center
        return [(x + px * self.scale, y + py * self.scale) for px, py in points]

    def line(self, points: list[Point], width: float, color: tuple = LINE) -> None:
        """Draw a smooth open line with round ends."""
        pixels = self.place(curve(points, closed=False))
        size = width * self.scale
        self.draw.line(pixels, fill=color, width=round(size), joint="curve")
        for x, y in (pixels[0], pixels[-1]):
            self.draw.ellipse((x - size / 2, y - size / 2, x + size / 2, y + size / 2), fill=color)

    def shape(self, points: list[Point], color: tuple, outline: float = 2.2) -> None:
        """Draw a smooth filled shape, with an outline unless its width is 0."""
        self.draw.polygon(self.place(curve(points)), fill=color)
        if outline:
            self.line([*points, points[0]], outline)

    def oval(self, box: tuple[float, float, float, float], color: tuple) -> None:
        """Draw a filled ellipse."""
        left, top, right, bottom = box
        (x1, y1), (x2, y2) = self.place([(left, top), (right, bottom)])
        self.draw.ellipse((x1, y1, x2, y2), fill=color)


def draw_back_hair(figure: Figure) -> None:
    """Draw the long hair behind the shoulders."""
    half = [
        (0, -118),
        (62, -104),
        (102, -52),
        (112, 20),
        (122, 110),
        (138, 200),
        (120, 270),
        (70, 262),
    ]
    figure.shape(mirrored(half), HAIR_SHADE)


def draw_clothes(figure: Figure) -> None:
    """Draw the neck, sweater, open coat and scarf."""
    figure.shape([(-24, 60), (24, 60), (28, 140), (-28, 140)], SKIN_SHADE)
    body = [(0, 122), (60, 130), (128, 154), (164, 200), (184, 300), (196, 420), (0, 430)]
    figure.shape(mirrored(body), SWEATER)
    for side in (-1, 1):
        coat = [(52, 128), (128, 152), (166, 200), (188, 300), (200, 430), (74, 430), (62, 300)]
        figure.shape([(side * x, y) for x, y in coat], COAT)
        lapel = [(50, 128), (88, 168), (94, 214), (60, 290), (44, 200)]
        figure.shape([(side * x, y) for x, y in lapel], COAT_SHADE)
        figure.line([(side * 138, 236), (side * 146, 320), (side * 148, 430)], 2.2)
    figure.shape([(18, 150), (50, 152), (60, 230), (58, 300), (24, 304), (20, 230)], SCARF_SHADE)
    figure.shape(mirrored([(0, 112), (42, 98), (68, 112), (62, 148), (0, 168)]), SCARF)
    figure.line([(-50, 126), (-10, 146), (40, 138)], 2)


def draw_eye(figure: Figure, side: int) -> None:
    """Draw one large eye with its lashes, lid and brow."""
    x = side * 35
    figure.oval((x - 18, -6, x + 18, 36), EYE_WHITE)
    figure.oval((x - 13, -5, x + 13, 35), IRIS)
    figure.oval((x - 10, 14, x + 10, 34), IRIS_LIGHT)
    figure.oval((x - 6, 4, x + 6, 26), PUPIL)
    figure.oval((x - 10, 0, x - 1, 11), EYE_WHITE)
    figure.oval((x + 3, 23, x + 8, 28), EYE_WHITE)
    figure.line([(x - side * 19, 6), (x - side * 8, -6), (x + side * 9, -7), (x + side * 21, 7)], 5)
    figure.line([(x + side * 19, 5), (x + side * 25, 1)], 3)
    figure.line([(x - side * 7, 37), (x + side * 9, 36)], 1.8)
    figure.line([(x - side * 16, -25), (x + side * 2, -31), (x + side * 19, -25)], 2.6, HAIR_SHADE)


def draw_face(figure: Figure) -> None:
    """Draw the face with a gentle smile."""
    half = [(0, -88), (48, -74), (71, -28), (69, 22), (50, 58), (22, 80), (0, 88)]
    figure.shape(mirrored(half), SKIN)
    for side in (-1, 1):
        figure.oval((side * 47 - 14, 38, side * 47 + 14, 50), BLUSH)
        draw_eye(figure, side)
    figure.line([(1, 40), (-2, 44)], 2, SKIN_SHADE)
    figure.line([(-12, 58), (0, 64), (12, 58)], 2.8, MOUTH)


def draw_front_hair(figure: Figure) -> None:
    """Draw the fringe, the locks beside the face and a hairpin."""
    for side in (-1, 1):
        lock = [
            (60, -72),
            (88, -40),
            (92, 30),
            (98, 110),
            (88, 172),
            (76, 110),
            (70, 40),
            (66, -14),
        ]
        figure.shape([(side * x, y) for x, y in lock], HAIR)
    outline = curve(
        [(-90, -18), (-94, -66), (-62, -110), (0, -126), (62, -110), (94, -66), (90, -18)], False
    )
    tips = [
        (66, -34),
        (58, 2),
        (34, -40),
        (20, -8),
        (2, -46),
        (-16, -6),
        (-34, -42),
        (-58, 4),
        (-68, -34),
    ]
    figure.draw.polygon(figure.place([*outline, *tips]), fill=HAIR)
    figure.line(outline[::CURVE_STEPS] + [(90, -18)], 2.2)
    edge = [(90, -18), *tips, (-90, -18)]
    for start, end in pairwise(edge):
        figure.line([start, end], 2)
    for start, end in (((-6, -118), (2, -50)), ((-26, -112), (-34, -48)), ((20, -114), (34, -48))):
        middle = ((start[0] + end[0]) / 2 + end[0] * 0.12, (start[1] + end[1]) / 2)
        figure.line([start, middle, end], 1.6, HAIR_SHADE)
    figure.line([(-64, -80), (-40, -90), (-14, -94)], 5, HAIR_SHINE)
    figure.line([(14, -94), (34, -91), (50, -85)], 5, HAIR_SHINE)
    figure.line([(60, -62), (80, -50)], 7, HAIRPIN)
    figure.line([(57, -50), (77, -38)], 7, HAIRPIN)


def draw_heroine(image: Image.Image, center: Point, scale: float) -> None:
    """Draw the heroine from the waist up, with the middle of the face at the center."""
    figure = Figure(image, center, scale)
    draw_back_hair(figure)
    draw_clothes(figure)
    draw_face(figure)
    draw_front_hair(figure)
