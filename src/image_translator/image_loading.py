"""Safe decoding of untrusted image files and bytes into RGB arrays."""

import io
import logging
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_PIXELS = 50_000_000
ALLOWED_FORMATS = ("PNG", "JPEG", "WEBP", "BMP")

# The device and inode of a file, which stay the same when it is renamed.
FileIdentity = tuple[int, int]

# log.py imports this module for its error type, so it cannot be imported back.
_logger = logging.getLogger(__name__)

_TOO_LARGE_FILE = "The image is larger than 50 MB."
_TOO_MANY_PIXELS = "The image has more than 50 megapixels."


class ImageLoadError(Exception):
    """An image cannot be loaded; the message is safe to show to the user."""


def identity_of(path: Path) -> FileIdentity | None:
    """The identity of the file at a path, through links too; None if there is none."""
    try:
        return _identity(path.stat())
    except OSError:
        return None


def load_image_file(
    path: Path, on_open: Callable[[FileIdentity], None] | None = None
) -> np.ndarray:
    """Load an image file as an RGB uint8 array.

    on_open receives the identity of the file that is read, also when decoding it fails.
    """
    try:
        # Opening a FIFO or device could block or never end.
        if not path.is_file():
            raise ImageLoadError("The image file does not exist or is not a regular file.")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ImageLoadError(_TOO_LARGE_FILE)
        with path.open("rb") as handle:
            if on_open is not None:
                on_open(_identity(os.fstat(handle.fileno())))
            # One byte over the limit, so a file that grew after stat() is still refused.
            data = handle.read(MAX_FILE_BYTES + 1)
    except OSError as error:
        raise ImageLoadError("The image file could not be read.") from error
    return load_image_bytes(data)


def _identity(status: os.stat_result) -> FileIdentity:
    """The identity in a file's status."""
    return status.st_dev, status.st_ino


def load_image_bytes(data: bytes) -> np.ndarray:
    """Decode image bytes as an upright RGB uint8 array on a white background."""
    if len(data) > MAX_FILE_BYTES:
        raise ImageLoadError(_TOO_LARGE_FILE)
    try:
        return _decode(data)
    except ImageLoadError:
        raise
    except Image.DecompressionBombError as error:
        raise ImageLoadError(_TOO_MANY_PIXELS) from error
    # Pillow's decoders raise many unrelated types on hostile input.
    except Exception as error:
        raise ImageLoadError("The image is damaged or not a PNG, JPEG, WebP or BMP.") from error


def check_pixel_count(width: int, height: int) -> None:
    """Refuse an image with more pixels than the limit."""
    if width * height > MAX_PIXELS:
        raise ImageLoadError(_TOO_MANY_PIXELS)


def flatten_image(image: Image.Image) -> np.ndarray:
    """Copy an image to an RGB uint8 array, compositing any transparency on white."""
    return np.array(_to_rgb(image))


def _decode(data: bytes) -> np.ndarray:
    """Check the header size, then decode the first frame."""
    with Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS) as image:
        width, height = image.size
        check_pixel_count(width, height)
        image.load()
        pixels = flatten_image(ImageOps.exif_transpose(image))
        _logger.info(
            "Image loaded: %s, %dx%d pixels, %d bytes.",
            image.format,
            pixels.shape[1],
            pixels.shape[0],
            len(data),
        )
        return pixels


def _to_rgb(image: Image.Image) -> Image.Image:
    """Convert to 8-bit RGB, compositing any transparency on white."""
    if image.mode.startswith("I;16"):
        image = _to_eight_bit(image)
    if not image.has_transparency_data:
        return image.convert("RGB")
    foreground = image.convert("RGBA")
    background = Image.new("RGBA", foreground.size, "white")
    return Image.alpha_composite(background, foreground).convert("RGB")


def _to_eight_bit(image: Image.Image) -> Image.Image:
    """Scale 16-bit grayscale to 8 bits, turning the transparent key value white."""
    # convert() would clip every value above 255 to white.
    pixels = np.asarray(image)
    shades = (pixels >> 8).astype(np.uint8)
    # The key has 16 bits, so it has to be matched before the low byte is dropped.
    key = image.info.get("transparency")
    if key is not None:
        shades[pixels == key] = 255
    return Image.fromarray(shades)
