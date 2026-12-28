"""What clipboard and drag content offers, and pixels from it as an RGB array.

Content comes from other programs and is untrusted. Links are only looked at, never
fetched.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QMimeData, QMimeDatabase
from PySide6.QtGui import QImage, QPixmap

from image_translator.image_loading import check_pixel_count, flatten_image

# The types of the formats that image_loading decodes.
_FILE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/bmp"})


@dataclass(frozen=True)
class ImageInput:
    """The image found in some content: a local file, pixels, or both."""

    pixels: QImage | None = None
    path: Path | None = None
    # Image files offered, of which only the first is used.
    file_count: int = 0


def find_input(data: QMimeData) -> ImageInput | None:
    """The image to load; None if there is none.

    A local file is preferred to pixels, so that the caller knows which file it must not
    overwrite. Pixels offered with it are kept in case the file cannot be loaded.
    """
    pixels = _pixels(data)
    paths = _image_files(data)
    if pixels is None and not paths:
        return None
    return ImageInput(pixels, paths[0] if paths else None, len(paths))


def can_use(data: QMimeData) -> bool:
    """Whether the content offers an image, without reading its pixels."""
    return data.hasImage() or bool(_image_files(data))


def has_web_link(data: QMimeData) -> bool:
    """Whether the content links to something that is not a local file."""
    return any(url.scheme() and not url.isLocalFile() for url in data.urls())


def pixels_to_array(image: QImage) -> np.ndarray:
    """Copy a QImage to an RGB array, under the limit and flattening of image files."""
    check_pixel_count(image.width(), image.height())
    rgba = image.convertToFormat(QImage.Format.Format_RGBA8888)
    view = Image.frombuffer(
        "RGBA",
        (rgba.width(), rgba.height()),
        rgba.constBits(),
        "raw",
        "RGBA",
        rgba.bytesPerLine(),
        1,
    )
    return flatten_image(view)


def _pixels(data: QMimeData) -> QImage | None:
    """The image data in the content, if it can be read."""
    if not data.hasImage():
        return None
    image = data.imageData()
    if isinstance(image, QPixmap):
        image = image.toImage()
    if not isinstance(image, QImage) or image.isNull():
        return None
    return image


def _image_files(data: QMimeData) -> list[Path]:
    """The local image files in the content, in the order given."""
    paths = [Path(url.toLocalFile()) for url in data.urls() if url.isLocalFile()]
    return [path for path in paths if _is_image_file(path)]


def _is_image_file(path: Path) -> bool:
    """Whether a path is a regular file whose name or content says it is a readable image."""
    # Checked first, as looking into a FIFO or device could block.
    if not path.is_file():
        return False
    return QMimeDatabase().mimeTypeForFile(str(path)).name() in _FILE_TYPES
