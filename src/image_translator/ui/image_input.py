"""What clipboard and drag content offers, and pixels from it as an RGB array.

Content comes from other programs and is untrusted. Links are only looked at, never
fetched. Image bytes are decoded by the file decoder and only in its formats, as Qt's
decoders take many more, among them SVG, which reads other local files.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QMimeData, QMimeDatabase
from PySide6.QtGui import QImage, QPixmap

from image_translator.image_loading import (
    check_pixel_count,
    flatten_image,
    load_image_bytes,
)

# The types of the formats that image_loading decodes, the preferred one first.
_IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/bmp")
# Qt's own type for an image that is already decoded.
_QT_IMAGE_TYPE = "application/x-qt-image"


@dataclass(frozen=True)
class ImageInput:
    """The image found in some content: a local file, pixels, or both.

    Pixels are either encoded bytes or an image that was already decoded in memory.
    """

    path: Path | None = None
    encoded: bytes | None = None
    decoded: QImage | None = None
    # Image files offered, of which only the first is used.
    file_count: int = 0

    @property
    def has_pixels(self) -> bool:
        """Whether the content holds the image itself."""
        return self.encoded is not None or self.decoded is not None


def find_input(data: QMimeData) -> ImageInput | None:
    """The image to load; None if there is none.

    A local file is preferred to pixels, so that the caller knows which file it must not
    overwrite. Pixels offered with it are kept in case the file cannot be loaded.
    """
    paths = _image_files(data)
    encoded = _encoded_image(data)
    decoded = _decoded_image(data) if encoded is None else None
    found = ImageInput(paths[0] if paths else None, encoded, decoded, len(paths))
    if found.path is None and not found.has_pixels:
        return None
    return found


def can_use(data: QMimeData) -> bool:
    """Whether the content offers an image, without decoding it."""
    return (
        any(data.hasFormat(kind) for kind in _IMAGE_TYPES)
        or _offers_decoded_image(data)
        or bool(_image_files(data))
    )


def decode_pixels(found: ImageInput) -> np.ndarray:
    """The pixels of found content as an RGB array, under the rules of image files."""
    if found.encoded is not None:
        return load_image_bytes(found.encoded)
    return pixels_to_array(found.decoded)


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


def _encoded_image(data: QMimeData) -> bytes | None:
    """The image bytes of the first accepted type that has any."""
    for kind in _IMAGE_TYPES:
        if not data.hasFormat(kind):
            continue
        content = data.data(kind).data()
        if content:
            return content
    return None


def _offers_decoded_image(data: QMimeData) -> bool:
    """Whether the content is an image in memory, which Qt hands over without decoding.

    Another program offers bytes under some type, which Qt would decode by their content,
    whatever the type is called.
    """
    if not data.hasImage() or any(kind.startswith("image/") for kind in data.formats()):
        return False
    return data.data(_QT_IMAGE_TYPE).isEmpty()


def _decoded_image(data: QMimeData) -> QImage | None:
    """The image in memory, if there is one."""
    if not _offers_decoded_image(data):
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
    return QMimeDatabase().mimeTypeForFile(str(path)).name() in _IMAGE_TYPES
