"""Save a translated image as a PNG without harming any existing file."""

import os
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

PNG_SUFFIX = ".png"


class ExportError(Exception):
    """The image was not saved; the message names no folder and can be shown to the user."""


def suggested_name(source: Path | None) -> str:
    """The file name to offer for the translation of an image."""
    if source is None:
        return f"translated{PNG_SUFFIX}"
    return f"{source.stem}_translated{PNG_SUFFIX}"


def is_same_file(first: Path, second: Path) -> bool:
    """Whether two paths name one existing file, through links too."""
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def save_png(image: np.ndarray, target: Path, source: Path | None) -> None:
    """Write an RGB array to a PNG file that must not be the image it was made from."""
    if source is not None and is_same_file(source, target):
        raise ExportError("The source image is not overwritten; choose another file.")
    try:
        write_png_atomically(image, target)
    except OSError as error:
        reason = error.strerror or type(error).__name__
        raise ExportError(f"Could not write {target.name} ({reason}).") from error


def write_png_atomically(image: np.ndarray, path: Path) -> None:
    """Write an RGB array as a PNG, keeping any old file until the new one is whole."""
    # Not derived from the target's name, which may already be as long as a name can be.
    temporary = path.with_name(f".{uuid.uuid4().hex[:12]}.part")
    # "x" refuses an existing name and, unlike mkstemp, applies the usual permissions.
    output = temporary.open("xb")
    try:
        with output:
            Image.fromarray(image).save(output, format="PNG")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
