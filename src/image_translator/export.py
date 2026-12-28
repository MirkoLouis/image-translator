"""Save a translated image as a PNG without harming any existing file."""

import itertools
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from image_translator.image_loading import FileIdentity, identity_of

PNG_SUFFIX = ".png"
# The longest file name that Linux file systems take, in bytes.
NAME_BYTE_LIMIT = 255


class ExportError(Exception):
    """The image was not saved; the message names no folder and can be shown to the user."""


def suggested_name(source: Path | None, number: int = 1) -> str:
    """The file name for the translation of an image; a number past 1 is added to it."""
    if source is None:
        return f"translated{PNG_SUFFIX}"
    count = f" ({number})" if number > 1 else ""
    ending = f"_translated{count}{PNG_SUFFIX}"
    return _shortened(source.stem, NAME_BYTE_LIMIT - len(os.fsencode(ending))) + ending


def _shortened(name: str, byte_limit: int) -> str:
    """The longest start of a name that fits the limit, cut between characters."""
    while len(os.fsencode(name)) > byte_limit:
        name = name[:-1]
    return name


def is_same_file(first: Path, second: Path) -> bool:
    """Whether two paths name one existing file, through links too."""
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def is_source(target: Path, source: Path | None, identity: FileIdentity | None) -> bool:
    """Whether a target is the source, by its path or by the identity it had when loaded."""
    if source is not None and is_same_file(source, target):
        return True
    return identity is not None and identity_of(target) == identity


def save_png(
    image: np.ndarray,
    target: Path,
    source: Path | None,
    source_identity: FileIdentity | None = None,
) -> None:
    """Write an RGB array to a PNG file that must not be the image it was made from."""
    if is_source(target, source, source_identity):
        raise ExportError("The source image is not overwritten; choose another file.")
    with _write_errors_named(target.name):
        write_png_atomically(image, target)


def save_beside(image: np.ndarray, source: Path) -> Path:
    """Write an RGB array as a new PNG in the source's folder, and return where.

    Nothing is ever replaced: a name that is taken is passed over for a numbered one.
    """
    with (
        _write_errors_named(suggested_name(source)),
        _temporary_png(image, source.parent) as temporary,
    ):
        for number in itertools.count(1):
            target = source.parent / suggested_name(source, number)
            try:
                _create_exclusively(temporary, target)
            except FileExistsError:
                continue
            return target


def write_png_atomically(image: np.ndarray, path: Path) -> None:
    """Write an RGB array as a PNG, keeping any old file until the new one is whole."""
    with _temporary_png(image, path.parent) as temporary:
        os.replace(temporary, path)


@contextmanager
def _write_errors_named(name: str) -> Iterator[None]:
    """Report a failed write by the file name and reason, without the folder."""
    try:
        yield
    except OSError as error:
        reason = error.strerror or type(error).__name__
        raise ExportError(f"Could not write {name} ({reason}).") from error


@contextmanager
def _temporary_png(image: np.ndarray, folder: Path) -> Iterator[Path]:
    """A finished PNG under a temporary name in a folder, removed afterwards if still there."""
    # Not derived from the target's name, which may already be as long as a name can be.
    temporary = folder / f".{uuid.uuid4().hex[:12]}.part"
    # "x" refuses an existing name and, unlike mkstemp, applies the usual permissions.
    output = temporary.open("xb")
    try:
        with output:
            Image.fromarray(image).save(output, format="PNG")
            output.flush()
            os.fsync(output.fileno())
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)


def _create_exclusively(finished: Path, target: Path) -> None:
    """Give a finished file a name that nothing has; FileExistsError if something does."""
    try:
        os.link(finished, target)
    except FileExistsError:
        raise
    except OSError:
        # Some file systems have no hard links.
        _copy_exclusively(finished, target)


def _copy_exclusively(finished: Path, target: Path) -> None:
    """Copy to a new file, removing it again if it cannot be written whole."""
    with finished.open("rb") as source:
        output = target.open("xb")
        try:
            with output:
                shutil.copyfileobj(source, output)
                output.flush()
                os.fsync(output.fileno())
        except OSError:
            target.unlink(missing_ok=True)
            raise
