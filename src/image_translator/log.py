"""Shared logging for every step; records hold numbers and names, never text from images."""

import logging
import traceback
from collections.abc import Iterator
from contextlib import contextmanager

from image_translator.image_loading import ImageLoadError
from image_translator.model_store import ModelError

PACKAGE = "image_translator"
# Their messages are written by the app and hold nothing that was read from an image.
_SAFE_ERRORS = (ModelError, ImageLoadError)

# Without a handler, Python would print warnings and errors to stderr unasked.
logging.getLogger(PACKAGE).addHandler(logging.NullHandler())


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the package logger."""
    if name == PACKAGE or name.startswith(f"{PACKAGE}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{PACKAGE}.{name}")


@contextmanager
def logging_to(handler: logging.Handler) -> Iterator[None]:
    """Send every record of the package to a handler for the length of a block."""
    package = logging.getLogger(PACKAGE)
    level = package.level
    package.addHandler(handler)
    package.setLevel(logging.DEBUG)
    try:
        yield
    finally:
        package.removeHandler(handler)
        package.setLevel(level)


def describe_error(error: BaseException) -> str:
    """Name an error and where it was raised, leaving out messages that could quote text."""
    kind = type(error).__name__
    if isinstance(error, _SAFE_ERRORS):
        description = f"{kind}: {error}"
    else:
        frames = [
            f"{frame.f_code.co_filename}:{line}"
            for frame, line in traceback.walk_tb(error.__traceback__)
        ]
        description = f"{kind} at {', '.join(frames)}" if frames else kind
    if error.__cause__ is None:
        return description
    return f"{description}; caused by {describe_error(error.__cause__)}"
