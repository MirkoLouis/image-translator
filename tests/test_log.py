"""Tests for the shared logging helpers."""

import io
import logging

import pytest

from image_translator.image_loading import ImageLoadError
from image_translator.log import describe_error, get_logger, logging_to
from image_translator.model_store import ModelError

SECRET = "秘密の文章"


def _raised(error: Exception) -> Exception:
    """The same error after it has been raised, so that it has a traceback."""
    try:
        raise error
    except type(error) as caught:
        return caught


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("image_translator.pipeline", "image_translator.pipeline"),
        ("image_translator", "image_translator"),
        ("pipeline", "image_translator.pipeline"),
    ],
)
def test_loggers_live_under_the_package(name, expected):
    """One handler on the package logger sees every step."""
    assert get_logger(name).name == expected


def test_package_logger_is_silent_until_asked():
    """A NullHandler keeps records away from the last-resort handler."""
    package = logging.getLogger("image_translator")
    assert any(isinstance(handler, logging.NullHandler) for handler in package.handlers)
    assert package.propagate


def test_describe_error_omits_the_message():
    """The type and each frame's file and line are given, never the message."""
    error = _raised(RuntimeError(f"cannot translate {SECRET}"))
    description = describe_error(error)
    assert SECRET not in description and "cannot translate" not in description
    assert description.startswith("RuntimeError at ")
    assert f"{__file__}:{error.__traceback__.tb_lineno}" in description


def test_describe_error_omits_the_message_of_the_cause():
    """A chained error is named, and its message is left out too."""
    error = ModelError("The model failed.")
    error.__cause__ = ValueError(SECRET)
    description = describe_error(error)
    assert "caused by ValueError" in description
    assert SECRET not in description


@pytest.mark.parametrize("kind", [ModelError, ImageLoadError])
def test_describe_error_includes_messages_written_for_the_user(kind):
    """These two types only carry messages composed by the app."""
    assert describe_error(kind("Run the download.")) == f"{kind.__name__}: Run the download."


def test_logging_to_attaches_a_handler_only_for_its_block():
    """The handler gets debug records, then the logger is left as it was."""
    stream = io.StringIO()
    package = logging.getLogger("image_translator")
    before = (list(package.handlers), package.level)
    with logging_to(logging.StreamHandler(stream)):
        get_logger("image_translator.test").debug("Step %d.", 1)
    get_logger("image_translator.test").debug("Step %d.", 2)
    assert stream.getvalue() == "Step 1.\n"
    assert (list(package.handlers), package.level) == before
