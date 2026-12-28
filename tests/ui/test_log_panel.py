"""Tests for the log panel, alone and in the main window."""

import logging
import re
import threading
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QPlainTextEdit, QPushButton
from test_main_window import FakeWorker, choose, load, pick, widget

from image_translator.blocks import ImageType
from image_translator.image_loading import load_image_file
from image_translator.log import PACKAGE, get_logger
from image_translator.model_store import ModelStore
from image_translator.options import TranslatorModel
from image_translator.pipeline import contains_japanese, create_default_pipeline
from image_translator.ui.log_panel import LogPanel
from image_translator.ui.main_window import MainWindow
from image_translator.ui.worker import TranslationWorker

FIXTURES = Path(__file__).parents[1] / "fixtures"
LOGGER = get_logger("test_log_panel")
MODEL_WAIT_MS = 120_000


def text(panel: LogPanel) -> str:
    """Everything the panel shows."""
    return widget(panel, QPlainTextEdit, "Log").toPlainText()


def lines(panel: LogPanel) -> list[str]:
    """The shown lines."""
    return text(panel).splitlines()


@pytest.fixture
def package_logger() -> logging.Logger:
    """The package logger."""
    return logging.getLogger(PACKAGE)


@pytest.fixture
def panel(qtbot, package_logger):
    """A shown panel attached to the package logger, detached after the test."""
    built = LogPanel()
    qtbot.addWidget(built)
    built.resize(600, 200)
    built.show()
    built.attach(package_logger)
    yield built
    built.detach()


@pytest.fixture
def window(qtbot):
    """A shown window over a fake worker, closed after the test."""
    built = MainWindow(FakeWorker())
    qtbot.addWidget(built)
    built.resize(1000, 700)
    built.show()
    yield built
    built.close()


def log_panel(window: MainWindow) -> LogPanel:
    """The window's panel."""
    return window.findChildren(LogPanel)[0]


def test_records_from_the_worker_thread_appear(qtbot, panel, monkeypatch):
    """Delivered through a signal: the widget is only written on the GUI thread."""
    writers = []
    edit = widget(panel, QPlainTextEdit, "Log")
    original_append = edit.appendPlainText

    def append(line):
        """Note the thread that writes."""
        writers.append(threading.current_thread())
        original_append(line)

    monkeypatch.setattr(edit, "appendPlainText", append)
    thread = threading.Thread(target=LOGGER.debug, args=("Read %d blocks.", 3))
    thread.start()
    thread.join()
    assert writers == []
    qtbot.waitUntil(lambda: bool(lines(panel)))
    assert writers == [threading.main_thread()]
    assert re.fullmatch(r"\d\d:\d\d:\d\d\.\d{3} DEBUG Read 3 blocks\.", lines(panel)[0])


def test_only_the_last_5000_lines_are_kept(qtbot, panel):
    """Older lines are dropped."""
    for number in range(5010):
        LOGGER.info("Line %d.", number)
    qtbot.waitUntil(lambda: text(panel).endswith("Line 5009."))
    assert len(lines(panel)) == 5000
    assert lines(panel)[0].endswith("Line 10.")


def test_markup_in_a_record_is_shown_literally(qtbot, panel):
    """Records are plain text."""
    LOGGER.info("<b>bold</b> &amp;")
    qtbot.waitUntil(lambda: bool(text(panel)))
    assert "<b>bold</b> &amp;" in text(panel)


def test_tracebacks_are_left_out(qtbot, panel):
    """An exception's message could quote text from an image, so it is never shown."""
    try:
        raise ValueError("秘密")
    except ValueError:
        LOGGER.exception("It failed.")
    qtbot.waitUntil(lambda: bool(text(panel)))
    assert lines(panel)[0].endswith("ERROR It failed.")
    assert len(lines(panel)) == 1


def test_a_broken_record_does_not_raise(qtbot, panel, monkeypatch):
    """A logging call never fails because of the panel."""
    monkeypatch.setattr(logging, "raiseExceptions", False)
    LOGGER.info("%d", "not a number")
    LOGGER.info("Still working.")
    qtbot.waitUntil(lambda: "Still working." in text(panel))


def test_attaching_changes_only_the_given_logger(qtbot, package_logger):
    """DEBUG is set on the package logger alone, and restored when detached."""
    root_level, root_handlers = logging.root.level, list(logging.root.handlers)
    level, handlers = package_logger.level, list(package_logger.handlers)
    panel = LogPanel()
    qtbot.addWidget(panel)
    panel.attach(package_logger)
    assert package_logger.isEnabledFor(logging.DEBUG)
    assert (logging.root.level, logging.root.handlers) == (root_level, root_handlers)
    panel.detach()
    panel.detach()
    assert (package_logger.level, package_logger.handlers) == (level, handlers)


def test_follows_the_end_only_when_already_there(qtbot, panel):
    """Reading older lines is not interrupted by new ones."""
    scroll = widget(panel, QPlainTextEdit, "Log").verticalScrollBar()
    for number in range(100):
        LOGGER.info("Line %d.", number)
    qtbot.waitUntil(lambda: text(panel).endswith("Line 99."))
    assert scroll.value() == scroll.maximum() > 0
    scroll.setValue(3)
    LOGGER.info("Newer.")
    qtbot.waitUntil(lambda: text(panel).endswith("Newer."))
    assert scroll.value() == 3


def test_copy_and_clear(qtbot, panel):
    """Copy takes every line; Clear empties the panel."""
    LOGGER.info("One.")
    LOGGER.info("Two.")
    qtbot.waitUntil(lambda: len(lines(panel)) == 2)
    QApplication.clipboard().clear()
    widget(panel, QPushButton, "Copy").click()
    assert QApplication.clipboard().text() == text(panel)
    widget(panel, QPushButton, "Clear").click()
    assert text(panel) == ""


def test_panel_starts_hidden_and_show_log_toggles_it(qtbot, window):
    """The button and Ctrl+L show and hide it, and the text follows the state."""
    panel = log_panel(window)
    button = widget(window, QPushButton, "Show log")
    assert panel.isHidden() and button.text() == "Show log"
    button.click()
    assert panel.isVisible() and button.text() == "Hide log"
    button.click()
    assert panel.isHidden() and button.text() == "Show log"
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    qtbot.keyClick(window, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
    assert panel.isVisible() and button.text() == "Hide log"
    # The dock's own close button.
    panel.close()
    assert button.text() == "Show log"


def test_records_are_kept_while_the_panel_is_hidden(qtbot, window):
    """An error can be read afterwards, and the end is in view when first shown."""
    for number in range(100):
        LOGGER.info("Line %d.", number)
    qtbot.waitUntil(lambda: text(log_panel(window)).endswith("Line 99."))
    widget(window, QPushButton, "Show log").click()
    scroll = widget(window, QPlainTextEdit, "Log").verticalScrollBar()
    qtbot.waitUntil(lambda: scroll.value() == scroll.maximum() > 0)


def test_closing_detaches_the_handler(window, package_logger):
    """A closed window no longer listens."""
    window.close()
    assert all(isinstance(item, logging.NullHandler) for item in package_logger.handlers)
    assert package_logger.level == logging.NOTSET


def test_no_log_file_is_written(qtbot, window, tmp_path, monkeypatch):
    """The log lives in memory only."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    load(window)
    pick(window, "Translator", TranslatorModel.OPUS)
    LOGGER.error("Something happened.")
    qtbot.waitUntil(lambda: "Something happened." in text(log_panel(window)))
    window.close()
    assert list(tmp_path.iterdir()) == []
    assert not any(
        isinstance(item, logging.FileHandler) for item in logging.getLogger(PACKAGE).handlers
    )


@pytest.mark.models
def test_real_pipeline_through_the_window_logs_no_text(qtbot):
    """The screenshot fixture, with both translators, leaves no text in the log."""
    worker = TranslationWorker(
        lambda: create_default_pipeline(ModelStore(allow_download=False)),
        shutdown_timeout_ms=MODEL_WAIT_MS,
    )
    window = MainWindow(worker)
    qtbot.addWidget(window)
    results, failures = [], []
    worker.finished.connect(lambda number, result, rendered: results.append(result))
    worker.failed.connect(lambda number, message: failures.append(message))
    try:
        choose(window, ImageType.SCREENSHOT)
        window.load_array(load_image_file(FIXTURES / "screenshot_two_lines.png"), None)
        qtbot.waitUntil(lambda: bool(results or failures), timeout=MODEL_WAIT_MS)
        pick(window, "Translator", TranslatorModel.OPUS)
        qtbot.waitUntil(lambda: len(results) == 2 or bool(failures), timeout=MODEL_WAIT_MS)
        assert failures == []
        qtbot.waitUntil(lambda: text(log_panel(window)).count("Run finished") == 2)
        log = text(log_panel(window))
        assert "OPUS-MT" in log and "LFM2" in log
        assert not contains_japanese(log)
        for result in results:
            assert result.translated_count >= 1
            for found in result.blocks:
                assert found.source_text and found.source_text not in log
                if found.translation:
                    assert found.translation not in log
    finally:
        window.close()
