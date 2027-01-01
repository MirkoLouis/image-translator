"""Start the desktop app."""

import argparse
import os
import signal
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication

from image_translator.model_store import MEGABYTE, ModelStore
from image_translator.pipeline import Pipeline, create_default_pipeline
from image_translator.self_check import run_check
from image_translator.ui.main_window import MainWindow
from image_translator.ui.worker import TranslationWorker

APP_NAME = "Image Translator"
# The window's preferred size, limited to this share of a smaller screen.
PREFERRED_WIDTH, PREFERRED_HEIGHT = 1400, 900
SCREEN_SHARE = 0.9
PROGRESS_INTERVAL_SECONDS = 0.1
# How often Python gets to run, so that it notices Ctrl+C while Qt waits.
SIGNAL_CHECK_MS = 200


class DownloadProgress(QObject):
    """Turns download callbacks from the worker thread into a few messages a second."""

    message = Signal(str)

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Start ready to report."""
        super().__init__()
        self._clock = clock
        self._reported = float("-inf")

    def __call__(self, name: str, done: int, total: int) -> None:
        """Report the first and the last step, and in between only now and then."""
        now = self._clock()
        if done != total and now - self._reported < PROGRESS_INTERVAL_SECONDS:
            return
        self._reported = now
        amount = f"{done * 100 // total}%" if total else f"{done // MEGABYTE} MB"
        self.message.emit(f"Downloading {name}: {amount}")


def _create_pipeline(progress: DownloadProgress) -> Pipeline:
    """The real pipeline, reporting its downloads."""
    return create_default_pipeline(ModelStore(on_progress=progress))


@contextmanager
def _closing_on_interrupt(application: QApplication) -> Iterator[None]:
    """Let Ctrl+C in the terminal close the windows and end the app."""

    def close(*arguments: object) -> None:
        """Close as the user would, so that the worker is shut down."""
        application.closeAllWindows()
        application.quit()

    previous = signal.signal(signal.SIGINT, close)
    wake = QTimer()
    wake.timeout.connect(lambda: None)
    wake.start(SIGNAL_CHECK_MS)
    try:
        yield
    finally:
        wake.stop()
        signal.signal(signal.SIGINT, previous)


def _resize_for_screen(window: MainWindow) -> None:
    """Give the window a comfortable size that still fits the screen."""
    available = window.screen().availableGeometry()
    window.resize(
        min(PREFERRED_WIDTH, int(available.width() * SCREEN_SHARE)),
        min(PREFERRED_HEIGHT, int(available.height() * SCREEN_SHARE)),
    )


def main(arguments: list[str] | None = None) -> int:
    """Show the window and return the exit code once it is closed."""
    parser = argparse.ArgumentParser(
        prog="image-translator", description="Translate Japanese screenshots and manga pages."
    )
    parser.add_argument("image", type=Path, nargs="?", help="image to open")
    parser.add_argument(
        "--check", action="store_true", help="test this installation without opening a window"
    )
    chosen = parser.parse_args(arguments)
    if chosen.check:
        if chosen.image is not None:
            parser.error("--check does not take an image.")
        # Replaces the desktop's setting too, so that it also works where there is no display.
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        return run_check(lambda: create_default_pipeline(ModelStore()))

    application = QApplication.instance() or QApplication(sys.argv[:1])
    application.setApplicationName(APP_NAME)
    progress = DownloadProgress()
    worker = TranslationWorker(partial(_create_pipeline, progress))
    window = MainWindow(worker)
    progress.message.connect(window.show_download_progress, Qt.ConnectionType.QueuedConnection)
    _resize_for_screen(window)
    if chosen.image is not None:
        window.open_when_ready(chosen.image)
    window.show()
    try:
        with _closing_on_interrupt(application):
            return application.exec()
    finally:
        # Also stops the worker if the loop ended without closing the window.
        worker.shutdown()


if __name__ == "__main__":
    sys.exit(main())
