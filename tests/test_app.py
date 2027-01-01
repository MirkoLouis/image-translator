"""Tests for the application entry point."""

import os
import signal

import pytest
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication

from image_translator import app as app_module
from image_translator.ui.main_window import MainWindow

EXIT_CODE = 7


class Recorder(QObject):
    """Collects the download messages."""

    def __init__(self, progress: app_module.DownloadProgress) -> None:
        """Listen to a progress relay."""
        super().__init__()
        self.messages: list[str] = []
        progress.message.connect(self.messages.append)


def test_download_progress_is_throttled_and_ends_at_the_full_size(qapp):
    """Reports arriving within a tenth of a second are dropped, except the last."""
    now = [0.0]
    progress = app_module.DownloadProgress(clock=lambda: now[0])
    recorder = Recorder(progress)
    for done in range(1, 100):
        now[0] = done * 0.01
        progress("encoder_model.onnx", done, 100)
    progress("encoder_model.onnx", 100, 100)
    assert 9 <= len(recorder.messages) <= 12
    assert recorder.messages[0] == "Downloading encoder_model.onnx: 1%"
    assert recorder.messages[-1] == "Downloading encoder_model.onnx: 100%"


def test_download_of_unknown_size_counts_megabytes(qapp):
    """Without a total there is no percentage."""
    progress = app_module.DownloadProgress()
    recorder = Recorder(progress)
    progress("model.zip", 5 * 1024 * 1024, 0)
    assert recorder.messages == ["Downloading model.zip: 5 MB"]


@pytest.fixture
def run_app(qapp, monkeypatch):
    """Run main() without entering the event loop and report the window it showed."""
    seen = {}

    def fake_exec(*arguments):
        """Note what exists while the loop would run."""
        windows = [
            item
            for item in QApplication.topLevelWidgets()
            if isinstance(item, MainWindow) and item.isVisible()
        ]
        seen["windows"] = windows
        seen["name"] = QApplication.applicationName()
        seen["pending"] = windows[0]._pending_path
        seen["sigint"] = signal.getsignal(signal.SIGINT)
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        seen["open_after_interrupt"] = windows[0].isVisible()
        return EXIT_CODE

    monkeypatch.setattr(QApplication, "exec", fake_exec)

    def run(arguments: list[str]):
        """Call main and return its exit code and what was seen."""
        return app_module.main(arguments), seen

    return run


def test_main_shows_the_window_and_returns_the_exit_code(run_app, tmp_path):
    """The path argument waits for the choices; Ctrl+C closes the window."""
    before = signal.getsignal(signal.SIGINT)
    path = tmp_path / "page.png"
    code, seen = run_app([str(path)])
    assert code == EXIT_CODE
    assert seen["name"] == "Image Translator"
    assert len(seen["windows"]) == 1
    assert seen["pending"] == path
    assert seen["sigint"] is not before
    assert not seen["open_after_interrupt"]
    assert signal.getsignal(signal.SIGINT) is before


def test_main_without_a_path(run_app):
    """The image is optional."""
    code, seen = run_app([])
    assert code == EXIT_CODE and seen["pending"] is None


def test_check_needs_no_display(monkeypatch):
    """A desktop's own Qt platform setting is overridden before Qt starts."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "wayland")
    seen = []

    def fake_check(create_pipeline):
        """Note the platform Qt would use."""
        seen.append(os.environ["QT_QPA_PLATFORM"])
        return EXIT_CODE

    monkeypatch.setattr(app_module, "run_check", fake_check)
    assert app_module.main(["--check"]) == EXIT_CODE
    assert seen == ["offscreen"]


def test_check_takes_no_image(capsys):
    """Combining them is a mistake, not a request to check that image."""
    with pytest.raises(SystemExit) as raised:
        app_module.main(["--check", "page.png"])
    assert raised.value.code == 2
    assert "--check" in capsys.readouterr().err
