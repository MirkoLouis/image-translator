"""Tests for paste, drag and drop, and Save in the main window.

The clipboard is always a fake, so the user's own is never read or changed.
"""

import logging
import socket
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QByteArray, QMetaType, QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QImage,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QMessageBox,
    QPushButton,
    QWidget,
)
from test_image_loading import encode, png_header_only
from test_main_window import (
    FakeWorker,
    block,
    choose,
    load,
    original,
    pick,
    shown_shade,
    status,
    translated,
    wait_for_jobs,
    widget,
)

from image_translator import image_loading
from image_translator.blocks import BlockStatus, ImageType
from image_translator.options import TranslatorModel
from image_translator.ui import image_input
from image_translator.ui.main_window import MainWindow

# PySide marks the only constructors of the drag events that it offers as deprecated.
pytestmark = pytest.mark.filterwarnings("ignore:Function. 'QDrag:DeprecationWarning")

WEB_LINK = "https://example.invalid/picture.png"
WEB_MESSAGE = "Web links are not opened. Copy the image itself and paste it."
NO_IMAGE = "Clipboard has no image"
CHOOSE = "Choose a type and a language to start."
SEVERAL = "Only the first image was loaded."
RUNNING = "Reading and translating…"
DONE = "Done: 1 block, 1.2 s, 0 skipped"
# The result of the block that `finished` reports, which was not translated.
OUTLINED = "Done: 1 block, 1.2 s, 1 skipped"
NOT_PNG = "Only PNG can be saved; use a name ending in .png."
FILE_NAME = "secret-title-秘密"


class FakeClipboard:
    """Holds what the test put there, in place of the real clipboard."""

    def __init__(self) -> None:
        """Start empty."""
        self.data = QMimeData()

    def mimeData(self) -> QMimeData:
        """What would be pasted."""
        return self.data


@pytest.fixture(autouse=True)
def clipboard(monkeypatch) -> FakeClipboard:
    """Replace the clipboard for every test here."""
    fake = FakeClipboard()
    monkeypatch.setattr(QApplication, "clipboard", staticmethod(lambda: fake))
    return fake


@pytest.fixture
def worker() -> FakeWorker:
    """The fake behind the window."""
    return FakeWorker()


@pytest.fixture
def window(qtbot, worker):
    """A shown window, closed after the test."""
    built = MainWindow(worker)
    qtbot.addWidget(built)
    built.resize(1000, 700)
    built.show()
    yield built
    end_drag(built)
    built.close()


def picture(shade: int = 60, width: int = 40, height: int = 30) -> QImage:
    """A one-color image as the clipboard would hold it."""
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(shade, shade, shade))
    return image


def image_file(folder: Path, name: str = "page.png", shade: int = 80) -> Path:
    """A small image file on disk."""
    path = folder / name
    Image.new("RGB", (50, 40), (shade, shade, shade)).save(path)
    return path


def mime(*, image: QImage | None = None, paths=(), links=()) -> QMimeData:
    """Clipboard or drag content."""
    data = QMimeData()
    urls = [QUrl.fromLocalFile(str(path)) for path in paths] + [QUrl(link) for link in links]
    if urls:
        data.setUrls(urls)
    if image is not None:
        data.setImageData(image)
    return data


ALL_ACTIONS = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction | Qt.DropAction.LinkAction


def end_drag(window: QWidget) -> None:
    """Leave the window, so that Qt forgets which widget accepted a drag.

    Qt keeps a bare pointer to it, and a later drop would crash once it is destroyed.
    """
    QApplication.sendEvent(window, QDragLeaveEvent())


def enter(window: QWidget, data: QMimeData, actions=ALL_ACTIONS) -> QDragEnterEvent:
    """Start a drag over the window."""
    end_drag(window)
    event = QDragEnterEvent(
        QPoint(5, 5), actions, data, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )
    return _send(window, event)


def move(window: QWidget, data: QMimeData) -> QDragMoveEvent:
    """Start a drag and move it, as Qt delivers a move only after an enter."""
    enter(window, data)
    event = QDragMoveEvent(
        QPoint(6, 6), ALL_ACTIONS, data, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )
    return _send(window, event)


def drop(window: QWidget, data: QMimeData) -> QDropEvent:
    """Drag content over the window and release it."""
    enter(window, data)
    event = QDropEvent(
        QPointF(5, 5),
        ALL_ACTIONS,
        data,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    return _send(window, event)


def _send(window: QWidget, event):
    """Deliver a drag event that starts out refused and proposing a move."""
    event.setDropAction(Qt.DropAction.MoveAction)
    event.ignore()
    QApplication.sendEvent(window, event)
    return event


def button(window: QWidget, name: str) -> QPushButton:
    """A button by its name."""
    return widget(window, QPushButton, name)


def paste(window: QWidget, clipboard: FakeClipboard, data: QMimeData) -> None:
    """Put content on the fake clipboard and press Paste."""
    clipboard.data = data
    button(window, "Paste").click()


def test_paste_accepts_image_and_copied_file(window, worker, clipboard, tmp_path):
    """Pixels and a copied image file are both loaded."""
    choose(window)
    paste(window, clipboard, mime(image=picture(60)))
    assert shown_shade(original(window)) == 60
    assert worker.jobs[0][0].shape == (30, 40, 3)
    assert worker.jobs[0][0].dtype == np.uint8
    paste(window, clipboard, mime(paths=[image_file(tmp_path, shade=80)]))
    assert shown_shade(original(window)) == 80
    assert worker.jobs[1][0].shape == (40, 50, 3)


def give(window: QWidget, clipboard: FakeClipboard, how: str, data: QMimeData) -> None:
    """Hand content to the window by pasting or dropping it."""
    if how == "paste":
        paste(window, clipboard, data)
    else:
        drop(window, data)


@pytest.mark.parametrize("how", ["paste", "drop"])
def test_local_file_is_preferred_to_pixels(window, worker, clipboard, dialog, tmp_path, how):
    """The file is loaded, so that Save knows it and refuses to overwrite it."""
    source = image_file(tmp_path, shade=80)
    before = source.read_bytes()
    choose(window)
    give(window, clipboard, how, mime(image=picture(60), paths=[source]))
    assert shown_shade(original(window)) == 80
    assert worker.jobs[0][0].shape == (40, 50, 3)
    assert len(worker.jobs) == 1
    worker.complete()
    dialog.answer = str(source)
    button(window, "Save as…").click()
    assert dialog.calls[-1][0] == str(tmp_path / "page_translated.png")
    assert source.read_bytes() == before
    assert "source" in status(window)


@pytest.mark.parametrize("how", ["paste", "drop"])
def test_unreadable_file_uses_pixels_and_stays_protected(
    window, worker, clipboard, dialog, tmp_path, how
):
    """The pixels are shown, and the file they came with is still the source."""
    source = tmp_path / "page.png"
    source.write_bytes(b"not an image")
    choose(window)
    give(window, clipboard, how, mime(image=picture(60), paths=[source]))
    assert shown_shade(original(window)) == 60
    assert len(worker.jobs) == 1
    worker.complete()
    dialog.answer = str(source)
    button(window, "Save as…").click()
    assert dialog.calls[-1][0] == str(tmp_path / "page_translated.png")
    assert source.read_bytes() == b"not an image"
    assert "source" in status(window)


@pytest.mark.parametrize("content", ["empty", "text", "link", "other file"])
def test_paste_without_image_shows_message(window, worker, clipboard, tmp_path, content):
    """Nothing is loaded and the current image stays."""
    load(window)
    other = tmp_path / "notes.txt"
    other.write_text("notes")
    data = QMimeData()
    if content == "text":
        data.setText(WEB_LINK)
    elif content == "link":
        data = mime(links=[WEB_LINK])
    elif content == "other file":
        data = mime(paths=[other])
    paste(window, clipboard, data)
    assert status(window) == f"{NO_IMAGE}. {RUNNING}"
    assert shown_shade(original(window)) == 100
    assert len(worker.jobs) == 1


def test_pasted_transparency_becomes_white(window, worker, clipboard):
    """Flattened the same way as a file."""
    choose(window)
    image = QImage(8, 6, QImage.Format.Format_ARGB32)
    image.fill(QColor(0, 0, 0, 0))
    paste(window, clipboard, mime(image=image))
    assert np.array_equal(worker.jobs[0][0], np.full((6, 8, 3), 255, dtype=np.uint8))


def test_pasted_colors_and_odd_widths_are_kept(window, worker, clipboard):
    """Channel order is RGB and row padding does not skew the image."""
    choose(window)
    image = QImage(5, 3, QImage.Format.Format_RGB888)
    image.fill(QColor(10, 20, 30))
    image.setPixelColor(4, 2, QColor(200, 100, 50))
    paste(window, clipboard, mime(image=image))
    array = worker.jobs[0][0]
    assert array.shape == (3, 5, 3)
    assert array[0, 0].tolist() == [10, 20, 30]
    assert array[2, 4].tolist() == [200, 100, 50]


@pytest.mark.parametrize("how", ["paste", "drop"])
def test_pasted_image_over_limit_is_rejected(window, worker, clipboard, monkeypatch, how):
    """Refused by its size, before any pixel is converted."""

    def forbidden(*arguments):
        """Fail if a conversion starts."""
        raise AssertionError("converted before the size check")

    load(window)
    monkeypatch.setattr(image_input, "flatten_image", forbidden)
    # One bit per pixel keeps the test's own memory small.
    huge = QImage(10_000, 5_001, QImage.Format.Format_Mono)
    huge.fill(0)
    assert huge.width() * huge.height() > image_loading.MAX_PIXELS
    if how == "paste":
        paste(window, clipboard, mime(image=huge))
    else:
        drop(window, mime(image=huge))
    assert status(window) == f"The image has more than 50 megapixels. {RUNNING}"
    assert shown_shade(original(window)) == 100
    assert len(worker.jobs) == 1
    assert QApplication.overrideCursor() is None


def test_drop_local_file_loads_it(window, worker, tmp_path):
    """The file is shown and translated, and the drop is a copy, never a move."""
    choose(window)
    path = image_file(tmp_path)
    assert drop(window, mime(paths=[path])).dropAction() == Qt.DropAction.CopyAction
    assert shown_shade(original(window)) == 80
    assert len(worker.jobs) == 1
    assert path.exists()


@pytest.mark.parametrize("stage", [enter, move])
def test_drag_shows_copy_only_for_usable_content(window, tmp_path, stage):
    """Images are copied; other files and plain text are refused."""
    choose(window)
    for data in (mime(image=picture()), mime(paths=[image_file(tmp_path)])):
        event = stage(window, data)
        assert event.isAccepted() and event.dropAction() == Qt.DropAction.CopyAction
    other = tmp_path / "notes.txt"
    other.write_text("notes")
    text = QMimeData()
    text.setText("words")
    for data in (mime(paths=[other]), mime(paths=[tmp_path]), text):
        assert not stage(window, data).isAccepted()


def test_drag_recognizes_an_image_without_a_suffix(window, tmp_path):
    """The content decides when the name says nothing."""
    path = image_file(tmp_path)
    bare = path.rename(tmp_path / "bare")
    assert enter(window, mime(paths=[bare])).isAccepted()


def test_drag_that_cannot_copy_is_refused(window, tmp_path):
    """A move would let the source delete the file."""
    data = mime(paths=[image_file(tmp_path)])
    assert not enter(window, data, Qt.DropAction.MoveAction).isAccepted()


def forbid_network(monkeypatch) -> None:
    """Make any use of a socket fail the test."""

    def forbidden(*arguments, **keywords):
        """Fail on any network use."""
        raise AssertionError("network used")

    for name in ("socket", "create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, forbidden)


def test_drop_web_link_is_not_fetched(window, worker, monkeypatch):
    """A message is shown and no socket is opened."""

    forbid_network(monkeypatch)
    load(window)
    data = mime(links=[WEB_LINK])
    event = enter(window, data)
    # Accepted so that the drop arrives, but not shown as a copy.
    assert event.isAccepted() and event.dropAction() == Qt.DropAction.LinkAction
    drop(window, data)
    assert status(window) == f"{WEB_MESSAGE} {RUNNING}"
    assert shown_shade(original(window)) == 100
    assert len(worker.jobs) == 1


def test_web_link_that_only_offers_copy_is_explained_without_a_copy_cursor(window):
    """With no link action the drag is refused and the reason is shown at once."""
    choose(window)
    event = enter(window, mime(links=[WEB_LINK]), Qt.DropAction.CopyAction)
    assert not event.isAccepted()
    assert status(window) == WEB_MESSAGE


@pytest.mark.parametrize("how", ["paste", "drop"])
def test_pixels_with_a_web_link_use_the_pixels(window, worker, clipboard, monkeypatch, how):
    """A browser offers both; the link is never fetched."""
    forbid_network(monkeypatch)
    choose(window)
    data = mime(image=picture(60), links=[WEB_LINK])
    assert enter(window, data).dropAction() == Qt.DropAction.CopyAction
    give(window, clipboard, how, data)
    assert shown_shade(original(window)) == 60
    assert len(worker.jobs) == 1


def test_drop_of_several_files_loads_the_first_and_says_so(window, worker, tmp_path):
    """The note stays with the job's messages and its result, and only for that load."""
    choose(window)
    first = image_file(tmp_path, "a.png", 80)
    second = image_file(tmp_path, "b.png", 90)
    drop(window, mime(paths=[first, second]))
    assert shown_shade(original(window)) == 80
    assert len(worker.jobs) == 1
    assert status(window) == f"{SEVERAL} Reading and translating…"
    worker.progress.emit("Drawing the translation…")
    assert status(window) == f"{SEVERAL} Drawing the translation…"
    worker.complete()
    assert status(window) == f"{SEVERAL} Done: 1 block, 1.2 s, 0 skipped"
    drop(window, mime(paths=[second]))
    assert status(window) == "Reading and translating…"


@pytest.mark.parametrize("content", ["file", "pixels"])
def test_input_is_ignored_until_selectors_are_set(window, worker, clipboard, tmp_path, content):
    """Paste is disabled, and a drop shows the same message as opening."""
    data = mime(image=picture()) if content == "pixels" else mime(paths=[image_file(tmp_path)])
    assert not button(window, "Paste").isEnabled()
    paste(window, clipboard, data)
    assert worker.jobs == []
    window.activateWindow()
    drop(window, data)
    assert status(window) == CHOOSE
    assert worker.jobs == [] and shown_shade(original(window)) is None
    choose(window)
    assert button(window, "Paste").isEnabled()


@pytest.mark.parametrize("place", ["original", "translated", "log", "status", "window"])
def test_drops_reach_the_window_from_anywhere(qtbot, window, place):
    """Qt gives a drag to the closest widget that takes drops; that is only the window."""
    button(window, "Show log").click()
    target = {
        "original": lambda: original(window).viewport(),
        "translated": lambda: translated(window).viewport(),
        "log": lambda: widget(window, QWidget, "Log").viewport(),
        "status": lambda: widget(window, QWidget, "Status"),
        "window": lambda: window,
    }[place]()
    while not target.acceptDrops():
        target = target.parentWidget()
    assert target is window


def test_no_child_of_the_window_takes_drops(window):
    """A widget that did would swallow drags over it."""
    takers = [child for child in window.findChildren(QWidget) if child.acceptDrops()]
    assert [child for child in takers if child.window() is window] == []


def test_save_is_disabled_without_result(qtbot, window, worker):
    """Enabled only while the shown translation belongs to the image and the choices."""
    save, save_as = button(window, "Save"), button(window, "Save as…")
    assert not save.isEnabled() and not save_as.isEnabled()
    load(window)
    assert not save.isEnabled()
    worker.complete()
    assert save.isEnabled() and save_as.isEnabled()
    pick(window, "Translator", TranslatorModel.OPUS)
    assert not save.isEnabled() and not save_as.isEnabled()
    wait_for_jobs(qtbot, worker, 2)
    assert not save.isEnabled()
    worker.failed.emit(2, "Broken.")
    assert not save.isEnabled()
    window.load_array(np.zeros((8, 8, 3), np.uint8), None)
    worker.complete()
    assert save.isEnabled()
    window.load_array(np.zeros((8, 8, 3), np.uint8), None)
    assert not save.isEnabled()


class SaveDialog:
    """Answers the save dialog and records what it was asked."""

    def __init__(self, monkeypatch) -> None:
        """Replace the dialog."""
        self.answer = ""
        self.calls: list[tuple[str, str]] = []
        monkeypatch.setattr(QFileDialog, "getSaveFileName", self.ask)

    def ask(self, parent, caption, start, file_filter):
        """Answer like a user."""
        self.calls.append((start, file_filter))
        return self.answer, file_filter


@pytest.fixture(autouse=True)
def dialog(monkeypatch) -> SaveDialog:
    """A scripted save dialog for every test, so that a real one never waits for an answer."""
    return SaveDialog(monkeypatch)


@pytest.fixture
def questions(monkeypatch) -> list:
    """Record replacement questions; the first entry is the answer to give."""
    asked = [QMessageBox.StandardButton.No]

    def ask(parent, title, text, *arguments):
        """Note the question and answer it."""
        asked.append(text)
        return asked[0]

    monkeypatch.setattr(QMessageBox, "question", ask)
    return asked


def finished(window, worker, source: Path | None = None) -> np.ndarray:
    """Load an image and complete its job with a block that gets an outline."""
    choose(window)
    if source is None:
        window.load_array(np.full((30, 40, 3), 100, np.uint8), None)
    else:
        window.load_path(source)
    return worker.complete([block(BlockStatus.FAILED)])


def test_saved_png_has_no_outlines_and_original_size(window, worker, dialog, tmp_path):
    """The file holds exactly the rendered array."""
    rendered = finished(window, worker)
    dialog.answer = str(tmp_path / "out.png")
    button(window, "Save").click()
    with Image.open(tmp_path / "out.png") as written:
        assert np.array_equal(np.asarray(written), rendered)
    assert status(window) == f"Saved out.png. {OUTLINED}"
    assert str(tmp_path) not in status(window)


def test_save_starts_in_the_source_folder_then_the_last_one(window, worker, dialog, tmp_path):
    """A file suggests its own folder; pasted pixels use the folder used last."""
    source = image_file(tmp_path, "page.jpg")
    finished(window, worker, source)
    button(window, "Save as…").click()
    assert dialog.calls[-1] == (str(tmp_path / "page_translated.png"), "PNG images (*.png)")
    (tmp_path / "out").mkdir()
    dialog.answer = str(tmp_path / "out" / "x.png")
    button(window, "Save as…").click()
    finished(window, worker)
    dialog.answer = ""
    button(window, "Save as…").click()
    assert dialog.calls[-1][0] == str(tmp_path / "out" / "translated.png")


def test_save_adds_the_missing_extension(window, worker, dialog, questions, tmp_path):
    """A bare name gets .png without a question when nothing is in the way."""
    finished(window, worker)
    dialog.answer = str(tmp_path / "out")
    button(window, "Save").click()
    assert [path.name for path in tmp_path.iterdir()] == ["out.png"]
    assert len(questions) == 1


@pytest.mark.parametrize("name", ["out.jpg", "out.png.bak", "out."])
def test_save_refuses_other_extensions(window, worker, dialog, tmp_path, name):
    """Nothing is written and the message says why."""
    finished(window, worker)
    dialog.answer = str(tmp_path / name)
    button(window, "Save").click()
    assert status(window) == f"{NOT_PNG} {OUTLINED}"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("replace", [False, True])
def test_save_asks_before_replacing_a_file_the_dialog_did_not(
    window, worker, dialog, questions, tmp_path, replace
):
    """Adding .png can reach a file the dialog never saw."""
    existing = tmp_path / "out.png"
    existing.write_bytes(b"old")
    finished(window, worker)
    if replace:
        questions[0] = QMessageBox.StandardButton.Yes
    dialog.answer = str(tmp_path / "out")
    button(window, "Save").click()
    assert len(questions) == 2 and "out.png" in questions[1]
    assert str(tmp_path) not in questions[1]
    assert (existing.read_bytes() != b"old") is replace


@pytest.mark.parametrize("name", ["page.png", "page"])
def test_save_over_the_source_is_refused_in_the_window(
    window, worker, dialog, questions, tmp_path, name
):
    """Also when only the added extension reaches it, and then without asking."""
    source = image_file(tmp_path)
    before = source.read_bytes()
    finished(window, worker, source)
    dialog.answer = str(tmp_path / name)
    button(window, "Save as…").click()
    assert source.read_bytes() == before
    assert "source" in status(window)
    assert len(questions) == 1


def test_save_failure_is_shown_without_the_path(window, worker, dialog, tmp_path):
    """A missing folder is explained by the file name alone."""
    finished(window, worker)
    dialog.answer = str(tmp_path / "no" / "out.png")
    button(window, "Save").click()
    assert status(window).startswith("Could not write out.png")
    assert str(tmp_path) not in status(window)
    assert QApplication.overrideCursor() is None


def test_shortcuts_paste_and_save(qtbot, window, worker, clipboard, dialog):
    """Ctrl+V pastes and Ctrl+S saves, also with the log focused; no file means a dialog."""
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    choose(window)
    button(window, "Show log").click()
    widget(window, QWidget, "Log").setFocus()
    clipboard.data = mime(image=picture())
    qtbot.keyClick(QApplication.focusWidget(), Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
    assert len(worker.jobs) == 1
    worker.complete()
    qtbot.keyClick(QApplication.focusWidget(), Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    assert len(dialog.calls) == 1
    qtbot.keyClick(
        QApplication.focusWidget(),
        Qt.Key.Key_S,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    assert len(dialog.calls) == 2


def test_input_and_save_are_logged_without_file_names(
    window, worker, clipboard, dialog, tmp_path, caplog
):
    """Sizes and results are logged; titles can appear in names, so those are not."""
    caplog.set_level(logging.DEBUG)
    folder = tmp_path / FILE_NAME
    folder.mkdir()
    source = image_file(folder, f"{FILE_NAME}.png")
    broken = folder / f"{FILE_NAME}-broken.png"
    broken.write_bytes(b"no")
    choose(window)
    window.load_path(source)
    paste(window, clipboard, mime(paths=[source]))
    paste(window, clipboard, mime(image=picture()))
    paste(window, clipboard, QMimeData())
    drop(window, mime(paths=[source]))
    drop(window, mime(paths=[broken]))
    drop(window, mime(links=[f"https://example.invalid/{FILE_NAME}"]))
    worker.complete()
    dialog.answer = str(folder / f"{FILE_NAME}-out.png")
    button(window, "Save as…").click()
    dialog.answer = str(folder / "missing" / f"{FILE_NAME}.png")
    button(window, "Save as…").click()
    dialog.answer = str(source)
    button(window, "Save as…").click()
    log = caplog.text
    assert "secret-title" not in log and "秘密" not in log
    for expected in (
        "Paste: loaded 50x40 pixels from a file.",
        "Paste: loaded 40x30 pixels.",
        "Paste: no image.",
        "Drop: loaded 50x40 pixels from a file.",
        "Drop: the file was not loaded.",
        "Drop: web link, not opened.",
        "Saved a 50x40 image",
        "Saving failed: ExportError",
    ):
        assert expected in log, expected
    assert not any(record.exc_info for record in caplog.records)


def test_type_change_after_a_drop_still_processes(qtbot, window, worker, tmp_path):
    """A dropped image is handled like an opened one."""
    choose(window)
    drop(window, mime(paths=[image_file(tmp_path)]))
    worker.complete()
    choose(window, ImageType.MANGA)
    wait_for_jobs(qtbot, worker, 2)
    assert worker.jobs[1][0] is worker.jobs[0][0]


QT_IMAGE = "application/x-qt-image"


class OfferedData(QMimeData):
    """What another program offers, as Qt's platform plugins hand it over: bytes by type.

    Like those, it also claims a Qt image for any image type, and decodes the bytes into
    one by their content when asked for it.
    """

    def __init__(self, offers: dict[str, bytes]) -> None:
        """Offer these types."""
        super().__init__()
        self._offers = offers

    def formats(self) -> list[str]:
        """The offered types, and Qt's own for any image."""
        offered = [*super().formats(), *self._offers]
        if QT_IMAGE not in offered and any(kind.startswith("image/") for kind in offered):
            offered.append(QT_IMAGE)
        return offered

    def hasFormat(self, kind: str) -> bool:
        """Whether a type is offered."""
        return kind in self.formats()

    def retrieveData(self, kind: str, preferred: QMetaType):
        """The bytes of a type, turned into an image where Qt would do that."""
        content = self._offers.get(kind)
        if kind == QT_IMAGE:
            content = content or next(
                (data for name, data in self._offers.items() if name.startswith("image/")), None
            )
            if content is not None and preferred.id() == QMetaType.Type.QImage.value:
                return QImage.fromData(content)
        if content is None:
            return super().retrieveData(kind, preferred)
        return QByteArray(content)


def svg_showing(path: Path) -> bytes:
    """An SVG whose only content is a picture read from a local file."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'
        f' width="50" height="40"><image xlink:href="{path}" width="50" height="40"/></svg>'
    ).encode()


@pytest.mark.parametrize("kind", ["image/svg+xml", "image/svg", QT_IMAGE])
@pytest.mark.parametrize("how", ["paste", "drop"])
def test_svg_is_not_decoded_and_reads_no_file(window, worker, clipboard, tmp_path, how, kind):
    """An SVG can name local files, so it is never rendered."""
    private = image_file(tmp_path, "private.png", 200)
    load(window)
    give(window, clipboard, how, OfferedData({kind: svg_showing(private)}))
    assert shown_shade(original(window)) == 100
    assert len(worker.jobs) == 1


@pytest.mark.parametrize("kind", ["image/svg+xml", "image/tiff", QT_IMAGE])
def test_drag_of_an_unaccepted_type_is_refused(window, kind):
    """The cursor follows the same rule as the drop."""
    choose(window)
    assert not enter(window, OfferedData({kind: b"bytes"})).isAccepted()


def test_tiff_only_is_no_image(window, worker, clipboard):
    """A type the app does not decode counts as nothing to paste."""
    choose(window)
    paste(window, clipboard, OfferedData({"image/tiff": encode(Image.new("RGB", (4, 4)), "TIFF")}))
    assert status(window) == NO_IMAGE
    assert worker.jobs == []


@pytest.mark.parametrize("image_format", ["PNG", "JPEG", "WEBP", "BMP"])
def test_offered_bytes_are_loaded(window, worker, clipboard, image_format):
    """The four decoded types are accepted from the clipboard and from a drag."""
    choose(window)
    content = encode(Image.new("RGB", (8, 6), (90, 90, 90)), image_format)
    data = OfferedData({f"image/{image_format.lower()}": content})
    assert enter(window, data).isAccepted()
    paste(window, clipboard, data)
    assert worker.jobs[0][0].shape == (6, 8, 3)


def test_offered_bytes_are_rotated_and_flattened_like_files(window, worker, clipboard):
    """EXIF rotation and transparency are handled by the file decoder."""
    choose(window)
    turned = Image.new("RGB", (8, 4))
    exif = turned.getexif()
    exif[0x0112] = 6
    paste(window, clipboard, OfferedData({"image/jpeg": encode(turned, "JPEG", exif=exif)}))
    assert worker.jobs[0][0].shape == (8, 4, 3)
    clear = Image.new("RGBA", (8, 4), (0, 0, 0, 0))
    paste(window, clipboard, OfferedData({"image/png": encode(clear, "PNG")}))
    assert np.array_equal(worker.jobs[1][0], np.full((4, 8, 3), 255, dtype=np.uint8))


@pytest.mark.parametrize("size", [(10_000, 5_001), (60_000, 60_000)])
@pytest.mark.parametrize("how", ["paste", "drop"])
def test_offered_image_over_limit_shows_the_limit(window, worker, clipboard, how, size):
    """Also at a size that Qt itself would refuse to decode."""
    load(window)
    give(window, clipboard, how, OfferedData({"image/png": png_header_only(*size)}))
    assert status(window) == f"The image has more than 50 megapixels. {RUNNING}"
    assert len(worker.jobs) == 1


@pytest.mark.parametrize("content", ["loaded", "unreadable"])
def test_renamed_source_is_not_overwritten(
    window, worker, clipboard, dialog, questions, tmp_path, content
):
    """The file is known by its identity, not only by the name it had."""
    source = image_file(tmp_path)
    if content == "loaded":
        finished(window, worker, source)
    else:
        source.write_bytes(b"not an image")
        choose(window)
        paste(window, clipboard, mime(image=picture(), paths=[source]))
        worker.complete()
    renamed = source.rename(tmp_path / "renamed.png")
    before = renamed.read_bytes()
    dialog.answer = str(renamed)
    button(window, "Save as…").click()
    assert renamed.read_bytes() == before
    assert "source" in status(window)


def test_save_writes_beside_the_original_without_asking(
    window, worker, dialog, questions, tmp_path
):
    """One press, the original's name, and only the name in the status."""
    source = image_file(tmp_path, "page.jpg")
    before = source.read_bytes()
    rendered = finished(window, worker, source)
    button(window, "Save").click()
    with Image.open(tmp_path / "page_translated.png") as written:
        assert np.array_equal(np.asarray(written), rendered)
    assert status(window) == f"Saved page_translated.png. {OUTLINED}"
    assert source.read_bytes() == before
    assert dialog.calls == [] and len(questions) == 1
    assert "_translated" in button(window, "Save").toolTip()


def test_saving_twice_keeps_both_and_old_files(window, worker, dialog, questions, tmp_path):
    """Existing names are passed over with a number; nothing is replaced."""
    source = image_file(tmp_path)
    (tmp_path / "page_translated.png").write_bytes(b"old")
    finished(window, worker, source)
    button(window, "Save").click()
    assert status(window) == f"Saved page_translated (2).png. {OUTLINED}"
    second = (tmp_path / "page_translated (2).png").read_bytes()
    button(window, "Save").click()
    assert status(window) == f"Saved page_translated (3).png. {OUTLINED}"
    assert (tmp_path / "page_translated.png").read_bytes() == b"old"
    assert (tmp_path / "page_translated (2).png").read_bytes() == second
    assert len(list(tmp_path.iterdir())) == 4
    assert dialog.calls == [] and len(questions) == 1


def test_save_with_a_long_japanese_name(window, worker, tmp_path):
    """81 characters leave no room for the ending, so the name is shortened."""
    source = image_file(tmp_path, f"{'あ' * 81}.jpg")
    finished(window, worker, source)
    button(window, "Save").click()
    button(window, "Save").click()
    saved = [path.name for path in tmp_path.iterdir() if path != source]
    assert len(saved) == 2 and all(name.startswith("あ" * 70) for name in saved)
    assert any(name.endswith("_translated (2).png") for name in saved)


def test_save_in_a_read_only_folder_suggests_save_as(window, worker, dialog, tmp_path):
    """The reason is shown without the folder, and nothing is left behind."""
    folder = tmp_path / "locked"
    folder.mkdir()
    finished(window, worker, image_file(folder))
    folder.chmod(0o500)
    try:
        button(window, "Save").click()
    finally:
        folder.chmod(0o700)
    assert status(window).startswith("Could not write page_translated.png (Permission denied).")
    assert "Save as…" in status(window)
    assert str(tmp_path) not in status(window)
    assert [path.name for path in folder.iterdir()] == ["page.png"]
    assert dialog.calls == []
    assert QApplication.overrideCursor() is None


@pytest.mark.parametrize("how", ["paste", "drop"])
def test_save_without_a_file_asks_where(window, worker, clipboard, dialog, tmp_path, how):
    """Pixels alone have no folder."""
    choose(window)
    give(window, clipboard, how, mime(image=picture()))
    worker.complete()
    dialog.answer = str(tmp_path / "out.png")
    button(window, "Save").click()
    assert [start for start, _ in dialog.calls] == ["translated.png"]
    assert (tmp_path / "out.png").exists()


def test_message_stays_through_progress_and_result(window, worker, clipboard):
    """A message about a paste is not replaced by the job that was already running."""
    load(window)
    paste(window, clipboard, QMimeData())
    worker.progress.emit("Drawing the translation…")
    assert status(window) == f"{NO_IMAGE}. Drawing the translation…"
    worker.complete()
    assert status(window) == f"{NO_IMAGE}. {DONE}"


def test_load_error_stays_beside_the_running_job(window, worker, tmp_path):
    """A file that cannot be read is still reported after the earlier job finishes."""
    load(window)
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"no")
    drop(window, mime(paths=[broken]))
    worker.complete()
    assert status(window) == f"The image is damaged or not a PNG, JPEG, WebP or BMP. {DONE}"


def test_message_stays_through_a_failure(window, worker, clipboard):
    """Also a failed job leaves the message of the last action in place."""
    load(window)
    paste(window, clipboard, mime(links=[WEB_LINK]))
    worker.failed.emit(1, "Broken.")
    assert status(window) == f"{NO_IMAGE}. Broken."


@pytest.mark.parametrize(
    "action", ["paste", "drop", "open", "save", "type", "reader", "translator"]
)
def test_message_goes_with_the_next_action(
    qtbot, window, worker, clipboard, monkeypatch, tmp_path, action
):
    """A new action or selection makes the old message stale."""
    load(window)
    worker.complete()
    paste(window, clipboard, QMimeData())
    assert NO_IMAGE in status(window)
    if action == "paste":
        paste(window, clipboard, mime(image=picture()))
    elif action == "drop":
        drop(window, mime(image=picture()))
    elif action == "open":
        chosen = str(image_file(tmp_path))
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *arguments: (chosen, ""))
        button(window, "Open image").click()
    elif action == "save":
        button(window, "Save as…").click()
        assert NO_IMAGE in status(window), "a cancelled dialog saves nothing"
        dialog_answer(monkeypatch, tmp_path / "out.png")
        button(window, "Save as…").click()
    elif action == "type":
        choose(window, ImageType.MANGA)
    elif action == "reader":
        widget(window, QComboBox, "Reader").setCurrentIndex(1)
    else:
        pick(window, "Translator", TranslatorModel.OPUS)
    assert NO_IMAGE not in status(window)


def dialog_answer(monkeypatch, target: Path) -> None:
    """Make the save dialog choose a file."""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *arguments: (str(target), ""))


def test_message_without_an_image_stands_alone(window, clipboard):
    """With no job there is nothing to add, and a selection brings the prompt back."""
    choose(window)
    paste(window, clipboard, QMimeData())
    assert status(window) == NO_IMAGE
    pick(window, "Translator", TranslatorModel.OPUS)
    assert status(window) == "Open an image to translate."
