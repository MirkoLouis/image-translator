"""Tests for the main window, with a fake worker."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QLabel,
    QPushButton,
    QRadioButton,
    QWidget,
)

from image_translator.blocks import BlockStatus, Box, ImageType, TextBlock
from image_translator.options import (
    Device,
    PipelineOptions,
    ReaderModel,
    TranslatorModel,
)
from image_translator.overlay import RenderedOverlay
from image_translator.pipeline import PipelineResult
from image_translator.ui import main_window as main_window_module
from image_translator.ui.image_pane import ImagePane
from image_translator.ui.main_window import MainWindow

SCREENSHOT_READERS = [ReaderModel.V6, ReaderModel.V4, ReaderModel.V4_FAST, ReaderModel.V5]
MANGA_READERS = [ReaderModel.MANGA_LARGE, ReaderModel.MANGA_SMALL]


class FakeWorker(QObject):
    """Records submitted jobs; a test delivers their outcomes."""

    finished = Signal(int, object, object)
    failed = Signal(int, str)
    progress = Signal(str)

    def __init__(self) -> None:
        """Start with nothing submitted."""
        super().__init__()
        self.jobs: list[tuple[np.ndarray, PipelineOptions]] = []
        self.shutdowns = 0

    def submit(self, image: np.ndarray, options: PipelineOptions) -> int:
        """Record the job and number it."""
        self.jobs.append((image, options))
        return len(self.jobs)

    def shutdown(self) -> bool:
        """Count the calls."""
        self.shutdowns += 1
        return True

    def complete(
        self,
        blocks: list[TextBlock] | None = None,
        drawn_boxes: tuple[Box | None, ...] | None = None,
        **result,
    ) -> np.ndarray:
        """Finish the newest job and return the image it rendered."""
        image = self.jobs[-1][0]
        rendered = 255 - image
        outcome = PipelineResult(
            [block()] if blocks is None else blocks, result.pop("elapsed", 1.2), **result
        )
        if drawn_boxes is None:
            drawn_boxes = (None,) * len(outcome.blocks)
        self.finished.emit(len(self.jobs), outcome, RenderedOverlay(rendered, drawn_boxes))
        return rendered


def block(status: BlockStatus = BlockStatus.TRANSLATED) -> TextBlock:
    """A processed block inside the test image."""
    box = Box(10, 10, 60, 40)
    return TextBlock(box, box, "こんにちは", 0.9, "Hello", status)


def gray_image(width: int = 1000, height: int = 800, shade: int = 100) -> np.ndarray:
    """A one-color RGB image."""
    return np.full((height, width, 3), shade, dtype=np.uint8)


def image_file(folder: Path, name: str = "page.png") -> Path:
    """A small PNG on disk."""
    path = folder / name
    Image.fromarray(gray_image(120, 80)).save(path)
    return path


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
    return built


def widget(window: QWidget, kind: type, name: str):
    """The one control of a kind with an accessible name."""
    found = [item for item in window.findChildren(kind) if item.accessibleName() == name]
    assert len(found) == 1, f"{name}: {len(found)} controls"
    return found[0]


def type_button(window: QWidget, image_type: ImageType) -> QRadioButton:
    """The radio button of an image type."""
    return widget(window, QRadioButton, image_type.value.title())


def combo(window: QWidget, name: str) -> QComboBox:
    """A dropdown by name."""
    return widget(window, QComboBox, name)


def items(dropdown: QComboBox) -> list[str]:
    """The labels of a dropdown."""
    return [dropdown.itemText(index) for index in range(dropdown.count())]


def status(window: QWidget) -> str:
    """The status text."""
    return widget(window, QLabel, "Status").text()


def original(window: QWidget) -> ImagePane:
    """The left pane."""
    return widget(window, ImagePane, "Original image")


def translated(window: QWidget) -> ImagePane:
    """The right pane."""
    return widget(window, ImagePane, "Translated image")


def shown_shade(pane: ImagePane) -> int | None:
    """The first pixel's red value of the image in a pane, or None without one."""
    for item in pane.scene().items():
        if isinstance(item, QGraphicsPixmapItem):
            return item.pixmap().toImage().pixelColor(0, 0).red()
    return None


def regions(pane: ImagePane) -> list[QGraphicsRectItem]:
    """The hover areas in a pane."""
    return [item for item in pane.scene().items() if isinstance(item, QGraphicsRectItem)]


def outlined(pane: ImagePane) -> list[bool]:
    """Whether each hover area is drawn."""
    return [region.pen().style() != Qt.PenStyle.NoPen for region in regions(pane)]


def choose(window: QWidget, image_type: ImageType = ImageType.SCREENSHOT) -> None:
    """Select a type and the language."""
    type_button(window, image_type).setChecked(True)
    combo(window, "Language").setCurrentIndex(0)


def pick(window: QWidget, name: str, value) -> None:
    """Select a choice in a dropdown by its value."""
    dropdown = combo(window, name)
    dropdown.setCurrentIndex(dropdown.findData(value))


def wait_for_jobs(qtbot, worker: FakeWorker, count: int) -> None:
    """Wait until the window has submitted, and check that it submits no more."""
    qtbot.waitUntil(lambda: len(worker.jobs) >= count)
    qtbot.wait(20)
    assert len(worker.jobs) == count


def load(window: MainWindow, image: np.ndarray | None = None) -> np.ndarray:
    """Choose a screenshot and load an array."""
    choose(window)
    image = gray_image() if image is None else image
    window.load_array(image, None)
    return image


def test_input_is_disabled_until_type_and_language_are_chosen(window, worker, tmp_path):
    """Neither is preselected, and opening needs both."""
    open_button = widget(window, QPushButton, "Open image")
    assert not type_button(window, ImageType.SCREENSHOT).isChecked()
    assert not type_button(window, ImageType.MANGA).isChecked()
    assert combo(window, "Language").currentIndex() == -1
    assert combo(window, "Language").placeholderText() == "Select language"
    assert not combo(window, "Reader").isEnabled() and combo(window, "Reader").count() == 0
    assert not open_button.isEnabled()
    window.load_path(image_file(tmp_path))
    assert worker.jobs == [] and shown_shade(original(window)) is None
    type_button(window, ImageType.SCREENSHOT).setChecked(True)
    assert not open_button.isEnabled()
    combo(window, "Language").setCurrentIndex(0)
    assert open_button.isEnabled()


def test_language_alone_does_not_enable_input(window):
    """The type is needed as well."""
    combo(window, "Language").setCurrentIndex(0)
    assert not widget(window, QPushButton, "Open image").isEnabled()


def test_japanese_is_the_only_language(window):
    """One entry."""
    assert items(combo(window, "Language")) == ["Japanese"]


def test_original_appears_before_translation_finishes(window, worker):
    """The left pane is filled at once, the right one when the result arrives."""
    image = load(window)
    assert shown_shade(original(window)) == 100
    assert shown_shade(translated(window)) is None
    assert worker.jobs[0][0] is image
    assert worker.jobs[0][1] == PipelineOptions(
        ImageType.SCREENSHOT, ReaderModel.V6, TranslatorModel.LFM2
    )
    worker.complete()
    assert shown_shade(translated(window)) == 155


def test_progress_is_shown_in_the_status(window, worker):
    """The worker's messages reach the status text."""
    load(window)
    worker.progress.emit("Loading models…")
    assert status(window) == "Loading models…"


def test_download_progress_is_shown_only_while_a_job_runs(window, worker):
    """A late download report does not replace a result."""
    load(window)
    window.show_download_progress("Downloading x: 4%")
    assert status(window) == "Downloading x: 4%"
    worker.complete()
    window.show_download_progress("Downloading x: 5%")
    assert status(window).startswith("Done")


def test_toggle_hides_and_restores_original(window):
    """The button text names what pressing it does."""
    load(window)
    button = widget(window, QPushButton, "Show translated only")
    assert button.text() == "Show translated only"
    button.click()
    assert original(window).isHidden() or not original(window).isVisible()
    assert translated(window).isVisible()
    assert button.text() == "Show side by side"
    button.click()
    assert original(window).isVisible()
    assert button.text() == "Show translated only"


def test_changing_type_processes_image_again(qtbot, window, worker):
    """One job with the new type and its reader."""
    image = load(window)
    worker.complete()
    type_button(window, ImageType.MANGA).setChecked(True)
    wait_for_jobs(qtbot, worker, 2)
    assert worker.jobs[1][0] is image
    assert worker.jobs[1][1] == PipelineOptions(ImageType.MANGA, ReaderModel.MANGA_LARGE)


def test_changing_any_choice_processes_image_again(qtbot, window, worker):
    """Reader, Translator and Device each submit the same array once."""
    image = load(window)
    worker.complete()
    pick(window, "Reader", ReaderModel.V4)
    wait_for_jobs(qtbot, worker, 2)
    pick(window, "Translator", TranslatorModel.OPUS)
    wait_for_jobs(qtbot, worker, 3)
    pick(window, "Device", Device.GPU)
    wait_for_jobs(qtbot, worker, 4)
    assert all(job[0] is image for job in worker.jobs)
    assert worker.jobs[3][1] == PipelineOptions(
        ImageType.SCREENSHOT, ReaderModel.V4, TranslatorModel.OPUS, Device.GPU
    )


def test_changes_in_one_turn_submit_one_job(qtbot, window, worker):
    """Several dropdown changes before the event loop runs are combined."""
    load(window)
    pick(window, "Reader", ReaderModel.V5)
    pick(window, "Translator", TranslatorModel.OPUS)
    pick(window, "Device", Device.GPU)
    wait_for_jobs(qtbot, worker, 2)
    assert worker.jobs[1][1].reader is ReaderModel.V5


def test_choice_without_an_image_submits_nothing(qtbot, window, worker):
    """There is nothing to process yet."""
    choose(window)
    pick(window, "Translator", TranslatorModel.OPUS)
    qtbot.wait(20)
    assert worker.jobs == []


def test_result_of_replaced_choices_is_ignored(qtbot, window, worker):
    """A result arriving after a change but before the new job is not shown."""
    load(window)
    pick(window, "Translator", TranslatorModel.OPUS)
    worker.complete()
    assert shown_shade(translated(window)) is None
    wait_for_jobs(qtbot, worker, 2)


def test_old_translation_stays_until_the_new_one_arrives(qtbot, window, worker):
    """While a choice change is processed, the status says that work is running."""
    load(window)
    worker.complete()
    pick(window, "Translator", TranslatorModel.OPUS)
    wait_for_jobs(qtbot, worker, 2)
    assert shown_shade(translated(window)) == 155
    assert status(window) == "Reading and translating…"


@pytest.mark.parametrize("translated_only", [False, True])
def test_zoom_survives_a_redraw(qtbot, window, worker, translated_only):
    """A redrawn translation keeps the user's zoom and point of view."""
    load(window)
    worker.complete()
    if translated_only:
        widget(window, QPushButton, "Show translated only").click()
    pane = translated(window)
    pane.zoom_by(4.0)
    zoom = pane.transform().m11()
    middle = pane.mapToScene(pane.viewport().rect().center())
    pick(window, "Translator", TranslatorModel.OPUS)
    wait_for_jobs(qtbot, worker, 2)
    worker.complete()
    assert pane.transform().m11() == pytest.approx(zoom)
    after = pane.mapToScene(pane.viewport().rect().center())
    assert after.x() == pytest.approx(middle.x(), abs=3)
    assert after.y() == pytest.approx(middle.y(), abs=3)


def test_new_image_clears_the_translated_pane(window, worker):
    """The old translation never stands beside a new original."""
    load(window)
    worker.complete()
    window.load_array(gray_image(shade=40), None)
    assert shown_shade(original(window)) == 40
    assert shown_shade(translated(window)) is None
    assert regions(original(window)) == [] and regions(translated(window)) == []


def test_failed_job_clears_the_translation(qtbot, window, worker):
    """An outdated translation is not left to be taken for the current one."""
    load(window)
    worker.complete()
    pick(window, "Translator", TranslatorModel.OPUS)
    wait_for_jobs(qtbot, worker, 2)
    worker.failed.emit(2, "Model <b>missing</b>.")
    assert shown_shade(translated(window)) is None
    assert regions(original(window)) == []
    assert shown_shade(original(window)) == 100
    assert status(window) == "Model <b>missing</b>."
    assert widget(window, QLabel, "Status").textFormat() == Qt.TextFormat.PlainText


def test_hover_is_on_both_panes_and_outlines_only_on_the_translated(window, worker):
    """Both panes explain a block; only the translation marks skipped ones."""
    load(window)
    worker.complete([block(BlockStatus.FAILED)])
    assert outlined(original(window)) == [False]
    assert outlined(translated(window)) == [True]
    assert regions(original(window))[0].toolTip() == regions(translated(window))[0].toolTip()


def test_drawn_boxes_reach_the_translated_pane_only(window, worker):
    """The English is hoverable where it was drawn, which the original does not have."""
    load(window)
    worker.complete(drawn_boxes=(Box(10, 10, 110, 90),))
    assert [region.rect().right() for region in regions(original(window))] == [60]
    assert sorted(region.rect().right() for region in regions(translated(window))) == [60, 110]


def test_status_shows_blocks_time_and_skipped(window, worker):
    """The counts and the time of the run."""
    load(window)
    blocks = [block()] * 12 + [block(BlockStatus.FAILED), block(BlockStatus.LOW_CONFIDENCE)]
    worker.complete(blocks)
    assert status(window) == "Done: 14 blocks, 1.2 s, 2 skipped"


def test_status_names_the_gpu_and_one_block(window, worker):
    """The device is added after the time only when the GPU read the image."""
    load(window)
    worker.complete(device=Device.GPU)
    assert status(window) == "Done: 1 block, 1.2 s, GPU, 0 skipped"


@pytest.mark.parametrize("blocks", [[], [block(BlockStatus.NOT_JAPANESE)]])
def test_no_text_message_shows_original_unchanged(window, worker, blocks):
    """Without Japanese the message says so, and the left image is as loaded."""
    load(window)
    worker.complete(blocks)
    assert status(window) == "No Japanese text found"
    assert shown_shade(original(window)) == 100


def test_gpu_fallback_reason_is_shown(window, worker):
    """The note follows as its own sentence."""
    load(window)
    worker.complete(device_note="GPU not used: CUDA could not start.")
    assert status(window) == "Done: 1 block, 1.2 s, 0 skipped. GPU not used: CUDA could not start."
    window.load_array(gray_image(), None)
    worker.complete([], device_note="GPU not used: CUDA could not start.")
    assert status(window) == "No Japanese text found. GPU not used: CUDA could not start."


def test_load_error_keeps_current_image(window, worker, tmp_path):
    """A file that cannot be decoded changes only the status."""
    load(window)
    worker.complete()
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    window.load_path(broken)
    assert status(window) == (
        "The image is damaged or not a PNG, JPEG, WebP or BMP. Done: 1 block, 1.2 s, 0 skipped"
    )
    assert shown_shade(original(window)) == 100
    assert shown_shade(translated(window)) == 155
    assert len(worker.jobs) == 1
    assert QApplication.overrideCursor() is None


def test_loading_shows_a_busy_cursor(window, monkeypatch, tmp_path):
    """The cursor is busy during the decode and restored after it."""
    seen = []

    def load_image(path, on_open):
        """Note the cursor."""
        seen.append(QApplication.overrideCursor().shape())
        return gray_image()

    monkeypatch.setattr(main_window_module, "load_image_file", load_image)
    choose(window)
    window.load_path(tmp_path / "any.png")
    assert seen == [Qt.CursorShape.WaitCursor]
    assert QApplication.overrideCursor() is None


def test_open_button_asks_for_an_image_and_remembers_the_folder(
    window, worker, monkeypatch, tmp_path
):
    """The dialog filters the four formats and starts in the last folder."""
    calls = []
    answers = [str(image_file(tmp_path)), ""]

    def ask(parent, caption, folder, file_filter):
        """Answer like a user."""
        calls.append((folder, file_filter))
        return answers.pop(0), file_filter

    monkeypatch.setattr(QFileDialog, "getOpenFileName", ask)
    choose(window)
    button = widget(window, QPushButton, "Open image")
    button.click()
    button.click()
    assert [folder for folder, _ in calls] == ["", str(tmp_path)]
    assert calls[0][1] == "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
    assert len(worker.jobs) == 1


def test_reader_options_follow_the_image_type(window):
    """Each type lists its own readers, the default first."""
    reader = combo(window, "Reader")
    type_button(window, ImageType.SCREENSHOT).setChecked(True)
    assert reader.isEnabled()
    assert items(reader) == [model.label for model in SCREENSHOT_READERS]
    assert reader.currentData() == ReaderModel.V6
    type_button(window, ImageType.MANGA).setChecked(True)
    assert items(reader) == [model.label for model in MANGA_READERS]
    assert reader.currentData() == ReaderModel.MANGA_LARGE


def test_each_type_remembers_its_reader(window):
    """Switching back restores the last choice."""
    choose(window)
    pick(window, "Reader", ReaderModel.V5)
    type_button(window, ImageType.MANGA).setChecked(True)
    pick(window, "Reader", ReaderModel.MANGA_SMALL)
    type_button(window, ImageType.SCREENSHOT).setChecked(True)
    assert combo(window, "Reader").currentData() == ReaderModel.V5
    type_button(window, ImageType.MANGA).setChecked(True)
    assert combo(window, "Reader").currentData() == ReaderModel.MANGA_SMALL


def test_cpu_and_lfm2_are_the_defaults(window):
    """The device starts on the CPU and the translator on LFM2."""
    device = combo(window, "Device")
    assert device.currentData() == Device.CPU
    assert device.currentText() == "CPU (recommended)"
    assert items(combo(window, "Translator")) == [model.label for model in TranslatorModel]
    assert combo(window, "Translator").currentData() == TranslatorModel.LFM2


def test_path_given_early_opens_once_the_choices_are_made(window, worker, tmp_path):
    """The command line image waits for a type and a language."""
    window.open_when_ready(image_file(tmp_path))
    type_button(window, ImageType.SCREENSHOT).setChecked(True)
    assert worker.jobs == []
    combo(window, "Language").setCurrentIndex(0)
    assert len(worker.jobs) == 1
    type_button(window, ImageType.MANGA).setChecked(True)
    assert shown_shade(original(window)) == 100


def test_keyboard_shortcuts(qtbot, window, monkeypatch):
    """Ctrl+O opens the dialog and F toggles the original."""
    asked = []
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *arguments: asked.append(1) or ("", "")
    )
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    choose(window)
    qtbot.keyClick(window, Qt.Key.Key_O, Qt.KeyboardModifier.ControlModifier)
    assert asked == [1]
    button = widget(window, QPushButton, "Show translated only")
    for text in ("Show side by side", "Show translated only", "Show side by side"):
        qtbot.keyClick(window, Qt.Key.Key_F)
        assert button.text() == text


def test_tab_order_follows_the_layout(window):
    """Focus moves from the top row down; a radio group is one stop, as is usual in Qt."""
    names = []
    current = type_button(window, ImageType.SCREENSHOT)
    for _ in range(60):
        name = current.accessibleName()
        takes_tab = current.focusPolicy() & Qt.FocusPolicy.TabFocus
        if takes_tab == Qt.FocusPolicy.TabFocus and name and name not in names:
            names.append(name)
        current = current.nextInFocusChain()
    assert names == [
        "Screenshot",
        "Language",
        "Open image",
        "Paste",
        "Reader",
        "Translator",
        "Device",
        "Original image",
        "Translated image",
        "Show translated only",
        "Save",
        "Save as…",
        "Show log",
        "Log",
        "Copy",
        "Clear",
    ]


def test_arrow_keys_reach_the_other_type(qtbot, window):
    """Manga can be chosen without the mouse: an arrow moves to it and Space checks it."""
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    screenshot = type_button(window, ImageType.SCREENSHOT)
    screenshot.setFocus()
    qtbot.keyClick(screenshot, Qt.Key.Key_Right)
    qtbot.keyClick(QApplication.focusWidget(), Qt.Key.Key_Space)
    assert type_button(window, ImageType.MANGA).isChecked()


def test_closing_window_shuts_down_worker(window, worker):
    """Closing stops the worker."""
    window.close()
    assert worker.shutdowns == 1
