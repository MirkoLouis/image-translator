"""The main window: the choices on top, the two images, and the state underneath."""

import itertools
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import (
    QCloseEvent,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from image_translator.blocks import BlockStatus, ImageType
from image_translator.export import (
    PNG_SUFFIX,
    ExportError,
    is_source,
    save_beside,
    save_png,
    suggested_name,
)
from image_translator.image_loading import (
    FileIdentity,
    ImageLoadError,
    identity_of,
    load_image_file,
)
from image_translator.log import PACKAGE, describe_error, get_logger
from image_translator.options import (
    READERS_BY_TYPE,
    Device,
    PipelineOptions,
    ReaderModel,
    TranslatorModel,
)
from image_translator.overlay import RenderedOverlay
from image_translator.pipeline import PipelineResult
from image_translator.ui.image_input import (
    ImageInput,
    can_use,
    decode_pixels,
    find_input,
    has_web_link,
)
from image_translator.ui.image_pane import ImagePane, link_panes
from image_translator.ui.log_panel import LogPanel
from image_translator.ui.worker import RUNNING_MESSAGE, TranslationWorker

WINDOW_TITLE = "Image Translator"
FILE_FILTER = "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
CHOOSE_MESSAGE = "Choose a type and a language to start."
OPEN_MESSAGE = "Open an image to translate."
NO_TEXT_MESSAGE = "No Japanese text found"
SHOW_TRANSLATED_ONLY = "Show translated only"
SHOW_SIDE_BY_SIDE = "Show side by side"
SHOW_LOG = "Show log"
HIDE_LOG = "Hide log"
SAVE_FILTER = "PNG images (*.png)"
SAVE_AS = "Save as…"
SAVE_TOOLTIP = (
    "Saves in the original's folder under its name plus _translated, replacing nothing.\n"
    "An image that has no file asks where to save."
)
NO_IMAGE_MESSAGE = "Clipboard has no image"
WEB_LINK_MESSAGE = "Web links are not opened. Copy the image itself and paste it."
NOT_PNG_MESSAGE = f"Only PNG can be saved; use a name ending in {PNG_SUFFIX}."
SEVERAL_MESSAGE = "Only the first image was loaded."

_logger = get_logger(__name__)


class MainWindow(QMainWindow):
    """Takes the choices and an image, and shows the original beside the translation.

    A loaded array is handed to the worker unchanged for every choice, so that only
    changing the translator does not read the image again.
    """

    def __init__(self, worker: TranslationWorker, parent: QWidget | None = None) -> None:
        """Build the layout around a worker that the window shuts down when closed."""
        super().__init__(parent)
        self.setWindowTitle(WINDOW_TITLE)
        # Attached first, so that nothing after this point is missing from the log.
        self._log_panel = LogPanel(self)
        self._log_panel.attach(logging.getLogger(PACKAGE))
        self._worker = worker
        self._image: np.ndarray | None = None
        self._source_path: Path | None = None
        # Taken when the source was read, so that it is known under any later name.
        self._source_identity: FileIdentity | None = None
        self._pending_path: Path | None = None
        # The job whose outcome is wanted; None when nothing is running for the choices.
        self._job: int | None = None
        # The translation of the current image and choices; None while there is none.
        self._result: np.ndarray | None = None
        # What the last paste, drop, load or save has to say, and what the job is doing.
        self._message = ""
        self._job_status = ""
        self._folder = ""
        self._readers = {kind: readers[0] for kind, readers in READERS_BY_TYPE.items()}
        # A zero interval combines all changes of one event-loop turn into one job.
        self._resubmit = QTimer(self, singleShot=True, interval=0)
        self._resubmit.timeout.connect(self._submit)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.addLayout(self._input_row())
        layout.addLayout(self._model_row())
        layout.addWidget(self._panes(), stretch=1)
        layout.addLayout(self._bottom_row())
        self.setCentralWidget(central)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self._log_panel)
        self._log_panel.hide()
        # The action follows the panel, also when its own close button hides it.
        self._log_panel.toggleViewAction().toggled.connect(self._name_log_button)

        self._shortcut("Ctrl+O", self._open_button.click)
        self._shortcut("Ctrl+V", self._paste_button.click)
        self._shortcut("Ctrl+S", self._save_button.click)
        self._shortcut("Ctrl+Shift+S", self._save_as_button.click)
        self._shortcut("F", self._toggle_button.click)
        self._shortcut("Ctrl+L", self._log_button.click)
        self._set_tab_order()
        self.setAcceptDrops(True)
        worker.finished.connect(self._show_result)
        worker.failed.connect(self._show_failure)
        worker.progress.connect(self._show_progress)

    def load_path(self, path: Path, note: str = "") -> bool:
        """Load an image file and translate it; a file that cannot be read changes nothing."""
        if not self._ready():
            self._show_message(CHOOSE_MESSAGE)
            return False
        image, identity = self._read_file(path)
        if image is None:
            return False
        self._show_original(image, path, identity, note)
        return True

    def load_array(self, image: np.ndarray, source_path: Path | None, note: str = "") -> None:
        """Show an RGB array as the original and translate it; do not change it afterwards."""
        if not self._ready():
            self._show_message(CHOOSE_MESSAGE)
            return
        identity = None if source_path is None else identity_of(source_path)
        self._show_original(image, source_path, identity, note)

    def _read_file(self, path: Path) -> tuple[np.ndarray | None, FileIdentity | None]:
        """The pixels and identity of an image file; without pixels if it cannot be read."""
        opened: list[FileIdentity] = []
        with _busy():
            try:
                image = load_image_file(path, opened.append)
            except ImageLoadError as error:
                _logger.error("Loading an image failed: %s", describe_error(error))
                self._show_message(str(error))
                image = None
        # A file that was never opened can only be asked for by its path.
        return image, opened[0] if opened else identity_of(path)

    def _show_original(
        self,
        image: np.ndarray,
        source_path: Path | None,
        source_identity: FileIdentity | None,
        note: str,
    ) -> None:
        """Take a new image with what is known about its source, and translate it."""
        self._image = image
        self._source_path = source_path
        self._source_identity = source_identity
        self._message = note
        self._forget_result()
        # Cleared first, so that an old translation never stands beside the new original.
        self._translated.set_image(None)
        self._original.set_image(image)
        self._submit()

    def open_when_ready(self, path: Path) -> None:
        """Load a file as soon as a type and a language are chosen."""
        self._pending_path = path
        self._load_pending()

    @Slot(str)
    def show_download_progress(self, message: str) -> None:
        """Show how far a model download is, unless its job is already over."""
        self._show_progress(message)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        """Show what a drop here would do."""
        self._answer_drag(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        """Keep the same answer while the drag moves."""
        self._answer_drag(event)

    def dropEvent(self, event: QDropEvent) -> None:
        """Load a dropped image, or say why a link is not opened."""
        data = event.mimeData()
        if not _accept_as(event, Qt.DropAction.CopyAction, can_use(data)) and not _accept_as(
            event, Qt.DropAction.LinkAction, has_web_link(data)
        ):
            event.ignore()
            return
        if not self._ready():
            self._show_message(CHOOSE_MESSAGE)
            return
        found = find_input(data)
        if found is not None:
            self._use_input(found, "Drop")
            return
        if has_web_link(data):
            _logger.info("Drop: web link, not opened.")
            self._show_message(WEB_LINK_MESSAGE)
            return
        _logger.info("Drop: no image.")
        self._show_message("")

    def closeEvent(self, event: QCloseEvent) -> None:
        """Stop the worker and the log."""
        self._resubmit.stop()
        self._job = None
        # A thread that cannot be stopped is handled by the worker when the process exits.
        self._worker.shutdown()
        self._log_panel.detach()
        super().closeEvent(event)

    def _input_row(self) -> QHBoxLayout:
        """Type, language and the button that opens a file."""
        self._types = QButtonGroup(self)
        self._type_buttons = {kind: self._type_button(kind) for kind in ImageType}
        self._types.buttonToggled.connect(self._change_type)

        self._language = _dropdown("Language")
        self._language.setPlaceholderText("Select language")
        self._language.addItem("Japanese")
        self._language.setCurrentIndex(-1)
        self._language.currentIndexChanged.connect(self._change_language)

        self._open_button = _button("Open image")
        self._open_button.setEnabled(False)
        self._open_button.clicked.connect(self._ask_for_image)

        self._paste_button = _button("Paste")
        self._paste_button.setEnabled(False)
        self._paste_button.clicked.connect(self._paste)

        row = QHBoxLayout()
        row.addWidget(QLabel("Type:"))
        for button in self._type_buttons.values():
            row.addWidget(button)
        row.addSpacing(12)
        _add_labelled(row, "Language:", self._language)
        row.addSpacing(12)
        row.addWidget(self._open_button)
        row.addWidget(self._paste_button)
        row.addStretch()
        return row

    def _type_button(self, image_type: ImageType) -> QRadioButton:
        """One radio button of the type group."""
        name = image_type.value.title()
        button = QRadioButton(name)
        button.setAccessibleName(name)
        self._types.addButton(button)
        return button

    def _model_row(self) -> QHBoxLayout:
        """The reader, translator and device dropdowns."""
        self._reader = _dropdown("Reader")
        self._reader.setEnabled(False)
        self._reader.setMinimumContentsLength(max(len(model.label) for model in ReaderModel))
        self._translator = _dropdown("Translator")
        _fill(self._translator, TranslatorModel)
        self._device = _dropdown("Device")
        _fill(self._device, Device)
        self._reader.currentIndexChanged.connect(self._change_reader)
        self._translator.currentIndexChanged.connect(self._change_selection)
        self._device.currentIndexChanged.connect(self._change_selection)

        row = QHBoxLayout()
        _add_labelled(row, "Reader:", self._reader)
        row.addSpacing(12)
        _add_labelled(row, "Translator:", self._translator)
        row.addSpacing(12)
        _add_labelled(row, "Device:", self._device)
        row.addStretch()
        return row

    def _panes(self) -> QSplitter:
        """The original and the translation, sharing zoom and position."""
        self._original = ImagePane()
        self._translated = ImagePane()
        link_panes(self._original, self._translated)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self._original_column = _captioned("Original", self._original)
        splitter.addWidget(self._original_column)
        splitter.addWidget(_captioned("Translated", self._translated))
        return splitter

    def _bottom_row(self) -> QHBoxLayout:
        """The view and log toggles and the status text."""
        self._toggle_button = _button(SHOW_TRANSLATED_ONLY)
        self._toggle_button.clicked.connect(self._toggle_original)
        self._save_button = _button("Save")
        self._save_button.setToolTip(SAVE_TOOLTIP)
        self._save_button.clicked.connect(self._save)
        self._save_as_button = _button(SAVE_AS)
        self._save_as_button.clicked.connect(self._save_as)
        self._allow_saving(False)
        self._log_button = _button(SHOW_LOG)
        self._log_button.clicked.connect(self._toggle_log)
        self._status = QLabel(CHOOSE_MESSAGE)
        self._status.setAccessibleName("Status")
        # Messages may hold file or model names, which must not be read as markup.
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self._status.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self._toggle_button)
        row.addWidget(self._save_button)
        row.addWidget(self._save_as_button)
        row.addWidget(self._log_button)
        row.addWidget(self._status, stretch=1)
        return row

    def _shortcut(self, keys: str, action) -> None:
        """Run an action on a key; a button's own shortcut is lost when its text changes."""
        QShortcut(QKeySequence(keys), self).activated.connect(action)

    def _set_tab_order(self) -> None:
        """Move the focus in the order of the layout."""
        order = [
            *self._type_buttons.values(),
            self._language,
            self._open_button,
            self._paste_button,
            self._reader,
            self._translator,
            self._device,
            self._original,
            self._translated,
            self._toggle_button,
            self._save_button,
            self._save_as_button,
            self._log_button,
            *self._log_panel.focus_order,
        ]
        for before, after in itertools.pairwise(order):
            QWidget.setTabOrder(before, after)

    def _image_type(self) -> ImageType | None:
        """The chosen type, or None before a choice."""
        chosen = self._types.checkedButton()
        return next((kind for kind, button in self._type_buttons.items() if button is chosen), None)

    def _ready(self) -> bool:
        """Whether an image may be loaded."""
        return self._image_type() is not None and self._language.currentIndex() >= 0

    def _options(self) -> PipelineOptions:
        """The choices as they are now."""
        return PipelineOptions(
            self._image_type(),
            ReaderModel(self._reader.currentData()),
            TranslatorModel(self._translator.currentData()),
            Device(self._device.currentData()),
        )

    def _change_type(self, button: QRadioButton, checked: bool) -> None:
        """List the readers of the new type and select the one last used with it."""
        if not checked:
            return
        self._show_message("")
        image_type = self._image_type()
        # Silenced, so that filling the list is not taken for the user's choice.
        self._reader.blockSignals(True)
        self._reader.clear()
        _fill(self._reader, READERS_BY_TYPE[image_type])
        self._reader.setCurrentIndex(self._reader.findData(self._readers[image_type]))
        self._reader.blockSignals(False)
        self._reader.setEnabled(True)
        self._update_readiness()
        self._schedule()

    def _change_reader(self) -> None:
        """Remember the reader for its type."""
        self._readers[self._image_type()] = ReaderModel(self._reader.currentData())
        self._change_selection()

    def _change_selection(self) -> None:
        """Drop the last message, which a new choice leaves behind, and process again."""
        self._show_message("")
        self._schedule()

    def _change_language(self) -> None:
        """Drop the last message and see whether input is possible now."""
        self._show_message("")
        self._update_readiness()

    def _update_readiness(self) -> None:
        """Enable input once both choices are made."""
        ready = self._ready()
        self._open_button.setEnabled(ready)
        self._paste_button.setEnabled(ready)
        if not ready or self._image is not None:
            return
        self._render_status()
        self._load_pending()

    def _load_pending(self) -> None:
        """Load the file that was waiting for the choices."""
        if self._pending_path is None or not self._ready():
            return
        path, self._pending_path = self._pending_path, None
        self.load_path(path)

    def _schedule(self) -> None:
        """Process the loaded image again after a changed choice."""
        if self._image is None:
            return
        # The running job no longer matches what is selected.
        self._job = None
        self._forget_result()
        self._set_job_status(RUNNING_MESSAGE)
        self._resubmit.start()

    def _submit(self) -> None:
        """Send the loaded image with the current choices to the worker."""
        self._resubmit.stop()
        self._set_job_status(RUNNING_MESSAGE)
        self._job = self._worker.submit(self._image, self._options())

    def _ask_for_image(self) -> None:
        """Let the user pick a file, starting in the folder used last."""
        chosen, _ = QFileDialog.getOpenFileName(self, "Open image", self._folder, FILE_FILTER)
        if not chosen:
            return
        path = Path(chosen)
        self._folder = str(path.parent)
        self.load_path(path)

    def _paste(self) -> None:
        """Load the image on the clipboard: a copied image file, or else its pixels."""
        found = find_input(QApplication.clipboard().mimeData())
        if found is None:
            _logger.info("Paste: no image.")
            self._show_message(NO_IMAGE_MESSAGE)
            return
        self._use_input(found, "Paste")

    def _use_input(self, found: ImageInput, how: str) -> None:
        """Load pasted or dropped content, logging sizes and results but never file names."""
        note = SEVERAL_MESSAGE if found.file_count > 1 else ""
        identity = None
        if found.path is not None:
            image, identity = self._read_file(found.path)
            if image is not None:
                self._show_original(image, found.path, identity, note)
                _logger.info(
                    "%s: loaded %dx%d pixels from a file.", how, image.shape[1], image.shape[0]
                )
                return
            _logger.info("%s: the file was not loaded.", how)
            if not found.has_pixels:
                return
        with _busy():
            try:
                image = decode_pixels(found)
            except ImageLoadError as error:
                _logger.error("%s: rejected, %s", how, describe_error(error))
                self._show_message(str(error))
                return
        _logger.info("%s: loaded %dx%d pixels.", how, image.shape[1], image.shape[0])
        # A file that could not be read is still the source, which Save must not overwrite.
        self._show_original(image, found.path, identity, note)

    def _answer_drag(self, event: QDragMoveEvent) -> None:
        """Offer a copy for images; a link is taken only so that its drop can be explained."""
        data = event.mimeData()
        if _accept_as(event, Qt.DropAction.CopyAction, can_use(data)):
            return
        web_link = has_web_link(data)
        if _accept_as(event, Qt.DropAction.LinkAction, web_link):
            return
        # No drop will follow, so the reason is given now.
        if web_link:
            self._show_message(WEB_LINK_MESSAGE)
        event.ignore()

    def _save(self) -> None:
        """Write the shown translation beside its source, or ask where without one."""
        source = self._source_path
        if source is None:
            self._save_as()
            return
        image = self._result
        with _busy():
            try:
                target = save_beside(image, source)
            except ExportError as error:
                self._report_failed_save(error, f" Try “{SAVE_AS}” for another folder.")
                return
        self._report_saved(target, image)

    def _save_as(self) -> None:
        """Ask where to save the shown translation, and write it there."""
        image, source, identity = self._result, self._source_path, self._source_identity
        folder = str(source.absolute().parent) if source else self._folder
        start = str(Path(folder) / suggested_name(source))
        chosen, _ = QFileDialog.getSaveFileName(self, "Save image", start, SAVE_FILTER)
        if not chosen:
            return
        target = Path(chosen)
        if target.suffix.lower() != PNG_SUFFIX:
            if target.suffix or not target.name:
                _logger.info("Save: refused, the name does not end in %s.", PNG_SUFFIX)
                self._show_message(NOT_PNG_MESSAGE)
                return
            target = target.with_name(f"{target.name}{PNG_SUFFIX}")
            if not self._may_replace(target, source, identity):
                return
        with _busy():
            try:
                save_png(image, target, source, identity)
            except ExportError as error:
                self._report_failed_save(error)
                return
        self._report_saved(target, image)

    def _report_saved(self, target: Path, image: np.ndarray) -> None:
        """Say which file was written, without its folder."""
        self._folder = str(target.parent)
        _logger.info("Saved a %dx%d image.", image.shape[1], image.shape[0])
        self._show_message(f"Saved {target.name}")

    def _report_failed_save(self, error: ExportError, advice: str = "") -> None:
        """Say why nothing was written."""
        _logger.error("Saving failed: %s", describe_error(error))
        self._show_message(f"{error}{advice}")

    def _may_replace(
        self, target: Path, source: Path | None, identity: FileIdentity | None
    ) -> bool:
        """Ask about a file that the dialog never saw; the source is left to be refused."""
        if not target.is_file() or is_source(target, source, identity):
            return True
        answer = QMessageBox.question(self, "Save image", f"Replace {target.name}?")
        return answer == QMessageBox.StandardButton.Yes

    def _toggle_original(self) -> None:
        """Hide the original, or bring it back."""
        hide = not self._original_column.isHidden()
        self._original_column.setHidden(hide)
        self._toggle_button.setText(SHOW_SIDE_BY_SIDE if hide else SHOW_TRANSLATED_ONLY)

    def _toggle_log(self) -> None:
        """Show the log, or hide it."""
        self._log_panel.setVisible(self._log_panel.isHidden())

    def _name_log_button(self, shown: bool) -> None:
        """Label the button with what pressing it does."""
        self._log_button.setText(HIDE_LOG if shown else SHOW_LOG)

    def _show_progress(self, message: str) -> None:
        """Show what the running job is doing."""
        if self._job is not None:
            self._set_job_status(message)

    def _show_result(self, number: int, result: PipelineResult, rendered: RenderedOverlay) -> None:
        """Show the translation and what was found."""
        if number != self._job:
            return
        self._job = None
        # Emptied first, so that the new image takes over the view instead of refitting.
        self._translated.set_image(None)
        self._translated.set_image(rendered.image)
        self._translated.set_blocks(result.blocks, drawn_boxes=rendered.drawn_boxes)
        self._original.set_blocks(result.blocks, outline=False)
        self._result = rendered.image
        self._allow_saving(True)
        self._set_job_status(_summary(result))

    def _show_failure(self, number: int, message: str) -> None:
        """Remove any older translation and say what went wrong."""
        if number != self._job:
            return
        self._job = None
        self._translated.set_image(None)
        self._original.set_blocks([])
        self._set_job_status(message)

    def _forget_result(self) -> None:
        """Nothing can be saved until a translation for the current choices arrives."""
        self._result = None
        self._allow_saving(False)

    def _allow_saving(self, allowed: bool) -> None:
        """Enable both ways of saving together."""
        self._save_button.setEnabled(allowed)
        self._save_as_button.setEnabled(allowed)

    def _set_job_status(self, status: str) -> None:
        """Replace what is said about the current job."""
        self._job_status = status
        self._render_status()

    def _show_message(self, message: str) -> None:
        """Replace what is said about the last action; it stays while the job reports."""
        self._message = message
        self._render_status()

    def _render_status(self) -> None:
        """Show the message before the job's status, or the next step when neither exists."""
        parts = [part for part in (self._message, self._job_status) if part]
        if len(parts) == 2 and not parts[0].endswith((".", "…")):
            parts[0] += "."
        prompt = OPEN_MESSAGE if self._ready() else CHOOSE_MESSAGE
        self._status.setText(" ".join(parts) or prompt)


@contextmanager
def _busy() -> Iterator[None]:
    """Show the busy cursor while the window cannot respond."""
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


def _accept_as(event: QDropEvent, action: Qt.DropAction, wanted: bool) -> bool:
    """Take a drag with one action, if wanted and offered; a move is never taken."""
    if not wanted or not event.possibleActions() & action:
        return False
    event.setDropAction(action)
    event.accept()
    return True


def _dropdown(name: str) -> QComboBox:
    """A dropdown with an accessible name."""
    dropdown = QComboBox()
    dropdown.setAccessibleName(name)
    dropdown.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
    return dropdown


def _fill(dropdown: QComboBox, models) -> None:
    """List models by label, keeping each one as the item's value."""
    for model in models:
        dropdown.addItem(model.label, model)


def _button(text: str) -> QPushButton:
    """A button named after its first text."""
    button = QPushButton(text)
    button.setAccessibleName(text)
    return button


def _add_labelled(row: QHBoxLayout, text: str, control: QWidget) -> None:
    """Put a label before a control and connect the two."""
    label = QLabel(text)
    label.setBuddy(control)
    row.addWidget(label)
    row.addWidget(control)


def _captioned(caption: str, pane: ImagePane) -> QWidget:
    """A pane under its caption."""
    pane.setAccessibleName(f"{caption} image")
    column = QWidget()
    layout = QVBoxLayout(column)
    layout.setContentsMargins(0, 0, 0, 0)
    label = QLabel(caption)
    label.setBuddy(pane)
    layout.addWidget(label)
    layout.addWidget(pane, stretch=1)
    return column


def _summary(result: PipelineResult) -> str:
    """One line about a finished run."""
    if all(block.status is BlockStatus.NOT_JAPANESE for block in result.blocks):
        summary = NO_TEXT_MESSAGE
    else:
        count = len(result.blocks)
        parts = [f"{count} block{'' if count == 1 else 's'}", f"{result.elapsed_seconds:.1f} s"]
        if result.device is Device.GPU:
            parts.append("GPU")
        parts.append(f"{result.skipped_count} skipped")
        summary = f"Done: {', '.join(parts)}"
    if not result.device_note:
        return summary
    return f"{summary}. {result.device_note}"
