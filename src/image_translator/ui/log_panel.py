"""A dockable panel listing the app's log records, kept in memory only."""

import logging

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QFontDatabase, QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

MAX_LINES = 5000
TIME_FORMAT = "%H:%M:%S"


class _Relay(QObject):
    """Carries a formatted line from any thread to the panel."""

    line = Signal(str)


class _PanelHandler(logging.Handler):
    """Formats a record and passes it on without touching a widget."""

    def __init__(self) -> None:
        """Take every level."""
        super().__init__(logging.DEBUG)
        self.relay = _Relay()

    def format(self, record: logging.LogRecord) -> str:
        """Time, level and message; a traceback could quote text, so it is left out."""
        clock = logging.Formatter().formatTime(record, TIME_FORMAT)
        return f"{clock}.{int(record.msecs):03d} {record.levelname} {record.getMessage()}"

    def emit(self, record: logging.LogRecord) -> None:
        """Send one line; a logging call must never fail."""
        try:
            self.relay.line.emit(self.format(record))
        except Exception:  # noqa: BLE001
            self.handleError(record)


class LogPanel(QDockWidget):
    """Shows the records of an attached logger, with buttons to copy and clear them."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Start empty and attached to nothing."""
        super().__init__("Log", parent)
        self.setObjectName("log")
        self._handler: _PanelHandler | None = None
        self._logger: logging.Logger | None = None
        self._level = logging.NOTSET
        self._shown_before = False

        self._text = QPlainTextEdit()
        self._text.setAccessibleName("Log")
        self._text.setReadOnly(True)
        # Drags over the log are for the window, which opens what is dropped.
        self._text.setAcceptDrops(False)
        self._text.viewport().setAcceptDrops(False)
        # Tab moves the focus on, as nothing can be typed here.
        self._text.setTabChangesFocus(True)
        self._text.setMaximumBlockCount(MAX_LINES)
        self._text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))

        self._copy_button = QPushButton("Copy")
        self._copy_button.setAccessibleName("Copy")
        self._copy_button.clicked.connect(self._copy)
        self._clear_button = QPushButton("Clear")
        self._clear_button.setAccessibleName("Clear")
        self._clear_button.clicked.connect(self._text.clear)

        buttons = QHBoxLayout()
        buttons.addWidget(self._copy_button)
        buttons.addWidget(self._clear_button)
        buttons.addStretch()
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.addWidget(self._text)
        layout.addLayout(buttons)
        self.setWidget(content)

    @property
    def focus_order(self) -> list[QWidget]:
        """The controls in the order the focus visits them."""
        return [self._text, self._copy_button, self._clear_button]

    def attach(self, logger: logging.Logger) -> None:
        """Start listing every record of a logger and its children."""
        self.detach()
        self._handler = _PanelHandler()
        # Queued even on the GUI thread, so that lines from two threads keep their order.
        self._handler.relay.line.connect(self._append, Qt.ConnectionType.QueuedConnection)
        self._logger, self._level = logger, logger.level
        logger.addHandler(self._handler)
        logger.setLevel(logging.DEBUG)

    def detach(self) -> None:
        """Stop listening and restore the logger's level."""
        if self._logger is None:
            return
        self._logger.removeHandler(self._handler)
        self._logger.setLevel(self._level)
        self._logger = self._handler = None

    def showEvent(self, event: QShowEvent) -> None:
        """Open at the newest line the first time."""
        super().showEvent(event)
        if self._shown_before:
            return
        self._shown_before = True
        # Deferred, as the text area has no final size until the layout has run.
        QTimer.singleShot(0, self, self._scroll_to_end)

    def _scroll_to_end(self) -> None:
        """Bring the newest line into view."""
        bar = self._text.verticalScrollBar()
        bar.setValue(bar.maximum())

    @Slot(str)
    def _append(self, line: str) -> None:
        """Add a line; the view follows only if it was at the end."""
        self._text.appendPlainText(line)

    def _copy(self) -> None:
        """Put every line on the clipboard."""
        QApplication.clipboard().setText(self._text.toPlainText())
