"""A zoomable view of one image with hover text per block, and linking of two views."""

import html
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import partial

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QResizeEvent,
    QShowEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QWidget,
)

from image_translator.blocks import BlockStatus, Box, TextBlock

MIN_ZOOM = 0.1
MAX_ZOOM = 20.0
# Zoom factor of one wheel notch, which Qt reports as 120.
WHEEL_STEP = 1.25
WHEEL_NOTCH = 120
OUTLINE_PX = 2
# Saturated pink stands out on both light and dark images.
OUTLINE_COLOR = QColor(255, 0, 144)
# Hover layers above the image; a text box lies over every drawn box.
_DRAWN_LAYER = 1
_TEXT_LAYER = 2

_OUTLINED = (BlockStatus.LOW_CONFIDENCE, BlockStatus.FAILED)
_REASONS = {
    BlockStatus.LOW_CONFIDENCE: "Low confidence",
    BlockStatus.FAILED: "Translation failed",
    BlockStatus.NOT_JAPANESE: "No Japanese text",
}


class ImagePane(QGraphicsView):
    """Shows an image that can be zoomed with the wheel and panned by dragging.

    The whole image is shown until the user zooms or pans; until then a resize refits it.
    """

    # The user or a call to zoom_by or fit changed what is visible.
    view_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Start empty."""
        super().__init__(parent)
        # Set while the pane moves itself, so that only other scrolling counts as panning.
        self._moving = True
        self._fitted = True
        self._partner: ImagePane | None = None
        self._picture: QGraphicsPixmapItem | None = None
        self._regions: list[QGraphicsRectItem] = []
        self.setScene(QGraphicsScene(self))
        # Drags over the image are for the window, which opens what is dropped.
        self.setAcceptDrops(False)
        self.viewport().setAcceptDrops(False)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        # Scroll bars would take space from one pane and not the other.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._moving = False

    def set_image(self, image: np.ndarray | None) -> None:
        """Show a copy of an RGB array, or nothing, and drop the old blocks.

        An image put into an empty pane takes the view of a linked pane that shows one of
        the same size; replacing an image shows the whole of the new one.
        """
        was_empty = self._picture is None
        with self._moving_itself():
            self.set_blocks([])
            if self._picture is not None:
                self.scene().removeItem(self._picture)
                self._picture = None
            if image is None:
                self.setSceneRect(QRectF())
                return
            self._picture = self.scene().addPixmap(QPixmap.fromImage(_to_qimage(image)))
            self._picture.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            self.setSceneRect(self._picture.boundingRect())
        partner = self._partner
        if was_empty and partner is not None and partner._image_rect() == self._image_rect():
            self._follow(partner)
            return
        self.fit()

    def set_blocks(
        self,
        blocks: list[TextBlock],
        outline: bool = True,
        drawn_boxes: Sequence[Box | None] = (),
    ) -> None:
        """Replace the hover regions, optionally outlining blocks without a translation.

        A block also responds in its drawn box, if this pane's image has its English there.
        """
        for region in self._regions:
            self.scene().removeItem(region)
        self._regions = []
        for block, drawn in zip(blocks, drawn_boxes or [None] * len(blocks), strict=True):
            tooltip = _tooltip(block)
            pen = _pen(block, outline)
            self._regions.append(self._add_region(block.text_box, tooltip, _TEXT_LAYER, pen))
            if drawn is not None:
                no_pen = QPen(Qt.PenStyle.NoPen)
                self._regions.append(self._add_region(drawn, tooltip, _DRAWN_LAYER, no_pen))

    def fit(self) -> None:
        """Show the whole image, and keep doing so when the pane is resized."""
        if self._picture is None:
            return
        self._show_whole()
        self.view_changed.emit()

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        """Zoom within the limits, keeping one point of the view still (the middle by default)."""
        if self._picture is None:
            return
        current = self.transform().m11()
        # A large image may be shown whole below MIN_ZOOM, and stays reachable.
        lowest = min(MIN_ZOOM, self._fit_scale(), current)
        scale = min(max(current * factor, lowest), MAX_ZOOM)
        if scale == current:
            return
        if anchor is None:
            anchor = QRectF(self.viewport().rect()).center()
        scene_point = self._to_scene(anchor)
        with self._moving_itself():
            self._set_scale(scale)
            shift = self.viewportTransform().map(scene_point) - anchor
            horizontal, vertical = self.horizontalScrollBar(), self.verticalScrollBar()
            horizontal.setValue(horizontal.value() + round(shift.x()))
            vertical.setValue(vertical.value() + round(shift.y()))
        self._fitted = False
        self.view_changed.emit()

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Zoom at the cursor instead of scrolling."""
        event.accept()
        turned = event.angleDelta().y()
        if turned:
            self.zoom_by(WHEEL_STEP ** (turned / WHEEL_NOTCH), event.position())

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        """Report panning by the user."""
        super().scrollContentsBy(dx, dy)
        if self._moving or self._picture is None:
            return
        self._fitted = False
        self.view_changed.emit()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Refit an untouched image; a chosen view keeps its zoom and middle."""
        with self._moving_itself():
            super().resizeEvent(event)
        if self._fitted and self._picture is not None:
            self._show_whole()

    def showEvent(self, event: QShowEvent) -> None:
        """Catch up with a linked pane, as a hidden one does not know its new size."""
        super().showEvent(event)
        if self._partner is not None and self._partner.isVisible():
            self._follow(self._partner)

    @contextmanager
    def _moving_itself(self) -> Iterator[None]:
        """Keep scrolling inside the block from counting as the user's."""
        was_moving, self._moving = self._moving, True
        try:
            yield
        finally:
            self._moving = was_moving

    def _image_rect(self) -> QRectF | None:
        """The area of the image in scene coordinates, or None without one."""
        return None if self._picture is None else self._picture.boundingRect()

    def _fit_scale(self) -> float:
        """The zoom at which the whole image just fits."""
        image, view = self._image_rect(), self.viewport().size()
        return min(view.width() / image.width(), view.height() / image.height(), MAX_ZOOM)

    def _set_scale(self, scale: float) -> None:
        """Set the screen pixels per image pixel."""
        self.resetTransform()
        self.scale(scale, scale)

    def _to_scene(self, point: QPointF) -> QPointF:
        """Map a viewport point to the image without rounding to whole pixels."""
        return self.viewportTransform().inverted()[0].map(point)

    def _show_whole(self) -> None:
        """Fit the image without telling the linked pane."""
        with self._moving_itself():
            self._set_scale(self._fit_scale())
            self.centerOn(self._image_rect().center())
        self._fitted = True

    def _follow(self, source: ImagePane) -> None:
        """Take over another pane's view; panes without an image are left out."""
        if self._picture is None or source._picture is None:
            return
        # Each pane fits for itself, as their sizes can differ during a layout change.
        if source._fitted:
            self._show_whole()
            return
        with self._moving_itself():
            self._set_scale(source.transform().m11())
            self.centerOn(source._to_scene(QRectF(source.viewport().rect()).center()))
        self._fitted = False

    def _add_region(self, box: Box, tooltip: str, layer: int, pen: QPen) -> QGraphicsRectItem:
        """Add one hover area above the image and apart from it."""
        region = self.scene().addRect(QRectF(box.left, box.top, box.width, box.height), pen)
        # Within a layer the smaller area lies on top, so that it stays reachable.
        region.setZValue(layer + 1 / (1 + box.width * box.height))
        region.setToolTip(tooltip)
        return region


def link_panes(first: ImagePane, second: ImagePane) -> None:
    """Keep two panes at the same zoom and around the same image point."""
    for source, target in ((first, second), (second, first)):
        source.view_changed.connect(partial(target._follow, source))
        target._partner = source


def _to_qimage(image: np.ndarray) -> QImage:
    """Copy an RGB array into a QImage that shares no memory with it."""
    pixels = np.ascontiguousarray(image)
    height, width = pixels.shape[:2]
    view = QImage(pixels.data, width, height, 3 * width, QImage.Format.Format_RGB888)
    return view.convertToFormat(QImage.Format.Format_RGB32)


def _pen(block: TextBlock, outline: bool) -> QPen:
    """The outline of a block without a translation, or no line."""
    if not outline or block.status not in _OUTLINED:
        return QPen(Qt.PenStyle.NoPen)
    pen = QPen(OUTLINE_COLOR, OUTLINE_PX)
    # The width stays the same on screen at any zoom.
    pen.setCosmetic(True)
    return pen


def _tooltip(block: TextBlock) -> str:
    """The Japanese, then the English or why there is none, as wrapping plain text."""
    if block.status is BlockStatus.TRANSLATED:
        detail = block.translation
    else:
        detail = _REASONS.get(block.status, "")
    text = "\n\n".join(part for part in (block.source_text, detail) if part)
    # Rich text is what Qt wraps, so the text is escaped to stay literal inside it.
    return f'<p style="white-space: pre-wrap">{html.escape(text)}</p>'
