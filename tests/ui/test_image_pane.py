"""Tests for the image pane and for linking two of them."""

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QHelpEvent, QMouseEvent, QTextDocument, QWheelEvent
from PySide6.QtGui import Qt as QtGuiQt
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QToolTip,
    QWidget,
)

from image_translator.blocks import BlockStatus, Box, TextBlock
from image_translator.overlay import render_overlay
from image_translator.ui.image_pane import ImagePane, link_panes

VIEW_WIDTH, VIEW_HEIGHT = 400, 300
TEXT_BOX = Box(100, 100, 300, 200)


def gray_image(width: int = 1000, height: int = 800) -> np.ndarray:
    """A one-color RGB image."""
    return np.full((height, width, 3), 128, dtype=np.uint8)


def block(
    status: BlockStatus = BlockStatus.TRANSLATED,
    source: str = "こんにちは",
    translation: str = "Hello",
    box: Box = TEXT_BOX,
) -> TextBlock:
    """A processed block whose layout box differs from its text box."""
    layout_box = Box(box.left, box.top, box.right + 100, box.bottom + 100)
    return TextBlock(box, layout_box, source, 0.9, translation, status)


@pytest.fixture
def make_pane(qtbot):
    """Build shown panes of a fixed size."""

    def make() -> ImagePane:
        """One visible pane."""
        pane = ImagePane()
        qtbot.addWidget(pane)
        pane.resize(VIEW_WIDTH, VIEW_HEIGHT)
        pane.show()
        return pane

    return make


@pytest.fixture
def linked(make_pane):
    """Two linked panes showing images of one size."""
    first, second = make_pane(), make_pane()
    link_panes(first, second)
    first.set_image(gray_image())
    second.set_image(gray_image())
    return first, second


def zoom(pane: ImagePane) -> float:
    """Screen pixels per image pixel."""
    return pane.transform().m11()


def center(pane: ImagePane) -> QPointF:
    """The image point in the middle of the view."""
    middle = QRectF(pane.viewport().rect()).center()
    return pane.viewportTransform().inverted()[0].map(middle)


def assert_same_view(first: ImagePane, second: ImagePane) -> None:
    """Both panes show the same zoom around the same point."""
    assert zoom(second) == pytest.approx(zoom(first))
    tolerance = 2 + 1 / zoom(first)
    assert center(second).x() == pytest.approx(center(first).x(), abs=tolerance)
    assert center(second).y() == pytest.approx(center(first).y(), abs=tolerance)


def drag(pane: ImagePane, qtbot, by: QPoint) -> None:
    """Drag the image with the left button."""
    viewport = pane.viewport()
    start = viewport.rect().center()
    qtbot.mousePress(viewport, Qt.MouseButton.LeftButton, pos=start)
    for step in (start + by / 2, start + by):
        QApplication.sendEvent(viewport, mouse_move(viewport, step))
    qtbot.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=start + by)


def mouse_move(viewport: QWidget, position: QPoint) -> QMouseEvent:
    """A move event with the left button held."""
    return QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(position),
        QPointF(viewport.mapToGlobal(position)),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )


def turn_wheel(pane: ImagePane, position: QPoint, degrees_eighths: int) -> None:
    """Send one wheel step over a point of the view."""
    viewport = pane.viewport()
    event = QWheelEvent(
        QPointF(position),
        QPointF(viewport.mapToGlobal(position)),
        QPoint(),
        QPoint(0, degrees_eighths),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(viewport, event)


def tooltip_at(pane: ImagePane, x: int, y: int) -> str:
    """The tooltip that hovering over an image point shows."""
    position = pane.mapFromScene(QPointF(x, y))
    event = QHelpEvent(QEvent.Type.ToolTip, position, pane.viewport().mapToGlobal(position))
    QApplication.sendEvent(pane.viewport(), event)
    # The last tooltip lingers while hiding, so only an accepted event counts.
    return QToolTip.text() if event.isAccepted() else ""


def plain(tooltip: str) -> str:
    """The characters a rich text tooltip renders."""
    document = QTextDocument()
    document.setHtml(tooltip)
    return document.toPlainText()


def outlines(pane: ImagePane) -> list[QGraphicsRectItem]:
    """The block rectangles that draw a line."""
    return [
        item
        for item in pane.scene().items()
        if isinstance(item, QGraphicsRectItem) and item.pen().style() != Qt.PenStyle.NoPen
    ]


def test_new_image_is_shown_whole(make_pane):
    """fit() is the state after set_image, below the zoom limit too."""
    pane = make_pane()
    pane.set_image(gray_image(8000, 6000))
    assert zoom(pane) < 0.1
    visible = pane.mapToScene(pane.viewport().rect()).boundingRect()
    assert visible.contains(QRectF(1, 1, 7998, 5998))


def test_linked_panes_share_zoom_and_scroll(linked, qtbot):
    """Zooming and dragging either pane moves the other, once per change."""
    first, second = linked
    changes = []
    first.view_changed.connect(lambda: changes.append("first"))
    second.view_changed.connect(lambda: changes.append("second"))
    first.zoom_by(4)
    assert_same_view(first, second)
    assert changes == ["first"]
    before = center(second)
    drag(second, qtbot, QPoint(60, 40))
    assert center(second).x() < before.x()
    assert center(second).y() < before.y()
    assert_same_view(second, first)
    changes.clear()
    second.zoom_by(0.5)
    assert_same_view(second, first)
    assert changes == ["second"]
    first.fit()
    assert_same_view(first, second)


def test_wheel_zooms_at_the_cursor(linked):
    """The image point under the cursor stays there, and the partner follows."""
    first, second = linked
    first.zoom_by(3)
    position = QPoint(100, 80)
    under_cursor = first.mapToScene(position)
    before = zoom(first)
    turn_wheel(first, position, 120)
    assert zoom(first) > before
    assert first.mapToScene(position).x() == pytest.approx(under_cursor.x(), abs=2)
    assert first.mapToScene(position).y() == pytest.approx(under_cursor.y(), abs=2)
    assert_same_view(first, second)
    turn_wheel(first, position, -120)
    assert zoom(first) == pytest.approx(before)


def test_zoom_is_limited(make_pane):
    """0.1x to 20x, except that a whole large image may be smaller."""
    pane = make_pane()
    pane.set_image(gray_image())
    pane.zoom_by(1000)
    assert zoom(pane) == pytest.approx(20)
    pane.zoom_by(0.0001)
    assert zoom(pane) == pytest.approx(0.1)
    pane.set_image(gray_image(8000, 6000))
    whole = zoom(pane)
    pane.zoom_by(1.5)
    assert zoom(pane) == pytest.approx(whole * 1.5)
    pane.zoom_by(0.0001)
    assert zoom(pane) == pytest.approx(whole)
    pane.set_image(gray_image(4, 4))
    assert zoom(pane) == pytest.approx(20)


def test_resize_refits_only_while_untouched(make_pane, qtbot):
    """A fitted image follows the pane's size; a zoomed or panned one keeps its view."""
    pane = make_pane()
    pane.set_image(gray_image())
    pane.resize(800, 600)
    qtbot.waitUntil(lambda: zoom(pane) > 0.7)
    pane.zoom_by(2)
    zoomed, middle = zoom(pane), center(pane)
    pane.resize(VIEW_WIDTH, VIEW_HEIGHT)
    qtbot.wait(20)
    assert zoom(pane) == pytest.approx(zoomed)
    assert center(pane).x() == pytest.approx(middle.x(), abs=2)
    pane.fit()
    pane.resize(800, 600)
    qtbot.waitUntil(lambda: zoom(pane) > 0.7)


def test_empty_pane_does_not_disturb_its_partner(linked):
    """A pane without an image neither moves its partner nor can be zoomed."""
    first, second = linked
    first.zoom_by(3)
    zoomed, middle = zoom(first), center(first)
    second.set_image(None)
    second.zoom_by(2)
    second.fit()
    turn_wheel(second, QPoint(10, 10), 120)
    assert zoom(first) == pytest.approx(zoomed)
    assert center(first) == middle
    first.zoom_by(1.5)
    assert zoom(first) == pytest.approx(zoomed * 1.5)


def test_image_arriving_in_an_empty_pane_takes_the_partner_view(linked):
    """A late translation appears where the user is looking."""
    first, second = linked
    second.set_image(None)
    first.zoom_by(3)
    zoomed = zoom(first)
    second.set_image(gray_image())
    assert zoom(first) == pytest.approx(zoomed)
    assert_same_view(first, second)


def test_replacing_an_image_fits_both(linked):
    """A different image starts from the whole view."""
    first, second = linked
    whole = zoom(first)
    first.zoom_by(3)
    first.set_image(gray_image())
    assert zoom(first) == pytest.approx(whole)
    assert_same_view(first, second)


def test_hidden_pane_leaves_the_visible_one_alone_and_catches_up(make_pane, qtbot):
    """Hiding one pane, resizing the other and showing it again keeps the views together."""
    first, second = make_pane(), make_pane()
    link_panes(first, second)
    first.set_image(gray_image())
    second.set_image(gray_image())
    second.zoom_by(3)
    first.hide()
    second.resize(800, 300)
    qtbot.wait(20)
    drag(second, qtbot, QPoint(-150, -90))
    zoomed, middle = zoom(second), center(second)
    first.show()
    second.resize(VIEW_WIDTH, VIEW_HEIGHT)
    qtbot.wait(20)
    assert zoom(second) == pytest.approx(zoomed)
    assert center(second).x() == pytest.approx(middle.x(), abs=3)
    assert_same_view(second, first)


def test_hover_shows_source_text_literally(make_pane):
    """Markup in recognized text is shown as characters, on separate lines."""
    pane = make_pane()
    pane.set_image(gray_image())
    pane.set_blocks([block(source="<b>x</b>\n&amp;", translation="<i>y</i>")])
    tooltip = tooltip_at(pane, 200, 150)
    assert QtGuiQt.mightBeRichText(tooltip)
    assert plain(tooltip) == "<b>x</b>\n&amp;\n\n<i>y</i>"


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (BlockStatus.LOW_CONFIDENCE, "Low confidence"),
        (BlockStatus.FAILED, "Translation failed"),
        (BlockStatus.NOT_JAPANESE, "No Japanese text"),
    ],
)
def test_hover_explains_an_untranslated_block(make_pane, status, reason):
    """The Japanese, a blank line and why there is no English."""
    pane = make_pane()
    pane.set_image(gray_image())
    pane.set_blocks([block(status, translation="")])
    assert plain(tooltip_at(pane, 200, 150)) == f"こんにちは\n\n{reason}"


def test_hover_covers_the_drawn_english_where_it_is_shown(make_pane):
    """The drawn box responds on the translated pane only; the text box on both."""
    original, translated = make_pane(), make_pane()
    for pane in (original, translated):
        pane.set_image(gray_image())
    original.set_blocks([block()], outline=False)
    translated.set_blocks([block()], drawn_boxes=[Box(100, 100, 400, 300)])
    assert tooltip_at(original, 105, 105) and tooltip_at(translated, 105, 105)
    assert plain(tooltip_at(translated, 350, 250)) == "こんにちは\n\nHello"
    assert not tooltip_at(original, 350, 250)
    assert not tooltip_at(translated, 450, 350)


def test_hover_covers_both_boxes_when_the_english_is_elsewhere(make_pane):
    """A drawn box that does not hold the text box adds to it rather than replacing it."""
    pane = make_pane()
    pane.set_image(gray_image())
    pane.set_blocks([block()], drawn_boxes=[Box(500, 400, 700, 500)])
    assert tooltip_at(pane, 200, 150) and tooltip_at(pane, 600, 450)
    assert not tooltip_at(pane, 400, 300)


def test_hover_covers_a_grown_box(make_pane):
    """A box grown past both of the block's own boxes responds."""
    pane = make_pane()
    pane.set_image(gray_image())
    english = "a long sentence that cannot fit in its box " * 30
    small = TextBlock(
        Box(400, 300, 460, 320),
        Box(400, 300, 460, 320),
        "こんにちは",
        0.9,
        english,
        BlockStatus.TRANSLATED,
    )
    rendered = render_overlay(gray_image(), [small])
    (grown,) = rendered.drawn_boxes
    assert grown.left < small.text_box.left
    pane.set_blocks([small], drawn_boxes=rendered.drawn_boxes)
    assert tooltip_at(pane, grown.left + 2, grown.top + 2)


def test_low_confidence_block_responds_in_its_text_box_only(make_pane):
    """Nothing is drawn for it, so its larger layout box stays silent."""
    pane = make_pane()
    pane.set_image(gray_image())
    skipped = block(BlockStatus.LOW_CONFIDENCE, translation="")
    pane.set_blocks([skipped], drawn_boxes=render_overlay(gray_image(), [skipped]).drawn_boxes)
    assert tooltip_at(pane, 200, 150)
    assert not tooltip_at(pane, 350, 250)


@pytest.mark.parametrize("reverse", [False, True], ids=["in order", "reversed"])
def test_overlapping_regions_prefer_the_text_box_then_the_smaller(make_pane, reverse):
    """A text box beats any drawn box; between two drawn boxes the smaller one wins."""
    pane = make_pane()
    pane.set_image(gray_image())
    boxes = {"wide": Box(100, 100, 200, 150), "narrow": Box(300, 300, 340, 330)}
    drawn = {"wide": Box(100, 100, 700, 500), "narrow": Box(250, 250, 450, 400)}
    names = list(boxes)[::-1] if reverse else list(boxes)
    pane.set_blocks(
        [block(source=name, box=boxes[name]) for name in names],
        drawn_boxes=[drawn[name] for name in names],
    )
    # The narrow block's text box, inside the wide block's drawn box.
    assert plain(tooltip_at(pane, 320, 315)).startswith("narrow")
    # Both drawn boxes, neither text box.
    assert plain(tooltip_at(pane, 400, 380)).startswith("narrow")
    assert plain(tooltip_at(pane, 600, 450)).startswith("wide")


def test_text_box_beats_a_smaller_drawn_box(make_pane):
    """The text box under the cursor wins even when another block's region is smaller."""
    pane = make_pane()
    pane.set_image(gray_image())
    large = block(source="large", box=Box(100, 100, 700, 500))
    small = block(source="small", box=Box(800, 600, 850, 650))
    pane.set_blocks([large, small], drawn_boxes=[large.text_box, Box(300, 300, 400, 400)])
    assert plain(tooltip_at(pane, 350, 350)).startswith("large")


def test_outlines_follow_the_text_box_not_the_drawn_box(make_pane):
    """One outline per skipped block, around its Japanese."""
    pane = make_pane()
    pane.set_image(gray_image())
    pane.set_blocks([block(BlockStatus.FAILED)], drawn_boxes=[Box(100, 100, 400, 300)])
    assert [item.rect() for item in outlines(pane)] == [QRectF(100, 100, 200, 100)]


def test_elided_translation_is_in_hover_text(make_pane, qtbot):
    """The full English is in the tooltip, wrapped rather than on one very wide line."""
    pane = make_pane()
    pane.set_image(gray_image())
    english = "a long sentence that cannot fit in its box " * 30
    pane.set_blocks([block(translation=english, box=Box(100, 100, 130, 120))])
    tooltip = tooltip_at(pane, 110, 110)
    assert plain(tooltip) == f"こんにちは\n\n{english}"
    label = next(w for w in QApplication.topLevelWidgets() if w.inherits("QTipLabel"))
    assert label.width() < 800
    assert label.height() > 100


def test_only_low_confidence_and_failed_are_outlined(make_pane):
    """A 2 px cosmetic line at any zoom, drawn over the image rather than into it."""
    pane = make_pane()
    image = gray_image()
    pane.set_image(image)
    boxes = {status: Box(100 * n, 100, 100 * n + 80, 200) for n, status in enumerate(BlockStatus)}
    pane.set_blocks([block(status, box=box) for status, box in boxes.items()])
    drawn = outlines(pane)
    expected = {boxes[BlockStatus.LOW_CONFIDENCE].left, boxes[BlockStatus.FAILED].left}
    assert {item.rect().left() for item in drawn} == expected
    assert all(item.pen().isCosmetic() and item.pen().widthF() == 2 for item in drawn)
    assert np.array_equal(image, gray_image())
    assert displayed_color(pane) == 128


def displayed_color(pane: ImagePane) -> int:
    """The red value of the image item's first pixel."""
    pictures = [i for i in pane.scene().items() if isinstance(i, QGraphicsPixmapItem)]
    return pictures[0].pixmap().toImage().pixelColor(0, 0).red()


def test_pane_shares_no_memory_with_the_array(make_pane):
    """Changing the array afterwards does not change what is shown."""
    pane = make_pane()
    image = gray_image(30, 20)
    pane.set_image(image)
    image[:] = 0
    assert displayed_color(pane) == 128


def test_new_image_clears_old_blocks(make_pane):
    """Neither outlines nor tooltips survive a new image or no image."""
    pane = make_pane()
    for replacement in (gray_image(), None):
        pane.set_image(gray_image())
        pane.set_blocks([block(BlockStatus.FAILED)])
        assert outlines(pane)
        pane.set_image(replacement)
        assert outlines(pane) == []
        assert not tooltip_at(pane, 200, 150)


def test_blocks_can_be_shown_without_outlines(make_pane):
    """The hover text stays; the outline is left off."""
    pane = make_pane()
    pane.set_image(gray_image())
    pane.set_blocks([block(BlockStatus.FAILED)], outline=False)
    regions = [item for item in pane.scene().items() if isinstance(item, QGraphicsRectItem)]
    assert [region.pen().style() for region in regions] == [Qt.PenStyle.NoPen]
    assert "Translation failed" in regions[0].toolTip()
