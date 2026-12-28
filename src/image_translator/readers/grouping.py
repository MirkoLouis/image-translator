"""Merge neighbouring text lines into paragraphs for the translator."""

from dataclasses import dataclass
from itertools import combinations

from image_translator.blocks import Box, TextBlock

# Gap and height limits are relative to the smaller line, overlap to the narrower one.
MAX_VERTICAL_GAP_RATIO = 0.7
MIN_HORIZONTAL_OVERLAP_RATIO = 0.3
MAX_HEIGHT_RATIO = 1.5


@dataclass(frozen=True)
class TextLine:
    """One recognized line of text."""

    box: Box
    text: str
    confidence: float


def group_lines(lines: list[TextLine]) -> list[TextBlock]:
    """Return one block per paragraph, ordered top to bottom then left to right."""
    links = _links(lines)
    paragraphs: list[set[int]] = []
    for index, linked in enumerate(links):
        # A line can bridge paragraphs that were separate until it arrived.
        joined = [p for p in paragraphs if p & linked]
        paragraphs = [p for p in paragraphs if not p & linked]
        paragraphs.append({index}.union(*joined))
    blocks = (_to_block([lines[index] for index in p]) for p in paragraphs)
    return sorted(blocks, key=_block_order)


def _links(lines: list[TextLine]) -> list[set[int]]:
    """For each line, the indices of the lines it may share a paragraph with."""
    links = [
        {j for j, other in enumerate(lines) if j != i and _belong_together(line, other)}
        for i, line in enumerate(lines)
    ]
    bridges = [
        (i, j)
        for i, line in enumerate(lines)
        for side in _sides(line, [(j, lines[j]) for j in links[i]])
        if _spans_columns([other for _, other in side])
        for j, _ in side
    ]
    for i, j in bridges:
        links[i].discard(j)
        links[j].discard(i)
    return links


def _sides(
    line: TextLine, neighbours: list[tuple[int, TextLine]]
) -> tuple[list[tuple[int, TextLine]], list[tuple[int, TextLine]]]:
    """Split neighbours into those above the line's middle and those below it."""
    middle = line.box.top + line.box.bottom
    above = [(j, other) for j, other in neighbours if other.box.top + other.box.bottom < middle]
    below = [(j, other) for j, other in neighbours if other.box.top + other.box.bottom > middle]
    return above, below


def _spans_columns(neighbours: list[TextLine]) -> bool:
    """Whether any two lines lie side by side, further apart than a line is high."""
    return any(
        max(a.box.left, b.box.left) - min(a.box.right, b.box.right)
        > min(a.box.height, b.box.height)
        for a, b in combinations(neighbours, 2)
    )


def _belong_together(first: TextLine, second: TextLine) -> bool:
    """Whether two lines are close, aligned and of similar size."""
    a, b = first.box, second.box
    smaller_height, larger_height = sorted((a.height, b.height))
    narrower_width = min(a.width, b.width)
    if smaller_height <= 0 or narrower_width <= 0:
        return False
    gap = max(a.top, b.top) - min(a.bottom, b.bottom)
    overlap = min(a.right, b.right) - max(a.left, b.left)
    return (
        gap <= MAX_VERTICAL_GAP_RATIO * smaller_height
        and overlap >= MIN_HORIZONTAL_OVERLAP_RATIO * narrower_width
        and larger_height <= MAX_HEIGHT_RATIO * smaller_height
    )


def _reading_order(lines: list[TextLine]) -> list[TextLine]:
    """Sort lines into rows, and each row from left to right."""
    rows: list[list[TextLine]] = []
    for line in sorted(lines, key=lambda line: (line.box.top, line.box.left, line.text)):
        # Same row when the line's middle is above the bottom of the row's first line.
        if rows and line.box.top + line.box.bottom < 2 * rows[-1][0].box.bottom:
            rows[-1].append(line)
            continue
        rows.append([line])
    return [line for row in rows for line in sorted(row, key=lambda line: line.box.left)]


def _to_block(lines: list[TextLine]) -> TextBlock:
    """Join a paragraph's lines, keeping the lowest confidence."""
    box = Box(
        min(line.box.left for line in lines),
        min(line.box.top for line in lines),
        max(line.box.right for line in lines),
        max(line.box.bottom for line in lines),
    )
    text = "".join(line.text for line in _reading_order(lines))
    return TextBlock(box, box, text, min(line.confidence for line in lines))


def _block_order(block: TextBlock) -> tuple[int, int, str]:
    """Sort key that does not depend on the order the lines arrived in."""
    return block.text_box.top, block.text_box.left, block.source_text
