"""Tests for saving the translated image."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_translator.export import ExportError, save_png, suggested_name
from image_translator.image_loading import identity_of, load_image_file


def pixels(shade: int = 100) -> np.ndarray:
    """A small one-color RGB image."""
    return np.full((20, 30, 3), shade, dtype=np.uint8)


def names(folder: Path) -> list[str]:
    """Every file in a folder, leftovers included."""
    return sorted(path.name for path in folder.iterdir())


@pytest.mark.parametrize("link", [None, "symlink", "hardlink"])
def test_save_refuses_source_file(tmp_path, link):
    """The source survives under its own name and through either kind of link."""
    source = tmp_path / "page.png"
    source.write_bytes(b"original")
    target = source
    if link:
        target = tmp_path / "alias.png"
        target.symlink_to(source) if link == "symlink" else target.hardlink_to(source)
    before = names(tmp_path)
    with pytest.raises(ExportError, match="source"):
        save_png(pixels(), target, source)
    assert source.read_bytes() == b"original"
    assert names(tmp_path) == before


def test_failed_save_keeps_existing_file(tmp_path, monkeypatch):
    """The old file stays whole and no temporary file is left."""
    target = tmp_path / "out.png"
    target.write_bytes(b"old")

    def fail(self, stream, **options):
        """Write a few bytes, then run out of space."""
        stream.write(b"half")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Image.Image, "save", fail)
    with pytest.raises(ExportError) as stopped:
        save_png(pixels(), target, None)
    assert str(stopped.value) == "Could not write out.png (No space left on device)."
    assert target.read_bytes() == b"old"
    assert names(tmp_path) == ["out.png"]


def test_save_writes_a_png_over_an_old_file(tmp_path):
    """A source elsewhere does not stop the replacement."""
    target = tmp_path / "out.png"
    target.write_bytes(b"old")
    save_png(pixels(7), target, tmp_path / "gone.png")
    with Image.open(target) as written:
        assert written.format == "PNG" and written.size == (30, 20)
        assert written.getpixel((0, 0)) == (7, 7, 7)
    assert names(tmp_path) == ["out.png"]


def test_save_accepts_a_long_name(tmp_path):
    """The temporary name does not grow with the target's, so it stays within the limit."""
    target = tmp_path / f"{'あ' * 75}.png"
    save_png(pixels(), target, None)
    assert names(tmp_path) == [target.name]


def test_suggested_name():
    """The source's name with a suffix, or a plain one."""
    assert suggested_name(Path("a/page.jpg")) == "page_translated.png"
    assert suggested_name(None) == "translated.png"


@pytest.mark.parametrize(
    "stem", ["あ" * 81, "a" * 251, "a" + "あ" * 80, "𠮷" * 62], ids=["kana", "ascii", "mixed", "4b"]
)
def test_suggested_name_fits_the_file_system(tmp_path, stem):
    """At most 255 bytes, cut between characters, and still recognizably the source's."""
    name = suggested_name(Path(f"{stem}.jpg"))
    assert 240 <= len(name.encode()) <= 255
    assert name.endswith("_translated.png")
    assert stem.startswith(name.removesuffix("_translated.png"))
    (tmp_path / name).touch()


def test_save_refuses_the_renamed_source(tmp_path):
    """The identity taken from the opened file still names it."""
    source = tmp_path / "page.png"
    Image.fromarray(pixels()).save(source)
    opened = []
    load_image_file(source, opened.append)
    assert opened == [identity_of(source)]
    renamed = source.rename(tmp_path / "other.png")
    before = renamed.read_bytes()
    with pytest.raises(ExportError, match="source"):
        save_png(pixels(7), renamed, source, opened[0])
    assert renamed.read_bytes() == before
