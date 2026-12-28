"""Tests for saving the translated image."""

import errno
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_translator import export
from image_translator.export import ExportError, save_beside, save_png, suggested_name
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


def no_hard_links(source, target) -> None:
    """Fail as a file system without hard links does."""
    raise PermissionError(errno.EPERM, "Operation not permitted")


@pytest.fixture(params=["hard link", "copy"])
def links(request, monkeypatch) -> str:
    """Run a test with and without support for hard links."""
    if request.param == "copy":
        monkeypatch.setattr(os, "link", no_hard_links)
    return request.param


def test_save_beside_never_replaces(tmp_path, links):
    """Files, folders and dangling links all keep their names."""
    source = tmp_path / "page.jpg"
    source.write_bytes(b"original")
    (tmp_path / "page_translated.png").write_bytes(b"old")
    (tmp_path / "page_translated (2).png").mkdir()
    (tmp_path / "page_translated (3).png").symlink_to(tmp_path / "nowhere")
    saved = save_beside(pixels(7), source)
    assert saved == tmp_path / "page_translated (4).png"
    with Image.open(saved) as written:
        assert written.format == "PNG" and written.getpixel((0, 0)) == (7, 7, 7)
    assert (tmp_path / "page_translated.png").read_bytes() == b"old"
    assert not (tmp_path / "nowhere").exists()
    assert not [name for name in names(tmp_path) if name.endswith(".part")]


def test_save_beside_keeps_a_file_that_appears_in_between(tmp_path, monkeypatch, links):
    """Creation is exclusive, so there is no moment in which a new file can be lost."""
    link = os.link

    def intrude(source, target) -> None:
        """Take the name just before it would be used, once."""
        if not (tmp_path / "page_translated.png").exists():
            (tmp_path / "page_translated.png").write_bytes(b"intruder")
        if links == "copy":
            no_hard_links(source, target)
        link(source, target)

    monkeypatch.setattr(os, "link", intrude)
    saved = save_beside(pixels(), tmp_path / "page.jpg")
    assert saved.name == "page_translated (2).png"
    assert (tmp_path / "page_translated.png").read_bytes() == b"intruder"


def test_failed_copy_leaves_no_partial_file(tmp_path, monkeypatch):
    """Without hard links the file is written in place, so a failure removes it."""

    def fail(source, target, *arguments) -> None:
        """Write a few bytes, then run out of space."""
        target.write(b"half")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "link", no_hard_links)
    monkeypatch.setattr(export.shutil, "copyfileobj", fail)
    with pytest.raises(ExportError) as stopped:
        save_beside(pixels(), tmp_path / "page.jpg")
    assert str(stopped.value) == "Could not write page_translated.png (No space left on device)."
    assert names(tmp_path) == []
