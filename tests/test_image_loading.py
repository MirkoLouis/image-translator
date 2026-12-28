"""Tests for safe image decoding."""

import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from image_translator.image_loading import ImageLoadError, load_image_bytes, load_image_file

SIZE_LIMIT = 50 * 1024 * 1024


def encode(image: Image.Image, image_format: str = "PNG", **options) -> bytes:
    """Encode a Pillow image to bytes."""
    buffer = io.BytesIO()
    image.save(buffer, image_format, **options)
    return buffer.getvalue()


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    """Build one PNG chunk with its length and checksum."""
    checksum = zlib.crc32(kind + payload)
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)


def png_header_only(width: int, height: int) -> bytes:
    """Build a PNG whose header claims a size its pixel data does not have."""
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", zlib.compress(b"\x00"))
        + png_chunk(b"IEND", b"")
    )


def noise_png() -> bytes:
    """Encode an image whose pixel data does not compress away."""
    pixels = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    return encode(Image.fromarray(pixels))


truncated_png = noise_png()[:2000]
svg_bytes = b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>'


def test_format_comes_from_content_not_extension(tmp_path):
    """PNG bytes in a .jpg file still decode."""
    path = tmp_path / "a.jpg"
    path.write_bytes(encode(Image.new("RGB", (30, 20), (10, 20, 30))))
    loaded = load_image_file(path)
    assert loaded.shape == (20, 30, 3)
    assert loaded.dtype == np.uint8
    assert loaded[0, 0].tolist() == [10, 20, 30]


@pytest.mark.parametrize("image_format", ["PNG", "JPEG", "WEBP", "BMP"])
def test_supported_formats_load_as_writable_rgb(image_format):
    """Each accepted format gives a writable RGB array."""
    loaded = load_image_bytes(encode(Image.new("L", (8, 4), 128), image_format))
    assert loaded.shape == (4, 8, 3)
    assert loaded.flags.writeable


def test_unsupported_format_is_rejected():
    """A format outside the accepted list does not decode."""
    with pytest.raises(ImageLoadError):
        load_image_bytes(encode(Image.new("RGB", (4, 4)), "GIF"))


def test_only_first_frame_is_used():
    """An animated image gives its first frame."""
    first = Image.new("RGB", (4, 4), (255, 0, 0))
    second = Image.new("RGB", (4, 4), (0, 0, 255))
    data = encode(first, save_all=True, append_images=[second])
    assert load_image_bytes(data)[0, 0].tolist() == [255, 0, 0]


def test_exif_rotation_is_applied():
    """Orientation 6 turns a 30x20 JPEG upright."""
    exif = Image.Exif()
    exif[0x0112] = 6
    data = encode(Image.new("RGB", (30, 20)), "JPEG", exif=exif)
    assert load_image_bytes(data).shape == (30, 20, 3)


@pytest.mark.parametrize("mode", ["RGBA", "LA"])
def test_transparent_pixels_become_white(mode):
    """Fully transparent pixels are composited on white."""
    data = encode(Image.new(mode, (4, 4)))
    assert load_image_bytes(data)[0, 0].tolist() == [255, 255, 255]


@pytest.mark.parametrize("mode", ["P", "L", "RGB"])
def test_keyed_transparency_becomes_white(mode):
    """Transparency given by a palette entry or color key is composited on white."""
    transparency = (0, 0, 0) if mode == "RGB" else 0
    data = encode(Image.new(mode, (4, 4)), transparency=transparency)
    assert load_image_bytes(data)[0, 0].tolist() == [255, 255, 255]


def test_sixteen_bit_grayscale_keeps_its_shades():
    """16-bit pixels are scaled to 8 bits instead of clipped to white."""
    pixels = np.full((4, 4), 0x4000, dtype=np.uint16)
    data = encode(Image.fromarray(pixels))
    assert load_image_bytes(data)[0, 0].tolist() == [64, 64, 64]


def test_sixteen_bit_grayscale_keyed_transparency_becomes_white():
    """Only the exact 16-bit key is transparent, not every value sharing its high byte."""
    pixels = np.full((4, 4), 0x4000, dtype=np.uint16)
    pixels[0, 1] = 0x4001
    data = encode(Image.fromarray(pixels), transparency=0x4000)
    loaded = load_image_bytes(data)
    assert loaded[0, 0].tolist() == [255, 255, 255]
    assert loaded[0, 1].tolist() == [64, 64, 64]


@pytest.mark.parametrize("data", [b"", b"not an image", truncated_png, svg_bytes])
def test_bad_data_raises_load_error(data):
    """Undecodable input raises the module's error."""
    with pytest.raises(ImageLoadError):
        load_image_bytes(data)


@pytest.mark.parametrize("error", [SyntaxError, ValueError, OSError, struct.error])
def test_decoder_exceptions_become_load_errors(monkeypatch, error):
    """Whatever Pillow raises on hostile input surfaces as ImageLoadError."""

    def raise_error(*args, **kwargs):
        """Fail the way a broken decoder would."""
        raise error("broken")

    monkeypatch.setattr(Image, "open", raise_error)
    with pytest.raises(ImageLoadError):
        load_image_bytes(b"anything")


@pytest.mark.parametrize("width, height", [(10000, 5001), (40000, 40000)])
def test_oversized_dimensions_rejected_before_decode(width, height):
    """The header size is refused, including past Pillow's own bomb limit."""
    with pytest.raises(ImageLoadError, match="50 megapixels"):
        load_image_bytes(png_header_only(width, height))


def test_oversized_file_rejected_before_read(tmp_path, monkeypatch):
    """A file over the size limit is refused without being opened."""
    path = tmp_path / "large.png"
    with path.open("wb") as handle:
        handle.truncate(SIZE_LIMIT + 1)

    def fail_open(*args, **kwargs):
        """Reject any attempt to open the file."""
        raise AssertionError("oversized file was opened")

    monkeypatch.setattr(type(path), "open", fail_open)
    with pytest.raises(ImageLoadError, match="50 MB"):
        load_image_file(path)


def test_oversized_bytes_rejected():
    """In-memory input has the same size limit as files."""
    with pytest.raises(ImageLoadError, match="50 MB"):
        load_image_bytes(bytes(SIZE_LIMIT + 1))


@pytest.mark.parametrize("name", ["missing.png", "."])
def test_unreadable_path_raises_load_error(tmp_path, name):
    """A missing file or a directory raises the module's error."""
    with pytest.raises(ImageLoadError):
        load_image_file(tmp_path / name)
