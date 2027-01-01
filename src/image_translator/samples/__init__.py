"""Sample images, drawn by scripts/make_samples.py."""

from pathlib import Path

from image_translator.blocks import ImageType

SAMPLES = {
    ImageType.SCREENSHOT: Path(__file__).with_name("dialogue.png"),
    ImageType.MANGA: Path(__file__).with_name("manga.png"),
}
