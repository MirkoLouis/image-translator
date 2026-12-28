"""Translate one image file and save the result as a PNG."""

import argparse
import logging
import os
import sys
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtGui import QGuiApplication

from image_translator.blocks import ImageType
from image_translator.image_loading import ImageLoadError, load_image_file
from image_translator.log import describe_error, logging_to
from image_translator.model_store import ModelError, ModelStore
from image_translator.options import (
    READERS_BY_TYPE,
    Device,
    PipelineOptions,
    ReaderModel,
    TranslatorModel,
)
from image_translator.overlay import render_overlay
from image_translator.pipeline import Pipeline, create_default_pipeline

LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"


def write_png_atomically(image: np.ndarray, path: Path) -> None:
    """Write an RGB array as a PNG, keeping any old file until the new one is whole."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
    try:
        # "x" refuses an existing name and, unlike mkstemp, applies the usual permissions.
        with temporary.open("xb") as output:
            Image.fromarray(image).save(output, format="PNG")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(
    arguments: list[str] | None = None,
    create_pipeline: Callable[[], Pipeline] = lambda: create_default_pipeline(ModelStore()),
) -> int:
    """Run the command line; 0 on success, 1 on failure, 2 on wrong usage."""
    parser = _parser()
    chosen = parser.parse_args(arguments)
    image_type = chosen.image_type
    try:
        options = PipelineOptions(
            image_type,
            chosen.reader or READERS_BY_TYPE[image_type][0],
            chosen.translator,
            chosen.device,
        )
    except ValueError as error:
        parser.error(str(error))
    if _is_same_file(chosen.input, chosen.output):
        parser.error("The output is the input image; choose another output file.")
    logging_on = nullcontext()
    if chosen.verbose:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logging_on = logging_to(handler)
    with logging_on:
        return _translate(chosen.input, chosen.output, options, create_pipeline)


def _parser() -> argparse.ArgumentParser:
    """Describe the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m image_translator.cli",
        description="Translate the Japanese text in an image.",
    )
    parser.add_argument(
        "--type", dest="image_type", type=ImageType, choices=tuple(ImageType), required=True
    )
    parser.add_argument(
        "--reader",
        type=ReaderModel,
        choices=tuple(ReaderModel),
        help="default: v6 for screenshots, manga-large for manga",
    )
    parser.add_argument(
        "--translator",
        type=TranslatorModel,
        choices=tuple(TranslatorModel),
        default=TranslatorModel.LFM2,
        help="default: lfm2",
    )
    parser.add_argument("--device", type=Device, choices=tuple(Device), default=Device.CPU)
    parser.add_argument("--verbose", action="store_true", help="print every step to stderr")
    parser.add_argument("input", type=Path, metavar="INPUT")
    parser.add_argument("output", type=Path, metavar="OUTPUT", help="PNG file to write")
    return parser


def _is_same_file(first: Path, second: Path) -> bool:
    """Whether two paths name one existing file, through links too."""
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def _translate(
    source: Path,
    output: Path,
    options: PipelineOptions,
    create_pipeline: Callable[[], Pipeline],
) -> int:
    """Load, translate, draw and save; explain any failure without quoting the image."""
    # There is no window, so no display is needed to draw text.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    # Held in a variable because Qt drops an application that nothing refers to.
    _application = QGuiApplication.instance() or QGuiApplication([])
    try:
        image = load_image_file(source)
        result = create_pipeline().run(image, options)
        rendered = render_overlay(image, result.blocks).image
    except (ImageLoadError, ModelError) as error:
        print(error, file=sys.stderr)
        return 1
    # A traceback could quote recognized text, so only the type and place are shown.
    except Exception as error:  # noqa: BLE001
        print(f"Translation failed: {describe_error(error)}", file=sys.stderr)
        return 1
    try:
        write_png_atomically(rendered, output)
    except OSError as error:
        print(f"Could not write {output} ({error.strerror or error}).", file=sys.stderr)
        return 1
    if result.device_note:
        print(result.device_note, file=sys.stderr)
    print(
        f"Blocks: {len(result.blocks)} found, {result.translated_count} translated, "
        f"{result.skipped_count} skipped, in {result.elapsed_seconds:.2f} s. Saved {output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
