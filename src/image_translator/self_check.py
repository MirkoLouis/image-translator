"""Check that this copy of the app works on this computer, and explain what does not."""

import platform
import sys
from collections.abc import Callable
from functools import partial
from importlib.metadata import version

from PySide6.QtWidgets import QApplication

from image_translator.blocks import ImageType
from image_translator.image_loading import load_image_file
from image_translator.installation import is_packaged, missing_cpu_features
from image_translator.log import describe_error
from image_translator.options import PipelineOptions, ReaderModel, TranslatorModel
from image_translator.overlay import render_overlay
from image_translator.pipeline import Pipeline
from image_translator.samples import SAMPLES
from image_translator.ui.main_window import MainWindow
from image_translator.ui.worker import TranslationWorker

# Flushed, so that the last line shows how far it came if compiled code crashes the process.
_print_now = partial(print, flush=True)


class _StepFailed(Exception):
    """A step that did not work; the message is written here and quotes no image."""


def run_check(
    create_pipeline: Callable[[], Pipeline], write: Callable[[str], None] = _print_now
) -> int:
    """Run every step, report each on one line, and return 0 if all worked, otherwise 1."""
    # Held in a variable because Qt drops an application that nothing refers to.
    _application = QApplication.instance() or QApplication(sys.argv[:1])
    # Together the samples load both kinds of reader and both translators.
    screenshot = PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V6, TranslatorModel.LFM2)
    manga = PipelineOptions(ImageType.MANGA, ReaderModel.MANGA_LARGE, TranslatorModel.OPUS)
    steps = {
        "version": _describe_version,
        "processor": _check_processor,
        "screenshot": partial(_translate_sample, create_pipeline, screenshot),
        "manga": partial(_translate_sample, create_pipeline, manga),
        "window": partial(_open_window, create_pipeline),
    }
    results = [_run_step(name, step, write) for name, step in steps.items()]
    return 0 if all(results) else 1


def _run_step(name: str, step: Callable[[], str], write: Callable[[str], None]) -> bool:
    """Run one step and report it; a failure must not hide what the later steps find."""
    try:
        detail = step()
    except _StepFailed as error:
        write(f"FAILED {name}: {error}")
        return False
    except Exception as error:  # noqa: BLE001
        write(f"FAILED {name}: {describe_error(error)}")
        return False
    write(f"ok {name}: {detail}")
    return True


def _describe_version() -> str:
    """Name the app's version, how it was installed, and the system."""
    source = "packaged" if is_packaged() else "from source"
    return f"{version('image-translator')} ({source}), {platform.platform()}"


def _check_processor() -> str:
    """Find out whether the packaged engine can run; from source it is compiled to fit."""
    missing = missing_cpu_features()
    if missing and is_packaged():
        raise _StepFailed(f"missing {', '.join(missing)}; LFM2 will not run, OPUS-MT will")
    return "has what the translation engine needs"


def _translate_sample(create_pipeline: Callable[[], Pipeline], options: PipelineOptions) -> str:
    """Read, translate and draw the sample image of the chosen type."""
    image = load_image_file(SAMPLES[options.image_type])
    result = create_pipeline().run(image, options)
    if not result.translated_count:
        raise _StepFailed("nothing was translated")
    render_overlay(image, result.blocks)
    return (
        f"{result.translated_count} of {len(result.blocks)} blocks translated "
        f"in {result.elapsed_seconds:.1f} s"
    )


def _open_window(create_pipeline: Callable[[], Pipeline]) -> str:
    """Create and show the main window."""
    worker = TranslationWorker(create_pipeline)
    try:
        window = MainWindow(worker)
        window.show()
        QApplication.processEvents()
        window.close()
    finally:
        worker.shutdown()
    return "opens"
