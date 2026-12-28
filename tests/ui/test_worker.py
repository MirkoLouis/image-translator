"""Tests for the background translation worker, with fakes driven by events."""

import logging
import subprocess
import sys
import threading
import time
import weakref

import numpy as np
import pytest
from PySide6.QtCore import Qt

from image_translator.blocks import ImageType
from image_translator.model_store import ModelError
from image_translator.options import PipelineOptions, ReaderModel
from image_translator.pipeline import PipelineCancelled, PipelineResult
from image_translator.ui import worker as worker_module
from image_translator.ui.worker import TranslationWorker

OPTIONS = PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V4)
GENERIC_FAILURE = "Translation failed. See the log for details."
WAIT_SECONDS = 5


class FakePipeline:
    """A pipeline whose runs a test can hold back or make fail."""

    def __init__(self) -> None:
        """Start open: runs return at once."""
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self.errors: list[Exception] = []
        self.images: list[int] = []
        self.cancel_checks = []
        self.honors_cancel = True

    def run(self, image, options, is_cancelled):
        """Record the call, wait for the gate, then fail or answer with the image's number."""
        self.images.append(int(image[0, 0, 0]))
        self.cancel_checks.append(is_cancelled)
        self.entered.set()
        self.gate.wait(WAIT_SECONDS * 2)
        if self.errors:
            raise self.errors.pop(0)
        if self.honors_cancel and is_cancelled():
            raise PipelineCancelled
        return PipelineResult([], float(image[0, 0, 0]))


class Outcomes:
    """Everything a worker's signals delivered."""

    def __init__(self, worker: TranslationWorker) -> None:
        """Listen to all three signals."""
        self.finished: list[tuple] = []
        self.failed: list[tuple[int, str]] = []
        self.progress: list[str] = []
        worker.finished.connect(lambda *values: self.finished.append(values))
        worker.failed.connect(lambda *values: self.failed.append(values))
        worker.progress.connect(self.progress.append)


def numbered_image(number: int) -> np.ndarray:
    """A small image whose pixels all hold one number."""
    return np.full((4, 6, 3), number, dtype=np.uint8)


@pytest.fixture
def pipeline() -> FakePipeline:
    """The fake behind the worker under test."""
    return FakePipeline()


@pytest.fixture
def make_worker(qtbot):
    """Build workers that are shut down after the test."""
    workers = []
    gates = []

    def make(factory, **settings) -> TranslationWorker:
        """Create one worker over a factory."""

        def recording_factory():
            """Keep each gate, so that it can be opened after the test."""
            built = factory()
            gates.append(built.gate)
            return built

        workers.append(TranslationWorker(recording_factory, **settings))
        return workers[-1]

    yield make
    for gate in gates:
        gate.set()
    for worker in workers:
        worker.shutdown()
        assert worker._thread.wait(WAIT_SECONDS * 1000)


def test_result_arrives_with_its_job_id(qtbot, make_worker, pipeline):
    """The id returned by submit comes back with the result and a new rendered array."""
    worker = make_worker(lambda: pipeline)
    outcomes = Outcomes(worker)
    image = numbered_image(7)
    job = worker.submit(image, OPTIONS)
    qtbot.waitUntil(lambda: bool(outcomes.finished))
    finished_job, result, rendered = outcomes.finished[0]
    assert finished_job == job
    assert result.elapsed_seconds == 7.0
    assert np.array_equal(rendered.image, image)
    assert not np.shares_memory(rendered.image, image)
    assert rendered.drawn_boxes == ()
    assert outcomes.failed == []


def test_progress_names_loading_only_while_the_pipeline_is_new(qtbot, make_worker, pipeline):
    """Plain messages are reported in order, and loading only for the first job."""
    worker = make_worker(lambda: pipeline)
    outcomes = Outcomes(worker)
    worker.submit(numbered_image(1), OPTIONS)
    qtbot.waitUntil(lambda: len(outcomes.finished) == 1)
    steps = ["Reading and translating…", "Drawing the translation…"]
    assert outcomes.progress == ["Loading models…", *steps]
    outcomes.progress.clear()
    worker.submit(numbered_image(2), OPTIONS)
    qtbot.waitUntil(lambda: len(outcomes.finished) == 2)
    assert outcomes.progress == steps


def test_newer_job_discards_older_result(qtbot, make_worker, pipeline, monkeypatch):
    """Only the newest job reports; a waiting one is replaced and a running one cancelled."""
    drawn = []
    monkeypatch.setattr(
        worker_module, "render_overlay", lambda image, blocks: drawn.append(1) or image.copy()
    )
    pipeline.gate.clear()
    pipeline.honors_cancel = False
    worker = make_worker(lambda: pipeline)
    outcomes = Outcomes(worker)
    worker.submit(numbered_image(1), OPTIONS)
    assert pipeline.entered.wait(WAIT_SECONDS)
    assert not pipeline.cancel_checks[0]()
    worker.submit(numbered_image(2), OPTIONS)
    newest = worker.submit(numbered_image(3), OPTIONS)
    assert pipeline.cancel_checks[0]()
    pipeline.gate.set()
    qtbot.waitUntil(lambda: bool(outcomes.finished))
    assert [values[0] for values in outcomes.finished] == [newest]
    assert pipeline.images == [1, 3]
    # The cancelled job was not drawn even though the pipeline returned a result for it.
    assert len(drawn) == 1
    assert outcomes.failed == []


def test_result_already_queued_is_dropped_when_a_newer_job_arrives(qtbot, make_worker, pipeline):
    """A result on its way to the GUI thread is not delivered after another submit."""
    worker = make_worker(lambda: pipeline)
    outcomes = Outcomes(worker)
    queued = threading.Event()
    # Direct, so it runs on the worker thread after the result was posted to this one.
    worker._thread.completed.connect(lambda *_: queued.set(), Qt.ConnectionType.DirectConnection)
    worker.submit(numbered_image(1), OPTIONS)
    assert queued.wait(WAIT_SECONDS)
    newest = worker.submit(numbered_image(2), OPTIONS)
    qtbot.waitUntil(lambda: bool(outcomes.finished))
    assert [values[0] for values in outcomes.finished] == [newest]


def test_error_message_is_reported_and_next_job_works(qtbot, make_worker, pipeline):
    """A ModelError is shown as written, and the worker goes on serving."""
    pipeline.errors.append(ModelError("The model is missing. Run the download."))
    worker = make_worker(lambda: pipeline)
    outcomes = Outcomes(worker)
    job = worker.submit(numbered_image(1), OPTIONS)
    qtbot.waitUntil(lambda: bool(outcomes.failed))
    assert outcomes.failed == [(job, "The model is missing. Run the download.")]
    assert outcomes.finished == []
    next_job = worker.submit(numbered_image(2), OPTIONS)
    qtbot.waitUntil(lambda: bool(outcomes.finished))
    assert outcomes.finished[0][0] == next_job


def test_unexpected_error_is_logged_without_its_message(qtbot, make_worker, pipeline, caplog):
    """Other errors give a short message; the log names the type and place only."""
    caplog.set_level(logging.DEBUG)
    pipeline.errors.append(ValueError("秘密の文章"))
    worker = make_worker(lambda: pipeline)
    outcomes = Outcomes(worker)
    job = worker.submit(numbered_image(1), OPTIONS)
    qtbot.waitUntil(lambda: bool(outcomes.failed))
    assert outcomes.failed == [(job, GENERIC_FAILURE)]
    assert "ValueError at " in caplog.text
    assert "秘密" not in caplog.text
    assert not any(record.exc_info for record in caplog.records)


def test_a_failed_factory_is_tried_again(qtbot, make_worker, pipeline):
    """No half-built pipeline is kept after the factory fails."""
    failures = [ModelError("Not downloaded yet.")]

    def factory() -> FakePipeline:
        """Fail once, then work."""
        if failures:
            raise failures.pop()
        return pipeline

    worker = make_worker(factory)
    outcomes = Outcomes(worker)
    worker.submit(numbered_image(1), OPTIONS)
    qtbot.waitUntil(lambda: bool(outcomes.failed))
    worker.submit(numbered_image(2), OPTIONS)
    qtbot.waitUntil(lambda: bool(outcomes.finished))


def test_pipeline_lives_on_the_worker_thread_only(qtbot, make_worker, monkeypatch):
    """The pipeline is built, run, drawn for and released on one thread that is not the GUI's."""
    threads = []

    class Watched(FakePipeline):
        """A fake that notes the thread that runs it."""

        def run(self, image, options, is_cancelled):
            """Note the thread, then behave as usual."""
            threads.append(threading.current_thread())
            return super().run(image, options, is_cancelled)

    def factory() -> FakePipeline:
        """Build a pipeline that notes where it is built and released."""
        threads.append(threading.current_thread())
        built = Watched()
        weakref.finalize(built, lambda: threads.append(threading.current_thread()))
        return built

    def draw(image, blocks):
        """Note where drawing happens."""
        threads.append(threading.current_thread())
        return image.copy()

    monkeypatch.setattr(worker_module, "render_overlay", draw)
    worker = make_worker(factory)
    outcomes = Outcomes(worker)
    worker.submit(numbered_image(1), OPTIONS)
    qtbot.waitUntil(lambda: bool(outcomes.finished))
    assert worker.shutdown()
    # Built, run, drawn, released.
    assert len(threads) == 4
    assert len(set(threads)) == 1
    assert threads[0] is not threading.main_thread()


def test_idle_worker_does_not_keep_the_image(qtbot, make_worker, pipeline):
    """After a job the worker holds no reference to its image."""
    worker = make_worker(lambda: pipeline)
    outcomes = Outcomes(worker)
    image = numbered_image(1)
    reference = weakref.ref(image)
    worker.submit(image, OPTIONS)
    del image
    qtbot.waitUntil(lambda: bool(outcomes.finished))
    qtbot.waitUntil(lambda: reference() is None)


def test_submit_returns_while_pipeline_is_blocked(qtbot, make_worker, pipeline):
    """Submitting never waits for the running job."""
    pipeline.gate.clear()
    worker = make_worker(lambda: pipeline)
    first = worker.submit(numbered_image(1), OPTIONS)
    assert pipeline.entered.wait(WAIT_SECONDS)
    start = time.monotonic()
    second = worker.submit(numbered_image(2), OPTIONS)
    assert time.monotonic() - start < 1
    assert second > first
    assert not pipeline.gate.is_set()


def open_when_cancelled(pipeline: FakePipeline) -> None:
    """Open the gate as soon as the running job is cancelled."""
    deadline = time.monotonic() + WAIT_SECONDS
    while not pipeline.cancel_checks[0]() and time.monotonic() < deadline:
        time.sleep(0.01)
    pipeline.gate.set()


def test_shutdown_while_running_does_not_hang(qtbot, make_worker, pipeline):
    """A job that stops when cancelled lets shutdown finish well within 5 s, twice."""
    pipeline.gate.clear()
    worker = make_worker(lambda: pipeline)
    outcomes = Outcomes(worker)
    worker.submit(numbered_image(1), OPTIONS)
    assert pipeline.entered.wait(WAIT_SECONDS)
    # Opens only once shutdown has cancelled the job, as a pipeline between stages would.
    watcher = threading.Thread(target=open_when_cancelled, args=(pipeline,))
    watcher.start()
    start = time.monotonic()
    assert worker.shutdown()
    assert time.monotonic() - start < 5
    assert worker.shutdown()
    watcher.join()
    qtbot.wait(50)
    assert outcomes.finished == []
    assert outcomes.failed == []


def test_shutdown_gives_up_on_a_call_that_will_not_stop(qtbot, make_worker, pipeline):
    """Shutdown returns False after its limit, and at once when called again."""
    pipeline.gate.clear()
    worker = make_worker(lambda: pipeline, shutdown_timeout_ms=200)
    worker.submit(numbered_image(1), OPTIONS)
    assert pipeline.entered.wait(WAIT_SECONDS)
    start = time.monotonic()
    assert not worker.shutdown()
    assert time.monotonic() - start < 2
    start = time.monotonic()
    assert not worker.shutdown()
    assert time.monotonic() - start < 0.1
    with pytest.raises(RuntimeError):
        worker.submit(numbered_image(2), OPTIONS)


STUCK_PROGRAM = """
import threading, time
import numpy as np
from PySide6.QtWidgets import QApplication
from image_translator.blocks import ImageType
from image_translator.options import PipelineOptions, ReaderModel
from image_translator.ui.worker import TranslationWorker

entered = threading.Event()

class Stuck:
    def run(self, image, options, is_cancelled):
        entered.set()
        time.sleep(60)

application = QApplication([])
worker = TranslationWorker(Stuck, shutdown_timeout_ms=100)
options = PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V4)
worker.submit(np.zeros((4, 4, 3), np.uint8), options)
assert entered.wait(5)
if {call_shutdown}:
    assert not worker.shutdown()
print("leaving", flush=True)
"""


@pytest.mark.parametrize("call_shutdown", [True, False])
def test_exit_with_a_stuck_job_does_not_crash(call_shutdown):
    """The process ends with status 1, not with Qt aborting on a running thread."""
    program = STUCK_PROGRAM.replace("{call_shutdown}", str(call_shutdown))
    command = [sys.executable, "-c", program]
    run = subprocess.run(command, check=False, capture_output=True, text=True, timeout=30)
    assert run.returncode == 1, run.stderr
    assert run.stdout == "leaving\n"
    assert "Destroyed while thread" not in run.stderr
