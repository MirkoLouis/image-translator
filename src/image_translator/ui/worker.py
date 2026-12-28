"""Run the pipeline on one background thread and hand results to the GUI thread."""

import atexit
import logging
import os
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot

from image_translator.log import describe_error, get_logger
from image_translator.model_store import ModelError
from image_translator.options import PipelineOptions
from image_translator.overlay import render_overlay
from image_translator.pipeline import Pipeline, PipelineCancelled

SHUTDOWN_WAIT_MS = 5000
LOADING_MESSAGE = "Loading models…"
RUNNING_MESSAGE = "Reading and translating…"
DRAWING_MESSAGE = "Drawing the translation…"
FAILURE_MESSAGE = "Translation failed. See the log for details."

_logger = get_logger(__name__)


@dataclass(frozen=True)
class _Job:
    """One submitted image and what to do with it."""

    number: int
    image: np.ndarray
    options: PipelineOptions


class _JobThread(QThread):
    """Holds at most one waiting job and runs the newest one.

    Its signals leave from the thread itself; nothing here refers to the GUI-side
    worker, which may be destroyed while a call that cannot be stopped still runs.
    """

    completed = Signal(int, object, object)
    errored = Signal(int, str)
    progressed = Signal(int, str)

    def __init__(self, pipeline_factory: Callable[[], Pipeline], shutdown_timeout_ms: int) -> None:
        """Keep the factory; it is only ever called on this thread."""
        super().__init__()
        self._pipeline_factory = pipeline_factory
        self._shutdown_timeout_ms = shutdown_timeout_ms
        self._condition = threading.Condition()
        self._waiting: _Job | None = None
        self._newest = 0
        self._closed = False

    def submit(self, image: np.ndarray, options: PipelineOptions) -> int:
        """Replace any waiting job with this one, which also cancels the running one."""
        with self._condition:
            if self._closed:
                raise RuntimeError("The translation worker has been shut down.")
            self._newest += 1
            self._waiting = _Job(self._newest, image, options)
            self._condition.notify()
            return self._newest

    def is_newest(self, number: int) -> bool:
        """Whether no later job has arrived and the thread is not closing."""
        return number == self._newest

    def _is_superseded(self, number: int) -> bool:
        """Whether the pipeline should give up on a job."""
        return not self.is_newest(number)

    def stop(self) -> bool:
        """Cancel everything and wait; False if a call is still running."""
        with self._condition:
            first_call = not self._closed
            if first_call:
                self._closed = True
                self._newest += 1
                self._waiting = None
                self._condition.notify()
        if not first_call:
            return not self.isRunning()
        return self.wait(self._shutdown_timeout_ms)

    def stop_at_exit(self) -> None:
        """End the process without cleanup if the thread cannot be stopped.

        Qt aborts the process when a running QThread is destroyed, and a native call
        cannot be interrupted safely, so the only clean way out is to skip destruction.
        """
        self.stop()
        if not self.isRunning():
            return
        _logger.warning("A translation step is still running; leaving without cleanup.")
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

    def run(self) -> None:
        """Serve jobs until stopped; the pipeline lives and dies in this method."""
        pipeline = None
        while True:
            job = self._next_job()
            if job is None:
                break
            pipeline = self._process(job, pipeline)
            # An idle thread must not keep the last image alive.
            del job
        # Dropped here, so that the models are released on this thread.
        del pipeline

    def _next_job(self) -> _Job | None:
        """Sleep until there is a job; None means stop."""
        with self._condition:
            self._condition.wait_for(lambda: self._closed or self._waiting is not None)
            job, self._waiting = self._waiting, None
            return job

    def _process(self, job: _Job, pipeline: Pipeline | None) -> Pipeline | None:
        """Translate and draw one job, and return the pipeline for the next one."""
        _logger.debug("Job %d started.", job.number)
        try:
            if pipeline is None:
                self.progressed.emit(job.number, LOADING_MESSAGE)
                pipeline = self._pipeline_factory()
            self.progressed.emit(job.number, RUNNING_MESSAGE)
            # Bound to the number alone: a closure over the job would hold its image.
            is_cancelled = partial(self._is_superseded, job.number)
            result = pipeline.run(job.image, job.options, is_cancelled)
            if not self.is_newest(job.number):
                raise PipelineCancelled
            self.progressed.emit(job.number, DRAWING_MESSAGE)
            rendered = render_overlay(job.image, result.blocks)
        except PipelineCancelled:
            _logger.debug("Job %d was cancelled.", job.number)
        except ModelError as error:
            _logger.error("Job %d failed: %s", job.number, describe_error(error))
            self.errored.emit(job.number, str(error))
        # A message or traceback could quote recognized text, so neither is logged.
        except Exception as error:  # noqa: BLE001
            _logger.error("Job %d failed: %s", job.number, describe_error(error))
            self.errored.emit(job.number, FAILURE_MESSAGE)
        else:
            self.completed.emit(job.number, result, rendered)
        return pipeline


class TranslationWorker(QObject):
    """Translates images in the background; only the newest job reports back.

    Create and use it on the GUI thread, where all three signals are emitted. A
    submitted array must not be changed afterwards.
    """

    finished = Signal(int, object, object)
    failed = Signal(int, str)
    progress = Signal(str)

    def __init__(
        self,
        pipeline_factory: Callable[[], Pipeline],
        parent: QObject | None = None,
        shutdown_timeout_ms: int = SHUTDOWN_WAIT_MS,
    ) -> None:
        """Start the thread; the pipeline is built there when the first job arrives."""
        super().__init__(parent)
        # No parent: destroying this object must never destroy a running thread.
        self._thread = _JobThread(pipeline_factory, shutdown_timeout_ms)
        queued = Qt.ConnectionType.QueuedConnection
        self._thread.completed.connect(self._deliver_result, queued)
        self._thread.errored.connect(self._deliver_failure, queued)
        self._thread.progressed.connect(self._deliver_progress, queued)
        atexit.register(self._thread.stop_at_exit)
        self._thread.start()

    def submit(self, image: np.ndarray, options: PipelineOptions) -> int:
        """Queue an image and return its job id at once."""
        return self._thread.submit(image, options)

    def shutdown(self) -> bool:
        """Cancel and wait up to the limit; False if a call is still running.

        Safe to call twice. A thread left running keeps its models until the process
        exits, which then skips cleanup instead of crashing.
        """
        return self._thread.stop()

    @Slot(int, object, object)
    def _deliver_result(self, number: int, result: object, rendered: object) -> None:
        """Pass on a result unless a newer job arrived while it was queued."""
        if self._thread.is_newest(number):
            self.finished.emit(number, result, rendered)

    @Slot(int, str)
    def _deliver_failure(self, number: int, message: str) -> None:
        """Pass on a failure of the newest job."""
        if self._thread.is_newest(number):
            self.failed.emit(number, message)

    @Slot(int, str)
    def _deliver_progress(self, number: int, message: str) -> None:
        """Pass on progress of the newest job."""
        if self._thread.is_newest(number):
            self.progress.emit(message)
