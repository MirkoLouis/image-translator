"""Tests for the installation check, with pipelines that load no models."""

import sys
from types import SimpleNamespace

import pytest

from image_translator import self_check
from image_translator.blocks import BlockStatus, Box, ImageType, TextBlock
from image_translator.model_store import ModelError
from image_translator.options import Device, PipelineOptions, ReaderModel, TranslatorModel
from image_translator.pipeline import PipelineResult

STEPS = ["version", "processor", "screenshot", "manga", "window"]


def _result(status=BlockStatus.TRANSLATED):
    """A result with one block."""
    box = Box(10, 10, 200, 60)
    return PipelineResult([TextBlock(box, box, "秘密", 1.0, "Secret", status)], 0.5)


@pytest.fixture
def check(qapp, monkeypatch):
    """Run the check with scripted answers per image type; return code, lines and options."""
    monkeypatch.setattr(self_check, "missing_cpu_features", lambda: ())

    def run(answers=None):
        """Each answer is a result to return or an error to raise."""
        seen, lines = [], []

        def translate(image, options):
            """Note the options and give the scripted answer."""
            seen.append(options)
            answer = (answers or {}).get(options.image_type, _result())
            if isinstance(answer, Exception):
                raise answer
            return answer

        code = self_check.run_check(lambda: SimpleNamespace(run=translate), lines.append)
        return code, lines, seen

    return run


def test_good_installation_passes_every_step(check):
    """One line per step, in order, and both translators are used."""
    code, lines, seen = check()
    assert code == 0
    assert [line.split(":")[0] for line in lines] == [f"ok {step}" for step in STEPS]
    assert seen == [
        PipelineOptions(ImageType.SCREENSHOT, ReaderModel.V6, TranslatorModel.LFM2, Device.CPU),
        PipelineOptions(ImageType.MANGA, ReaderModel.MANGA_LARGE, TranslatorModel.OPUS, Device.CPU),
    ]


def test_failed_step_is_explained_and_the_rest_still_runs(check):
    """One report should show everything that is wrong."""
    code, lines, _ = check({ImageType.SCREENSHOT: ModelError("No connection.")})
    assert code == 1
    assert lines[2] == "FAILED screenshot: ModelError: No connection."
    assert [line.split()[0] for line in lines] == ["ok", "ok", "FAILED", "ok", "ok"]


def test_unexpected_error_does_not_quote_its_message(check):
    """Its message could hold text from an image, as in the log."""
    code, lines, _ = check({ImageType.MANGA: ValueError("秘密")})
    assert code == 1
    assert lines[3].startswith("FAILED manga: ValueError")
    assert "秘密" not in lines[3]


@pytest.mark.parametrize("result", [_result(BlockStatus.FAILED), PipelineResult([], 0.5)])
def test_nothing_translated_is_a_failure(check, result):
    """Models that load but produce nothing do not work."""
    code, lines, _ = check({ImageType.MANGA: result})
    assert code == 1
    assert lines[3] == "FAILED manga: nothing was translated"


def test_older_processor_fails_only_a_packaged_copy(check, monkeypatch):
    """From source the engine is compiled for the processor at hand."""
    monkeypatch.setattr(self_check, "missing_cpu_features", lambda: ("avx2", "fma"))
    assert check()[0] == 0
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    code, lines, _ = check()
    assert code == 1
    assert lines[1] == "FAILED processor: missing avx2, fma; LFM2 will not run, OPUS-MT will"
