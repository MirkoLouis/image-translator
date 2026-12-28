"""Tests for the benchmark script."""

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import run_benchmark
from PIL import Image

from image_translator.model_store import ModelStore

FIXTURES = Path(__file__).parent / "fixtures"
SECRET = "秘密の文章"

# Runs the real worker with fake readers and translators in place of the models.
FAKE_WORKER = """
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, {benchmarks!r})
import run_benchmark
from image_translator.blocks import Box, TextBlock

BROKEN = {broken!r}
CRASHING = {crashing!r}
PROVIDERS = {providers!r}


class FakeReader:
    def __init__(self, name):
        self.name = name

    def read(self, image):
        box = Box(10, 10, 100, 40)
        text = {secret!r} + ("" if self.name in ("v4", "large") else self.name)
        return [TextBlock(box, box, text + "<b>x|y</b>", 0.5)]


class FakeTranslator:
    def __init__(self, name):
        self.name = name
        self._engine = SimpleNamespace(device="cuda")

    def translate(self, texts):
        return [None if "v5" in text else f"{{self.name}} english" for text in texts]


def build(fake):
    def create(name, *unused):
        if name in CRASHING:
            os._exit(7)
        if name in BROKEN:
            raise RuntimeError(f"fake {{name}} broke")
        return fake(name)

    return create


run_benchmark.build_reader = build(FakeReader)
run_benchmark.build_translator = build(FakeTranslator)
run_benchmark.sessions_of = lambda reader: [SimpleNamespace(get_providers=lambda: PROVIDERS)]
sys.exit(run_benchmark.main(sys.argv[1:]))
"""


@pytest.fixture
def folders(tmp_path):
    """Images and results folders holding a copy of each fixture."""
    images, results = tmp_path / "images", tmp_path / "results"
    for kind, name in (("screenshot", "screenshot_two_lines.png"), ("manga", "manga_vertical.png")):
        (images / kind).mkdir(parents=True)
        shutil.copyfile(FIXTURES / name, images / kind / name)
    return images, results


@pytest.fixture
def models_present(monkeypatch):
    """Skip the model check, which the fake worker does not need."""
    monkeypatch.setattr(run_benchmark, "missing_models", list)


def _run(tmp_path, folders, *options, broken=(), crashing=(), providers=("CPUExecutionProvider",)):
    """Run the benchmark with a fake worker; return the exit code and the report."""
    script = tmp_path / "fake_worker.py"
    script.write_text(
        FAKE_WORKER.format(
            benchmarks=str(Path(run_benchmark.__file__).parent),
            broken=tuple(broken),
            crashing=tuple(crashing),
            providers=list(providers),
            secret=SECRET,
        ),
        encoding="utf-8",
    )
    images, results = folders
    code = run_benchmark.main(
        ["--images", str(images), "--results", str(results), *options],
        worker_command=[sys.executable, str(script)],
    )
    return code, (results / "report.md").read_text(encoding="utf-8")


def _status(report, candidate):
    """The status cell of one candidate's row in the table."""
    row = next(line for line in report.splitlines() if line.startswith(f"| {candidate} |"))
    return row.strip(" |").rsplit(" | ", 1)[-1]


def _main(folders):
    """Run the benchmark on the folders with its real worker."""
    images, results = folders
    return run_benchmark.main(["--images", str(images), "--results", str(results)])


def test_aborts_without_images(tmp_path, capsys):
    """Exit code 2, the empty folders are named and no report is written."""
    images, results = tmp_path / "images", tmp_path / "results"
    assert _main((images, results)) == 2
    error = capsys.readouterr().err
    assert str(images / "screenshot") in error
    assert str(images / "manga") in error
    assert not results.exists()


@pytest.mark.parametrize("empty", ["screenshot", "manga"])
def test_aborts_when_only_one_type_has_images(folders, empty, capsys):
    """Both image types are needed."""
    images, results = folders
    shutil.rmtree(images / empty)
    (images / empty).mkdir()
    (images / empty / "notes.txt").write_text("not an image")
    assert _main(folders) == 2
    assert str(images / empty) in capsys.readouterr().err
    assert not (results / "report.md").exists()


def test_aborts_when_every_image_of_a_type_is_damaged(folders, models_present, capsys):
    """A type with nothing readable counts as missing input."""
    images, results = folders
    (images / "manga" / "manga_vertical.png").write_bytes(b"broken")
    assert _main(folders) == 2
    assert str(images / "manga") in capsys.readouterr().err
    assert not (results / "report.md").exists()


def test_aborts_when_models_are_missing(folders, tmp_path, monkeypatch, capsys):
    """Exit code 2 before anything runs, naming what is missing."""
    monkeypatch.setenv("IMAGE_TRANSLATOR_MODEL_DIR", str(tmp_path / "no-models"))
    assert _main(folders) == 2
    error = capsys.readouterr().err
    assert "encoder_model.onnx" in error
    assert "model_store --all" in error
    assert not (folders[1] / "report.md").exists()


def test_refuses_results_inside_the_images_folder(folders, capsys):
    """Box images must never overwrite the user's own files."""
    images, _ = folders
    assert _main((images, images / "screenshot")) == 2
    assert "inside" in capsys.readouterr().err


def test_failed_candidate_is_reported_not_hidden(tmp_path, folders, models_present):
    """A fake raising reader appears as failed with its error, and the exit code is 1."""
    code, report = _run(tmp_path, folders, "--full", broken=["v5"])
    assert code == 1
    assert _status(report, "v5") == "failed: RuntimeError: fake v5 broke"
    assert "### Why v5 failed" in report
    assert "    RuntimeError: fake v5 broke" in report
    assert _status(report, "v6") == "ok"


def test_crashed_candidate_is_reported(tmp_path, folders, models_present):
    """A process that dies without output counts as failed."""
    code, report = _run(tmp_path, folders, "--full", crashing=["small"])
    assert code == 1
    assert _status(report, "small") == "failed: exit code 7"


def test_full_run_reports_every_candidate(tmp_path, folders, models_present, capsys):
    """All seven run in order; the text is in the report and never on the terminal."""
    code, report = _run(tmp_path, folders, "--full")
    assert code == 0
    output = capsys.readouterr()
    assert SECRET not in output.out + output.err
    assert str(folders[1] / "report.md") in output.out
    ran = [
        line.split("] ")[1].split(":")[0]
        for line in output.out.splitlines()
        if line.startswith("[")
    ]
    assert ran == ["v4", "large", "opus", "lfm2", "small", "v5", "v6"]
    assert all(_status(report, name) == "ok" for name in ran)
    assert (
        f"| 1 | {SECRET}&lt;b&gt;x\\|y&lt;/b&gt; | 0.50 | opus english | lfm2 english |" in report
    )
    assert f"{SECRET}v5" in report
    assert "<b>" not in report
    assert not list(folders[1].glob("work-*"))


def test_box_images_get_distinct_names(tmp_path, folders, models_present):
    """Two images with one stem do not overwrite each other's boxes."""
    images, results = folders
    for kind in ("screenshot", "manga"):
        shutil.copyfile(FIXTURES / "manga_vertical.png", images / kind / "page.png")
    _, report = _run(tmp_path, folders, "--full")
    names = sorted(path.name for path in results.glob("*-boxes.png"))
    assert len(names) == 4
    assert "manga_vertical-boxes.png" in names
    assert all(name in report for name in names)


def test_box_image_is_drawn_with_a_legend_strip(tmp_path):
    """The legend goes above the picture, so it covers nothing."""
    picture = np.full((60, 120, 3), 255, np.uint8)
    block = {"box": [10, 10, 100, 40], "text": "x", "confidence": 1.0}
    output = tmp_path / "boxes.png"
    run_benchmark.draw_boxes(picture, {"v4": [block], "v5": [block]}, output)
    with Image.open(output) as drawn:
        strip = drawn.height - 60
        assert strip > 0
        assert drawn.getpixel((10, strip + 25)) != (255, 255, 255)


def test_damaged_image_is_listed_and_the_run_goes_on(tmp_path, folders, models_present):
    """One unreadable file does not stop the others."""
    (folders[0] / "screenshot" / "bad.png").write_bytes(b"broken")
    code, report = _run(tmp_path, folders, "--full")
    assert code == 0
    assert "## Unreadable images" in report
    assert "screenshot/bad.png" in report


def test_budget_stops_new_candidates(tmp_path, folders, models_present, monkeypatch):
    """After the budget nothing new starts, and the rest are listed."""
    monkeypatch.setattr(run_benchmark, "BUDGET_SECONDS", 0)
    code, report = _run(tmp_path, folders)
    assert code == 0
    assert _status(report, "v4") == "ok"
    for name in ("large", "opus", "lfm2", "small", "v5", "v6"):
        assert _status(report, name).startswith("not run: 0 s budget")


def test_full_ignores_the_budget(tmp_path, folders, models_present, monkeypatch):
    """--full runs everything."""
    monkeypatch.setattr(run_benchmark, "BUDGET_SECONDS", 0)
    _, report = _run(tmp_path, folders, "--full")
    assert "not run" not in report


def test_another_reader_feeds_the_translators_when_one_fails(tmp_path, folders, models_present):
    """The translators use the next reader of that type, and the report says which."""
    code, report = _run(tmp_path, folders, "--full", broken=["v4", "large"])
    assert code == 1
    assert _status(report, "opus") == "ok"
    assert "Screenshot text given to the translators: read by v5." in report
    assert "Manga text given to the translators: read by small." in report


def test_translators_are_not_run_without_a_reader(tmp_path, folders, models_present):
    """Nothing to translate is said, not hidden."""
    code, report = _run(tmp_path, folders, "--full", broken=["v4", "v5", "v6", "large", "small"])
    assert code == 1
    assert _status(report, "opus") == "not run: no reader succeeded"
    assert _status(report, "lfm2") == "not run: no reader succeeded"


def test_cuda_fails_when_a_session_runs_on_the_cpu(tmp_path, folders, models_present):
    """A silent fallback to CPU is a failure."""
    code, report = _run(tmp_path, folders, "--full", "--device", "cuda")
    assert code == 1
    for name in ("v4", "v5", "v6", "large", "small"):
        assert _status(report, name) == "failed: GPU not available"


def test_cuda_lists_lfm2_as_cpu_only(tmp_path, folders, models_present):
    """The llama.cpp build has no GPU support."""
    code, report = _run(
        tmp_path, folders, "--full", "--device", "cuda", providers=["CUDAExecutionProvider"]
    )
    assert code == 0
    assert _status(report, "v4") == "ok"
    assert _status(report, "opus") == "ok"
    assert _status(report, "lfm2") == "ok (CPU only)"


def test_one_cpu_session_is_enough_to_fail_the_gpu_check():
    """Every session has to be on the GPU."""
    gpu = SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    cpu = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    run_benchmark.require_gpu([gpu, gpu])
    with pytest.raises(run_benchmark.GpuUnavailable):
        run_benchmark.require_gpu([gpu, cpu])


@pytest.mark.parametrize(("name", "count"), [("v4", 2), ("large", 3)])
@pytest.mark.models
def test_sessions_of_finds_every_session(name, count):
    """The GPU check reaches the sessions inside the real readers."""
    reader = run_benchmark.build_reader(name, ModelStore(allow_download=False), None)
    sessions = run_benchmark.sessions_of(reader)
    assert len(sessions) == count
    assert all(session.get_providers() == ["CPUExecutionProvider"] for session in sessions)
