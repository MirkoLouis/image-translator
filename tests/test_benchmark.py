"""Tests for the benchmark script."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import run_benchmark
from PIL import Image

from image_translator import model_catalog, options
from image_translator.model_store import ModelStore

FIXTURES = Path(__file__).parent / "fixtures"
SECRET = "秘密の文章"

# Runs the real worker with fake readers and translators in place of the models.
FAKE_WORKER = """
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

# The fakes never use RapidOCR, and importing it is most of a worker's start-up time.
for module in ("rapidocr", "rapidocr.utils", "rapidocr.utils.typings"):
    sys.modules[module] = MagicMock()
sys.path.insert(0, {benchmarks!r})
import run_benchmark
from image_translator.blocks import Box, TextBlock

BROKEN = {broken!r}
CRASHING = {crashing!r}
PROVIDERS = {providers!r}
GPU_PROBLEM = {gpu_problem!r}
OPUS_DEVICE = {opus_device!r}


class FakeReader:
    def __init__(self, name):
        self.name = name

    def read(self, image):
        box = Box(10, 10, 100, 40)
        text = {secret!r} + ("" if self.name in ("v4", "large") else self.name)
        return [TextBlock(box, box, text + "<b>x|y</b>", 0.5)]

    def session_providers(self):
        return [PROVIDERS]


class FakeTranslator:
    def __init__(self, name):
        self.name = name
        self._engine = SimpleNamespace(device=OPUS_DEVICE)

    def translate(self, texts):
        return [None if "v5" in text else f"{{self.name}} english" for text in texts]


def build(fake):
    def create(name, *unused):
        if name in CRASHING:
            # Some machines make the libraries print warnings, which explain nothing.
            print("a harmless warning", file=sys.stderr, flush=True)
            os._exit(7)
        if name in BROKEN:
            raise RuntimeError(f"fake {{name}} broke")
        return fake(name)

    return create


run_benchmark.build_reader = build(FakeReader)
run_benchmark.build_translator = build(FakeTranslator)
run_benchmark.prepare_gpu = lambda: GPU_PROBLEM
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
    monkeypatch.setattr(run_benchmark, "missing_models", lambda types: [])


def _run(
    tmp_path,
    folders,
    *options,
    broken=(),
    crashing=(),
    providers=("CPUExecutionProvider",),
    opus_device="cuda",
    gpu_problem=None,
):
    """Run the benchmark with a fake worker; return the exit code and the report."""
    script = tmp_path / "fake_worker.py"
    script.write_text(
        FAKE_WORKER.format(
            benchmarks=str(Path(run_benchmark.__file__).parent),
            broken=tuple(broken),
            crashing=tuple(crashing),
            providers=list(providers),
            opus_device=opus_device,
            gpu_problem=gpu_problem,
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
    """A process that dies without an exception names its exit code, not its last output."""
    code, report = _run(tmp_path, folders, "--full", crashing=["small"])
    assert code == 1
    assert _status(report, "small") == "failed: exit code 7"


def test_full_run_reports_every_candidate(tmp_path, folders, models_present, capsys):
    """All eight run in order; the text is in the report and never on the terminal."""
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
    assert ran == ["v4", "large", "opus", "lfm2", "v4-fast", "small", "v5", "v6"]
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


def test_budget_stops_only_the_later_candidates(tmp_path, folders, models_present, monkeypatch):
    """v4, large, opus and lfm2 always run; after the budget the rest are listed."""
    monkeypatch.setattr(run_benchmark, "BUDGET_SECONDS", 0)
    code, report = _run(tmp_path, folders)
    assert code == 0
    for name in ("v4", "large", "opus", "lfm2"):
        assert _status(report, name) == "ok"
    for name in ("v4-fast", "small", "v5", "v6"):
        assert _status(report, name).startswith("not run: 0 s budget")
    assert "v4, large, opus and lfm2 always run" in report


def test_budget_does_not_stop_a_fallback_the_translators_need(
    tmp_path, folders, models_present, monkeypatch
):
    """A failed first reader must not let the budget leave the translators without text."""
    monkeypatch.setattr(run_benchmark, "BUDGET_SECONDS", 0)
    _, report = _run(tmp_path, folders, broken=["v4"])
    assert _status(report, "opus") == "ok"
    assert "Screenshot text given to the translators: read by v5." in report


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
    broken = ["v4", "v4-fast", "v5", "v6", "large", "small"]
    code, report = _run(tmp_path, folders, "--full", broken=broken)
    assert code == 1
    assert _status(report, "opus") == "not run: no reader succeeded"
    assert _status(report, "lfm2") == "not run: no reader succeeded"


def test_cuda_fails_when_a_session_runs_on_the_cpu(tmp_path, folders, models_present):
    """A silent fallback to CPU is a failure."""
    code, report = _run(tmp_path, folders, "--full", "--device", "cuda")
    assert code == 1
    for name in ("v4", "v4-fast", "v5", "v6", "large", "small"):
        assert _status(report, name) == "failed: GPU not available"


def test_cuda_without_a_gpu_reader_reads_the_text_on_the_cpu(
    tmp_path, folders, models_present, capsys
):
    """The translators still run, the report says where the text came from, readers stay failed."""
    code, report = _run(tmp_path, folders, "--full", "--device", "cuda")
    assert code == 1
    assert _status(report, "v4") == "failed: GPU not available"
    assert _status(report, "large") == "failed: GPU not available"
    assert _status(report, "opus") == "ok"
    assert _status(report, "lfm2") == "ok (CPU only)"
    for kind, name in (("Screenshot", "v4"), ("Manga", "large")):
        source = f"read by {name} on the CPU, as no reader ran on the GPU."
        assert f"{kind} text given to the translators: {source}" in report
        assert f"Text read by {name} on the CPU:" in report
    assert "opus english" in report
    assert not any(line.startswith("| v4 on the CPU") for line in report.splitlines())
    output = capsys.readouterr()
    assert SECRET not in output.out + output.err


def test_cuda_still_requires_opus_on_the_gpu(tmp_path, folders, models_present):
    """Text read on the CPU does not let the translator run there."""
    _, report = _run(tmp_path, folders, "--full", "--device", "cuda", opus_device="cpu")
    assert _status(report, "opus") == "failed: GPU not available"


def test_cuda_says_when_the_cpu_text_reader_fails_too(tmp_path, folders, models_present):
    """A failing text source is explained, and there is nothing to translate."""
    broken = ["v4", "v4-fast", "v5", "v6", "large", "small"]
    _, report = _run(tmp_path, folders, "--full", "--device", "cuda", broken=broken)
    assert _status(report, "opus") == "not run: no reader succeeded"
    assert "### Why v4 on the CPU failed" in report


def test_cuda_lists_lfm2_as_cpu_only(tmp_path, folders, models_present):
    """The llama.cpp build has no GPU support."""
    code, report = _run(
        tmp_path, folders, "--full", "--device", "cuda", providers=["CUDAExecutionProvider"]
    )
    assert code == 0
    assert _status(report, "v4") == "ok"
    assert _status(report, "opus") == "ok"
    assert _status(report, "lfm2") == "ok (CPU only)"
    assert "on the CPU" not in report


def test_cuda_reports_why_the_gpu_could_not_be_prepared(tmp_path, folders, models_present):
    """The readers fail with the preparation's reason, whatever their sessions claim."""
    _, report = _run(
        tmp_path,
        folders,
        "--full",
        "--device",
        "cuda",
        providers=["CUDAExecutionProvider"],
        gpu_problem="the NVIDIA driver was not found",
    )
    assert _status(report, "v4") == "failed: GPU not available"
    assert "GpuUnavailable: the NVIDIA driver was not found" in report


def test_one_cpu_session_is_enough_to_fail_the_gpu_check():
    """Every session has to be on the GPU."""
    gpu = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    cpu = ["CPUExecutionProvider"]
    run_benchmark.require_gpu([gpu, gpu])
    with pytest.raises(run_benchmark.GpuUnavailable):
        run_benchmark.require_gpu([gpu, cpu])


@pytest.mark.parametrize(("name", "count"), [("v4", 2), ("v4-fast", 2), ("large", 3)])
@pytest.mark.models
def test_session_providers_finds_every_session(name, count):
    """The GPU check reaches the sessions inside the real readers."""
    reader = run_benchmark.build_reader(name, ModelStore(allow_download=False), None)
    assert reader.session_providers() == [["CPUExecutionProvider"]] * count


def test_fast_candidate_is_the_v4_reader_with_a_limited_detector(monkeypatch):
    """v4-fast differs from v4 only in the detector's side limit."""
    calls = []
    monkeypatch.setattr(
        run_benchmark, "ScreenshotReader", lambda *args, **options: calls.append((args, options))
    )
    run_benchmark.build_reader("v4", None, None)
    run_benchmark.build_reader("v4-fast", None, None)
    assert calls == [((None, "v4", None), {}), ((None, "v4", None), {"max_detection_side": 1280})]
    assert "1280" in run_benchmark.DESCRIPTIONS["v4-fast"]
    assert run_benchmark.FAST_DETECTION_SIDE is options.FAST_DETECTION_SIDE


def test_fast_candidate_is_the_last_text_source(tmp_path, folders, models_present):
    """v4-fast feeds the translators only when the other screenshot readers failed."""
    _, report = _run(tmp_path, folders, "--full", broken=["v4", "v5", "v6"])
    assert "Screenshot text given to the translators: read by v4-fast." in report
    assert _status(report, "opus") == "ok"


def test_four_readers_fit_on_one_box_image(tmp_path):
    """Every screenshot reader gets its own colour and number position."""
    picture = np.full((60, 120, 3), 255, np.uint8)
    block = {"box": [10, 10, 100, 40], "text": "x", "confidence": 1.0}
    names = run_benchmark.READERS[run_benchmark.ImageType.SCREENSHOT]
    assert len({run_benchmark.COLORS[name] for name in names}) == 4
    output = tmp_path / "boxes.png"
    run_benchmark.draw_boxes(picture, {name: [block] for name in names}, output)
    with Image.open(output) as drawn:
        assert drawn.height > 60


def _block(box, text):
    """One block as the workers report it."""
    return {"box": list(box), "text": text, "confidence": 0.9}


@pytest.mark.parametrize("merged_first", [False, True])
def test_a_block_split_by_one_reader_shows_the_merged_one(merged_first):
    """Both halves point at the block that holds them instead of saying there is none."""
    split = [_block((0, 0, 100, 20), "one"), _block((0, 30, 100, 50), "two")]
    readings = {"v4": split, "v5": [_block((0, 0, 100, 50), "onetwo")]}
    if merged_first:
        readings = dict(reversed(readings.items()))
    table = "\n".join(run_benchmark._differences(readings))
    assert "part of 1" in table
    assert "(no block)" not in table


def test_a_block_nobody_else_saw_has_no_counterpart():
    """Text found by one reader only is still shown as missing from the other."""
    readings = {"v4": [_block((0, 0, 100, 20), "one")], "v5": [_block((0, 80, 100, 99), "two")]}
    table = "\n".join(run_benchmark._differences(readings))
    assert table.count("(no block)") == 2
    assert "part of" not in table


KINDS = {
    "screenshot": {"other": "manga", "readers": ("v4", "v4-fast", "v5", "v6"), "source": "v4"},
    "manga": {"other": "screenshot", "readers": ("large", "small"), "source": "large"},
}


@pytest.mark.parametrize("kind", KINDS)
def test_one_type_runs_without_the_other_folder(tmp_path, folders, models_present, kind):
    """Only the chosen folder is needed; the other readers are not run and nothing fails."""
    other = KINDS[kind]["other"]
    shutil.rmtree(folders[0] / other)
    code, report = _run(tmp_path, folders, "--full", "--type", kind)
    assert code == 0
    for name in (*KINDS[kind]["readers"], "opus", "lfm2"):
        assert _status(report, name) == "ok"
    for name in KINDS[other]["readers"]:
        assert _status(report, name) == f"not run: {other} not selected"
    assert f"- Image type measured: {kind} only (--type {kind})" in report
    assert f"{kind.title()} text given to the translators" in report
    assert f"{other.title()} text given to the translators" not in report
    assert f"### {other}/" not in report


@pytest.mark.parametrize("kind", KINDS)
def test_one_type_never_reads_the_other_folder(tmp_path, folders, models_present, kind):
    """A damaged file in the unselected folder is not even listed."""
    other = KINDS[kind]["other"]
    (folders[0] / other / "bad.png").write_bytes(b"broken")
    _, report = _run(tmp_path, folders, "--full", "--type", kind)
    assert "bad.png" not in report
    assert "## Unreadable images" not in report


def test_both_types_are_reported_by_default(tmp_path, folders, models_present):
    """Without --type the report says both were measured."""
    _, report = _run(tmp_path, folders, "--full")
    assert "- Image types measured: screenshot and manga" in report
    assert "not selected" not in report


@pytest.mark.parametrize("damaged", [False, True])
def test_abort_without_one_type_mentions_the_option(folders, models_present, capsys, damaged):
    """An empty or unreadable folder still aborts, and the message says how to skip it."""
    path = folders[0] / "manga" / "manga_vertical.png"
    if damaged:
        path.write_bytes(b"broken")
    else:
        path.unlink()
    assert _main(folders) == 2
    assert "--type" in capsys.readouterr().err


@pytest.mark.parametrize("kind", KINDS)
def test_chosen_folder_must_have_images(folders, models_present, capsys, kind):
    """The option does not excuse the folder it selects."""
    images, results = folders
    shutil.rmtree(images / kind)
    code = run_benchmark.main(["--images", str(images), "--results", str(results), "--type", kind])
    assert code == 2
    assert str(images / kind) in capsys.readouterr().err
    assert not results.exists()


@pytest.mark.parametrize(
    ("kind", "needed", "unneeded"),
    [
        ("screenshot", model_catalog.OCR_REC_V4, model_catalog.MANGA_ENCODER),
        ("manga", model_catalog.MANGA_ENCODER, model_catalog.OCR_REC_V4),
    ],
)
def test_model_check_covers_only_the_selected_candidates(
    folders, tmp_path, monkeypatch, capsys, kind, needed, unneeded
):
    """Models of the other type may be missing; the translators' are still required."""
    monkeypatch.setenv("IMAGE_TRANSLATOR_MODEL_DIR", str(tmp_path / "no-models"))
    images, results = folders
    code = run_benchmark.main(["--images", str(images), "--results", str(results), "--type", kind])
    assert code == 2
    error = capsys.readouterr().err
    assert needed.name in error
    assert model_catalog.LFM2_GGUF.name in error
    assert "OPUS-MT" in error
    assert unneeded.name not in error


def test_every_catalog_model_belongs_to_a_candidate():
    """A new model file cannot be left out of the check."""
    listed = {file for files in run_benchmark.MODEL_FILES.values() for file in files}
    assert listed == set(model_catalog.ALL_FILES) - {model_catalog.OPUS_ZIP}
    assert set(run_benchmark.MODEL_FILES) == set(run_benchmark.ORDER) - {"opus"}


def test_budget_applies_to_the_selected_candidates(tmp_path, folders, models_present, monkeypatch):
    """The essential ones of the chosen type run; its later ones are cut off."""
    monkeypatch.setattr(run_benchmark, "BUDGET_SECONDS", 0)
    _, report = _run(tmp_path, folders, "--type", "manga")
    for name in ("large", "opus", "lfm2"):
        assert _status(report, name) == "ok"
    assert _status(report, "small").startswith("not run: 0 s budget")
    assert _status(report, "v4") == "not run: screenshot not selected"


@pytest.mark.parametrize("kind", KINDS)
def test_cuda_cpu_fallback_covers_only_the_selected_type(tmp_path, folders, models_present, kind):
    """No CPU reading happens for the type that was left out."""
    _, report = _run(tmp_path, folders, "--full", "--device", "cuda", "--type", kind)
    source = KINDS[kind]["source"]
    other_source = KINDS[KINDS[kind]["other"]]["source"]
    assert f"Text read by {source} on the CPU:" in report
    assert f"{other_source} on the CPU" not in report
    assert _status(report, "opus") == "ok"
