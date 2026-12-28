"""Tests for the command line."""

import shutil
from pathlib import Path

import pytest
from PIL import Image

from image_translator import cli, gpu
from image_translator.blocks import Box, TextBlock
from image_translator.model_store import ModelError
from image_translator.options import Device, ReaderModel, TranslatorModel
from image_translator.pipeline import Pipeline

FIXTURE = Path(__file__).parent / "fixtures" / "screenshot_two_lines.png"
SECRET_SOURCE = "秘密の文章"
SECRET_ENGLISH = "classified sentence"


class _Reader:
    """Finds one block, or raises the scripted error."""

    def __init__(self, error=None):
        """Keep the error to raise."""
        self.error = error

    def read(self, image):
        """Return the made-up block."""
        if self.error:
            raise self.error
        box = Box(30, 40, 500, 80)
        return [TextBlock(box, box, SECRET_SOURCE, 0.9)]

    def session_providers(self):
        """Claim a session that runs on the GPU."""
        return [gpu.CUDA_PROVIDERS]


class _Translator:
    """Translates everything to the same words."""

    def translate(self, texts):
        """Return the made-up English."""
        return [SECRET_ENGLISH] * len(texts)


@pytest.fixture
def source(tmp_path):
    """A copy of the screenshot fixture."""
    path = tmp_path / "input.png"
    shutil.copyfile(FIXTURE, path)
    return path


def _run(arguments, loads=None, error=None):
    """Run the CLI over fake models and record what it asked for."""
    loads = [] if loads is None else loads

    def create_reader(model, device):
        """Record the choice."""
        loads.extend([model, device])
        return _Reader(error)

    def create_translator(model):
        """Record the choice."""
        loads.append(model)
        return _Translator()

    return cli.main(
        [str(argument) for argument in arguments],
        create_pipeline=lambda: Pipeline(create_reader, create_translator),
    )


def test_cli_writes_png_at_original_size(qapp, tmp_path, source, capsys):
    """The output is a PNG of the same size; only counts and time are printed."""
    output = tmp_path / "output.png"
    loads = []
    assert _run(["--type", "screenshot", source, output], loads) == 0
    with Image.open(output) as written, Image.open(source) as original:
        assert written.format == "PNG" and written.size == original.size
        assert written.convert("RGB").tobytes() != original.convert("RGB").tobytes()
    assert loads == [ReaderModel.V6, Device.CPU, TranslatorModel.LFM2]
    captured = capsys.readouterr()
    assert "1 found, 1 translated, 0 skipped" in captured.out
    assert captured.err == ""
    assert SECRET_SOURCE not in captured.out and SECRET_ENGLISH not in captured.out
    assert sorted(path.name for path in tmp_path.iterdir()) == ["input.png", "output.png"]


def test_cli_passes_the_choices_on_and_logs_when_verbose(
    qapp, tmp_path, source, capsys, monkeypatch
):
    """Reader, translator and device reach the pipeline; the log goes to stderr."""
    monkeypatch.setattr(gpu, "prepare_gpu", lambda: None)
    loads = []
    arguments = ["--type", "manga", "--reader", "manga-small", "--translator", "opus"]
    arguments += ["--device", "gpu", "--verbose", source, tmp_path / "out.png"]
    assert _run(arguments, loads) == 0
    assert loads == [ReaderModel.MANGA_SMALL, Device.GPU, TranslatorModel.OPUS]
    captured = capsys.readouterr()
    assert "Image loaded: PNG, 900x200 pixels" in captured.err
    assert "Block 1: box 30,40 to 500,80" in captured.err
    assert "Block 1: font " in captured.err
    for secret in (SECRET_SOURCE, SECRET_ENGLISH):
        assert secret not in captured.err and secret not in captured.out


def test_cli_says_why_the_gpu_was_not_used(qapp, tmp_path, source, capsys, monkeypatch):
    """The note is shown without --verbose, and the image is still translated."""
    monkeypatch.setattr(gpu, "prepare_gpu", lambda: "the NVIDIA driver was not found")
    arguments = ["--type", "screenshot", "--device", "gpu", source, tmp_path / "out.png"]
    assert _run(arguments) == 0
    captured = capsys.readouterr()
    assert captured.err == "GPU not used: the NVIDIA driver was not found.\n"
    assert "1 translated" in captured.out


def test_cli_uses_the_default_reader_of_the_type(qapp, tmp_path, source):
    """Manga without --reader takes the large detector."""
    loads = []
    assert _run(["--type", "manga", source, tmp_path / "out.png"], loads) == 0
    assert loads[0] is ReaderModel.MANGA_LARGE


def test_cli_help_names_the_defaults(capsys):
    """The help says what is used when a choice is left out."""
    with pytest.raises(SystemExit):
        _run(["--help"])
    shown = " ".join(capsys.readouterr().out.split())
    assert "default: v6 for screenshots, manga-large for manga" in shown
    assert "default: lfm2" in shown


@pytest.mark.parametrize("link", [None, "symlink", "hardlink"])
def test_cli_refuses_to_overwrite_input(tmp_path, source, capsys, link):
    """The input survives, also when the output is another name for it."""
    output = source
    if link:
        output = tmp_path / "alias.png"
        output.symlink_to(source) if link == "symlink" else output.hardlink_to(source)
    before = source.read_bytes()
    with pytest.raises(SystemExit) as stopped:
        _run(["--type", "screenshot", source, output])
    assert stopped.value.code == 2
    assert source.read_bytes() == before
    assert "input" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments",
    [
        ["in.png", "out.png"],
        ["--type", "screenshot", "in.png"],
        ["--type", "screenshot", "--reader", "manga-large", "in.png", "out.png"],
        ["--type", "screenshot", "--device", "tpu", "in.png", "out.png"],
    ],
)
def test_cli_wrong_usage_exits_2(arguments):
    """Missing or mismatched options are usage errors."""
    with pytest.raises(SystemExit) as stopped:
        _run(arguments)
    assert stopped.value.code == 2


@pytest.mark.parametrize("output", ["", ".", "/"])
def test_cli_refuses_an_output_without_a_file_name_before_translating(qapp, source, capsys, output):
    """It is wrong usage, and no model is loaded."""
    loads = []
    with pytest.raises(SystemExit) as stopped:
        _run(["--type", "screenshot", source, output], loads)
    assert stopped.value.code == 2
    assert loads == []
    assert "output" in capsys.readouterr().err


def test_cli_writes_a_long_output_name(qapp, tmp_path, source):
    """A name close to the file system's limit still saves."""
    output = tmp_path / f"{'あ' * 75}.png"
    assert _run(["--type", "screenshot", source, output]) == 0
    assert output.is_file()


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (ModelError("A model is missing."), "A model is missing."),
        (RuntimeError(SECRET_SOURCE), "RuntimeError at "),
    ],
)
def test_cli_explains_failures_without_text(qapp, tmp_path, source, capsys, error, shown):
    """It exits 1, writes no output and never quotes an unexpected message."""
    output = tmp_path / "out.png"
    assert _run(["--type", "screenshot", source, output], error=error) == 1
    captured = capsys.readouterr()
    assert shown in captured.err and SECRET_SOURCE not in captured.err
    assert not output.exists()


def test_cli_reports_an_unreadable_input(qapp, tmp_path, capsys):
    """A missing input is explained."""
    assert _run(["--type", "screenshot", tmp_path / "no.png", tmp_path / "out.png"]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_cli_reports_an_unwritable_output(qapp, tmp_path, source, capsys):
    """A missing output folder is explained and leaves nothing behind."""
    assert _run(["--type", "screenshot", source, tmp_path / "no" / "out.png"]) == 1
    assert "Could not write" in capsys.readouterr().err


def test_failed_write_keeps_the_old_output(qapp, tmp_path, source, monkeypatch):
    """The PNG is moved into place only when complete."""
    output = tmp_path / "out.png"
    output.write_bytes(b"old")

    def fail(self, stream, **options):
        """Write a few bytes, then run out of space."""
        stream.write(b"half")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Image.Image, "save", fail)
    assert _run(["--type", "screenshot", source, output]) == 1
    assert output.read_bytes() == b"old"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["input.png", "out.png"]
