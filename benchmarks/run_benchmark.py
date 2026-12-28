"""Compare the OCR, detector and translation models on the user's own images.

Each candidate runs in its own process, one at a time, so that load times, memory
and timings do not disturb each other. Recognized text goes only into the report.
"""

import argparse
import html
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from urllib.parse import quote

import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont

from image_translator import model_catalog
from image_translator.blocks import Box, ImageType
from image_translator.image_loading import ImageLoadError, load_image_file
from image_translator.model_store import DOWNLOAD_COMMAND, ModelError, ModelStore
from image_translator.options import FAST_DETECTION_SIDE
from image_translator.readers.manga import MangaReader
from image_translator.readers.onnx_session import INTRA_OP_THREADS
from image_translator.readers.screenshot import ScreenshotReader
from image_translator.translators.lfm2 import Lfm2Translator
from image_translator.translators.opus import OpusTranslator

BENCHMARKS = Path(__file__).resolve().parent
# The first reader of each type feeds the translators; the others are its fallbacks.
READERS = {
    ImageType.SCREENSHOT: ("v4", "v5", "v6", "v4-fast"),
    ImageType.MANGA: ("large", "small"),
}
TRANSLATORS = ("opus", "lfm2")
# The essential candidates always run; the budget only decides whether the later ones start.
ESSENTIAL = ("v4", "large", *TRANSLATORS)
ORDER = (*ESSENTIAL, "v4-fast", "small", "v5", "v6")
# What each candidate loads; OPUS-MT is a converted directory and is checked apart.
_MANGA_OCR_FILES = (
    model_catalog.MANGA_ENCODER,
    model_catalog.MANGA_DECODER,
    model_catalog.MANGA_VOCAB,
)
MODEL_FILES = {
    "v4": (model_catalog.OCR_DET_V6, model_catalog.OCR_REC_V4),
    "v5": (model_catalog.OCR_DET_V6, model_catalog.OCR_REC_V5),
    "v6": (model_catalog.OCR_DET_V6, model_catalog.OCR_REC_V6),
    "v4-fast": (model_catalog.OCR_DET_V6, model_catalog.OCR_REC_V4),
    "large": (model_catalog.BUBBLE_LARGE, *_MANGA_OCR_FILES),
    "small": (model_catalog.BUBBLE_SMALL, *_MANGA_OCR_FILES),
    "lfm2": (model_catalog.LFM2_GGUF,),
}
DESCRIPTIONS = {
    "v4": "screenshot reader, PP-OCRv4 Japanese recognizer",
    "v5": "screenshot reader, PP-OCRv5 recognizer",
    "v6": "screenshot reader, PP-OCRv6 recognizer",
    "v4-fast": f"v4 with the detector's long side limited to {FAST_DETECTION_SIDE} px",
    "large": "manga reader, large bubble detector with manga-ocr",
    "small": "manga reader, small bubble detector with manga-ocr",
    "opus": "OPUS-MT translator",
    "lfm2": "LFM2-350M translator",
}
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
BUDGET_SECONDS = 60
TIMED_RUNS = 3
MEMORY_SAMPLE_SECONDS = 0.02
STDERR_TAIL_LINES = 15
GPU_EXIT_CODE = 3
CUDA_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
MATCH_OVERLAP_RATIO = 0.5
COLORS = {
    "v4": (220, 0, 0),
    "v5": (0, 140, 0),
    "v6": (0, 60, 220),
    "v4-fast": (170, 0, 170),
    "large": (220, 0, 0),
    "small": (0, 60, 220),
}
LABEL_SIZE = 16
LEGEND_LINE_HEIGHT = 20


class GpuUnavailable(Exception):
    """A candidate asked to use the GPU is not really running on it."""


class MissingInput(Exception):
    """The benchmark cannot start; the message says what to add or change."""


@dataclass(frozen=True)
class Picture:
    """One input image; name is its path below the images folder."""

    key: str
    image_type: ImageType
    path: Path
    name: str


@dataclass
class Result:
    """What one candidate produced, or why it produced nothing."""

    status: str
    data: dict | None = None
    peak_bytes: int = 0
    stderr_tail: str = ""

    @property
    def ok(self) -> bool:
        """Whether the candidate ran to the end."""
        return self.data is not None

    @property
    def failed(self) -> bool:
        """Whether the candidate was started and did not finish properly."""
        return self.status.startswith("failed")


# Worker process: loads one candidate, times it and writes what it produced.


def build_reader(name: str, store: ModelStore, providers: list[str] | None):
    """Load the screenshot or manga reader that a candidate name stands for."""
    if name == "v4-fast":
        return ScreenshotReader(store, "v4", providers, max_detection_side=FAST_DETECTION_SIDE)
    if name in READERS[ImageType.SCREENSHOT]:
        return ScreenshotReader(store, name, providers)
    return MangaReader(store, name, providers)


def build_translator(name: str, store: ModelStore, device: str):
    """Load the translator that a candidate name stands for."""
    if name == "opus":
        return OpusTranslator(store, device)
    return Lfm2Translator(store)


def sessions_of(reader) -> list:
    """Every ONNX Runtime session a reader runs on; neither library exposes them."""
    if isinstance(reader, ScreenshotReader):
        engine = reader._engine
        return [engine.text_det.session.session, engine.text_rec.session.session]
    return [reader._detector._session, reader._ocr._encoder, reader._ocr._decoder]


def require_gpu(sessions: list) -> None:
    """Fail unless every session still lists CUDA; ONNX Runtime falls back silently."""
    for session in sessions:
        providers = session.get_providers()
        if "CUDAExecutionProvider" not in providers:
            raise GpuUnavailable(f"a session is running on {providers}")


def _timed(function, *arguments) -> tuple[float, object]:
    """Seconds taken by one call, and what it returned."""
    start = time.perf_counter()
    value = function(*arguments)
    return time.perf_counter() - start, value


def _measure(function, argument) -> tuple[float, object]:
    """Median seconds of the timed runs, and the last result."""
    runs = [_timed(function, argument) for _ in range(TIMED_RUNS)]
    return statistics.median(seconds for seconds, _ in runs), runs[-1][1]


def _block_data(block) -> dict:
    """A text block as JSON-ready values."""
    box = block.text_box
    return {
        "box": [box.left, box.top, box.right, box.bottom],
        "text": block.source_text,
        "confidence": block.confidence,
    }


def _run_reader(name: str, device: str, images: dict[str, str]) -> dict:
    """Load a reader, warm it up and time it on every image of its type."""
    providers = CUDA_PROVIDERS if device == "cuda" else None
    store = ModelStore(allow_download=False)
    load_seconds, reader = _timed(build_reader, name, store, providers)
    arrays = {key: load_image_file(Path(path)) for key, path in images.items()}
    reader.read(next(iter(arrays.values())))
    if device == "cuda":
        require_gpu(sessions_of(reader))
    outputs = {}
    for key, array in arrays.items():
        seconds, blocks = _measure(reader.read, array)
        outputs[key] = {"seconds": seconds, "blocks": [_block_data(block) for block in blocks]}
    # A session can also drop to the CPU while running.
    if device == "cuda":
        require_gpu(sessions_of(reader))
    return {"load_seconds": load_seconds, "images": outputs}


def _load_translator(name: str, device: str, warm_up: list[str]) -> tuple[float, object]:
    """Load and warm up a translator; for OPUS on CUDA, prove that the GPU is in use."""
    store = ModelStore(allow_download=False)
    wants_gpu = name == "opus" and device == "cuda"
    try:
        load_seconds, translator = _timed(build_translator, name, store, device)
        translator.translate(warm_up)
    except ModelError as error:
        if wants_gpu:
            # The report already holds the texts, so the engine's own message may be shown.
            raise GpuUnavailable(f"{error} Cause: {error.__cause__}") from error
        raise
    if wants_gpu and translator._engine.device != "cuda":
        raise GpuUnavailable(f"CTranslate2 is running on {translator._engine.device}")
    return load_seconds, translator


def _run_translator(name: str, device: str, texts: dict[str, list[str]]) -> dict:
    """Load a translator, warm it up and time it on each image's texts."""
    load_seconds, translator = _load_translator(name, device, next(iter(texts.values())))
    outputs = {}
    for key, source in texts.items():
        seconds, translations = _measure(translator.translate, source)
        outputs[key] = {"seconds": seconds, "translations": translations}
    return {"load_seconds": load_seconds, "images": outputs}


def run_worker(job_path: Path) -> int:
    """Run the candidate described by a job file and write its output file."""
    job = json.loads(job_path.read_text(encoding="utf-8"))
    name, device = job["candidate"], job["device"]
    run = _run_translator if name in TRANSLATORS else _run_reader
    try:
        data = run(name, device, job["inputs"])
    except GpuUnavailable as error:
        print(f"GpuUnavailable: {error}", file=sys.stderr)
        return GPU_EXIT_CODE
    Path(job["output"]).write_text(json.dumps(data), encoding="utf-8")
    return 0


# Parent process: finds the input, starts the candidates and collects their results.


def _type_hint(types: tuple[ImageType, ...]) -> str:
    """How to get past a missing folder when both types were asked for."""
    if len(types) < 2:
        return ""
    choices = " or ".join(f"--type {image_type}" for image_type in types)
    return f" To measure one type only, use {choices}."


def find_pictures(images_dir: Path, types: tuple[ImageType, ...]) -> list[Picture]:
    """The images of the selected types; abort if one of their folders has none."""
    pictures, empty = [], []
    for image_type in types:
        folder = images_dir / image_type
        files = sorted(
            path
            for path in folder.glob("*")
            if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
        )
        if not files:
            empty.append(str(folder))
        pictures += [
            Picture(f"{image_type}/{path.name}", image_type, path, f"{image_type}/{path.name}")
            for path in files
        ]
    if empty:
        raise MissingInput(
            f"No images in: {', '.join(empty)}. Add images there.{_type_hint(types)}"
        )
    return pictures


def load_pictures(
    pictures: list[Picture], types: tuple[ImageType, ...]
) -> tuple[dict[str, np.ndarray], list[tuple[str, str]]]:
    """Decode every image; return the readable ones and why the others are not."""
    arrays, unreadable = {}, []
    for picture in pictures:
        try:
            arrays[picture.key] = load_image_file(picture.path)
        except ImageLoadError as error:
            unreadable.append((picture.name, str(error)))
    lacking = [
        image_type
        for image_type in types
        if not any(p.image_type == image_type and p.key in arrays for p in pictures)
    ]
    if lacking:
        folders = ", ".join(str(pictures[0].path.parents[1] / kind) for kind in lacking)
        raise MissingInput(f"No readable images in: {folders}.{_type_hint(types)}")
    return arrays, unreadable


def missing_models(types: tuple[ImageType, ...]) -> list[str]:
    """Names of the selected candidates' absent or damaged models; nothing is downloaded."""
    store = ModelStore(allow_download=False)
    problems = []
    candidates = [name for image_type in types for name in READERS[image_type]] + ["lfm2"]
    for file in dict.fromkeys(file for name in candidates for file in MODEL_FILES[name]):
        try:
            store.ensure(file)
        except ModelError:
            problems.append(file.name)
    try:
        store.ensure_opus()
    except ModelError:
        problems.append("the converted OPUS-MT model")
    return problems


def _wait_and_sample(process: subprocess.Popen) -> int:
    """Wait for a process to end and return the largest resident size seen."""
    peak = 0
    monitor = psutil.Process(process.pid)
    while True:
        with suppress(psutil.Error):
            peak = max(peak, monitor.memory_info().rss)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=MEMORY_SAMPLE_SECONDS)
            return peak


def _tail(path: Path) -> str:
    """The last lines of a candidate's stderr."""
    lines = path.read_text(encoding="utf-8", errors="replace").rstrip().splitlines()
    return "\n".join(lines[-STDERR_TAIL_LINES:])


def _failure_status(code: int, stderr_tail: str) -> str:
    """The table's wording for a candidate that did not finish."""
    if code == GPU_EXIT_CODE:
        return "failed: GPU not available"
    if code == 0:
        return "failed: no output"
    # A killed or crashed process leaves no exception to quote.
    last = stderr_tail.splitlines()[-1] if stderr_tail else ""
    if code < 0 or not last:
        return f"failed: exit code {code}"
    return f"failed: {last}"


@dataclass
class Benchmark:
    """Starts the candidates one at a time and keeps what they produced."""

    pictures: list[Picture]
    device: str
    full: bool
    work_dir: Path
    worker_command: list[str]
    types: tuple[ImageType, ...] = tuple(ImageType)
    results: dict[str, Result] = field(default_factory=dict)
    # CPU readings that only supply the translators when no reader ran on the GPU.
    cpu_texts: dict[ImageType, Result] = field(default_factory=dict)
    started_at: float | None = None

    def run(self) -> None:
        """Start every candidate in order, as far as the budget allows."""
        for name in ORDER:
            if name in self.results:
                continue
            unselected = self._unselected_type(name)
            if unselected:
                self._record(name, Result(f"not run: {unselected} not selected"))
                continue
            if name in TRANSLATORS:
                self._find_feeders()
            self._start(name)

    def _unselected_type(self, name: str) -> ImageType | None:
        """The image type of a reader that is left out of this run."""
        return next(
            (
                image_type
                for image_type, names in READERS.items()
                if name in names and image_type not in self.types
            ),
            None,
        )

    def _source(self, image_type: ImageType) -> tuple[str, Result] | None:
        """The reader name and result that supply the translators for one image type."""
        for name in READERS[image_type]:
            if name in self.results and self.results[name].ok:
                return name, self.results[name]
        on_cpu = self.cpu_texts.get(image_type)
        if on_cpu and on_cpu.ok:
            return READERS[image_type][0], on_cpu
        return None

    def feeder(self, image_type: ImageType) -> str | None:
        """The reader whose text is translated for one image type."""
        source = self._source(image_type)
        return source[0] if source else None

    def read_on_cpu(self, image_type: ImageType) -> bool:
        """Whether that text comes from the CPU stand-in rather than a candidate."""
        source = self._source(image_type)
        return bool(source) and source[1] is self.cpu_texts.get(image_type)

    def source_label(self, image_type: ImageType) -> str:
        """The feeding reader as the report names it."""
        suffix = " on the CPU" if self.read_on_cpu(image_type) else ""
        return f"{self.feeder(image_type)}{suffix}"

    def fed_blocks(self, image_type: ImageType, key: str) -> list[dict]:
        """The blocks of one image whose text is translated."""
        return self._source(image_type)[1].data["images"][key]["blocks"]

    def _find_feeders(self) -> None:
        """Where a type has no successful reader yet, try its other readers now."""
        for image_type in self.types:
            for name in READERS[image_type]:
                if self.feeder(image_type):
                    break
                if name not in self.results:
                    # The translators must not be stopped by the budget, so nor can this.
                    self._start(name, required=True)
        if self.device == "cuda" and not any(self.feeder(kind) for kind in self.types):
            self._read_on_cpu()

    def _read_on_cpu(self) -> None:
        """No reader ran on the GPU, so read each type's text on the CPU, only to translate it."""
        for image_type in self.types:
            if image_type in self.cpu_texts:
                continue
            name = READERS[image_type][0]
            result = self._run_process(name, self._inputs(name), "cpu", f"{name}-cpu-text")
            self.cpu_texts[image_type] = result
            self._announce(f"{name} on the CPU (text only)", result)

    def _inputs(self, name: str) -> dict:
        """What a candidate works on: image paths, or the texts read from each image."""
        if name not in TRANSLATORS:
            return {p.key: str(p.path) for p in self.pictures if name in READERS[p.image_type]}
        texts = {}
        for picture in self.pictures:
            feeder = self.feeder(picture.image_type)
            if not feeder:
                continue
            blocks = self.fed_blocks(picture.image_type, picture.key)
            if blocks:
                texts[picture.key] = [block["text"] for block in blocks]
        return texts

    def _elapsed(self) -> float:
        """Seconds since the first candidate started."""
        return time.monotonic() - self.started_at if self.started_at is not None else 0

    def _start(self, name: str, required: bool = False) -> None:
        """Run one candidate unless there is a reason not to, and record the outcome."""
        optional = not (self.full or required or name in ESSENTIAL)
        if optional and self.started_at is not None and self._elapsed() > BUDGET_SECONDS:
            self._record(name, Result(f"not run: {BUDGET_SECONDS} s budget used up (use --full)"))
            return
        if name in TRANSLATORS and not any(self.feeder(kind) for kind in ImageType):
            self._record(name, Result("not run: no reader succeeded"))
            return
        inputs = self._inputs(name)
        if not inputs:
            self._record(name, Result("not run: the readers found no text"))
            return
        if self.started_at is None:
            self.started_at = time.monotonic()
        self._record(name, self._run_process(name, inputs, self.device, name))

    def _run_process(self, name: str, inputs: dict, device: str, stem: str) -> Result:
        """Run one candidate in its own process and watch its memory."""
        job, output, log = (self.work_dir / f"{stem}{end}" for end in (".job", ".out", ".log"))
        description = {
            "candidate": name,
            "device": device,
            "inputs": inputs,
            "output": str(output),
        }
        job.write_text(json.dumps(description), encoding="utf-8")
        with (
            log.open("wb") as errors,
            subprocess.Popen(
                [*self.worker_command, "--worker", str(job)],
                stdout=subprocess.DEVNULL,
                stderr=errors,
            ) as process,
        ):
            try:
                peak = _wait_and_sample(process)
            except BaseException:
                process.kill()
                raise
        if process.returncode == 0 and output.is_file():
            data = json.loads(output.read_text(encoding="utf-8"))
            cpu_only = name == "lfm2" and device == "cuda"
            return Result("ok (CPU only)" if cpu_only else "ok", data, peak)
        stderr_tail = _tail(log)
        status = _failure_status(process.returncode, stderr_tail)
        return Result(status, peak_bytes=peak, stderr_tail=stderr_tail)

    def _record(self, name: str, result: Result) -> None:
        """Keep a result and print the running total, without any recognized text."""
        self.results[name] = result
        self._announce(name, result)

    def _announce(self, label: str, result: Result) -> None:
        """Print the running total and one outcome."""
        status = "failed (see the report)" if result.failed else result.status
        print(f"[{self._elapsed():6.1f} s] {label}: {status}", flush=True)


# Report and box images.


def escape_markdown(text: str) -> str:
    """Make untrusted text safe inside a table cell or heading."""
    one_line = " ".join(text.split())
    return re.sub(r"([\\`*_\[\]|~#])", r"\\\1", html.escape(one_line, quote=False))


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    """A Markdown table from cells that are already escaped."""
    lines = [header, ["---"] * len(header), *rows]
    return [f"| {' | '.join(cells)} |" for cells in lines]


def _code_block(text: str) -> list[str]:
    """An indented code block, which its own contents cannot close."""
    return [f"    {line}" for line in text.splitlines()]


def box_image_names(pictures: list[Picture]) -> dict[str, str]:
    """A distinct box image file name for every picture."""
    stems = Counter(picture.path.stem for picture in pictures)
    names: dict[str, str] = {}
    for picture in pictures:
        stem = picture.path.stem
        if stems[stem] > 1:
            stem = f"{stem}-{picture.image_type}-{picture.path.suffix[1:]}"
        while f"{stem}-boxes.png" in names.values():
            stem += "-2"
        names[picture.key] = f"{stem}-boxes.png"
    return names


def draw_boxes(image: np.ndarray, readings: dict[str, list[dict]], output: Path) -> None:
    """Draw each reader's numbered boxes on the image, below a legend."""
    legend_height = LEGEND_LINE_HEIGHT * len(readings)
    height, width = image.shape[:2]
    canvas = Image.new("RGB", (max(width, 240), height + legend_height), "white")
    canvas.paste(Image.fromarray(image), (0, legend_height))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(LABEL_SIZE)
    for index, (name, blocks) in enumerate(readings.items()):
        color = COLORS[name]
        count = f"{name} (blocks: {len(blocks)})"
        draw.text((4, index * LEGEND_LINE_HEIGHT), count, fill=color, font=font)
        for number, block in enumerate(blocks, 1):
            left, top, right, bottom = block["box"]
            # Each reader draws a little further out, with its number on another corner.
            grow = index * 3
            corners = (
                left - grow,
                top + legend_height - grow,
                right + grow,
                bottom + legend_height + grow,
            )
            draw.rectangle(corners, outline=color, width=2)
            top_right, bottom_left = (corners[2], corners[1]), (corners[0], corners[3])
            position = [corners[:2], top_right, bottom_left, corners[2:]][index]
            label = draw.textbbox(position, str(number), font=font)
            draw.rectangle(label, fill=color)
            draw.text(position, str(number), fill="white", font=font)
    canvas.save(output)


def _cpu_name() -> str:
    """The processor's model name."""
    with suppress(OSError), open("/proc/cpuinfo", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or "unknown"


def _types_line(types: tuple[ImageType, ...]) -> str:
    """Which image types the numbers were measured on."""
    if len(types) == 1:
        return f"- Image type measured: {types[0]} only (--type {types[0]})"
    return f"- Image types measured: {' and '.join(types)}"


def _settings_section(benchmark: Benchmark) -> list[str]:
    """The machine and the settings the numbers belong to."""
    packages = ("rapidocr", "onnxruntime", "ctranslate2", "llama-cpp-python")
    versions = []
    for package in packages:
        with suppress(ImportError):
            versions.append(f"{package} {version(package)}")
    budget = "none (--full)"
    if not benchmark.full:
        budget = (
            f"{BUDGET_SECONDS} s; {', '.join(ESSENTIAL[:-1])} and {ESSENTIAL[-1]} always run, "
            "and the budget only decides whether later candidates start"
        )
    return [
        "## Machine and settings",
        "",
        f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
        f"- CPU: {_cpu_name()} ({os.cpu_count()} threads)",
        f"- RAM: {psutil.virtual_memory().total / 2**30:.1f} GiB",
        f"- System: {platform.system()} {platform.release()}, Python {platform.python_version()}",
        f"- Packages: {', '.join(versions)}",
        f"- Device: {benchmark.device}; {INTRA_OP_THREADS} threads per model",
        _types_line(benchmark.types),
        f"- Time budget: {budget}",
        f"- Timing: one warm-up, then the median of {TIMED_RUNS} runs per image",
        (
            f"- Peak memory: resident size of the process, sampled every "
            f"{MEMORY_SAMPLE_SECONDS * 1000:.0f} ms; GPU memory is not counted"
        ),
    ]


def _candidate_row(name: str, result: Result) -> list[str]:
    """One row of the candidates table."""
    load = median = peak = "-"
    if result.ok:
        load = f"{result.data['load_seconds']:.2f}"
        seconds = [image["seconds"] for image in result.data["images"].values()]
        median = f"{statistics.median(seconds):.3f}"
    if result.peak_bytes:
        peak = f"{result.peak_bytes / 2**20:.0f}"
    return [name, DESCRIPTIONS[name], load, median, peak, escape_markdown(result.status)]


def _candidates_section(benchmark: Benchmark) -> list[str]:
    """The table of candidates, then the failures and what did not run."""
    header = ["Candidate", "What", "Load (s)", "Median per image (s)", "Peak memory (MB)", "Status"]
    rows = [_candidate_row(name, benchmark.results[name]) for name in ORDER]
    lines = ["## Candidates", "", *_table(header, rows), ""]
    for image_type in benchmark.types:
        source = "from no reader, as none succeeded"
        if benchmark.feeder(image_type):
            source = f"read by {benchmark.source_label(image_type)}"
        if benchmark.read_on_cpu(image_type):
            source += ", as no reader ran on the GPU"
        lines.append(f"- {image_type.title()} text given to the translators: {source}.")
    failures = list(benchmark.results.items())
    failures += [(f"{READERS[k][0]} on the CPU", r) for k, r in benchmark.cpu_texts.items()]
    for name, result in failures:
        if result.stderr_tail:
            lines += ["", f"### Why {name} failed", "", *_code_block(result.stderr_tail)]
    skipped = [name for name in ORDER if benchmark.results[name].status.startswith("not run")]
    if skipped:
        lines += ["", "## Not run", ""]
        lines += [f"- {name}: {benchmark.results[name].status}" for name in skipped]
    return lines


def _translation_cell(benchmark: Benchmark, translator: str, key: str, index: int) -> str:
    """One translator's English for one block."""
    result = benchmark.results[translator]
    if not result.ok:
        return "(not available)"
    translation = result.data["images"][key]["translations"][index]
    return "(failed)" if translation is None else escape_markdown(translation)


def _translation_table(benchmark: Benchmark, picture: Picture, blocks: list[dict]) -> list[str]:
    """The feeding reader's blocks beside both translations."""
    if not blocks:
        return ["No text found."]
    rows = [
        [
            str(index + 1),
            escape_markdown(block["text"]),
            f"{block['confidence']:.2f}",
            *(_translation_cell(benchmark, name, picture.key, index) for name in TRANSLATORS),
        ]
        for index, block in enumerate(blocks)
    ]
    return _table(["#", "Japanese", "Confidence", *TRANSLATORS], rows)


def _align(readings: dict[str, list[dict]]) -> list[dict[str, tuple[int, dict]]]:
    """Group the blocks that different readers found in the same place."""
    rows: list[dict[str, tuple[int, dict]]] = []
    for name, blocks in readings.items():
        for number, block in enumerate(blocks, 1):
            box = Box(*block["box"])
            matches = [
                (max(box.overlap_ratio(Box(*other["box"])) for _, other in row.values()), row)
                for row in rows
                if name not in row
            ]
            ratio, row = max(matches, key=lambda match: match[0], default=(0.0, None))
            if ratio <= MATCH_OVERLAP_RATIO:
                row = {}
                rows.append(row)
            row[name] = (number, block)
    return rows


def _merged_into(row: dict, blocks: list[dict]) -> int | None:
    """The number of a reader's block that also covers what others split into this row."""
    boxes = [Box(*block["box"]) for _, block in row.values()]
    for number, block in enumerate(blocks, 1):
        box = Box(*block["box"])
        if any(box.overlap_ratio(other) > MATCH_OVERLAP_RATIO for other in boxes):
            return number
    return None


def _difference_cell(row: dict, name: str, blocks: list[dict]) -> str:
    """One reader's block in a comparison row."""
    if name not in row:
        merged = _merged_into(row, blocks)
        return "(no block)" if merged is None else f"part of {merged}"
    number, block = row[name]
    return f"{number}: {escape_markdown(block['text'])} ({block['confidence']:.2f})"


def _differences(readings: dict[str, list[dict]]) -> list[str]:
    """The places where the readers of one image do not agree."""
    if len(readings) < 2:
        return ["Fewer than two readers succeeded, so there is nothing to compare."]
    rows = [
        [_difference_cell(row, name, blocks) for name, blocks in readings.items()]
        for row in _align(readings)
        if len(row) < len(readings) or len({block["text"] for _, block in row.values()}) > 1
    ]
    if not rows:
        return [f"No differences between {', '.join(readings)}."]
    return _table([f"{name} (box number: text)" for name in readings], rows)


def _image_section(
    benchmark: Benchmark, picture: Picture, readings: dict[str, list[dict]], box_name: str
) -> list[str]:
    """Everything the report says about one image."""
    kind = picture.image_type
    lines = [f"### {escape_markdown(picture.name)}", "", f"[Boxes]({quote(box_name)})", ""]
    if not benchmark.feeder(kind):
        return [*lines, "No reader succeeded."]
    lines += [f"Text read by {benchmark.source_label(kind)}:", ""]
    lines += _translation_table(benchmark, picture, benchmark.fed_blocks(kind, picture.key))
    lines += ["", "How the readers differ:", "", *_differences(readings)]
    return lines


def write_report(
    benchmark: Benchmark,
    arrays: dict[str, np.ndarray],
    unreadable: list[tuple[str, str]],
    results_dir: Path,
) -> Path:
    """Write the box images and the report; return the report's path."""
    lines = ["# Benchmark report", "", *_settings_section(benchmark), ""]
    lines += _candidates_section(benchmark)
    if unreadable:
        lines += ["", "## Unreadable images", ""]
        lines += [f"- {escape_markdown(name)}: {reason}" for name, reason in unreadable]
    lines += ["", "## Images"]
    box_names = box_image_names(benchmark.pictures)
    for picture in benchmark.pictures:
        readings = {
            name: benchmark.results[name].data["images"][picture.key]["blocks"]
            for name in READERS[picture.image_type]
            if benchmark.results[name].ok
        }
        box_name = box_names[picture.key]
        drawn = dict(readings)
        # The table's block numbers need boxes even when the text came from the CPU.
        if benchmark.read_on_cpu(picture.image_type):
            feeder = benchmark.feeder(picture.image_type)
            drawn[feeder] = benchmark.fed_blocks(picture.image_type, picture.key)
        draw_boxes(arrays[picture.key], drawn, results_dir / box_name)
        lines += ["", *_image_section(benchmark, picture, readings, box_name)]
    report = results_dir / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def _parse_arguments(arguments: list[str] | None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Compare the models on your own images.")
    parser.add_argument(
        "--images",
        type=Path,
        default=BENCHMARKS / "images",
        help="folder holding screenshot/ and manga/",
    )
    parser.add_argument("--results", type=Path, default=BENCHMARKS / "results")
    parser.add_argument(
        "--type",
        dest="image_type",
        type=ImageType,
        choices=tuple(ImageType),
        help="measure one image type only (default: both)",
    )
    parser.add_argument("--full", action="store_true", help="run everything, however long")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args(arguments)


def _prepare(options: argparse.Namespace, types: tuple[ImageType, ...]):
    """Check the input and the models before anything runs or is written."""
    images_dir, results_dir = options.images.resolve(), options.results.resolve()
    if results_dir.is_relative_to(images_dir):
        raise MissingInput("The results folder must not be inside the images folder.")
    pictures = find_pictures(images_dir, types)
    arrays, unreadable = load_pictures(pictures, types)
    missing = missing_models(types)
    if missing:
        raise MissingInput(
            f"Missing or damaged models: {', '.join(missing)}. Run: {DOWNLOAD_COMMAND}"
        )
    return [p for p in pictures if p.key in arrays], arrays, unreadable, results_dir


def main(arguments: list[str] | None = None, worker_command: list[str] | None = None) -> int:
    """Run the benchmark; 0 if every started candidate succeeded, 1 if not, 2 if it cannot run."""
    options = _parse_arguments(arguments)
    if options.worker:
        return run_worker(options.worker)
    types = (options.image_type,) if options.image_type else tuple(ImageType)
    try:
        pictures, arrays, unreadable, results_dir = _prepare(options, types)
    except MissingInput as error:
        print(error, file=sys.stderr)
        return 2
    results_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=results_dir, prefix="work-") as work_dir:
        benchmark = Benchmark(
            pictures,
            options.device,
            options.full,
            Path(work_dir),
            worker_command or [sys.executable, str(Path(__file__).resolve())],
            types,
        )
        benchmark.run()
    report = write_report(benchmark, arrays, unreadable, results_dir)
    print(f"Report: {report}")
    return 1 if any(result.failed for result in benchmark.results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
