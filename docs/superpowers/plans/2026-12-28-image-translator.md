# Image Translator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local desktop app that translates Japanese text in game screenshots and manga pages and shows the result beside the original.

**Architecture:** A Qt-free core (image loading, readers, translators, pipeline) turns an image into `TextBlock`s. A renderer fills and draws those blocks with Qt painting. A PySide6 window runs the pipeline on one worker thread that keeps the models loaded.

**Tech Stack:** Python 3.14, uv, PySide6-Essentials, RapidOCR, ONNX Runtime, CTranslate2, Pillow, pytest, pytest-qt, ruff.

**Spec:** `docs/superpowers/specs/2026-12-28-image-translator-design.md`

## Global Constraints

- Versions checked on 2026-12-28, all installable on Python 3.14: `rapidocr==3.10.1`, `onnxruntime==1.32.0`, `ctranslate2==4.9.5`, `sentencepiece==0.2.3`, `PySide6-Essentials==6.12.1`, `pillow==13.0.0`, `numpy==2.5.5`, `pytest==9.2.0`, `pytest-qt==4.5.0`, `psutil==7.2.2`.
- Use the container's Python: `UV_PYTHON_DOWNLOADS=never`. The app runs in the distrobox.
- CPU must always work. No PyTorch or `transformers` dependency.
- Images are `numpy.uint8` arrays shaped `(height, width, 3)`, RGB, everywhere except inside the RapidOCR call, which takes BGR.
- `readers/`, `translators/`, `pipeline.py`, `model_store.py` and `image_loading.py` never import PySide6.
- Limits: files over 50 MB or 50 megapixels are rejected.
- No network after model download. Images and recognized text never leave the machine or reach a log.
- 4-space indent; a one-line docstring on every function and class.
- Tests write only to pytest's `tmp_path`, with `--basetemp=.pytest_tmp` (gitignored).
- Tests needing real models carry `@pytest.mark.models` and **fail**, not skip, when models are missing.
- Never commit the user's images, models, or benchmark output.
- All visual checks are done by the user.

## Facts verified while planning

- The bubble detector takes `images` float32 `[N,3,640,640]` and `orig_target_sizes` int64 `[N,2]` in **(width, height)** order. It returns `labels`, `boxes` (xyxy, original pixels) and `scores`, 300 per image. Labels: 0 bubble, 1 text in bubble, 2 free text.
- `detector_int8.onnx` ran in 0.37 s and `detector-v4-s_int8.onnx` in 0.11 s on this CPU, on a blank input. The large model's config says divide by 255 without normalization. The small model's preprocessing is undocumented.
- The manga-ocr decoder takes `input_ids` and `encoder_hidden_states` and returns `logits` over 6144 tokens. It has no key/value cache. Start token 2, end token 3, pad 0.
- The original OPUS-MT zip converts with CTranslate2 alone to an 80 MB int8 model. Four short lines took 0.04 s. It mistranslated "セーブデータ" as "seve data".
- RapidOCR with explicit model paths ran with sockets blocked. PP-OCRv6 small read one `り` as `リ`; PP-OCRv4 Japanese read both test lines correctly. A blank image returns `None` for boxes, texts and scores.
- `llama-cpp-python` 0.3.38 has only a source package, so LFM2 needs a local compile.
- CUDA libraries are visible at `/run/host/run/opengl-driver/lib`, but no GPU inference has been tried.
- Qt's Wayland plugin has all its libraries here. The X11 plugin does not.

## Review Focus

1. **Text that isn't Japanese** ("HP 120", "OK"): left untouched and not outlined. Pinned in Task 8.
2. **Phone photos with EXIF rotation, or PNGs with transparency:** upright, and transparent areas become white. Pinned in Task 1.
3. **Recognized text that looks like markup** (`<b>x</b>`): shown literally on hover. Pinned in Task 10.
4. **A long English word in a narrow vertical bubble:** wrapped inside the word, never drawn outside the box. Pinned in Task 7.
5. **Dragging an image from a browser:** pixel data works; a web link gives a clear message and is never fetched. Pinned in Task 12.

## Files

    pyproject.toml  uv.lock  .gitignore  README.md
    src/image_translator/
        blocks.py           Box, TextBlock, BlockStatus, ImageType
        image_loading.py    Safe decode to an RGB array
        model_catalog.py    Pinned URLs, sizes, hashes
        model_store.py      Download, verify, convert, locate
        readers/            base.py grouping.py screenshot.py
                            bubble_detector.py manga_ocr.py manga.py
        translators/        base.py opus.py lfm2.py
        overlay.py          Fill, fit and draw text
        pipeline.py         Stage order, statuses, timing, cancellation
        cli.py              Image in, translated PNG out
        ui/                 worker.py image_pane.py main_window.py
        app.py              Entry point
    benchmarks/run_benchmark.py
    tests/                  Mirrors the package, plus fixtures/

## Branches

The spec's increments 1 and 2 are combined, because the benchmark already needs both readers.

| Branch | Tasks | Mergeable result |
| --- | --- | --- |
| `feat/benchmark` | 1-6 | Benchmark; the user picks the models |
| `feat/translated-image` | 7-8 | Translated PNG from the command line |
| `feat/desktop-window` | 9-11 | Working window |
| `feat/input-and-export` | 12-13 | Paste, drag, save, errors, README |

Before Task 1: `git init -b main`, commit `docs/` to `main` (the guardrail asks the user), then branch. There is no remote. Ask the user before creating one or pushing; until then, stop at the end of each branch for their review. Commit messages follow the user's Conventional Commits format with a body.

---

### Task 1: Project setup, types and safe image loading

**Files:** Create `pyproject.toml`, `.gitignore`, `src/image_translator/{__init__,blocks,image_loading}.py`, `tests/test_blocks.py`, `tests/test_image_loading.py`

**Interfaces (produces):**
- `ImageType(StrEnum)`: `SCREENSHOT`, `MANGA`
- `BlockStatus(StrEnum)`: `PENDING`, `TRANSLATED`, `LOW_CONFIDENCE`, `FAILED`, `NOT_JAPANESE`
- `Box(left: int, top: int, right: int, bottom: int)`, frozen, with `width`, `height`, `clamped(width, height) -> Box`, `overlap_ratio(other) -> float` (intersection over the smaller area)
- `TextBlock(text_box: Box, layout_box: Box, source_text: str, confidence: float, translation: str = "", status: BlockStatus = PENDING)`, frozen. `text_box` is covered; English is drawn in `layout_box`.
- `load_image_file(path: Path) -> np.ndarray`, `load_image_bytes(data: bytes) -> np.ndarray`, `ImageLoadError(Exception)` with a user-readable message

- [ ] **Step 1:** Create the project with the pinned versions, `ruff`, console script `image-translator = "image_translator.app:main"`, marker `models`, and `addopts = "--basetemp=.pytest_tmp"`. Ignore `.venv/`, `.pytest_tmp*/`, `benchmarks/images/`, `benchmarks/results/`.
- [ ] **Step 2: Write failing tests**

```python
def test_clamped_box_stays_inside_image():
    assert Box(-5, 10, 120, 90).clamped(100, 80) == Box(0, 10, 100, 80)

def test_format_comes_from_content_not_extension(tmp_path): # PNG bytes in "a.jpg"
    assert load_image_file(path).shape == (20, 30, 3)

def test_exif_rotation_is_applied():        # 30x20 JPEG, orientation 6
    assert load_image_bytes(data).shape == (30, 20, 3)

def test_transparent_pixels_become_white():
    assert load_image_bytes(data)[0, 0].tolist() == [255, 255, 255]

@pytest.mark.parametrize("data", [b"", b"not an image", truncated_png, svg_bytes])
def test_bad_data_raises_load_error(data):
    with pytest.raises(ImageLoadError): load_image_bytes(data)

def test_oversized_dimensions_rejected_before_decode(): # header claims 10000x5001
    with pytest.raises(ImageLoadError, match="50 megapixels"): load_image_bytes(data)

def test_oversized_file_rejected_before_read(tmp_path): # sparse file, 50 MB + 1 byte
    with pytest.raises(ImageLoadError, match="50 MB"): load_image_file(path)
```

- [ ] **Step 3:** Run `uv run pytest tests/test_blocks.py tests/test_image_loading.py`. Expected: import errors.
- [ ] **Step 4:** Implement. Pillow with `formats=("PNG", "JPEG", "WEBP", "BMP")`; check `size` before `load()`; first frame only; 50 MB means 50 * 1024 * 1024 bytes.
- [ ] **Step 5:** Run the tests and `uv run ruff check`. Expected: all pass. Commit `feat: add safe image loading`.

### Task 2: Model store

**Files:** Create `src/image_translator/{model_catalog,model_store}.py`, `tests/test_model_store.py`

**Interfaces (produces):**
- `ModelFile(name: str, url: str, sha256: str, size: int | None = None)`, frozen
- `ModelStore(root: Path | None = None)`; default `$XDG_DATA_HOME/image-translator/models`, else `~/.local/share/...`; `IMAGE_TRANSLATOR_MODEL_DIR` overrides
- `ModelStore.ensure(file, on_progress: Callable[[str, int, int], None] | None = None) -> Path`
- `ModelStore.ensure_opus(on_progress=None) -> Path`, a directory with the CTranslate2 model, `source.spm` and `target.spm`
- `ModelError(Exception)`

**Catalog values.** Hugging Face URLs are `https://huggingface.co/<repo>/resolve/<revision>/<file>`; RapidOCR URLs start `https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/`.

| Name | Source | SHA-256 |
| --- | --- | --- |
| `OCR_DET_V6` | `PP-OCRv6/det/PP-OCRv6_det_small.onnx` | `090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f` |
| `OCR_REC_V6` | `PP-OCRv6/rec/PP-OCRv6_rec_small.onnx` | `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884` |
| `OCR_REC_V5` | `PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx` | `5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5` |
| `OCR_REC_V4` | `PP-OCRv4/rec/japan_PP-OCRv4_rec_mobile.onnx` | `e1075a67dba758ecfc7ebc78a10ae61c95ac8fb66a9c86fab5541e33f085cb7a` |
| `BUBBLE_LARGE` | `ogkalu/comic-text-and-bubble-detector` @ `16e8a622f91fabc6b5b65c96d32d1183f8843546`, `detector_int8.onnx` | `b5022ad46416b6fe4f88b0cc082cfd2ff5b1cfc624088c2f19879485493f5913` |
| `BUBBLE_SMALL` | same revision, `detector-v4-s_int8.onnx` | `5fe9e4f576e49d4e7e8b0e029d6d3cdc252abd4694113e1cae120e62c931ea79` |
| `MANGA_ENCODER` | `mayocream/manga-ocr-onnx` @ `24b12778d85800835e2ca409236de281b8ab7b9f`, `encoder_model.onnx` | `15fa8155fe9bc1a7d25d9bb353debaa4def033d0174e907dbd2dd6d995def85f` |
| `MANGA_DECODER` | same revision, `decoder_model.onnx` | `ef7765261e9d1cdc34d89356986c2bbc2a082897f753a89605ae80fdfa61f5e8` |
| `MANGA_VOCAB` | same revision, `vocab.txt` (30216 bytes) | `5cb5c5586d98a2f331d9f8828e4586479b0611bfba5d8c3b6dadffc84d6a36a3` |
| `OPUS_ZIP` | `https://object.pouta.csc.fi/OPUS-MT-models/ja-en/opus-2019-12-18.zip` | `64cba8697989961ff02bda5834b978345f72635b172f03b55eb4b9464004ced9` |
| `LFM2_GGUF` | `LiquidAI/LFM2-350M-ENJP-MT-GGUF` @ `889c88c3d3681b4f342ae210a1d2a1369aba0e10`, `LFM2-350M-ENJP-MT-Q4_K_M.gguf` | `574ef7980dd20d69b494bce82565db5f25124d404be02052bbca62277d33077b` |

- [ ] **Step 1: Write failing tests** against a local `http.server` fixture:

```python
def test_download_is_verified_and_reused():     # second ensure() makes no request
    assert store.ensure(file).read_bytes() == payload and server.hits == 1
def test_wrong_hash_is_never_kept():
    with pytest.raises(ModelError): store.ensure(bad_file)
    assert [p for p in store.root.iterdir() if p.suffix != ".lock"] == []
def test_interrupted_download_is_never_kept():  # server closes halfway; same assertions
def test_damaged_cached_file_is_downloaded_again():
    path.write_bytes(b"damaged"); assert store.ensure(file).read_bytes() == payload
def test_two_processes_ensure_the_same_file():  # multiprocessing, both succeed
def test_unwritable_directory_raises_model_error():
def test_zip_extraction_ignores_unexpected_members(): # "../evil" is never written
def test_damaged_converted_model_is_rebuilt():
```

- [ ] **Step 2:** Run `uv run pytest tests/test_model_store.py`. Expected: import errors.
- [ ] **Step 3:** Implement with `urllib.request`. Download to a unique temporary name in `root`, verify, then `os.replace`. Hash each file once per process. Hold an `fcntl` lock per model.
- [ ] **Step 4:** Implement `ensure_opus`. Extract only these members by exact name: `decoder.yml`, `source.spm`, `target.spm`, `opus.spm32k-spm32k.vocab.yml`, `opus.spm32k-spm32k.transformer-align.model1.npz.best-perplexity.npz`. Convert with `ctranslate2.converters.OpusMTConverter(...).convert(..., quantization="int8")` in a temporary directory, write `manifest.json` with each output file's SHA-256, then rename the directory into place. Verify the manifest on later loads.
- [ ] **Step 5:** Add `python -m image_translator.model_store --all`, which downloads every catalog entry with up to 3 parallel downloads and prints progress. Run it. Expected: exit 0 and every file verified.
- [ ] **Step 6:** Run the tests. Expected: all pass. Commit `feat: add verified model store`.

### Task 3: Screenshot reader

**Files:** Create `readers/{__init__,base,grouping,screenshot}.py`, `tests/readers/test_grouping.py`, `tests/readers/test_screenshot.py`, `tests/fixtures/screenshot_two_lines.png`, `tests/make_fixtures.py`

**Interfaces:**
- Consumes: `Box`, `TextBlock`, `ModelStore.ensure`
- Produces: `Reader(Protocol)` with `read(image: np.ndarray) -> list[TextBlock]`; `TextLine(box: Box, text: str, confidence: float)`; `group_lines(lines: list[TextLine]) -> list[TextBlock]`; `ScreenshotReader(store, recognizer: Literal["v4", "v5", "v6"] = "v4", providers: list[str] | None = None)`

- [ ] **Step 1:** `make_fixtures.py` draws the fixture as white 32 px text on navy, 900x200: `セーブデータが見つかりません。` at (30, 40) and `もう一度やり直してください。` at (30, 90). Take a font path argument and commit the PNG, so tests need no Japanese font.
- [ ] **Step 2: Write failing tests**

```python
def test_close_aligned_lines_become_one_block():  # joined without spaces, lowest confidence
    block, = group_lines([TextLine(Box(30, 40, 500, 72), "一行目", .9), TextLine(Box(30, 90, 480, 122), "二行目", .7)])
    assert (block.source_text, block.confidence, block.text_box) == ("一行目二行目", .7, Box(30, 40, 500, 122))
def test_distant_lines_stay_separate():           # gap larger than one line height
def test_side_by_side_columns_stay_separate():    # no horizontal overlap
def test_different_text_sizes_stay_separate():    # heights 60 and 24
def test_no_lines_gives_no_blocks():

@pytest.mark.models
def test_reads_fixture():
    block, = reader.read(fixture)
    assert "見つかりません" in block.source_text and "やり直してください" in block.source_text
@pytest.mark.models
def test_blank_image_returns_no_blocks():
    assert reader.read(np.full((200, 300, 3), 255, np.uint8)) == []
```

- [ ] **Step 3:** Run them. Expected: import errors.
- [ ] **Step 4:** Implement grouping. Merge lines when the vertical gap is at most 0.7 of the smaller height, horizontal overlap is at least 0.3 of the narrower width, and the height ratio is at most 1.5. Keep these as named constants. `layout_box` equals `text_box`.
- [ ] **Step 5:** Implement the reader with explicit `Det.model_path` and `Rec.model_path`, `Global.use_cls=False`, and `Global.text_score=0.0`. The default of 0.5 would silently drop lines the spec wants outlined.
- [ ] **Step 6:** Run the tests. Expected: all pass. Commit `feat: add screenshot reader`.

### Task 4: Manga reader

**Files:** Create `readers/{bubble_detector,manga_ocr,manga}.py`, matching tests, `tests/fixtures/manga_vertical.png`; modify `tests/make_fixtures.py`

**Interfaces:**
- Consumes: Task 1 types, `Reader`, `ModelStore.ensure`
- Produces: `Detection(kind: Literal["bubble", "bubble_text", "free_text"], box: Box, score: float)`; `BubbleDetector(store, size: Literal["large", "small"] = "large", providers=None).detect(image) -> list[Detection]`; `MangaOcr(store, providers=None).recognize(crops: list[np.ndarray]) -> list[tuple[str, float]]`; `pair_text_with_bubbles(detections) -> list[tuple[Box, Box]]`; `MangaReader(store, detector_size="large", providers=None)`

- [ ] **Step 1:** Add a 700x1000 white fixture: an ellipse outlined in black with `もう遅い` and `早く逃げろ` as two vertical columns at 40 px, read right to left.
- [ ] **Step 2: Write failing tests**

```python
def test_text_uses_containing_bubble_for_layout():
    # bubble (100,100,300,400), text (150,150,250,350): bubble inset by 10% per side
    assert pairs == [(Box(150, 150, 250, 350), Box(120, 130, 280, 370))]
def test_free_text_uses_its_own_box():
def test_duplicate_text_boxes_are_merged():       # overlap_ratio > 0.7 keeps the higher score
def test_two_texts_in_one_bubble_keep_their_own_boxes():  # otherwise the English overlaps
def test_recognize_nothing_returns_empty_list():
def test_vocabulary_tokens_have_no_line_endings():  # vocab.txt uses CRLF

@pytest.mark.models
def test_reads_vertical_fixture():
    text = "".join(b.source_text for b in reader.read(fixture))
    assert "もう遅い" in text and "逃げろ" in text
@pytest.mark.models
def test_blank_page_returns_no_blocks():
```

- [ ] **Step 3:** Run them. Expected: import errors.
- [ ] **Step 4:** Implement the detector: bilinear resize to 640x640 without padding, divide by 255, keep scores of at least 0.4, clamp boxes to the image.
- [ ] **Step 5:** Implement recognition: grayscale, back to three channels, 224x224 bilinear, scaled to [-1, 1]. Encode in batches of up to 8. Decode greedily from token 2 until token 3 or 128 tokens. Drop special tokens (ids 0-4) and `##`. Confidence is `exp(mean log-probability)`; use 0.0 when the token limit is hit.
- [ ] **Step 6:** Run the tests. Expected: all pass. If the fixture fails, compare against the original manga-ocr preprocessing before changing any threshold. Commit `feat: add manga reader`.

### Task 5: Translators

**Files:** Create `translators/{__init__,base,opus,lfm2}.py`, `tests/translators/test_opus.py`, `tests/translators/test_lfm2.py`; modify `pyproject.toml`

**Interfaces (produces):** `Translator(Protocol)` with `translate(texts: list[str]) -> list[str | None]` (same length and order; `None` means failed); `split_sentences(text: str) -> list[str]`; `OpusTranslator(store, device: Literal["cpu", "cuda"] = "cpu")`; `Lfm2Translator(store)`

- [ ] **Step 1: Write failing tests**

```python
def test_split_keeps_punctuation():
    assert split_sentences("もう遅い！逃げろ。早く") == ["もう遅い！", "逃げろ。", "早く"]
def test_split_keeps_repeated_marks_together():
    assert split_sentences("何！？本当？") == ["何！？", "本当？"]
def test_output_matches_input_order_and_length():  # fake engine, blocks of 1, 3 and 0 sentences
def test_empty_engine_output_becomes_none():

@pytest.mark.models
def test_opus_translates():
    assert "nice day" in opus.translate(["今日はいい天気ですね。"])[0].lower()
@pytest.mark.models
def test_lfm2_translates():
    assert "weather" in result or "nice" in result
```

- [ ] **Step 2:** Run them. Expected: import errors.
- [ ] **Step 3:** Implement OPUS: all sentences from all blocks in one `translate_batch`, `beam_size=2`, `max_decoding_length=256`, `intra_threads=6`, int8 on CPU. Join a block's sentences with spaces.
- [ ] **Step 4:** Add the optional dependency group `lfm2` with `llama-cpp-python==0.3.38`; run `uv sync --group lfm2` in the background, since it compiles. Implement with system prompt `Translate to English.`, `temperature=0.5`, `min_p=0.1`, `repeat_penalty=1.05`, `seed=0`, `max_tokens=256`, one text per call. Import `llama_cpp` only inside the class. If the build fails, report it to the user and continue with OPUS.
- [ ] **Step 5:** Run the tests. Expected: all pass. Commit `feat: add translators`.

### Task 6: Benchmark, then the user picks

**Files:** Create `benchmarks/run_benchmark.py`, `tests/test_benchmark.py`

**Interfaces:** Consumes every reader and translator. Reads `benchmarks/images/{screenshot,manga}/`; writes `benchmarks/results/report.md` and `benchmarks/results/<image>-boxes.png`.

- [ ] **Step 1: Write failing tests**

```python
def test_aborts_without_images():        # exit code 2, names the empty folder, writes no report
def test_aborts_when_only_one_type_has_images():
def test_aborts_when_models_are_missing():
def test_failed_candidate_is_reported_not_hidden():  # fake raising reader appears as "failed: ..."
```

- [ ] **Step 2:** Implement. Each candidate runs in its own process, one at a time so timings don't disturb each other: load time, one warm-up, then the median of 3 runs per image, and peak memory from `psutil`. Candidates: recognizers v4, v5, v6; detectors large and small; translators OPUS and LFM2. The report lists each image's recognized Japanese beside both translations. Print a running total and stop starting new candidates after 60 s unless `--full` is given; list any that did not run.
- [ ] **Step 3:** Run the tests. Expected: all pass. Commit `feat: add model benchmark`.
- [ ] **Step 4: Ask the user** to put 5-10 images in the two folders, then run `uv run --group lfm2 python benchmarks/run_benchmark.py`.
- [ ] **Step 5: Try the GPU** in a separate environment, since `onnxruntime-gpu` conflicts with `onnxruntime`. Set `LD_LIBRARY_PATH=/run/host/run/opengl-driver/lib` for that process only. Require `CUDAExecutionProvider` in `session.get_providers()`; ONNX Runtime can fall back to CPU without failing. If it doesn't load, record "GPU not available in the container" and continue on CPU.
- [ ] **Step 6: Stop. The user picks** the recognizer, detector, translator, and CPU or GPU. Record the choice and measured times in the spec under "Benchmark result", and set the constructor defaults to match. If they pick LFM2, move it to the main dependencies. If they pick GPU, add a `gpu` extra and a test that a failed GPU setup falls back to CPU and reports it.

### Task 7: Overlay renderer

**Files:** Create `src/image_translator/overlay.py`, `tests/test_overlay.py`

**Interfaces (produces):**
- `sample_background(image, box: Box) -> tuple[int, int, int]`: median color of the 3 px ring around the box
- `FittedText(text: str, box: Box, font_px: int, elided: bool)`; `fit_text(text, box, image_width, image_height) -> FittedText`
- `render_overlay(image: np.ndarray, blocks: list[TextBlock]) -> np.ndarray`: a new array; draws only `TRANSLATED` blocks

- [ ] **Step 1: Write failing tests** (Qt offscreen):

```python
def test_input_image_is_not_modified():
def test_background_ignores_text_color():        # black text on a yellow box gives yellow
def test_background_at_image_corner():           # ring clipped by the edge still works
def test_only_translated_blocks_change_pixels(): # LOW_CONFIDENCE, FAILED, NOT_JAPANESE unchanged
def test_text_color_contrasts():                 # white text on navy, black on white
def test_short_text_is_not_elided():
def test_font_shrinks_before_box_grows():
def test_long_word_wraps_inside_narrow_box():    # "Congratulations" in 40x200: no ink outside box
def test_overlong_text_is_elided_at_minimum_size():
    assert fitted.elided and fitted.font_px == 10 and fitted.text.endswith("…")
def test_grown_box_stays_inside_image():
```

- [ ] **Step 2:** Run them. Expected: import errors.
- [ ] **Step 3:** Implement. Binary search font sizes from 48 down to 10 px using `QFontMetricsF` with word wrap; allow breaks inside a word only when it is wider than the box. If 10 px doesn't fit, grow the box around its center up to 1.5x per side, clamped to the image, then elide. Font family `Noto Sans`. Paint on a `QImage` with a clip rectangle, copying the pixels in and out so no buffer is shared.
- [ ] **Step 4:** Run the tests. Expected: all pass. Commit `feat: add overlay renderer`.

### Task 8: Pipeline and command line

**Files:** Create `src/image_translator/{pipeline,cli}.py`, `tests/test_pipeline.py`, `tests/test_cli.py`

**Interfaces (produces):**
- `PipelineResult(blocks: list[TextBlock], elapsed_seconds: float)` with `translated_count` and `skipped_count` (`LOW_CONFIDENCE` + `FAILED`)
- `Pipeline(readers: Mapping[ImageType, Callable[[], Reader]], translator: Callable[[], Translator])`; factories are called once, on first use
- `Pipeline.run(image, image_type, is_cancelled: Callable[[], bool] = lambda: False) -> PipelineResult`; `PipelineCancelled(Exception)`
- `create_default_pipeline(store) -> Pipeline`
- `python -m image_translator.cli --type {screenshot,manga} INPUT OUTPUT`

- [ ] **Step 1: Write failing tests** with fake readers and translators:

```python
def test_low_confidence_blocks_are_not_translated():      # 0.59 is, 0.60 is not, LOW_CONFIDENCE
@pytest.mark.parametrize("text", ["HP 120", "OK", "!?", "12:30"])
def test_text_without_japanese_is_left_alone(text):       # NOT_JAPANESE
def test_failed_translation_marks_only_that_block():
def test_translator_exception_marks_blocks_failed():
def test_no_text_returns_empty_result():                  # translator is not called
def test_models_load_once_across_runs():
def test_cancelled_run_stops_before_translation():
def test_cli_refuses_to_overwrite_input():                # also through a symlink
def test_cli_writes_png_at_original_size():
```

- [ ] **Step 2:** Run them. Expected: import errors.
- [ ] **Step 3:** Implement. Japanese means at least one hiragana, katakana or kanji character. Reader exceptions propagate. Check `is_cancelled` between stages. The CLI defaults `QT_QPA_PLATFORM` to `offscreen` and prints counts and time, never the recognized text.
- [ ] **Step 4:** Add a `models` test that runs both fixtures end to end with sockets blocked, after models are downloaded. It proves the no-network rule.
- [ ] **Step 5:** Run the full suite. Expected: all pass. Commit `feat: add translation pipeline and CLI`.
- [ ] **Step 6: The user checks** translated PNGs from two of their own images per type. Tune the grouping, confidence and layout constants from their feedback, adding a test for each change.

### Task 9: Background worker

**Files:** Create `src/image_translator/ui/{__init__,worker}.py`, `tests/ui/test_worker.py`

**Interfaces (produces):** `TranslationWorker(pipeline_factory: Callable[[], Pipeline])` with `submit(image, image_type) -> int` (job id), `shutdown()`, and signals `finished(int, object, object)` (job id, `PipelineResult`, rendered array), `failed(int, str)`, `progress(str)`. Only the newest job emits `finished` or `failed`.

- [ ] **Step 1: Write failing tests** with `qtbot` and fakes controlled by `threading.Event`:

```python
def test_result_arrives_with_its_job_id():
def test_newer_job_discards_older_result():
def test_error_message_is_reported_and_next_job_works():
def test_submit_returns_while_pipeline_is_blocked():
def test_shutdown_while_running_does_not_hang():   # returns within 5 s
```

- [ ] **Step 2:** Run them, then implement with one `QThread`. The pipeline is created and used only on that thread. Unexpected exceptions are logged with a traceback and shown as a short message.
- [ ] **Step 3:** Run the tests 5 times in a row to catch timing faults. Expected: all pass. Commit `feat: add translation worker`.

### Task 10: Synchronized image panes

**Files:** Create `src/image_translator/ui/image_pane.py`, `tests/ui/test_image_pane.py`

**Interfaces (produces):** `ImagePane(QGraphicsView)` with `set_image(image: np.ndarray | None)`, `set_blocks(blocks: list[TextBlock])`, `fit()`, `zoom_by(factor: float)` and signal `view_changed`; `link_panes(first: ImagePane, second: ImagePane) -> None`

- [ ] **Step 1: Write failing tests**

```python
def test_linked_panes_share_zoom_and_scroll():     # both directions, no endless signal loop
def test_zoom_is_limited():                        # 0.1x to 20x
def test_hover_shows_source_text_literally():      # "<b>x</b>" tooltip renders as those characters
def test_elided_translation_is_in_hover_text():
def test_only_low_confidence_and_failed_are_outlined():
def test_new_image_clears_old_blocks():
```

- [ ] **Step 2:** Run them, then implement. Tooltips detect rich text automatically, so escape the text and preserve line breaks. Tooltip content is the Japanese, then the full English. The wheel zooms at the cursor; dragging pans.
- [ ] **Step 3:** Run the tests. Expected: all pass. Commit `feat: add synchronized image panes`.

### Task 11: Main window

**Files:** Create `src/image_translator/ui/main_window.py`, `src/image_translator/app.py`, `tests/ui/test_main_window.py`

**Interfaces:**
- Consumes: `TranslationWorker`, `ImagePane`, `link_panes`, `load_image_file`
- Produces: `MainWindow(worker)` with `load_path(path: Path)` and `load_array(image: np.ndarray, source_path: Path | None)`; `app.main() -> int`

- [ ] **Step 1: Write failing tests** with a fake worker:

```python
def test_input_is_disabled_until_type_and_language_are_chosen():  # neither is preselected
def test_japanese_is_the_only_language():
def test_original_appears_before_translation_finishes():
def test_toggle_hides_and_restores_original():     # label: "Show translated only" / "Show side by side"
def test_changing_type_processes_image_again():
def test_status_shows_blocks_time_and_skipped():
    assert status == "Done: 14 blocks, 1.2 s, 2 skipped"
def test_no_text_message_shows_original_unchanged():
    assert status == "No Japanese text found"
def test_load_error_keeps_current_image():
def test_closing_window_shuts_down_worker():
```

- [ ] **Step 2:** Run them, then implement the layout from the design: selectors on top, panes in a splitter, toggle and status at the bottom. Model downloads show their name and percentage in the status bar.
- [ ] **Step 3:** Run the tests. Expected: all pass. Commit `feat: add main window`.
- [ ] **Step 4: The user runs** `uv run image-translator` and checks the panes, zoom, toggle, hover and outlines. If Qt reports a missing platform plugin, collect the message; the X11 plugin's libraries are not installed.

### Task 12: Paste, drag, save

**Files:** Modify `ui/main_window.py`; create `src/image_translator/export.py`, `tests/test_export.py`, `tests/ui/test_input.py`

**Interfaces (produces):** `save_png(image: np.ndarray, target: Path, source: Path | None) -> None`, raising `ExportError`; `suggested_name(source: Path | None) -> str`

- [ ] **Step 1: Write failing tests**

```python
def test_paste_accepts_image_and_copied_file():
def test_paste_without_image_shows_message():      # "Clipboard has no image"
def test_drop_local_file_loads_it():
def test_drop_web_link_is_not_fetched():           # message, and no socket is opened
def test_drop_with_pixels_and_link_uses_pixels():
def test_input_is_ignored_until_selectors_are_set(): # paste and drop
def test_pasted_image_over_limit_is_rejected():
def test_save_refuses_source_file():               # same path, symlink, hard link
def test_failed_save_keeps_existing_file():        # atomic replace
def test_saved_png_has_no_outlines_and_original_size():
def test_suggested_name():
    assert suggested_name(Path("a/page.jpg")) == "page_translated.png"
    assert suggested_name(None) == "translated.png"
def test_save_is_disabled_without_result():
```

- [ ] **Step 2:** Run them, then implement. Make the CLI use `save_png` too. Drops of several files load the first and say so.
- [ ] **Step 3:** Run the full suite. Expected: all pass. Commit `feat: add paste, drag and save`.
- [ ] **Step 4: The user checks** paste, drag from the file manager, drag from a browser, and save.

### Task 13: README and final check

**Files:** Create `README.md`

- [ ] **Step 1:** Document setup, model download size, usage, known limits, and every model's source and license, including LFM 1.0's commercial limit at $10M annual revenue if LFM2 was chosen.
- [ ] **Step 2:** Run these at the same time. Expected: all pass with nothing skipped.

```bash
uv run ruff check
uv run pytest -m "not models" --basetemp=.pytest_tmp_unit
uv run pytest -m models --basetemp=.pytest_tmp_models
```

- [ ] **Step 3:** Run the `spec-reviewer` subagent against the spec and this plan. Fix blocking gaps. Commit `docs: add README`.

---

# Amendment 1 (2026-12-28)

Implements Amendment 1 of the spec. Where it differs from the tasks above, this section wins.

**Constraint changes**
- "Images and recognized text never reach a log" stays, and now also covers translations and exception messages.
- `llama-cpp-python==0.3.38` moves from the `lfm2` group to the main dependencies.
- Task 6 step 6 no longer blocks: defaults are provisional, and the user changes them after comparing in the app.

**Verified for this amendment:** loading `/run/host/run/opengl-driver/lib/libcuda.so.1` with `ctypes` and then calling `onnxruntime.preload_dlls()` gives a working CUDA session without `LD_LIBRARY_PATH` (0.11 s against 0.86 s on the fixture). Without the driver, ONNX Runtime falls back to the CPU and only prints an error.

| Branch | Tasks |
| --- | --- |
| `feat/translated-image` | 7, 8 (extended), 8A |
| `feat/desktop-window` | 9, 10, 11 (extended), 11A |
| `feat/input-and-export` | 12, 13 |

### Task 8 changes: options, logging and small renderer fixes

**Files, added:** `src/image_translator/options.py`, `src/image_translator/log.py`, `tests/test_options.py`, `tests/test_log.py`; modify `overlay.py`

**Interfaces (replacing Task 8's `Pipeline` constructor and `run`):**
- `ReaderModel(StrEnum)`: `V4`, `V4_FAST`, `V5`, `V6`, `MANGA_LARGE`, `MANGA_SMALL`; `TranslatorModel(StrEnum)`: `OPUS`, `LFM2`; `Device(StrEnum)`: `CPU`, `GPU`
- `READERS_BY_TYPE: dict[ImageType, tuple[ReaderModel, ...]]`, default first; every member has a `label`
- `PipelineOptions(image_type, reader, translator=OPUS, device=CPU)`, frozen; raises `ValueError` when the reader doesn't belong to the image type
- `Pipeline(create_reader: Callable[[ReaderModel, Device], Reader], create_translator: Callable[[TranslatorModel], Translator])`
- `Pipeline.run(image, options, is_cancelled=...) -> PipelineResult`
- `log.py`: `get_logger(name) -> logging.Logger` under `image_translator`; `describe_error(error: BaseException) -> str`, giving the exception type and the file:line of each frame but never the message; `ModelError` and `ImageLoadError` messages are safe and are included

**Extra tests**

```python
def test_changing_translator_reuses_the_reading():      # reader called once for two runs
def test_changing_image_or_reader_reads_again():        # same-size different image too
def test_only_current_models_stay_loaded():             # old reader is released before the new one loads
def test_failed_load_does_not_poison_the_next_run():
def test_every_stage_is_logged_with_its_time():
def test_log_never_contains_text():                     # source, translation, and a fake error quoting both
def test_describe_error_omits_the_message():
def test_options_reject_a_reader_of_the_other_type():
def test_text_color_has_the_higher_contrast():          # gray 150 gives black, navy gives white
def test_broken_word_uses_the_largest_size_that_fits():
```

- CLI: `--reader`, `--translator`, `--device {cpu,gpu}`, `--verbose`. The log goes to stderr.
- Renderer: choose black or white by higher contrast ratio; search font sizes with broken words too, before growing the box; sample the background from a crop instead of a full-size mask.
- **User check:** render both of the user's screenshots with every screenshot reader and translator into `benchmarks/results/rendered/`, for the user to compare before the window exists.

### Task 8A: GPU option

**Files:** Create `src/image_translator/gpu.py`, `tests/test_gpu.py`; modify `pyproject.toml`, `readers/onnx_session.py`, `readers/screenshot.py`, `readers/manga.py`, `pipeline.py`

**Interfaces (produces):** `prepare_gpu() -> str | None`, returning `None` when CUDA is ready, else the reason in plain words; `PipelineResult.device: Device` and `PipelineResult.device_note: str`

- `onnxruntime` and `onnxruntime-gpu[cuda,cudnn]==1.32.0` can't be installed together. Move them to conflicting dependency groups `cpu` (default) and `gpu`. The GPU environment is separate, chosen with `UV_PROJECT_ENVIRONMENT=.venv-gpu`, so the CPU one is never changed. (Replaced on 2026-12-29: `onnxruntime-gpu` is now a normal dependency in one environment; see Amendment 1 of the spec.)
- Look for the driver in the normal library path first, then in `/run/host/run/opengl-driver/lib` and `/run/opengl-driver/lib`.
- After loading a reader for the GPU, check every session's active providers. If CUDA isn't active, or a run fails on the GPU, read on the CPU and fill in `device_note`.

```python
def test_cpu_only_package_gives_a_reason():
def test_missing_driver_gives_a_reason():
def test_silent_cpu_fallback_is_detected_and_noted():
def test_gpu_failure_while_reading_falls_back_to_cpu():   # for example out of memory
def test_cpu_never_touches_the_gpu_code():
```

- Verify for real with both fixtures in the GPU environment.

### Task 9 change

`TranslationWorker.submit(image, options: PipelineOptions) -> int`.

### Task 11 changes: dropdowns

- Reader options follow the image type, and each type remembers its last choice. Selecting the type fills in the default reader.
- Changing Reader, Translator or Device with an image loaded processes it again. A GPU fallback appears in the status bar.

```python
def test_reader_options_follow_the_image_type():
def test_each_type_remembers_its_reader():
def test_changing_any_choice_processes_image_again():
def test_cpu_is_the_default_and_marked_recommended():
def test_gpu_fallback_reason_is_shown():
```

### Task 11A: Log panel

**Files:** Create `src/image_translator/ui/log_panel.py`, `tests/ui/test_log_panel.py`; modify `ui/main_window.py`

**Interfaces (produces):** `LogPanel(QDockWidget)` with `attach(logger: logging.Logger)` and `detach()`

```python
def test_records_from_the_worker_thread_appear():         # delivered through a signal
def test_only_the_last_5000_lines_are_kept():
def test_markup_in_a_record_is_shown_literally():
def test_copy_and_clear():
def test_panel_starts_hidden_and_show_log_toggles_it():
def test_closing_detaches_the_handler():
def test_no_log_file_is_written():
```
