# Image Translator: design

Status: approved 2026-12-28; next step is the implementation plan. Items marked (call) are the author's proposals.

## Intent

Read Japanese text in game screenshots and manga pages by loading an image and
seeing an English version of it beside the original. Assumed to be a personal,
single-user tool (call).

## Goals

- Choose image type (Screenshot or Manga) and source language before loading.
- OCR, translate, and draw English over the original text.
- Show original and translated side by side, with a translated-only toggle.
- As fast as possible, using pretrained models as libraries.

## Non-goals for the first version (call)

Live screen capture, batch or chapter translation, editing translations,
reconstructing artwork behind text, source languages other than Japanese,
installers and auto-update.

## Anti-goals

- Training, fine-tuning, or prompt engineering.
- Sending images or text to an online service.
- Silently covering text with a guess when OCR failed.

## Constraints

- Development machine: i5-11260H (12 threads), 15 GB RAM, RTX 3050 Ti Mobile,
  Ubuntu distrobox on a NixOS host. The app runs in the container.
- CUDA inside the container is unverified. The app must work on CPU alone.
- Practical Japanese OCR and translation use neural networks. "No AI modeling"
  is met by using fixed pretrained models, not by avoiding them.

## Approaches

| Approach | Trade-off | Outcome |
| --- | --- | --- |
| Python with a browser UI | Least work, but not a native window | Rejected: native UI wanted |
| **Python with PySide6** | One process, images stay in memory; less styling freedom than CSS | **Chosen by the user** |
| Python sidecar with Tauri or Electron | HTML/CSS UI, but two processes and a localhost API | Rejected: too much for this UI |
| pywebview | One Python app with HTML UI; needs a system webview | Rejected |
| C# with Avalonia | Native, but more hand-written model code | Rejected |
| Koharu (existing app) | No build; full manga editor, no screenshot mode found | Rejected |

## User-visible behavior

1. Type and language are selected first. Open, drag-and-drop, and paste stay
   disabled until both are set. Japanese is the only language listed.
2. Loading an image starts translation. The original appears immediately and
   the window stays responsive while work runs in the background.
3. Both panes share zoom and pan. "Show translated only" hides the original;
   pressing it again restores it.
4. Hovering over a translated block shows the recognized Japanese.
5. Blocks with low OCR confidence, or that fail to translate, keep their
   original pixels and get an on-screen outline. Outlines are not exported.
6. The status bar shows the block count, elapsed time, and skipped blocks.
7. Save exports the translated image as PNG at the original resolution. It
   never overwrites the source image.
8. Changing the type with an image loaded processes that image again.
9. Loading another image while one is processing discards the older result.
10. An image with no detected text says so and shows the original unchanged.

## Pipeline

    load ─► detect + recognize (per type) ─► group ─► translate ─► fill ─► draw

| Stage | Screenshot | Manga |
| --- | --- | --- |
| Detection | RapidOCR text lines | comic-text-and-bubble-detector (ONNX) |
| Recognition | RapidOCR, Japanese-capable model | manga-ocr ONNX, one crop per block |
| Grouping | Merge nearby lines into paragraphs | One block per bubble or text region |
| Direction | Mostly horizontal | Vertical and horizontal |

Shared stages:

- **Translate:** all blocks of an image go to the translator in one batch.
- **Fill:** cover the text region with the color sampled around it. Text over
  artwork will show a visible patch; this is an accepted limit.
- **Draw:** Qt wraps and centers English inside the block, shrinking the font
  down to a readable minimum. If it still does not fit, the box may grow within
  the image; any remainder is elided and the full text is in the hover text.

## Components

| Component | Responsibility |
| --- | --- |
| `TextBlock` | Region, source text, confidence, translation, status |
| Reader interface | Image to list of `TextBlock`; one implementation per type |
| Translator interface | List of Japanese strings to list of English strings |
| Overlay renderer | Image and blocks to translated image; used by view and export |
| Model store | Download, verify, locate, and load models once |
| Pipeline worker | Runs stages off the UI thread, reports progress and errors |
| Main window | Selectors, panes, toggle, status, save |

Readers and the translator do not depend on Qt, so they can be tested alone.

## Step 0: benchmark

Before any UI work, measure 5-10 of the user's own images, covering both types.
The user judges translation quality; the script reports load time, time per
stage, and memory. It aborts if no images or models are present.

- Translators: OPUS-MT ja-en (CC BY 4.0) and LFM2-350M-ENJP-MT (LFM 1.0
  license). Terms are checked before either is adopted.
- Screenshot OCR: RapidOCR's PP-OCRv4 Japanese model against PP-OCRv5.
- Hardware: CPU against CUDA, if CUDA works in the container.

The user picks from the results. That sets the speed target for later steps;
no target is claimed before measurement.

## Errors and safety

- Images are untrusted: decode by content, not extension, and reject files over
  50 MB or 50 megapixels (call).
- Models come from fixed sources at pinned revisions and are checked against a
  SHA-256 before loading. A failed or partial download is never loaded.
- After models are downloaded the app makes no network requests.
- If GPU setup fails, fall back to CPU and say so in the status bar.
- Recognized text is displayed as plain text, never as rich text or markup.
- Access control does not apply: one local user, no accounts, no server, no
  privileged operations.

## Increments and acceptance checks

| # | Increment | Proven by |
| --- | --- | --- |
| 0 | Benchmark | Results table on the user's images; user picks models |
| 1 | Screenshot pipeline, no UI | Tests on fixtures; translated PNG reviewed by user |
| 2 | Manga pipeline, no UI | Tests with vertical text; translated PNG reviewed by user |
| 3 | Desktop window | UI logic tests; user checks panes, toggle, and hover |
| 4 | Paste, drag, save, error states | Tests for bad, huge, and empty images; user check |

All visual checks are done by the user.

## Left to the builder

Python version and packaging tool, grouping thresholds, confidence cutoff,
font choice, and module layout, within the project conventions.

## Amendment 1 (2026-12-28): choices in the app, GPU option, log panel

Where this differs from the text above, this section wins.

**Why:** results can't be judged from a text report. The user compares them on the image, so
the choices stay available in the app instead of being fixed after the benchmark.

- **Model choices.** The window has dropdowns for Reader, Translator and Device. Changing one
  processes the current image again. Changing only the translator reuses the text already read.

  | Dropdown | Options | Default |
  | --- | --- | --- |
  | Reader, Screenshot | PP-OCRv4, PP-OCRv4 fast (1280 px), PP-OCRv5, PP-OCRv6 | PP-OCRv4, provisional |
  | Reader, Manga | Large detector, Small detector | Large, provisional |
  | Translator | OPUS-MT (fast), LFM2 (slower) | OPUS-MT, provisional |
  | Device | CPU (recommended), GPU | CPU |

  **Defaults since 2026-12-29** (these replace the table's where they differ): PP-OCRv6 reads
  screenshots and LFM2 translates, each listed first; the translators are labelled "LFM2
  (recommended)" and "OPUS-MT (faster, for short text)". Reason: the user compared the choices
  on their own screenshots, kept PP-OCRv6, and found that OPUS-MT broke down on images with a
  lot of text. The device and manga defaults are unchanged.

- **Memory.** Only the selected reader and translator stay loaded. Measured load times are
  0.1-0.3 s for the screenshot readers and translators, and 1.4 s for the manga reader.
- **GPU.** It speeds up reading only. Both translators stay on the CPU: OPUS-MT needs other CUDA
  libraries and takes 0.14 s per image, and LFM2 is a CPU build. The GPU packages take about
  2.4 GB and are a separate, optional install. If GPU is chosen and can't be used, the app reads
  on the CPU and says why.

  **One environment since 2026-12-29** (replaces "separate, optional install"): the GPU package
  of ONNX Runtime, with its CUDA libraries, is a normal dependency, so `uv run image-translator`
  is the only start command and choosing GPU needs no extra flags. The cost is about 2.5 GB more
  disk on every install, also where no NVIDIA GPU exists. The package includes the CPU provider;
  with CPU selected no CUDA library is loaded, and import and CPU read times did not change.
- **Saving since 2026-12-29** (replaces item 7 where they differ): "Save" (Ctrl+S) writes at
  once, without a dialog, to the original's folder as `<name>_translated.png`, or
  `<name>_translated (2).png` and so on when the name is taken. It never replaces a file and never
  asks. A pasted image or dropped pixels without a file open the dialog instead. "Save as…"
  (Ctrl+Shift+S) always opens the dialog. A long name is shortened to fit the file system. The
  source is never overwritten, also after it was renamed. Reason: the user asked for one-click
  saving under the original's name.
- **Log panel.** A panel in the window, hidden until "Show log" is pressed, lists every step:
  image size and format, models and load times, device in use, blocks found with position,
  confidence and status, translation time, drawing details, and errors. Blocks appear by number.
  - Recognized and translated text never appears in the log, including through error messages.
  - The log is kept in memory only (the last 5000 lines). Copy and Clear buttons; no log file.
- The command line gets the same choices, and `--verbose` prints the same log.
