# GTK Version Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a GTK 4 / libadwaita window with every feature of the Qt one, and release both as AppImages in 1.0.0.

**Architecture:** Everything except the widgets moves into modules without a toolkit: a Pillow text painter, a job queue, and a presenter (Model-View-Presenter) that holds the choices, messages and saving rules. Each window is a view that draws what the presenter says and reports what the user did. Each package contains one view.

**Tech Stack:** Python 3.14, Pillow 13.0.0, PySide6 6.12.1, PyGObject 3.58.2 with GTK 4.14 and libadwaita 1.5, PyInstaller 6.22.3, GitHub Actions.

**Spec:** `docs/superpowers/specs/2027-01-02-gtk-version-design.md`

## Global Constraints

- Only `src/image_translator/ui/qt/` imports `PySide6`; only `src/image_translator/ui/gtk/` imports `gi`.
- GTK code uses nothing newer than GTK 4.14 and libadwaita 1.5. So no `Adw.ToggleGroup` (1.7). Local GTK is 4.22, so only CI on Ubuntu 24.04 proves this.
- `uv run image-translator` stays the one command for the Qt version, GPU included. GTK: `uv run --group gtk image-translator-gtk`.
- Existing tests move with their code. Setup and imports may change; assertions may not, except where a task names the change.
- Pasted and dropped data: encoded bytes only, at most `MAX_FILE_BYTES` (50 MB), decoded by `load_image_bytes`. GTK never decodes. Web links are not opened. Names are never read as markup.
- Logs never contain image text or file names.
- Packages: CPU only, no NVIDIA file, no AVX-512, one toolkit. glibc: Qt at most 2.35, GTK at most 2.39.
- Actions stay pinned to the commit hashes already in the workflows.
- Each push, PR, merge and tag needs the author's approval. The author does all visual checks and runs the AppImages.
- 4-space indent, one-line docstring on every function and class, ruff line length 100.

Test command, called **the unit tests** below:
`uv run pytest -n 4 -m "not models and not gpu" --basetemp=.pytest_tmp_unit` (657 passed on 2027-01-02).

Fonts, downloaded and hashed on 2027-01-02:

| File | Source | SHA-256 |
|---|---|---|
| `NotoSans-Regular.ttf` (hinted) | notofonts/latin-greek-cyrillic, `NotoSans-v2.015` | `478c558ea716033cd60c03438f628dfa75694dcf6b5f6d505a2f05fd2b4f3823` |
| `NotoSansSymbols2-Regular.ttf` (hinted) | notofonts/symbols, `NotoSansSymbols2-v2.008` | `c4a0a80f0041ce4be81e2478faad22776d23edb98ae3f0d19bd37044820ecf9d` |
| `NotoSansJP-Regular.otf` | notofonts/noto-cjk, tag `Sans2.004`, `Sans/SubsetOTF/JP/` | `dff723ba59d57d136764a04b9b2d03205544f7cd785a711442d6d2d085ac5073` |

Together 5.8 MB. Checked: ♥ and ★ are in Symbols2 and JP, ♪ only in JP, ❤ only in Symbols2, emoji such as 😀 in none.

## Review Focus

1. **Pasting from a program that never finishes sending:** the window stays usable, and after 10 seconds says that nothing arrived. Task 9.
2. **Opening another image while a slow paste is still arriving:** the newer action wins; the late paste is dropped. Task 9.
3. **Changing a choice, or dropping a new image, while the save dialog is open:** the file holds the translation that was shown when Save was pressed. Task 5.
4. **A very tall page, such as 1,000 × 20,000 pixels:** it is shown whole and can be zoomed, although it exceeds many graphics cards' texture limit. Task 8.
5. **English with characters that no bundled font has, such as emoji:** a placeholder box is drawn and the rest of the sentence is normal. Task 1.

## File Structure

| File | Responsibility |
|---|---|
| `src/image_translator/fonts/` | The three fonts and their license texts |
| `src/image_translator/text_font.py` | Font choice per character, widths, line metrics, drawing one line |
| `src/image_translator/overlay.py` | Fitting and covering, as today, on Pillow |
| `src/image_translator/job_queue.py` | Background thread, newest job wins |
| `src/image_translator/download_progress.py` | Throttled download messages |
| `src/image_translator/start_up.py` | Arguments and `--check` handling shared by both versions |
| `src/image_translator/self_check.py` | The five steps; the window step is passed in |
| `src/image_translator/ui/presenter.py` | Choices, readiness, messages, loading and saving rules |
| `src/image_translator/ui/image_input.py` | What was pasted or dropped, without a toolkit |
| `src/image_translator/ui/log_lines.py` | Logging handler that formats lines for a log view |
| `src/image_translator/ui/block_info.py` | Hover text and which blocks get an outline |
| `src/image_translator/ui/qt/` | `app.py`, `main_window.py`, `image_pane.py`, `log_panel.py`, `mime_input.py` |
| `src/image_translator/ui/gtk/` | `app.py`, `main_window.py`, `image_pane.py`, `viewport.py`, `log_view.py`, `transfer_input.py` |
| `tests/ui/features/` | One feature test set, run against either window through a driver |
| `tests/ui/qt/`, `tests/ui/gtk/` | Tests of one toolkit's widgets |

`app.py` and `ui/worker.py` are deleted once their contents have moved.

---

## PR 1: shared text painter — branch `feat/pillow-painter`

Branches from `docs/gtk-version-design`, so that the design and this plan are merged with it.

### Task 1: Fonts and text measurement

**Files:** Create `src/image_translator/fonts/` (three fonts, `OFL-NotoSans.txt`, `OFL-NotoSansSymbols2.txt`, `OFL-NotoSansJP.txt`), `src/image_translator/text_font.py`; modify `pyproject.toml`; test `tests/test_text_font.py`.

**Interfaces — produces:**
- `class TextFont(size: int)` with `ascent: int`, `line_height: int` (ascent + descent of Noto Sans), `width(text: str) -> float`, `draw(canvas: ImageDraw.ImageDraw, position: tuple[float, float], text: str, color: Color) -> None`; position is the left end of the baseline.
- `text_font(size: int) -> TextFont`, cached. `font_file_for(character: str) -> str`, cached.

Decisions:
- Order: Noto Sans, Symbols2, JP. A character in none uses Noto Sans, whose missing-glyph box is the placeholder. Zero-width characters (Unicode category `Cf`, and U+FE00 to U+FE0F) are left out.
- Pillow cannot list a font's characters. A character counts as missing when its mask at 40 px equals that of U+10FFFE.
- `ImageFont.Layout.BASIC`, not Raqm. Pillow loads Raqm's FriBidi from the system and silently changes layout without it, which would break "the same image from both versions". The cost is no kerning.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize(("character", "file"), [
    ("A", "NotoSans-Regular.ttf"), ("…", "NotoSans-Regular.ttf"), (" ", "NotoSans-Regular.ttf"),
    ("♥", "NotoSansSymbols2-Regular.ttf"), ("★", "NotoSansSymbols2-Regular.ttf"),
    ("♪", "NotoSansJP-Regular.otf"), ("あ", "NotoSansJP-Regular.otf"), ("😀", "NotoSans-Regular.ttf"),
])
def test_character_comes_from_the_first_font_that_has_it(character, file):
    assert font_file_for(character) == file

def test_width_of_mixed_text_is_the_sum_of_its_parts():
    font = text_font(20)
    assert font.width("Hi♪") == pytest.approx(font.width("Hi") + font.width("♪"))

def test_invisible_characters_take_no_space():
    assert text_font(20).width("❤\ufe0f\u200b") == text_font(20).width("❤")

def test_emoji_leaves_a_placeholder_and_the_rest_of_the_text():
    assert ink("Hi 😀") != ink("Hi ")          # ink(): drawn pixels as bytes
    assert text_font(20).width("Hi 😀 there") > text_font(20).width("Hi  there")

def test_font_files_are_the_reviewed_ones():
    # SHA-256 of each file equals the table in this plan
```

- [ ] **Step 2:** `uv run pytest tests/test_text_font.py` → FAIL, no module `text_font`.
- [ ] **Step 3:** Download the fonts, compare the hashes, add the license texts (`OFL.txt` of each release archive; `LICENSE` at the root of noto-cjk `Sans2.004`), and add `src/image_translator/fonts/OFL-*.txt` to `license-files`.
- [ ] **Step 4:** Implement `text_font.py`. Files are found with `Path(__file__).with_name("fonts")`.
- [ ] **Step 5:** Same command → PASS. `uv build --wheel -o build/wheel-check` and `unzip -l` list all six files.
- [ ] **Step 6:** Commit `feat: bundle Noto fonts and measure text with Pillow`.

### Task 2: Paint the overlay with Pillow

**Files:** Modify `src/image_translator/overlay.py`, `cli.py`, `self_check.py`, `ui/image_pane.py`; tests `tests/test_overlay.py`, `tests/test_cli.py`, `tests/ui/test_image_pane.py`.

**Interfaces:** Consumes `text_font(size)`. Keeps `fit_text`, `render_overlay`, `FittedText`, `RenderedOverlay`, `sample_background` unchanged. `_text_color(background: Color) -> Color`. `to_canvas` moves to `ui/image_pane.py` as `_to_qimage(image: np.ndarray) -> QImage`.

Decisions: `_wrap_lines`, `_split_word`, `_text_height` and `_fits` take a `TextFont` in place of `QFontMetricsF`. Translations are normalized to NFC first. Text is drawn on a copy of its box's pixels, which is then pasted back; that is the clipping.

- [ ] **Step 1:** In `tests/test_overlay.py` drop every `qapp`, compare `_text_color(...)` with the tuple directly, and delete `test_missing_gui_application_is_reported`, whose condition no longer exists. Add:

```python
def test_drawing_needs_no_toolkit():
    # subprocess: import image_translator.cli, render one block; then
    assert not {"PySide6", "gi"} & set(sys.modules)

def test_text_never_leaves_its_box():
    box = Box(20, 20, 32, 28)   # smaller than one line
    assert outside_unchanged(image, drawn_image(image, [block(box, "Wide")]), box)
```

- [ ] **Step 2:** `uv run pytest tests/test_overlay.py` → FAIL.
- [ ] **Step 3:** Implement. Remove the `QGuiApplication` from `cli.py` and its `QT_QPA_PLATFORM` line.
- [ ] **Step 4:** The unit tests → PASS; then `uv run pytest -m models --basetemp=.pytest_tmp_models` → PASS.
- [ ] **Step 5:** Compare speed: time `render_overlay` on both sample images before and after; the result goes into the PR. More than twice as slow is a problem to report.
- [ ] **Step 6:** Commit `feat: draw translations with Pillow instead of Qt`.
- [ ] **Author checks:** the Qt app with one screenshot and one manga page of their own.

---

## PR 2: shared job queue and window state — branch `refactor/shared-window-logic`

### Task 3: Move the Qt window, and enforce the import rule

**Files:** Move `ui/{main_window,image_pane,log_panel}.py` to `ui/qt/`, `ui/image_input.py` to `ui/qt/mime_input.py`, and their tests to `tests/ui/qt/`. Create `tests/test_imports.py`.

- [ ] **Step 1:** Write `test_toolkits_stay_in_their_folders`: parse every file under `src/image_translator` with `ast`, including imports inside functions, and collect the files that import `PySide6` outside `ui/qt/` or `gi` outside `ui/gtk/`. Until Task 6 the expected set is exactly `{"app.py", "self_check.py", "ui/worker.py"}`; afterwards it is empty.
- [ ] **Step 2:** Move with `git mv`, fix imports. The unit tests → PASS, same count plus one.
- [ ] **Step 3:** Commit `refactor: move the Qt window to its own folder`.

### Task 4: Job queue and download progress without Qt

**Files:** Create `job_queue.py`, `download_progress.py`; delete `ui/worker.py`; modify `ui/qt/main_window.py`, `app.py`, `self_check.py`. Move `tests/ui/test_worker.py` to `tests/test_job_queue.py`, and the two download tests to `tests/test_download_progress.py`.

**Interfaces — produces:**

```python
type Dispatch = Callable[[Callable[[], None]], None]   # runs a call later on the window's thread

class JobQueue:
    def __init__(self, pipeline_factory: Callable[[], Pipeline], dispatch: Dispatch,
                 shutdown_timeout_seconds: float = 5.0) -> None
    on_result: Callable[[int, PipelineResult, RenderedOverlay], None]
    on_failure: Callable[[int, str], None]
    on_progress: Callable[[str], None]
    def submit(self, image: np.ndarray, options: PipelineOptions) -> int
    def shutdown(self) -> bool

class DownloadProgress:
    def __init__(self, report: Callable[[str], None], clock: Callable[[], float] = time.monotonic)
    def __call__(self, name: str, done: int, total: int) -> None
```

`ui/qt/dispatch.py`: `class QtDispatch(QObject)`, callable as a `Dispatch`, using a queued signal.

Decisions: a `threading.Thread` with `daemon=True`, because Python waits for other threads before it runs `atexit` functions. The `atexit` function keeps today's behavior: stop, wait, then `os._exit(1)` if a native call is still running. The newest-job check runs again inside the dispatched call. The four messages keep their text.

- [ ] **Step 1:** Port the 13 worker tests with a `Dispatch` that puts calls in a `queue.Queue` drained by the test. Assertions stay, including the exit test in a subprocess. Add:

```python
def test_nothing_is_delivered_after_shutdown():
    # complete a job, do not drain, shutdown(), then drain
    assert delivered == []
```

- [ ] **Step 2:** `uv run pytest tests/test_job_queue.py` → FAIL. Implement → PASS.
- [ ] **Step 3:** Connect the Qt window. The unit tests → PASS.
- [ ] **Step 4:** Commit `refactor: run translations on a thread without Qt`.

### Task 5: Presenter

**Files:** Create `ui/presenter.py`, `ui/image_input.py`, `ui/log_lines.py`, `ui/block_info.py`; modify all of `ui/qt/`; test `tests/ui/test_presenter.py`, `tests/ui/test_image_input.py`.

**Interfaces — produces:**

```python
class WindowView(Protocol):
    def set_status(self, text: str) -> None
    def set_input_enabled(self, enabled: bool) -> None
    def set_saving_enabled(self, enabled: bool) -> None
    def set_readers(self, readers: Sequence[ReaderModel], selected: ReaderModel) -> None  # reports no choice
    def show_original(self, image: np.ndarray) -> None          # also empties the translation
    def show_translation(self, result: PipelineResult, rendered: RenderedOverlay) -> None
    def clear_translation(self) -> None                         # also drops the original's hover text
    def busy(self) -> AbstractContextManager[None]
    def run_soon(self, call: Callable[[], None]) -> None        # once this turn of the event loop ends
    def ask_open(self, folder: str, answer: Callable[[Path | None], None]) -> None
    def ask_save(self, start: Path, answer: Callable[[Path | None], None]) -> None
    def ask_replace(self, name: str, answer: Callable[[bool], None]) -> None

class Presenter:
    def __init__(self, view: WindowView, jobs: JobQueue) -> None
    def choose_type(self, image_type: ImageType) -> None
    def choose_language(self, chosen: bool) -> None
    def choose_reader(self, reader: ReaderModel) -> None
    def choose_translator(self, translator: TranslatorModel) -> None
    def choose_device(self, device: Device) -> None
    def open(self) -> None
    def open_when_ready(self, path: Path) -> None
    def load_path(self, path: Path, note: str = "") -> bool
    def use_input(self, found: ImageInput | None, how: Literal["Paste", "Drop"], web_link: bool) -> None
    def show_message(self, message: str) -> None
    def show_download_progress(self, message: str) -> None
    def save(self) -> None
    def save_as(self) -> None
    def close(self) -> None
    ready: bool            # read-only
    input_number: int      # read-only; counts every load, paste, drop and choice

@dataclass(frozen=True)
class ImageInput:          # ui/image_input.py
    path: Path | None
    read_pixels: Callable[[], np.ndarray] | None
    file_count: int

IMAGE_TYPES: tuple[str, ...]                       # the accepted MIME types, in today's order
def is_image_file(path: Path) -> bool              # regular file, by suffix or by its first 16 bytes
def image_files(uri_list: Sequence[str]) -> list[Path]
def has_web_link(uri_list: Sequence[str]) -> bool

class LineHandler(logging.Handler): __init__(self, deliver: Callable[[str], None])   # ui/log_lines.py
def listening(logger, handler) -> AbstractContextManager[None]                       # restores the level
def hover_text(block: TextBlock) -> str            # ui/block_info.py, plain text
def is_outlined(block: TextBlock) -> bool
```

Decisions:
- All message texts, `SAVE_AS`, `SAVE_TOOLTIP` and `_summary` move to `presenter.py` unchanged. Dialogs answer through a callback because GTK's are asynchronous; Qt calls it before returning.
- `save_as` keeps the image, source and identity from the moment it was called.
- Qt's in-memory image stays possible: `read_pixels` is then `partial(pixels_to_array, qimage)`.
- `is_image_file` replaces `QMimeDatabase`. It checks `is_file()` first, so that a FIFO is never opened.

- [ ] **Step 1:** Write `tests/ui/test_presenter.py` with a recording view and a fake `JobQueue`:

```python
def test_save_as_writes_what_was_shown_when_asked(tmp_path):
    presenter.save_as()                      # the view holds the answer back
    presenter.choose_translator(TranslatorModel.OPUS)
    presenter.load_path(other_file)
    view.answer_save(tmp_path / "out.png")
    assert np.array_equal(read(tmp_path / "out.png"), first_translation)

def test_changes_in_one_turn_submit_one_job()
def test_a_late_answer_after_closing_does_nothing()   # ask_open answered after close(): no job
```

and `tests/ui/test_image_input.py`: PNG, JPEG, WebP and BMP without a suffix are recognized; SVG, TIFF, a folder, a FIFO and a missing file are not; `file:///a%20b.png` is decoded; `file://server/share/x.png`, `https://…` and `javascript:` give no path.

- [ ] **Step 2:** Run both → FAIL. Implement the shared modules → PASS.
- [ ] **Step 3:** Reduce `MainWindow` to a `WindowView`. The Qt tests → PASS with unchanged assertions.
- [ ] **Step 4:** Commit `refactor: share the window's rules between toolkits`.

### Task 6: Shared start-up, and the feature test set

**Files:** Create `start_up.py`, `ui/qt/app.py`, `tests/ui/features/{driver.py,conftest.py,test_features.py}`, `tests/ui/qt/qt_driver.py`; delete `app.py`; modify `self_check.py`, `pyproject.toml`, `packaging/start.py`, `tests/conftest.py`, `.github/workflows/ci.yml`, `CONTRIBUTING.md`, `packaging/build_appimage.sh`.

**Interfaces — produces:**
- `start_up.run(program: str, arguments: list[str] | None, open_app: Callable[[Path | None], int], open_window: WindowStep) -> int`; `type WindowStep = Callable[[Callable[[], Pipeline]], str]`
- `self_check.run_check(create_pipeline, open_window: WindowStep, write=...) -> int`; `self_check.StepFailed` becomes public.
- `ui/qt/app.py`: `main(arguments: list[str] | None = None) -> int`; script `image-translator = "image_translator.ui.qt.app:main"`.
- `WindowDriver` (Protocol in `driver.py`), the only thing feature tests touch: `choose_type/language/reader/translator/device`, `readers()`, `press(action)` and `shortcut(keys)`, `offer_clipboard(offer)` and `drop(offer)` with `Offer(types: dict[str, bytes])`, `status()`, `enabled(action)`, `original()` and `translation()` (arrays or `None`), `original_visible()`, `log_visible()`, `log_text()`, `hover(pane, x, y)`, `zoom(pane)`, `zoom_by(pane, factor)`, `answer_open/save/replace(...)`, `focus_order()`, `accessible_names()`, `settle()`, `close()`.

Decisions:
- pytest option `--toolkit {qt,gtk}`, default `qt`, picks the driver. The other toolkit's folder is not collected. `--toolkit gtk` without `gi` or a display is an error, never a skip.
- Dependency groups: `qt = ["pyside6-essentials==6.12.1"]`; `default-groups = ["dev", "gpu", "qt"]`. `--group qt` is added to the commands in `ci.yml`, `CONTRIBUTING.md` and `build_appimage.sh`.

- [ ] **Step 1:** Write `test_features.py`, one test per feature, each from an existing Qt test: input disabled until both choices; readers follow and are remembered per type; each choice translates again; paste, drop and open; local file before pixels; several files; web link explained; SVG and TIFF refused; transparency turns white; 50 MB and 50 megapixel limits; save beside, save as, replace question, source protected; messages stay and go; translated only; linked zoom; zoom kept on redraw; hover text literal; log shown, copied and cleared, without image text; every shortcut in the README; focus order; accessible names; early path; closing stops the queue.
- [ ] **Step 2:** Write the Qt driver. `uv run pytest tests/ui/features` → PASS.
- [ ] **Step 3:** Move start-up. Set the expected set in `tests/test_imports.py` to empty. The unit tests → PASS.
- [ ] **Step 4:** `uv run image-translator --check` → five `ok` lines.
- [ ] **Step 5:** Commit `refactor: share start-up and test features through a driver`.
- [ ] **Author checks:** the Qt app, and its menu entry after `uv sync`.

---

## PR 3: GTK window — branch `feat/gtk-window`

The container first needs `libgtk-4-dev libadwaita-1-dev libgirepository-2.0-dev libcairo2-dev gir1.2-adw-1 xvfb`, by `apt`.

### Task 7: GTK environment and CI

**Files:** Modify `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`; create `ui/gtk/__init__.py`, `ui/gtk/dispatch.py`, `tests/ui/gtk/test_dispatch.py`.

**Interfaces — produces:** group `gtk = ["pygobject==3.58.2"]`, not a default; `gtk_dispatch: Dispatch` (`GLib.idle_add`, returning `GLib.SOURCE_REMOVE`).

Decisions:
- `ui/gtk/__init__.py` calls `gi.require_version` for Gtk 4.0 and Adw 1. Without `gi` it raises `SystemExit` naming `uv run --group gtk image-translator-gtk` and the packages to install.
- CI gets the jobs `qt` (today's) and `gtk` (`ubuntu-24.04`, `xvfb-run -a uv run --no-sync pytest --toolkit gtk -p no:pytest-qt tests/ui`, groups `cpu`, `dev`, `gtk`). A last job named `ci` needs both, runs with `if: always()` and fails unless both succeeded. The name stays because branch protection requires it.
- The `gtk` job prints the GTK and libadwaita versions and fails unless they are 4.14 and 1.5, so that the version limit stays tested.

- [ ] **Step 1:** Test: a call from another thread runs on the main thread, once, in order. → FAIL, implement → PASS with `xvfb-run -a uv run --group gtk pytest --toolkit gtk -p no:pytest-qt tests/ui/gtk`.
- [ ] **Step 2:** Commit `build: add a dependency group and CI job for GTK`.

### Task 8: Image pane

**Files:** Create `ui/gtk/viewport.py`, `ui/gtk/image_pane.py`; tests `tests/ui/gtk/test_viewport.py`, `tests/ui/gtk/test_image_pane.py`. Move `MIN_ZOOM`, `MAX_ZOOM`, `WHEEL_STEP`, `OUTLINE_PX` and the outline color to `ui/block_info.py`.

**Interfaces — produces:**
- `Viewport`, arithmetic only: `resize(width, height)`, `set_image(width, height)`, `fit()`, `zoom_by(factor, anchor: Point | None)`, `pan(dx, dy)`, `follow(other: Viewport)`, `to_image(point) -> Point`, `scale: float`, `offset: Point`, `fitted: bool`.
- `ImagePane(Gtk.Widget)`: `set_image(image | None)`, `set_blocks(blocks, outline=True, drawn_boxes=())`, `hover_text_at(x, y) -> str | None`; `link_panes(first, second)`.

Decisions: same rules as the Qt pane (limits, refit while untouched, centered when smaller than the view, text box before drawn box, smaller region first). `Gdk.MemoryTexture` in `R8G8B8`, drawn with `append_scaled_texture` and `Gsk.ScalingFilter.TRILINEAR`. Tooltips with `Gtk.Tooltip.set_text`, never markup. Drag and arrow keys pan, the wheel zooms at the pointer. Accessible role `IMG`.

- [ ] **Step 1:** Port the zoom, link, resize and hover assertions of `tests/ui/qt/test_image_pane.py` to the two new files. Add:

```python
def test_very_tall_page_is_drawn_to_its_end():
    # 1000 x 20000, last 1000 rows red; render the pane fitted through its Gsk renderer
    assert bottom_pixel == RED and top_pixel == GRAY
```

- [ ] **Step 2:** Run → FAIL, implement → PASS. Commit `feat: show images in GTK with linked zoom`.

### Task 9: Paste and drop

**Files:** Create `ui/gtk/transfer_input.py`; test `tests/ui/gtk/test_transfer_input.py`.

**Interfaces — produces:**
- `class TransferReader(finished: Callable[[ImageInput | None, bool], None])` with `read(source: Gdk.Clipboard | Gdk.Drop) -> None` and `cancel() -> None`; the second argument of `finished` is `web_link`.
- `offers_image(formats: Gdk.ContentFormats) -> bool`. `READ_TIMEOUT_SECONDS = 10`. Message: `"The other program did not send the image."`

Decisions:
- Read `text/uri-list` first (at most 1 MB), then the first offered type of `IMAGE_TYPES`, in pieces up to `MAX_FILE_BYTES + 1`. The extra byte lets the loader refuse it with its own message. `read_texture_async` and `read_value_async` are not used, because GTK would decode.
- `read` cancels the read before it. The window also cancels when `Presenter.input_number` has changed since the read began.
- Drop: `Gtk.DropTargetAsync` for `COPY`, and `LINK` only to explain a web link; `MOVE` is never accepted. `drop.finish(0)` on failure.

- [ ] **Step 1:** Write tests with `Gdk.ContentProvider`s on the real clipboard of the virtual display, and with a fake source whose stream stays open:

```python
def test_bytes_arrive_unchanged()
def test_offer_over_the_limit_is_cut_and_refused()     # message "The image is larger than 50 MB."
def test_source_that_never_finishes_is_given_up()      # timeout shortened; reader is usable again
def test_newer_read_drops_the_older_one()              # finished called once, with the second image
def test_image_opened_during_a_read_wins()             # through the window: late paste starts no job
```

- [ ] **Step 2:** Run → FAIL, implement → PASS. Commit `feat: read pasted and dropped images in GTK`.

### Task 10: The window

**Files:** Create `ui/gtk/main_window.py`, `ui/gtk/log_view.py`, `ui/gtk/app.py`, `tests/ui/gtk/gtk_driver.py`, `tests/ui/gtk/test_app.py`; modify `pyproject.toml`, `README.md`, `CONTRIBUTING.md`.

**Interfaces:** `MainWindow(Adw.ApplicationWindow)` implements `WindowView`; `main(arguments=None) -> int`; script `image-translator-gtk = "image_translator.ui.gtk.app:main"`.

Decisions:
- `Adw.ToolbarView`; header bar: Open, Paste, two linked `Gtk.ToggleButton`s with neither active, `Adw.SplitButton` "Save" with "Save as…", and the menu button. Status is a plain `Gtk.Label` with wrapping.
- The menu has the submenus Language, Reader, Translator and Device, as `Gio.SimpleAction`s with a string state; Language starts as `""`, and Reader is disabled until a type is chosen. Then "Show translated only", "Show log", "About".
- Shortcuts as in the README. Dialogs: `Gtk.FileDialog`, `Adw.AlertDialog`, `Adw.AboutDialog`. Their text is never markup.
- Application ID `io.github.mirkolouis.ImageTranslator.Gtk`, `NON_UNIQUE`, so that a second start opens a second window as in Qt. Ctrl+C through `GLib.unix_signal_add`.
- Window step of `--check`: `StepFailed("no display; start it from a desktop session")` if `Gtk.init_check()` is false.

- [ ] **Step 1:** Write the driver. `xvfb-run -a uv run --group gtk pytest --toolkit gtk -p no:pytest-qt tests/ui` → the feature tests FAIL.
- [ ] **Step 2:** Implement until every feature test passes with both `--toolkit` values, with no test marked for one toolkit only.
- [ ] **Step 3:** Write `test_app.py`: exit code; early path; SIGINT closes the window; `--check` without a display prints `FAILED window: no display; …` and returns 1; a file named `<b>&.png` appears literally in the status.
- [ ] **Step 4:** Document the command, its packages and the software drawing fallback (`GSK_RENDERER=cairo`) in the README and CONTRIBUTING.
- [ ] **Step 5:** Commit `feat: add a GTK window`. Run `spec-reviewer` on the PR's diff.
- [ ] **Author checks:** `uv run --group gtk image-translator-gtk` on Hyprland with the Dracula theme, then with `GTK_THEME=Adwaita`; paste from a browser, drop from a file manager, both dialogs, tall page.

---

## PR 4: both packages — branch `feat/gtk-package`

### Task 11: Package either toolkit

**Files:** Modify `packaging/{build_appimage.sh,image-translator.spec,inspect_package.py,collect_licenses.py,start.py}`, `ui/qt/app.py`, `tests/test_packaging.py`; replace `image-translator.desktop` with `io.github.mirkolouis.ImageTranslator.{Qt,Gtk}.desktop`.

**Interfaces — produces:**
- `build_appimage.sh TOOLKIT VERSION` → `dist/Image-Translator-{Qt,GTK}-$VERSION-x86_64.AppImage`. Each toolkit has its own folders below `build/`; `build/wheels` is shared.
- `inspect_package.py --toolkit {qt,gtk} FOLDER`; `find_problems(folder, toolkit, objdump)`; `NEWEST_GLIBC = {"qt": (2, 35), "gtk": (2, 39)}`.
- Menu names "Image Translator (Qt)" and "Image Translator (GTK)". Qt calls `setDesktopFileName` with its ID.

Decisions:
- The spec file reads the toolkit from the environment variable `IMAGE_TRANSLATOR_TOOLKIT` and excludes the other one (`PySide6` and `shiboken6`, or `gi`). For GTK: `hooksconfig={"gi": {"module-versions": {"Gtk": "4.0", "Adw": "1"}, "icons": ["Adwaita", "hicolor"], "themes": [], "languages": []}}`.
- Libraries in `SYSTEM_LIBRARIES` stay out of both packages. A GTK library that the inspection reports as missing is bundled, not added to that list, unless AppImage's list has it.
- Licenses: the Qt notices only for Qt; GTK's libraries, typelibs and icons through their Debian packages; the font licenses in both. `SOURCES.txt` names the toolkit in the package.
- Before its first run, list the `build/` folder: the script empties parts of it.

- [ ] **Step 1:** Extend `tests/test_packaging.py`:

```python
@pytest.mark.parametrize(("toolkit", "file"), [
    ("gtk", "PySide6/QtCore.abi3.so"), ("gtk", "libQt6Core.so.6"), ("qt", "gi/_gi.so"), ("qt", "libgtk-4.so.1")])
def test_other_toolkit_is_reported(tmp_path, toolkit, file)

def test_glibc_limit_depends_on_the_toolkit(tmp_path)          # 2.39 passes for gtk, fails for qt
def test_gtk_package_without_its_runtime_files_is_reported()   # Gtk-4.0.typelib, Adw-1.typelib,
                                                               # gschemas.compiled, Adwaita icons
def test_font_licenses_are_collected(tmp_path)
def test_build_refuses_an_unknown_toolkit()
```

- [ ] **Step 2:** Run → FAIL, implement → PASS. Commit `build: package the app with Qt or GTK`.

### Task 12: Release workflow

**Files:** Modify `.github/workflows/release.yml`.

- [ ] **Step 1:** `build` becomes a matrix: `qt` on `ubuntu-22.04`, `gtk` on `ubuntu-24.04` with the GTK development packages. Artifact names `appimage-qt` and `appimage-gtk`; the wheel cache key gains the system name. Version and model hash move to a small job `prepare`, because a matrix has no single output.
- [ ] **Step 2:** `check` covers `qt` on 22.04 and 26.04, `gtk` on 24.04 and 26.04. The GTK checks first remove `libgtk-4-1` and fail if `ldconfig -p` still lists `libgtk-4`, then run `--check` under `xvfb-run -a`. One more GTK run without a display must fail and print `FAILED window: no display`.
- [ ] **Step 3:** `release` needs both builds and all checks, downloads both artifacts, and fails unless there are exactly two AppImages.
- [ ] **Step 4:** Commit `ci: build and check both packages`. The PR runs the workflow without `release`; all jobs green.

### Task 13: Documents and release

**Files:** Modify `README.md`, `CONTRIBUTING.md`, `AI_DISCLOSURE.md`; add `docs/images/gtk.png` (taken by the author).

- [ ] **Step 1:** README: a table for choosing (GNOME and similar on Ubuntu 24.04 or newer: GTK; everything else, and GPU from source: Qt), exact file names, NixOS and FUSE notes for both, `GSK_RENDERER=cairo`, actual sizes, fonts and their license.
- [ ] **Step 2:** CONTRIBUTING: the new folders, the import rule, both test commands. AI_DISCLOSURE: one row.
- [ ] **Step 3:** Commit `docs: explain the two packages`. Run `spec-reviewer` on the diff against the spec.
- [ ] **Author checks:** both AppImages from the PR's workflow run, on NixOS with `appimage-run`.
- [ ] **Step 4:** After the merge, with approval: tag `v1.0.0` and push it. Expected: a draft with two AppImages and `SHA256SUMS`. The author tries it and publishes.

## Acceptance

| Spec goal | Proof |
|---|---|
| Every Qt feature in GTK | `tests/ui/features` passes with `--toolkit qt` and `--toolkit gtk` |
| Works on Ubuntu 24.04 and newer | `gtk` CI job; `check` on 24.04 and 26.04 |
| Same translated image | One painter; `test_drawing_needs_no_toolkit`, `test_font_files_are_the_reviewed_ones` |
| One toolkit per package | `test_other_toolkit_is_reported`; `inspect_package.py` in each build |
| Qt package not worse | Existing assertions unchanged; `check` on 22.04; author's check |
| Release with both | Draft `v1.0.0` with two AppImages |
