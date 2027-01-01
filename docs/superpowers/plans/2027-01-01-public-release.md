# Public Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish the app on GitHub under the GPL with documents and screenshots, and offer a CPU-only Linux AppImage that runs on other people's computers.

**Architecture:** Two pull requests on top of a published `main`. The first prepares the repository (license, documents, CI). The second adds the package: small app changes for packaged copies, an installation check, a PyInstaller build wrapped in an AppImage, and a release workflow.

**Tech Stack:** uv dependency groups, PyInstaller 6.22.3, appimagetool 1.9.1, GitHub Actions.

**Spec:** `docs/superpowers/specs/2027-01-01-public-release-design.md`

## Global Constraints

- `uv run image-translator` stays the only command needed from source, GPU included.
- Packages contain no NVIDIA file. The LFM2 engine in them contains no AVX-512 code.
- Packages are built on `ubuntu-22.04` and need glibc 2.35 or older.
- License: `GPL-3.0-or-later`. Version: `1.0.0` (changed from 0.1.0 by the author on 2027-01-02). Repository: `MirkoLouis/image-translator`, public.
- Workflows: `permissions: contents: read`; only the release job gets `contents: write`. Actions are pinned by commit hash with the version in a comment. Downloaded tools are checked against a SHA-256.
- The author's own images and their text never enter git, logs, CI or screenshots.
- Every `gh` write, push, merge and release needs the author's approval first. The author does all visual checks and starts the AppImage.
- 4-space indent in Python; one-line docstring on every function and class; ruff line length 100.

Pinned versions, looked up on 2027-01-01:

| Item | Version | Hash |
|---|---|---|
| actions/checkout | v7.0.1 | `3d3c42e5aac5ba805825da76410c181273ba90b1` |
| actions/cache | v6.1.0 | `55cc8345863c7cc4c66a329aec7e433d2d1c52a9` |
| actions/upload-artifact | v7.0.2 | `cf430e030ddbb5b0abf93d22962f4752f3646cd9` |
| actions/download-artifact | v8.0.2 | `9000827ccba6bdab643e8b6fd33ac0654aef8333` |
| astral-sh/setup-uv | v10.4.2 | `36300bab3f61b84e19f32b6bd26b7897f3c7e951` |
| appimagetool x86_64 | 1.9.1 | `ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0` |
| AppImage runtime x86_64 | 20251108 | `2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d` |

## Review Focus

1. **A system that keeps its certificates elsewhere** (Fedora, openSUSE): model downloads still work. Task 5.
2. **A CPU without AVX2:** choosing LFM2 gives a message, not a crash. Task 5.
3. **GPU chosen in a package:** the image is still translated, and the status line says why on the CPU. Task 5.
4. **A file the packager missed** that loads only when used, such as the OPUS converter: the build fails. Tasks 6 and 8.
5. **A tag that does not match the version in `pyproject.toml`:** no release is made. Task 8.

---

> **Changed by the author on 2027-01-01:** nothing is published until the license, README and
> screenshots are ready. Tasks 1 to 3 and the first three steps of Task 4 are done locally, then
> `main` is moved forward and Task 0 publishes it. There is no pull request 1; the `ci` workflow
> first runs on that push. `main` is protected after it is green. Part C stays a pull request.

## Part A: publish

### Task 0: Create the repository

Done by the main session, with the author's approval of each command.

- [ ] Search the whole history for images, recognized text and private paths; list every tracked binary file.
- [ ] `gh repo create MirkoLouis/image-translator --public --source . --remote origin --description "Translate Japanese text in game screenshots and manga pages, offline, on your own computer"`
- [ ] `git push -u origin main`
- [ ] Expected: GitHub shows 33 commits on `main` and no other branch.

---

## Part B: pull request 1, repository (branch `feat/public-release`)

### Task 1: License and dependency groups

**Files:** Create `LICENSE`. Modify `pyproject.toml`, `uv.lock`, `.gitignore`.

**Produces:** groups `cpu`, `gpu`, `package`, used by Tasks 3 and 8.

- [ ] **Step 1:** Save the unmodified text of `https://www.gnu.org/licenses/gpl-3.0.txt` as `LICENSE`.
- [ ] **Step 2:** In `pyproject.toml` add `license = "GPL-3.0-or-later"`, `license-files = ["LICENSE"]`, `readme = "README.md"`, and the repository under `[project.urls]`. Add `certifi` as a direct dependency at its locked version. Remove `onnxruntime-gpu` from `dependencies`, keep its comment with the group, and add:

```toml
[dependency-groups]
gpu = ["onnxruntime-gpu[cuda,cudnn]==1.32.0"]
cpu = ["onnxruntime==1.32.0"]
package = ["pyinstaller==6.22.3"]

[tool.uv]
default-groups = ["dev", "gpu"]
conflicts = [[{ group = "cpu" }, { group = "gpu" }]]
```

- [ ] **Step 3:** Add `/build/` and `/dist/` to `.gitignore`. Run `uv lock`; only the intended packages may change in `uv.lock`.
- [ ] **Step 4:** Check the source setup: `uv sync`, then the unit, `models` and `gpu` tests from the README. Expected: 578, 25 and 3 pass.
- [ ] **Step 5:** Check the CPU setup in a separate environment in the scratchpad (`UV_PROJECT_ENVIRONMENT=<scratchpad>/cpu-env uv sync --frozen --no-default-groups --group cpu --group dev`), and run the unit tests there. Expected: pass, and no `nvidia` folder in its `site-packages`. Fix any test that assumes the GPU package.
- [ ] **Step 6:** Commit `chore: license under GPL-3.0 and split CPU and GPU packages`.

### Task 2: Sample images

**Files:** Create `scripts/make_samples.py`, `src/image_translator/samples/dialogue.png`, `src/image_translator/samples/manga.png`. Test: `tests/test_samples.py`.

**Produces:** the two images as package data, used by the README and Task 6.

Content, all invented:

| Image | Size | Look | Text |
|---|---|---|---|
| `dialogue.png` | 1280x720 | A visual novel scene: a heroine before an evening sky and hills, a text box with a name plate, two choices | `美咲`; `今日は夕日がとてもきれいですね。`; `もう少し一緒に歩きませんか？`; `はい`; `いいえ` |
| `manga.png` | 900x1280 | Three panels with simple shapes and a bubble in each, vertical text | `雨が降ってきた`; `傘を忘れたの？`; `一緒に帰ろう` |

- [ ] **Step 1:** Write `tests/test_samples.py`, marked `models`: each sample is read and translated with the default options for its type; every line above is found within an edit distance of 1, and every block has status `TRANSLATED`.
- [ ] **Step 2:** Write the script. It takes the font path like `make_fixtures.py`, which moves to `scripts/`, and shares that file's vertical text drawing through one function. Use Noto Sans CJK JP (SIL Open Font License), unpacked in the scratchpad.
- [ ] **Step 3:** Run the test; expected PASS. If a translation reads badly, change the Japanese sentence, never the result.
- [ ] **Step 4:** The author looks at both images. Commit `feat: add sample images`.

### Task 3: Documents and CI

**Files:** Create `CONTRIBUTING.md`, `AI_DISCLOSURE.md`, `.github/workflows/ci.yml`, `.github/pull_request_template.md`. Modify `README.md`.

- [ ] **Step 1:** `ci.yml`, job name `ci`, on `pull_request` and pushes to `main`, `ubuntu-26.04`, with concurrency that cancels older runs:
  install Qt's system libraries (`libegl1 libgl1 libxkbcommon0 libdbus-1-3 libfontconfig1`), setup-uv with Python 3.14 and its cache, `uv sync --frozen --no-default-groups --group cpu --group dev`, `uv run --no-sync ruff check src tests benchmarks scripts`, `uv run --no-sync pytest -n 4 -m "not models and not gpu"`.
- [ ] **Step 2:** `README.md` in the order given in the spec. The GPU section says exactly:

> GPU reading is implemented and works on the one card it was tried with, an NVIDIA RTX 3050 Ti laptop
> GPU on Linux. Other cards are untested, so some tinkering may be needed. The CPU is the default and
> the recommended choice, because it works on the widest range of computers.

  The download section comes with pull request 2, because no download exists before it.
- [ ] **Step 3:** `CONTRIBUTING.md`: requirements, setup, the two dependency groups, tests and markers, a table of the source folders, how to add a model to `model_catalog.py`, pull request expectations, and that contributions are under the GPL. Ask reporters not to attach private or copyrighted images.
- [ ] **Step 4:** `AI_DISCLOSURE.md`: what AI did (code, tests, documents), what the author did (decisions, trying the app), and sessions with date and summary.
- [ ] **Step 5:** Run every command the two documents name. Commit as `ci: check pull requests` and `docs: prepare the README for publication`.

### Task 4: Screenshots and pull request

- [ ] **Step 1:** The author opens each sample in the app and saves three screenshots of the window: `docs/images/screenshot.png`, `docs/images/manga.png` (side by side) and `docs/images/log.png` (log open).
- [ ] **Step 2:** Check that they show only the samples and no personal path; strip metadata; add them to the README with alternative text.
- [ ] **Step 3:** Run the `spec-reviewer` agent on `main..feat/public-release`; fix blocking gaps.
- [ ] **Step 4:** With approval: push, open the pull request, wait for a green `ci`, merge.
- [ ] **Step 5:** With approval: protect `main` (pull request and `ci` required, no force push, administrators may bypass), squash merge only, delete merged branches.

---

## Part C: pull request 2, package (branch `feat/linux-package`)

### Task 5: Behavior of a packaged copy

**Files:** Create `src/image_translator/installation.py`, `tests/test_installation.py`. Modify `gpu.py`, `translators/lfm2.py`, `model_store.py` and their tests.

**Produces:** `is_packaged() -> bool` (true when `sys.frozen` is set); `missing_cpu_features(cpuinfo: Path = Path("/proc/cpuinfo")) -> tuple[str, ...]`.

- [ ] **Step 1:** Write the failing tests:
  - `missing_cpu_features` returns `()` for a file whose first `flags` line has `avx avx2 fma f16c bmi2`; `("avx2",)` when only that one is gone; `()` when the file is missing or has no `flags` line, since nothing is then known.
  - Packaged and `avx2` missing: `Lfm2Translator(store)` raises `ModelError` with `LFM2 cannot run on this processor (missing: avx2). Choose OPUS-MT instead.` and never imports `llama_cpp`. From source the check is skipped, because the engine was compiled on that computer.
  - Packaged, no CUDA provider: `prepare_gpu()` returns `this download supports only the CPU; run the app from source to use the GPU`. From source the present message stays.
  - With `SSL_CERT_FILE` and `SSL_CERT_DIR` naming missing paths, the context used for downloads still has CA certificates.
- [ ] **Step 2:** Run them; expected FAIL.
- [ ] **Step 3:** Implement. Downloads use one `ssl.create_default_context()` that also loads `certifi.where()`; system certificates stay valid, so company proxies keep working.
- [ ] **Step 4:** Unit tests and ruff pass. Commit `feat: handle CPU-only packages and older processors`.

### Task 6: Installation check

**Files:** Create `src/image_translator/self_check.py`, `tests/test_self_check.py`. Modify `app.py`, `README.md`, `tests/test_app.py`.

**Consumes:** the samples from Task 2. **Produces:** `run_check(create_pipeline: Callable[[], Pipeline], write: Callable[[str], None] = print) -> int`; `image-translator --check`.

Steps, in order: version, processor features, screenshot sample with PP-OCRv6 and LFM2, manga sample with the large detector and OPUS-MT, main window.

- [ ] **Step 1:** Write the failing tests with fake pipelines: all steps good gives 0 and one `ok` line per step; a step that raises gives 1, a `FAILED` line with the reason, and the later steps still run; a result without a translated block is a failure; `--check` uses Qt's offscreen platform even if `QT_QPA_PLATFORM` is set; `--check` with an image is a usage error.
- [ ] **Step 2:** Implement until they pass.
- [ ] **Step 3:** Run `uv run image-translator --check` with the real models; expected exit 0.
- [ ] **Step 4:** Commit `feat: add an installation check`.

### Task 7: Build scripts

**Files:** Create `packaging/image-translator.spec`, `packaging/build_appimage.sh`, `packaging/collect_licenses.py`, `packaging/inspect_package.py`, `packaging/licenses/`, `packaging/image-translator.desktop`, `packaging/image-translator.svg`. Test: `tests/test_packaging.py`.

- [ ] **Step 1:** PyInstaller spec: one-folder build of `image_translator.app`; collect data and libraries of `llama_cpp`, `rapidocr`, `ctranslate2` and the samples; hidden import `ctranslate2.converters`; metadata of `image-translator`. It writes the source path of every collected system library to `build/system-libraries.txt`.
- [ ] **Step 2:** `collect_licenses.py OUTPUT_DIR`: copies the license files of every installed package outside the `dev` and `package` groups, of Python, and of each system library through its Debian `copyright` file. Exits 1 and names anything without a text; `packaging/licenses/` supplies those by hand. Adds where to get the Qt source code. Tests: a package with a license is copied, one without fails, a hand-supplied text satisfies it.
- [ ] **Step 3:** `inspect_package.py FOLDER`: exits 1 if a file name contains `nvidia`, `libcuda`, `libcudnn`, `libcublas` or `providers_cuda`; if `libggml-cpu.so` is missing or its disassembly uses `zmm` registers; if any library needs glibc above 2.35; or if `objdump` is missing or fails. Tests use fake folders and a fake `objdump` result for each case.
- [ ] **Step 4:** `build_appimage.sh VERSION`: stops on any error; runs PyInstaller, both scripts above and `appimagetool` with the pinned runtime file; writes `dist/Image-Translator-VERSION-x86_64.AppImage`. Both downloads are checked against their hash before use. It refuses to run if the environment contains `onnxruntime-gpu`.
- [ ] **Step 5:** Unit tests and ruff pass. Commit `build: add the AppImage build`.

### Task 8: Release workflow and download instructions

**Files:** Create `.github/workflows/release.yml`. Modify `README.md`.

- [ ] **Step 1:** Triggers: tags `v*`, manual start, and pull requests that touch `packaging/`, `release.yml`, `pyproject.toml` or `uv.lock`. Jobs:

| Job | Machine | Work |
|---|---|---|
| `build` | `ubuntu-22.04` | On a tag, fail unless it equals `v` + the version in `pyproject.toml`. Install the X11, Wayland and EGL libraries Qt loads. `uv sync --frozen --no-default-groups --group cpu --group package` with `CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF"`. Build, upload the AppImage. |
| `check` | `ubuntu-22.04` and `ubuntu-26.04` | Without uv or the repository's environment: run the AppImage with `--appimage-extract-and-run --check`. Models cached by the hash of `model_catalog.py`. |
| `release` | `ubuntu-26.04`, tags only, after `check` | `SHA256SUMS`, then `gh release create --draft` with both files. |

- [ ] **Step 2:** The compiled engine must not come from a cache made with other compiler settings: put `CMAKE_ARGS` in the cache key.
- [ ] **Step 3:** README, section "Download": requirements (x86-64, glibc 2.35 or newer, about 260 MB of models on first use), the three commands to download, mark as executable and start, `--appimage-extract-and-run` if FUSE is missing, `appimage-run` on NixOS, how to verify `SHA256SUMS`, and `--check` for problem reports. Update `AI_DISCLOSURE.md`.
- [ ] **Step 4:** Run `spec-reviewer` on the branch; fix blocking gaps. With approval: push and open the pull request. Expected: `ci`, `build` and both `check` jobs are green. Record the package size in the README.
- [ ] **Step 5:** The author downloads the built file and tries it on the NixOS host: start, open, paste, translate, save, GPU message. Fix what fails, then merge with approval.

### Task 9: Release 1.0.0

- [ ] With approval: tag `v1.0.0` on `main` and push the tag. Expected: a draft release with the AppImage and `SHA256SUMS`.
- [ ] Write the release notes: what it does, how to start it, CPU only, known limits.
- [ ] The author starts the file from the draft and then publishes the release.
- [ ] Record the result in the ledger and memory. Next: the design for Windows.
