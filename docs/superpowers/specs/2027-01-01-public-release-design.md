# Public release design

Date: 2027-01-01. Status: approved by the author on 2027-01-01.

## Intent

The app was made for its author's own use. Publishing it should let other people see what it does,
try it without setting up a development environment, and build on it under the same open terms.

**Success:** someone on an ordinary Linux PC downloads one file, runs it and translates an image.
A developer clones the repository, runs one command and has the app with the tests passing.

## Goals

1. Public repository `MirkoLouis/image-translator`, licensed GPL-3.0.
2. README with screenshots, download steps, an honest GPU statement and a link to the developer setup.
3. Linux x86-64 AppImage, CPU only, built and checked by GitHub Actions and attached to a release.
4. Checks on every pull request.

**Non-goals for this release:** Windows (next release, own design), GPU support in the packages,
macOS, ARM, automatic updates, PyPI, Flatpak, new translation models.

**Failure even if it works:** a package that runs only on the machine that built it; a README that
promises GPU support on untested cards; personal or copyrighted images in the repository.

## Decisions by the author

| Topic | Decision |
|---|---|
| License | GPL-3.0 |
| Platforms | Linux first, Windows as the following release |
| GPU | Packages are CPU only; GPU works from source with the same single command |
| Build | PyInstaller folder wrapped in an AppImage |
| First publish | `main` with the finished app, then pull requests |
| Commit author | Existing name and address stay |

## Approaches considered for the package

- **PyInstaller + AppImage (chosen).** One file to run, supports Python 3.14, and the PyInstaller
  part is reusable for Windows. It can miss files that are loaded at run time, so the finished
  package is tested, not only the source.
- **Nuitka + AppImage.** Long builds and harder debugging. The slow parts of the app are already
  compiled libraries, so little speed is gained.
- **Flatpak.** More setup, needs Flatpak on the user's system, and nothing carries over to Windows.

## Constraints found

- The LFM2 engine (`llama-cpp-python`) has no ready-made build on PyPI. The copy compiled on the
  development machine needs glibc 2.43 and contains AVX-512 instructions, so it must not be shipped.
- PySide6 needs glibc 2.34, so Ubuntu 22.04 (glibc 2.35) is the oldest usable GitHub build machine.
- NVIDIA's libraries are proprietary and take 2 GB installed. They are never put in a package.

## Design

### Dependencies

`onnxruntime-gpu[cuda,cudnn]` moves from the normal dependencies to a dependency group `gpu`. A
group `cpu` holds plain `onnxruntime` at the same version. The groups are declared as conflicting,
and `gpu` and `dev` are default groups. `uv run image-translator` therefore still installs and does
what it does today. Package builds and CI leave out `gpu` and choose `cpu`.

### Package

- Runs on x86-64 Linux with glibc 2.35 or newer.
- The LFM2 engine is compiled with `GGML_NATIVE=OFF` and AVX2, FMA and F16C set explicitly. AVX-512
  is off. On a CPU without those features, LFM2 reports that it is unavailable and suggests OPUS-MT,
  instead of crashing the app.
- Contents: app, Python, libraries, desktop entry, icon, `LICENSE` and the license texts of every
  bundled library. Models are not included: they are downloaded on first use, as they are today.
- Choosing GPU in a package falls back to the CPU. The status line says that this download is CPU
  only and that running from source supports the GPU.
- File name: `Image-Translator-<version>-x86_64.AppImage`.

### Package check

`image-translator --check` tests an installation without opening a window the user must act on. It
loads both readers and both translators, translates a small built-in image with each, and creates the
main window on Qt's offscreen platform. It prints one line per step and exits with 1 on any failure.
It downloads missing models. The build runs it on the finished AppImage, on Ubuntu 22.04 and on the
newest Ubuntu image. It also helps users who report a problem. It does not replace the author's own
look at the window.

### GitHub Actions

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | pull requests, `main` | ruff, unit tests on the `cpu` group |
| `release.yml` | tags `v*`, by hand, and pull requests that touch the packaging | Builds and checks the AppImage; on a tag also creates a **draft** release with the file and `SHA256SUMS` |

A release stays a draft until the author has downloaded and tried the file. Workflows get read-only
permissions; only the job that creates the release may write. Actions and `appimagetool` are pinned
by hash. After the first green run, `main` requires the CI check and a pull request.

### Documents

- `LICENSE`: GPL-3.0 text. `pyproject.toml` declares `GPL-3.0-or-later`.
- `README.md`, in this order: what it is, screenshots, download and run, usage, GPU, known limits,
  models and licenses, development, license. NixOS users get the `appimage-run` command.
- GPU wording: reading on the GPU is implemented and works on the one card it was tried with, an
  NVIDIA RTX 3050 Ti laptop GPU on Linux. Other cards are untested and may need some tinkering. The
  CPU is the default and recommended choice because it works on the widest range of computers.
- `CONTRIBUTING.md`: requirements, setup, tests, code layout, how to propose a change.
- `AI_DISCLOSURE.md`: how AI was used, with dated sessions.

### Screenshots

Two invented sample images with harmless text, made by a script in the repository: a game dialogue
and a simple manga page. The author opens them in the app and takes the screenshots: one per image,
plus one with the log open. Nothing from the author's own pictures is published.

### Access control

The app has no accounts, server or shared data, so roles, MFA and separation of duties do not
apply. Least privilege applies to the workflows, as described above.

## Order of work

1. **Publish** `main` as it is now.
2. **Pull request 1, repository:** license, documents, sample images, screenshots, dependency
   groups, `ci.yml`.
3. **Pull request 2, package:** CPU feature check, `--check`, PyInstaller and AppImage build,
   `release.yml`.
4. **Release 1.0.0:** tag, author tries the draft, author publishes it.

Creating the repository, every push and publishing the release each need the author's approval.

## Acceptance criteria

| Criterion | Proof |
|---|---|
| One command still gives the GPU app from source | `uv run image-translator`, GPU tests pass |
| CI checks every pull request | Green run on pull request 1 |
| The package runs on other systems | `--check` passes on both Ubuntu versions |
| The package has no AVX-512 code in the LFM2 engine and no NVIDIA files | Build step that inspects it and fails otherwise |
| All bundled libraries have their license text | Build step that fails on a missing one |
| The window of the packaged app looks and works right | The author, on the NixOS host |

## Calls made while writing, open to correction

- `GPL-3.0-or-later` instead of `-only`: allows a later GPL version, the Free Software Foundation's
  recommended form.
- Version 1.0.0, decided by the author on 2027-01-02 in place of 0.1.0. It starts as a draft release,
  because nobody else has run the app yet.
- `--check` as a user-visible option.

## Risks

- **Package size** is not known until the first build; a few hundred MB is expected.
- **Downloads in the build:** the check depends on the model hosts being reachable. Models are cached
  between runs.
- **Older CPUs:** a CPU without AVX2 cannot use LFM2. This path can only be tested by simulating it.
