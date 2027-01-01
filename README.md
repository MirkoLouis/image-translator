# Image Translator

A desktop app that translates the Japanese text in game screenshots and manga pages. It draws the
English over the original and shows both images side by side. Everything runs on your own computer:
the network is used only to download the models.

![The app window with a visual novel scene: the Japanese original on the left, the English version on the right](docs/images/screenshot.png)

![The app window with a three-panel manga page whose speech bubbles are translated into English](docs/images/manga.png)

The pictures in these screenshots were drawn for this project.

## Download

For Linux on x86-64 with glibc 2.35 or newer, such as Ubuntu 22.04, and a processor with AVX2. Get the
`.AppImage` file and `SHA256SUMS` from the [releases page](https://github.com/MirkoLouis/image-translator/releases), then run
this in the folder you saved them to:

```
sha256sum --check SHA256SUMS
chmod +x Image-Translator-*.AppImage
./Image-Translator-*.AppImage
```

The package is about 150 MB, and the app downloads about 260 MB of models when they are first needed.
The package uses only the CPU; for the GPU, install from source.

- **No FUSE:** if the app does not start and the error mentions FUSE, add `--appimage-extract-and-run`
  to the last command.
- **NixOS:** start it with `appimage-run ./Image-Translator-*.AppImage`.
- **Other problems:** add `--check` to the last command, see
  [Checking an installation](#checking-an-installation).

## Installation from source

You need Linux on x86-64, [uv](https://docs.astral.sh/uv/) and a C/C++ compiler (`build-essential` on
Ubuntu), because the LFM2 translator is compiled during installation. uv downloads Python 3.14 if you
do not have it.

```
git clone https://github.com/MirkoLouis/image-translator.git
cd image-translator
uv run image-translator
```

The last command is also how you start the app later. The first time it installs everything into
`.venv`, which takes about 3 GB. Most of that is the NVIDIA libraries, which are installed even if you
use only the CPU. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to leave them out.

Models are downloaded when they are first needed and checked against fixed hashes. The default
choices need about 260 MB, and all models together about 1.1 GB. To download them all beforehand:

```
uv run python -m image_translator.model_store --all
```

They are stored in `~/.local/share/image-translator/models`.

### NixOS

NixOS cannot run the downloaded programs directly. Install and start the app inside a container
such as a [Distrobox](https://distrobox.it/) with Ubuntu. From the host, with your container's name:

```
distrobox enter CONTAINER -- bash -c "cd /path/to/image-translator && uv run image-translator"
```

## Usage

1. Choose **Screenshot** or **Manga**, then the language.
2. Open, paste or drop an image. Links to web pages are not opened; copy the image itself instead.
3. Point at a text to see the Japanese that was read and the full English. A pink outline marks
   text that could not be read or translated reliably.
4. **Save** writes the translation at once beside the original, as `<name>_translated.png`, then
   `<name>_translated (2).png` and so on. It never replaces a file. A pasted picture has no file,
   so Save asks where to put it. **Save as…** always asks. The original file is never overwritten.

| Key | Action |
|---|---|
| Ctrl+O, Ctrl+V | Open, paste |
| Ctrl+S, Ctrl+Shift+S | Save, save as |
| F | Show only the translation, or both images |
| Ctrl+L | Show or hide the log |
| Mouse wheel, drag | Zoom, move |

### Choices

- **Reader:** PP-OCRv6 is the default for screenshots. Manga uses its own detector in two sizes.
- **Translator:** LFM2 is the default. OPUS-MT is faster, but gets confused by longer text.
- **Device:** the CPU is the default. See [GPU](#gpu) for the other choice.

The log lists every step with sizes and times. It never contains text from your images and is not
written to disk.

![The app window with the log open below the images, listing each step with its time](docs/images/log.png)

### Command line

```
uv run python -m image_translator.cli --type screenshot INPUT OUTPUT.png
```

`--help` lists the options for the models, the device and the log.

### Checking an installation

```
uv run image-translator --check
```

This translates two built-in samples and prints one line per step. It downloads any missing models.
Please include its output when you report a problem.

## GPU

GPU reading is implemented and works on the one card it was tried with, an NVIDIA RTX 3050 Ti laptop
GPU on Linux. Other cards are untested, so some tinkering may be needed. The CPU is the default and
the recommended choice, because it works on the widest range of computers.

The GPU makes reading faster; translation always runs on the CPU. You need an NVIDIA card and its
driver. If the GPU cannot be used, the CPU takes over and the status line says why.

## Known limits

- Only Japanese to English.
- The models are small. Expect mistakes, above all with slang, names and explicit terms. Nothing is
  filtered or censored on purpose.
- Text over detailed artwork leaves a visible patch of plain color. In manga, the patch can cut
  small gaps into the outline of a speech bubble.
- English that does not fit its space is shortened in the image; pointing at it shows all of it.
- Images over 50 MB or 50 megapixels are refused.
- A model download cannot be cancelled. Closing the window during one takes about 5 seconds.

## Models and licenses

| Used for | Model | License |
|---|---|---|
| Finding and reading text in screenshots | [PP-OCR](https://github.com/PaddlePaddle/PaddleOCR) v4, v5 and v6, converted by [RapidOCR](https://github.com/RapidAI/RapidOCR) | Apache-2.0 |
| Finding text in manga | [comic-text-and-bubble-detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector) | Apache-2.0 |
| Reading manga | [manga-ocr](https://huggingface.co/kha-white/manga-ocr-base), [ONNX version](https://huggingface.co/mayocream/manga-ocr-onnx) | Apache-2.0 |
| Translating | [LFM2-350M-ENJP-MT](https://huggingface.co/LiquidAI/LFM2-350M-ENJP-MT-GGUF) by Liquid AI | [LFM 1.0](https://huggingface.co/LiquidAI/LFM2-350M-ENJP-MT-GGUF/blob/main/LICENSE) |
| Translating | [OPUS-MT ja-en](https://github.com/Helsinki-NLP/OPUS-MT) (2019-12-18) by the University of Helsinki, converted to CTranslate2 | Apache-2.0 or CC BY 4.0 |

LFM 1.0 does not cover commercial use by organizations with an annual revenue of 10 million US
dollars or more.

## Development

[CONTRIBUTING.md](CONTRIBUTING.md) explains the setup, the tests and the source folders. This project
was written with AI, see [AI_DISCLOSURE.md](AI_DISCLOSURE.md).

## License

[GPL-3.0-or-later](LICENSE). You may use, change and share this app. If you distribute it or a changed
version, you must offer the source code under the same license. The models have their own licenses,
listed above.
