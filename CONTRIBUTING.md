# Contributing

Bug reports, fixes and results from other graphics cards are welcome.

**Do not attach private or copyrighted images**, or their text, to issues and pull requests. Describe
the problem, or show it with one of the sample images in `src/image_translator/samples`.

## Setup

You need Linux on x86-64, [uv](https://docs.astral.sh/uv/) and a C/C++ compiler (`build-essential`
on Ubuntu). uv downloads Python 3.14 if you do not have it.

```
git clone https://github.com/MirkoLouis/image-translator.git
cd image-translator
uv run image-translator
```

This installs the group `gpu`, which also works on a computer without an NVIDIA card but takes about
3 GB. To work without NVIDIA's libraries, use the group `cpu`, as the automatic checks do:

```
uv sync --no-default-groups --group cpu --group dev
uv run --no-sync image-translator
```

Keep `--no-sync` in later commands, otherwise uv switches back to the default groups.

## Checks

```
uv run ruff check src tests benchmarks scripts
uv run pytest -n 4 -m "not models and not gpu" --basetemp=.pytest_tmp_unit
uv run pytest -m models --basetemp=.pytest_tmp_models
uv run pytest -m gpu --basetemp=.pytest_tmp_gpu
```

Only the first two run on GitHub. The `models` tests need all models, about 1.1 GB, which
`uv run python -m image_translator.model_store --all` downloads. The `gpu` tests need a working NVIDIA
GPU. Say in your pull request which of them you ran.

## Where things are

| Path | Contents |
|---|---|
| `src/image_translator/pipeline.py` | Runs reading, translating and the fallback to the CPU |
| `src/image_translator/readers/` | Finds and reads text, one reader per image type |
| `src/image_translator/translators/` | LFM2 and OPUS-MT |
| `src/image_translator/overlay.py` | Covers the original text and draws the English |
| `src/image_translator/text_font.py`, `fonts/` | Measures and draws text with the bundled fonts |
| `src/image_translator/model_catalog.py`, `model_store.py` | Model addresses and hashes; download and checks |
| `src/image_translator/options.py` | The choices offered in the window |
| `src/image_translator/ui/` | The window |
| `benchmarks/run_benchmark.py` | Compares models on your own images, which git ignores |
| `scripts/` | Draw the sample and test images |
| `docs/superpowers/` | Designs and plans |

## Adding a model

1. Add its files to `model_catalog.py`, with an address that names a fixed version, and the SHA-256.
   List them in `ALL_FILES` too, so that `model_store --all` downloads them.
2. Write a class that follows `readers/base.py` or `translators/base.py`.
3. Add the choice to `options.py` and create it in `pipeline.py`.
4. Add a `models` test, and the model with its license to the table in the README.

## Pull requests

- Branch from `main` and keep to one topic.
- Add a test that fails without your change.
- Never log or store text from an image. Logs hold sizes, counts and times only.
- Write commit subjects like `fix: keep the zoom when the image changes`.
- Say whether you used AI. This project does too, see [AI_DISCLOSURE.md](AI_DISCLOSURE.md).

By contributing you agree to license your work under the GPL, version 3 or later.
