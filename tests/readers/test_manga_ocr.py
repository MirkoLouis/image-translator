"""Tests for the manga-ocr recognizer."""

import math
from pathlib import Path

import numpy as np
import pytest

from image_translator import model_catalog
from image_translator.model_store import ModelStore
from image_translator.readers import manga_ocr
from image_translator.readers.manga_ocr import MangaOcr

# Ids 0-4 are the special tokens, as in the real vocabulary.
TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "あ", "い", "##う", "\u2028"]
END = 3


class _FakeStore:
    """Serves a CRLF vocabulary from tmp_path and made-up model paths."""

    def __init__(self, directory):
        """Write the vocabulary file."""
        self.vocabulary = directory / "vocab.txt"
        self.vocabulary.write_bytes("".join(f"{t}\r\n" for t in TOKENS).encode())

    def ensure(self, file):
        """Return the vocabulary or a made-up model path."""
        if file == model_catalog.MANGA_VOCAB:
            return self.vocabulary
        return Path("/models") / file.name


class _FakeEncoder:
    """Passes each row's first pixel on so the decoder can tell rows apart."""

    def __init__(self):
        """Start with no batches seen."""
        self.batches = []

    def run(self, output_names, feeds):
        """Return one hidden state per row."""
        pixels = feeds["pixel_values"]
        self.batches.append(pixels)
        return [pixels[:, :1, 0, :1]]


class _FakeDecoder:
    """Follows a script of (token, probability) per row, chosen by the row's brightness."""

    def __init__(self, scripts):
        """Keep the scripts, keyed by the encoded first pixel."""
        self.scripts = scripts
        self.steps = 0

    def run(self, output_names, feeds):
        """Return logits whose softmax gives the scripted probability."""
        self.steps += 1
        step = feeds["input_ids"].shape[1] - 1
        logits = np.zeros((len(feeds["input_ids"]), step + 1, len(TOKENS)), np.float32)
        for row, state in enumerate(feeds["encoder_hidden_states"]):
            script = self.scripts[round(float(state[0, 0]))]
            token, probability = script[min(step, len(script) - 1)]
            others = (1 - probability) / (len(TOKENS) - 1)
            logits[row, -1] = np.log(np.full(len(TOKENS), others))
            logits[row, -1, token] = math.log(probability)
        return [logits]


def _recognizer(monkeypatch, tmp_path, scripts):
    """A MangaOcr over fake sessions, with the fakes it created."""
    fakes = {"encoder": _FakeEncoder(), "decoder": _FakeDecoder(scripts)}

    def build(path, providers=None):
        """Hand out the fake matching the file."""
        return fakes["encoder" if path.name == model_catalog.MANGA_ENCODER.name else "decoder"]

    monkeypatch.setattr(manga_ocr, "create_session", build)
    return MangaOcr(_FakeStore(tmp_path)), fakes


def _crop(value):
    """A small flat RGB crop; black encodes to -1 and white to 1."""
    return np.full((10, 20, 3), value, np.uint8)


def test_recognize_nothing_returns_empty_list(monkeypatch, tmp_path):
    """No crops means no model runs."""
    recognizer, fakes = _recognizer(monkeypatch, tmp_path, {})
    assert recognizer.recognize([]) == []
    assert fakes["encoder"].batches == [] and fakes["decoder"].steps == 0


def test_vocabulary_tokens_have_no_line_endings(monkeypatch, tmp_path):
    """CRLF is stripped and only newlines separate tokens."""
    recognizer, _ = _recognizer(monkeypatch, tmp_path, {})
    assert recognizer._tokens == TOKENS


def test_crops_become_grayscale_224_in_minus_one_to_one(monkeypatch, tmp_path):
    """Colour is removed, the size is fixed and the range is [-1, 1]."""
    recognizer, fakes = _recognizer(
        monkeypatch, tmp_path, {value: [(END, 0.9)] for value in (-1, 0, 1)}
    )
    red = np.zeros((30, 7, 3), np.uint8)
    red[..., 0] = 255
    recognizer.recognize([_crop(0), _crop(255), red])
    (pixels,) = fakes["encoder"].batches
    assert pixels.shape == (3, 3, 224, 224) and pixels.dtype == np.float32
    assert np.all(pixels[0] == -1) and np.all(pixels[1] == 1)
    assert np.array_equal(pixels[2, 0], pixels[2, 1]) and np.array_equal(pixels[2, 0], pixels[2, 2])


def test_decoding_drops_special_tokens_and_ignores_ended_rows(monkeypatch, tmp_path):
    """A finished row keeps its text and confidence while the batch goes on."""
    scripts = {
        -1: [(5, 0.8), (END, 0.8)],
        1: [(1, 0.5), (6, 0.5), (7, 0.5), (END, 0.5)],
    }
    recognizer, fakes = _recognizer(monkeypatch, tmp_path, scripts)
    (short, long) = recognizer.recognize([_crop(0), _crop(255)])
    assert short[0] == "あ" and short[1] == pytest.approx(0.8, abs=1e-4)
    assert long[0] == "いう" and long[1] == pytest.approx(0.5, abs=1e-4)
    assert fakes["decoder"].steps == 4


def test_confidence_is_the_geometric_mean(monkeypatch, tmp_path):
    """Every generated token, the end token included, counts once."""
    recognizer, _ = _recognizer(monkeypatch, tmp_path, {1: [(5, 0.9), (END, 0.4)]})
    ((_, confidence),) = recognizer.recognize([_crop(255)])
    assert confidence == pytest.approx(math.sqrt(0.36), abs=1e-4)


def test_token_limit_gives_zero_confidence(monkeypatch, tmp_path):
    """Text that never ends is cut at 128 tokens and not trusted."""
    recognizer, fakes = _recognizer(monkeypatch, tmp_path, {1: [(5, 0.9)]})
    ((text, confidence),) = recognizer.recognize([_crop(255)])
    assert text == "あ" * 128 and confidence == 0.0
    assert fakes["decoder"].steps == 128


def test_crops_are_encoded_in_batches_of_eight_in_order(monkeypatch, tmp_path):
    """Seventeen crops take three batches and keep their order."""
    recognizer, fakes = _recognizer(
        monkeypatch, tmp_path, {-1: [(5, 0.9), (END, 0.9)], 1: [(6, 0.9), (END, 0.9)]}
    )
    values = [0, 255] * 8 + [0]
    results = recognizer.recognize([_crop(value) for value in values])
    assert [len(batch) for batch in fakes["encoder"].batches] == [8, 8, 1]
    assert [text for text, _ in results] == ["あ", "い"] * 8 + ["あ"]


@pytest.mark.models
def test_batched_reading_matches_single_reading():
    """Neighbours in a batch do not change a crop's text or confidence."""
    recognizer = MangaOcr(ModelStore(allow_download=False))
    blank = np.full((60, 60, 3), 255, np.uint8)
    dark = np.zeros((40, 120, 3), np.uint8)
    together = recognizer.recognize([blank, dark])
    for crop, (text, confidence) in zip((blank, dark), together, strict=True):
        ((alone_text, alone_confidence),) = recognizer.recognize([crop])
        assert text == alone_text
        assert confidence == pytest.approx(alone_confidence, abs=1e-3)


def test_session_providers_reports_encoder_and_decoder(monkeypatch, tmp_path):
    """Both sessions are listed, encoder first."""
    recognizer, fakes = _recognizer(monkeypatch, tmp_path, {})
    for name, session in fakes.items():
        session.get_providers = lambda name=name: [name]
    assert recognizer.session_providers() == [["encoder"], ["decoder"]]
