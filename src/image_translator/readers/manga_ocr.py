"""Read cropped manga text with the manga-ocr ONNX encoder and decoder."""

import math
from pathlib import Path

import numpy as np
from PIL import Image

from image_translator import model_catalog
from image_translator.model_store import ModelStore
from image_translator.readers.onnx_session import create_session

INPUT_SIZE = (224, 224)
BATCH_SIZE = 8
MAX_TOKENS = 128
PAD_TOKEN = 0
START_TOKEN = 2
END_TOKEN = 3
# Ids up to this one are markers, not text.
LAST_SPECIAL_TOKEN = 4


class MangaOcr:
    """Recognizer for Japanese text, vertical or horizontal."""

    def __init__(self, store: ModelStore, providers: list[str] | None = None) -> None:
        """Load the encoder, the decoder and the vocabulary."""
        self._encoder = create_session(store.ensure(model_catalog.MANGA_ENCODER), providers)
        self._decoder = create_session(store.ensure(model_catalog.MANGA_DECODER), providers)
        self._tokens = _load_tokens(store.ensure(model_catalog.MANGA_VOCAB))

    def session_providers(self) -> list[list[str]]:
        """The active providers of the encoder's and the decoder's sessions."""
        return [self._encoder.get_providers(), self._decoder.get_providers()]

    def recognize(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        """Return the text and confidence of each non-empty RGB crop."""
        results = []
        for start in range(0, len(crops), BATCH_SIZE):
            results += self._recognize_batch(crops[start : start + BATCH_SIZE])
        return results

    def _recognize_batch(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        """Decode greedily until every row has ended or the token limit is reached."""
        pixels = np.stack([_to_pixels(crop) for crop in crops])
        (hidden,) = self._encoder.run(["last_hidden_state"], {"pixel_values": pixels})
        rows = np.arange(len(crops))
        tokens = np.full((len(crops), 1), START_TOKEN, np.int64)
        log_sums = np.zeros(len(crops))
        counts = np.zeros(len(crops))
        ended = np.zeros(len(crops), bool)
        for _ in range(MAX_TOKENS):
            (logits,) = self._decoder.run(
                ["logits"], {"input_ids": tokens, "encoder_hidden_states": hidden}
            )
            last = logits[:, -1]
            chosen = last.argmax(axis=-1)
            log_probabilities = last[rows, chosen] - np.logaddexp.reduce(last, axis=-1)
            log_sums[~ended] += log_probabilities[~ended]
            counts[~ended] += 1
            chosen[ended] = PAD_TOKEN
            tokens = np.column_stack([tokens, chosen])
            ended |= chosen == END_TOKEN
            if ended.all():
                break
        return [
            (self._to_text(row[1:]), math.exp(total / count) if done else 0.0)
            for row, total, count, done in zip(tokens, log_sums, counts, ended, strict=True)
        ]

    def _to_text(self, token_ids: np.ndarray) -> str:
        """Join the tokens' text, leaving out markers and word-piece prefixes."""
        return "".join(
            self._tokens[token].removeprefix("##")
            for token in token_ids
            if token > LAST_SPECIAL_TOKEN
        )


def _load_tokens(path: Path) -> list[str]:
    """One token per line; only newlines separate, since tokens may be exotic spaces."""
    lines = path.read_bytes().decode("utf-8").removesuffix("\n").split("\n")
    return [line.removesuffix("\r") for line in lines]


def _to_pixels(crop: np.ndarray) -> np.ndarray:
    """Make a crop grayscale, three-channel, 224x224 and in [-1, 1]."""
    gray = Image.fromarray(crop).convert("L").resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, np.float32) / 127.5 - 1
    return np.repeat(pixels[None], 3, axis=0)
