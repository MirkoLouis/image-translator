"""Translate with the OPUS-MT Japanese-to-English model through CTranslate2."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import ctranslate2
import sentencepiece

from image_translator.model_store import ModelError, ModelStore
from image_translator.translators.base import split_sentences

BEAM_SIZE = 2
MAX_DECODING_LENGTH = 256
THREADS = 6


class OpusTranslator:
    """Sentence-by-sentence translation, all sentences in one batch."""

    def __init__(self, store: ModelStore, device: Literal["cpu", "cuda"] = "cpu") -> None:
        """Load the model and both tokenizers on the given device."""
        directory = store.ensure_opus()
        self._device = device
        with self._gpu_errors():
            self._engine = ctranslate2.Translator(
                str(directory),
                device=device,
                compute_type="int8" if device == "cpu" else "default",
                intra_threads=THREADS,
            )
        self._source = sentencepiece.SentencePieceProcessor(
            model_file=str(directory / "source.spm")
        )
        self._target = sentencepiece.SentencePieceProcessor(
            model_file=str(directory / "target.spm")
        )

    def translate(self, texts: list[str]) -> list[str | None]:
        """Translate each text; None if it is blank or any sentence fails or is cut off."""
        grouped = [split_sentences(text) for text in texts]
        translated = iter(self._translate_sentences([s for group in grouped for s in group]))
        return [_join([next(translated) for _ in group]) for group in grouped]

    def _translate_sentences(self, sentences: list[str]) -> list[str]:
        """Run one batch through the engine."""
        if not sentences:
            return []
        batch = [self._source.encode(sentence, out_type=str) for sentence in sentences]
        with self._gpu_errors():
            results = self._engine.translate_batch(
                batch, beam_size=BEAM_SIZE, max_decoding_length=MAX_DECODING_LENGTH
            )
        return [self._decode(result.hypotheses[0]) for result in results]

    def _decode(self, pieces: list[str]) -> str:
        """The sentence in English, or nothing if the output was cut off."""
        # A reply that fills the limit would read as a complete translation.
        if len(pieces) >= MAX_DECODING_LENGTH:
            return ""
        return self._target.decode(pieces).strip()

    @contextmanager
    def _gpu_errors(self) -> Iterator[None]:
        """Explain engine failures on the GPU; CUDA libraries may load only on first use."""
        try:
            yield
        except (RuntimeError, ValueError) as error:
            if self._device != "cuda":
                raise
            # The engine's message is left out, as it could quote what was being translated.
            raise ModelError(
                f"The translation model could not use the GPU ({type(error).__name__}). "
                "Use the CPU instead."
            ) from error


def _join(sentences: list[str]) -> str | None:
    """One block's translation; a partly translated block would mislead the reader."""
    if not sentences or not all(sentences):
        return None
    return " ".join(sentences)
