"""Translate with the small LFM2 Japanese-to-English model through llama.cpp."""

import contextlib
import os

from image_translator import model_catalog
from image_translator.model_store import ModelError, ModelStore

SYSTEM_PROMPT = "Translate to English."
CONTEXT_TOKENS = 2048
MAX_TOKENS = 256
THREADS = 6
INSTALL_MESSAGE = (
    "The LFM2 translator is not installed. Run: uv sync --group lfm2, "
    "then start with: uv run --group lfm2"
)


class Lfm2Translator:
    """Translation of each text as its own chat request."""

    def __init__(self, store: ModelStore) -> None:
        """Load the model on the CPU; llama-cpp-python is an optional install."""
        try:
            import llama_cpp
        except ImportError as error:
            raise ModelError(INSTALL_MESSAGE) from error
        path = store.ensure(model_catalog.LFM2_GGUF)
        # llama.cpp prints some load messages even with verbose=False.
        with open(os.devnull, "w") as sink, contextlib.redirect_stderr(sink):
            self._model = llama_cpp.Llama(
                model_path=str(path),
                n_ctx=CONTEXT_TOKENS,
                n_threads=THREADS,
                n_threads_batch=THREADS,
                verbose=False,
            )

    def translate(self, texts: list[str]) -> list[str | None]:
        """Translate each text; None if it is blank or cannot be translated whole."""
        return [self._translate_one(text.strip()) for text in texts]

    def _translate_one(self, text: str) -> str | None:
        """Ask the model for one translation, carrying nothing over from earlier texts."""
        if not text:
            return None
        self._model.reset()
        try:
            response = self._model.create_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                temperature=0.5,
                min_p=0.1,
                top_p=1.0,
                repeat_penalty=1.05,
                seed=0,
                max_tokens=MAX_TOKENS,
            )
        except ValueError:
            # llama.cpp raises this when a text does not fit the context window.
            return None
        choice = response["choices"][0]
        # A reply cut off at the token limit would read as a complete translation.
        if choice["finish_reason"] == "length":
            return None
        return (choice["message"]["content"] or "").strip() or None
