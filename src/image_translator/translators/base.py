"""The interface every translator offers the pipeline."""

import re
from typing import Protocol

# A sentence runs to its end marks, plus any bracket or quote closing right after them.
_SENTENCE = re.compile(r"[^。！？!?…]*(?:[。！？!?…]+[」』）)]*)+|[^。！？!?…]+")


class Translator(Protocol):
    """Translates Japanese texts into English."""

    def translate(self, texts: list[str]) -> list[str | None]:
        """Return one translation per text, in order; None means it failed."""
        ...


def split_sentences(text: str) -> list[str]:
    """Split text at end marks and newlines, keeping the marks and dropping blanks."""
    return [
        sentence
        for line in text.splitlines()
        for match in _SENTENCE.findall(line)
        if (sentence := match.strip())
    ]
