"""The interface every reader offers the pipeline."""

from typing import Protocol

import numpy as np

from image_translator.blocks import TextBlock


class Reader(Protocol):
    """Finds and reads the text in an RGB image."""

    def read(self, image: np.ndarray) -> list[TextBlock]:
        """Return the text blocks found in the image."""
        ...

    def session_providers(self) -> list[list[str]]:
        """The active execution providers of every model session the reader runs on."""
        ...
