"""Find speech bubbles and text on a manga page with an RT-DETR ONNX model."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image

from image_translator import model_catalog
from image_translator.blocks import Box
from image_translator.model_store import ModelStore
from image_translator.readers.onnx_session import create_session

INPUT_SIZE = (640, 640)
MIN_SCORE = 0.4
# Undocumented for the small model; measured to box text much more tightly than plain 0-1.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
# Model label numbers in order.
_KINDS = ("bubble", "bubble_text", "free_text")
_MODELS = {"large": model_catalog.BUBBLE_LARGE, "small": model_catalog.BUBBLE_SMALL}


@dataclass(frozen=True)
class Detection:
    """One found region and the model's score for it."""

    kind: Literal["bubble", "bubble_text", "free_text"]
    box: Box
    score: float


class BubbleDetector:
    """Detector of bubbles, text in bubbles and free text."""

    def __init__(
        self,
        store: ModelStore,
        size: Literal["large", "small"] = "large",
        providers: list[str] | None = None,
    ) -> None:
        """Load the large or small model."""
        self._normalize = size == "small"
        self._session = create_session(store.ensure(_MODELS[size]), providers)

    def session_providers(self) -> list[list[str]]:
        """The active providers of the model's session."""
        return [self._session.get_providers()]

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Return the regions found in an RGB image, boxes in its own pixels."""
        height, width = image.shape[:2]
        labels, boxes, scores = self._session.run(
            ["labels", "boxes", "scores"],
            {
                "images": _to_pixels(image, self._normalize),
                "orig_target_sizes": np.array([[width, height]], np.int64),
            },
        )
        found = []
        for label, corners, score in zip(labels[0], boxes[0], scores[0], strict=True):
            if score < MIN_SCORE:
                continue
            box = Box.enclosing(*corners).clamped(width, height)
            if box.width <= 0 or box.height <= 0:
                continue
            found.append(Detection(_KINDS[label], box, float(score)))
        return found


def _to_pixels(image: np.ndarray, normalize: bool) -> np.ndarray:
    """Stretch to the model's size, without padding, as a batch of one."""
    resized = Image.fromarray(image).resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, np.float32) / 255
    if normalize:
        pixels = (pixels - IMAGENET_MEAN) / IMAGENET_STD
    return pixels.transpose(2, 0, 1)[None]
