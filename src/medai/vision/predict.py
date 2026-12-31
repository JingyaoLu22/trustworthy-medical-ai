"""A calibrated checkpoint that answers for one photo at a time. The API and the agent share it."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from medai.utils import pick_device
from medai.vision.data import MELANOMA, build_transform
from medai.vision.explain import explain
from medai.vision.models import load_checkpoint

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 25_000_000


class BadImage(ValueError):
    def __init__(self, message: str, too_large: bool = False):
        super().__init__(message)
        self.too_large = too_large


def read_image(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise BadImage("The photo is larger than 8 MB.", too_large=True)
    try:
        img = Image.open(io.BytesIO(data), formats=["PNG", "JPEG"])
        if img.width * img.height > MAX_PIXELS:  # checked before any pixel is decoded
            raise BadImage("The photo has more than 25 million pixels.", too_large=True)
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise BadImage("The file is not a readable PNG or JPEG photo.") from e


@dataclass(frozen=True)
class Prediction:
    decision: str  # a class name, or "refer" when the model is not confident enough
    confidence: float
    probabilities: dict[str, float]
    melanoma_alert: bool
    heatmap: np.ndarray | None = None

    def finding(self) -> dict:
        """The part that the agent works with, as plain JSON types."""
        return {
            "decision": self.decision,
            "confidence": round(self.confidence, 3),
            "melanoma_alert": self.melanoma_alert,
        }


class Predictor:
    def __init__(self, checkpoint: str | Path):
        self.device = pick_device()
        self.model, self.meta = load_checkpoint(checkpoint, self.device)
        missing = {"temperature", "abstain_threshold", "melanoma_threshold"} - self.meta.keys()
        if missing:
            raise RuntimeError(f"Run `medai vision-eval` first; checkpoint lacks {sorted(missing)}")
        self.transform = build_transform(train=False)

    def __call__(self, img: Image.Image, heatmap: bool = False) -> Prediction:
        x = self.transform(img)[None].to(self.device)
        with torch.no_grad():
            logits = self.model(x)[0].float()
        probs = (logits / self.meta["temperature"]).softmax(dim=0).cpu().numpy()
        names = self.meta["class_names"]
        top = int(probs.argmax())
        sure = probs[top] >= self.meta["abstain_threshold"]
        return Prediction(
            decision=names[top] if sure else "refer",
            confidence=float(probs[top]),
            probabilities={n: float(p) for n, p in zip(names, probs, strict=True)},
            melanoma_alert=bool(probs[MELANOMA] >= self.meta["melanoma_threshold"]),
            heatmap=explain(self.model, x)[0].cpu().numpy() if heatmap else None,
        )
