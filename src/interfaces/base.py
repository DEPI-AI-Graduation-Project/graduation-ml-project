
from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np


@dataclass
class Box:
    """Bounding box returned by the detector."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    track_id: Optional[int] = None


@dataclass
class FrameResult:
    """Complete result produced by the pipeline for one frame."""

    timestamp: float
    boxes: list[Box]
    fight_prob: float
    alert: bool

    # proposed, pending team review
    active_region: Optional[Box] = None


@runtime_checkable
class Detector(Protocol):
    """Frame-level detection interface."""

    def detect(self, frame: np.ndarray) -> list[Box]:
        ...


@runtime_checkable
class Classifier(Protocol):
    """Video-window classification interface."""

    def predict(self, window: np.ndarray) -> float:
        """
        Predict fight probability from preprocessed frames.
        Expected shape: (T, H, W, 3)
        """
        ...


@runtime_checkable
class Pipeline(Protocol):
    """Complete detection and classification pipeline."""

    def process(self, frame: np.ndarray) -> FrameResult:
        ...
