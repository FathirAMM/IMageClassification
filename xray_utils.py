"""Helpers for the COVID-19 vs Normal chest X-ray classifier (numpy only, easy to test)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

IMAGE_SIZE = 100
CLASSES = {0: "Normal", 1: "COVID-19"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def list_images(folder: Path) -> List[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def stratified_split(labels, test_size: float = 0.2, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Index arrays (train, test) that keep the class balance the same in both parts.

    The notebook used a plain random split with no seed, so results changed every run.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train, test = [], []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size)))
        test.extend(idx[:n_test])
        train.extend(idx[n_test:])
    return np.sort(np.array(train)), np.sort(np.array(test))


def class_weights(labels) -> Dict[int, float]:
    """Balanced weights so the rarer class (COVID-19, ~26% of images) isn't ignored."""
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    return {int(c): float(total / (len(classes) * n)) for c, n in zip(classes, counts)}


def binary_report(y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    """Accuracy alone hides how many COVID cases are missed, so report recall too."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob).ravel() >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    def safe(a, b):
        return a / b if b else 0.0

    precision, recall = safe(tp, tp + fp), safe(tp, tp + fn)
    return {
        "accuracy": safe(tp + tn, len(y_true)),
        "precision_covid": precision,
        "recall_covid": recall,
        "specificity": safe(tn, tn + fp),
        "f1_covid": safe(2 * precision * recall, precision + recall),
        "baseline_accuracy": safe(max((y_true == 0).sum(), (y_true == 1).sum()), len(y_true)),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
