"""Configuration pytest commune (V2)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402


def make_synthetic_ecg(
    height: int = 600, width: int = 400, seed: int = 0,
    n_cycles: float = 6.0, base_amp: float = 40.0, qrs_amp: float = 60.0,
) -> np.ndarray:
    """Crée une image ECG synthétique (fond blanc, grille, tracé noir)."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    # grille type papier ECG
    for x in range(0, width, 20):
        cv2.line(img, (x, 0), (x, height), (245, 220, 220), 1)
    for y in range(0, height, 20):
        cv2.line(img, (0, y), (width, y), (245, 220, 220), 1)
    # tracé synthétique avec un complexe QRS
    t = np.linspace(0, n_cycles * np.pi, width)
    y = height // 2 + (
        base_amp * np.sin(t)
        + qrs_amp * np.sin(5 * t) * np.exp(-((t % (2 * np.pi)) - np.pi) ** 2 / 0.05)
    ).astype(int)
    y = y + rng.integers(-2, 3, size=width)
    pts = np.stack([np.arange(width), np.clip(y, 0, height - 1)], axis=1).astype(np.int32)
    cv2.polylines(img, [pts], isClosed=False, color=(0, 0, 0), thickness=2)
    return img


@pytest.fixture(scope="session")
def synthetic_ecg_path(tmp_path_factory) -> Path:
    """Écrit une image ECG synthétique sur disque et retourne son chemin."""
    folder = tmp_path_factory.mktemp("ecg_imgs")
    path = folder / "synthetic_ecg.png"
    img = make_synthetic_ecg()
    ok = cv2.imwrite(str(path), img)
    assert ok, "Impossible d'écrire l'image synthétique"
    return path


@pytest.fixture(scope="session")
def synthetic_images_with_copies(tmp_path_factory):
    """Deux copies exactes + une image différente (pour la déduplication)."""
    folder = tmp_path_factory.mktemp("dups")
    img = make_synthetic_ecg(seed=1)
    # tracé très différent (fréquence et amplitude) pour chuter la corrélation
    img2 = make_synthetic_ecg(seed=2, n_cycles=20.0, base_amp=120.0, qrs_amp=150.0)
    p1 = folder / "a.png"
    p2 = folder / "b.png"
    p3 = folder / "c.png"
    cv2.imwrite(str(p1), img)
    cv2.imwrite(str(p2), img)
    cv2.imwrite(str(p3), img2)
    return p1, p2, p3
