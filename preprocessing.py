# =============================================================================
# PREPROCESSING.PY — Prétraitement des images ECG (V2)
# =============================================================================
"""
Prétraitement reproductible et non destructif des images ECG.

Pipeline V2 :
1. lecture de l'image en niveaux de gris ;
2. redimensionnement **avec conservation du ratio d'aspect** (letterbox) :
   le tracé n'est pas étiré (la V1 écrasait 2213x1572 vers 224x224, soit une
   distorsion anisotrope de ~40 % entre l'axe temps et l'axe amplitude) ;
3. aucune exaltation de contraste (CLAHE) ni débruitage bilatéral par défaut :
   ces opérations peuvent créer ou masquer un sus-décalage ST / une onde Q
   (elles restent disponibles pour des études d'ablation) ;
4. normalisation en flottants [0, 1] (canal unique).

Le modèle applique ensuite explicitement ``Rescaling(255.0)`` car EfficientNet
(Keras) attend des pixels dans [0, 255].
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from config import Config


@dataclass(frozen=True)
class PreprocessMeta:
    """Métadonnées géométriques du prétraitement (traçabilité)."""

    original_shape: Tuple[int, int]          # (hauteur, largeur) source
    content_shape: Tuple[int, int]           # (hauteur, largeur) après resize
    target_size: int
    scale: float
    pad_top: int
    pad_left: int
    keep_aspect_ratio: bool
    use_clahe: bool
    use_denoise: bool

    def to_dict(self) -> dict:
        return asdict(self)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convertit une image BGR / BGRA / grise en niveaux de gris uint8."""
    if image is None:
        raise ValueError("Image None : impossible de convertir en niveaux de gris.")
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0].astype(np.uint8, copy=False)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Format d'image non géré : shape={image.shape}")


def letterbox_resize(
    gray: np.ndarray,
    target_size: int,
    pad_value: int = Config.PAD_VALUE,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Redimensionne en conservant le ratio d'aspect et complète avec une bordure.

    Returns:
        (image_carrée, échelle_appliquée, (pad_top, pad_left))
    """
    if gray.ndim != 2:
        raise ValueError("letterbox_resize attend une image 2D (niveaux de gris).")
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Image vide.")

    scale = target_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    # INTER_AREA est le choix recommandé pour réduire une image.
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interpolation)

    canvas = np.full((target_size, target_size), pad_value, dtype=np.uint8)
    pad_top = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2
    canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
    return canvas, float(scale), (int(pad_top), int(pad_left))


class ECGPreprocessor:
    """Prétraiteur d'images ECG (interface compatible V1 en lecture)."""

    def __init__(
        self,
        config=Config,
        keep_aspect_ratio: Optional[bool] = None,
        use_clahe: Optional[bool] = None,
        use_denoise: Optional[bool] = None,
    ) -> None:
        self.config = config
        self.keep_aspect_ratio = (
            config.KEEP_ASPECT_RATIO if keep_aspect_ratio is None else keep_aspect_ratio
        )
        self.use_clahe = config.USE_CLAHE if use_clahe is None else use_clahe
        self.use_denoise = config.USE_DENOISE if use_denoise is None else use_denoise

    # ------------------------------------------------------------------ #
    def pretraiter_avec_meta(self, image: np.ndarray):
        """Prétraite une image et retourne (image_prête, métadonnées)."""
        gray = to_grayscale(image)
        original_shape = (int(gray.shape[0]), int(gray.shape[1]))
        size = int(self.config.IMG_SIZE)

        if self.use_denoise:
            gray = cv2.bilateralFilter(
                gray,
                d=self.config.BILATERAL_D,
                sigmaColor=self.config.BILATERAL_SIGMA_COLOR,
                sigmaSpace=self.config.BILATERAL_SIGMA_SPACE,
            )

        if self.use_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=self.config.CLAHE_CLIP_LIMIT,
                tileGridSize=self.config.CLAHE_TILE_GRID_SIZE,
            )
            gray = clahe.apply(gray)

        if self.keep_aspect_ratio:
            canvas, scale, (pad_top, pad_left) = letterbox_resize(
                gray, size, pad_value=self.config.PAD_VALUE
            )
            content_shape = (int(gray.shape[0]), int(gray.shape[1]))
        else:
            # Option historique V1 (déformante) — conservée pour ablation.
            canvas = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
            scale = 0.0
            pad_top = pad_left = 0
            content_shape = (size, size)

        img = canvas.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=-1)

        meta = PreprocessMeta(
            original_shape=original_shape,
            content_shape=content_shape,
            target_size=size,
            scale=float(scale),
            pad_top=int(pad_top),
            pad_left=int(pad_left),
            keep_aspect_ratio=bool(self.keep_aspect_ratio),
            use_clahe=bool(self.use_clahe),
            use_denoise=bool(self.use_denoise),
        )
        return img, meta

    def pretraiter_image(self, image: np.ndarray) -> np.ndarray:
        """Prétraite une image (BGR ou grise) -> float32 (224, 224, 1) dans [0, 1]."""
        img, _ = self.pretraiter_avec_meta(image)
        return img

    # ------------------------------------------------------------------ #
    def charger_image(self, chemin: str | Path):
        """Charge une image depuis le disque en niveaux de gris.

        Returns:
            (image_prête, métadonnées) ou (None, None) si illisible.
        """
        chemin = Path(chemin)
        if not chemin.exists():
            return None, None
        gray = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return None, None
        return self.pretraiter_avec_meta(gray)


# ------------------------------------------------------------------------- #
# Fonctions utilitaires (compatibilité et usage direct)
# ------------------------------------------------------------------------- #
def preprocess_image(image: np.ndarray, **kwargs) -> np.ndarray:
    """Raccourci fonctionnel autour de ``ECGPreprocessor``."""
    return ECGPreprocessor(**kwargs).pretraiter_image(image)


def preprocess_path(path: str | Path, **kwargs) -> Optional[np.ndarray]:
    """Charge et prétraite une image depuis un chemin (None si illisible)."""
    img, _ = ECGPreprocessor(**kwargs).charger_image(path)
    return img


__all__ = [
    "ECGPreprocessor",
    "PreprocessMeta",
    "letterbox_resize",
    "preprocess_image",
    "preprocess_path",
    "to_grayscale",
]
