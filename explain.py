# =============================================================================
# EXPLAIN.PY — Explicabilité Grad-CAM d'une prédiction (V2)
# =============================================================================
"""
Grad-CAM (Gradient-weighted Class Activation Mapping) sur la dernière couche
convolutive d'EfficientNetB0 (``top_activation``).

Objectif : visualiser les zones de l'image qui contribuent le plus à la
prédiction. C'est un outil d'inspection **qualitatif** : il ne prouve pas que
le modèle raisonne sur les ondes P-QRS-T plutôt que sur la mise en page ou
l'identification du patient.

Usage :
    python explain.py chemin/vers/image.jpg
    python explain.py image.jpg --class-index 1 --output results/gradcam_idm.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Union

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import keras

from config import Config
from model import (
    SparseMacroF1,
    apply_temperature_to_probs,
    build_gradcam_model,
    compute_gradcam,
    load_calibration,
)
from preprocessing import ECGPreprocessor


def build_figure(
    model: keras.Model,
    chemin_image: Union[str, Path],
    chemin_sortie: Union[str, Path],
    class_index: Optional[int] = None,
    preprocessor: Optional[ECGPreprocessor] = None,
    temperature: float = 1.0,
    conv_layer_name: str = "top_activation",
) -> dict:
    """Génère et sauvegarde une figure Grad-CAM ; retourne un résumé."""
    preprocessor = preprocessor or ECGPreprocessor()
    chemin_image = Path(chemin_image)
    img, _ = preprocessor.charger_image(chemin_image)
    if img is None:
        raise FileNotFoundError(f"Image introuvable ou illisible : {chemin_image}")
    original = cv2.imread(str(chemin_image), cv2.IMREAD_COLOR)

    gradcam_model = build_gradcam_model(model, conv_layer_name=conv_layer_name)
    heatmap, probs_raw = compute_gradcam(
        gradcam_model, np.expand_dims(img, axis=0), pred_index=class_index
    )
    probs = apply_temperature_to_probs(probs_raw.astype(np.float64), temperature)
    idx = int(np.argmax(probs)) if class_index is None else int(class_index)

    gray = img[:, :, 0]
    hm = cv2.resize(heatmap, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_CUBIC)
    hm = np.clip(hm, 0.0, 1.0)
    jet = plt.colormaps["jet"](hm)[..., :3]
    overlay = np.clip(0.55 * gray[..., None] + 0.45 * jet, 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    if original is not None:
        axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Image originale", fontsize=11, fontweight="bold")
    axes[0].axis("off")
    axes[1].imshow(gray, cmap="gray")
    axes[1].set_title("Prétraitement V2 (letterbox 224×224)", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    axes[2].imshow(overlay)
    axes[2].set_title(
        f"Grad-CAM — {Config.CLASSES[idx]} (p calibrée = {probs[idx]:.2f})",
        fontsize=11, fontweight="bold",
    )
    axes[2].axis("off")
    fig.suptitle(
        "Explication Grad-CAM (qualitative — ne constitue pas une validation clinique)",
        fontsize=11,
    )
    plt.tight_layout()
    chemin_sortie = Path(chemin_sortie)
    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin_sortie, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "image": str(chemin_image),
        "classe_expliquee": Config.CLASSES[idx],
        "probabilites_calibrees": {
            cls: float(p) for cls, p in zip(Config.CLASSES, probs)
        },
        "temperature": float(temperature),
        "figure": str(chemin_sortie),
    }


def main(argv: Optional[List[str]] = None) -> int:
    from utils import enable_utf8_console

    enable_utf8_console()
    parser = argparse.ArgumentParser(description="Grad-CAM sur une image ECG (V2)")
    parser.add_argument("image", help="Image ECG à expliquer")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--calibration", type=str, default=None)
    parser.add_argument("--class-index", type=int, default=None,
                        help="Classe à expliquer (défaut : classe prédite)")
    parser.add_argument("--layer", type=str, default="top_activation")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args(argv)

    model_path = Path(args.model) if args.model else Config.get_model_path()
    if not model_path.exists():
        print(f"ERREUR : modèle introuvable : {model_path}", file=sys.stderr)
        return 1
    model = keras.models.load_model(model_path, custom_objects={"SparseMacroF1": SparseMacroF1})
    calibration = load_calibration(
        Path(args.calibration) if args.calibration else None
    )
    output = Path(args.output) if args.output else Config.get_results_path(
        f"gradcam_{Path(args.image).stem}.png"
    )
    try:
        summary = build_figure(
            model, args.image, output,
            class_index=args.class_index,
            temperature=calibration["temperature"],
            conv_layer_name=args.layer,
        )
    except FileNotFoundError as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
