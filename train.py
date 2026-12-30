# =============================================================================
# TRAIN.PY — Entraînement du modèle ECG (V2)
# =============================================================================
"""
Entraînement en deux phases :

1. Tête de classification seule (EfficientNetB0 gelé), lr = 1e-3 ;
2. Fine-tuning des derniers blocs (à partir de ``block6a_expand_conv``,
   BatchNormalization gelées), lr = 1e-5.

Le meilleur modèle est choisi sur la perte de validation (val_loss, plus
stable que le macro-F1 sur 70 images de validation), sérialisé dans
``models/ecg_classifier.keras`` puis évalué sur le jeu de test (calibration
par température ajustée sur la validation, métriques + IC bootstrap, figures,
Grad-CAM, baselines).

Usage :
    python train.py                       # entraînement complet V2
    python train.py --epochs-head 5 --no-finetune --no-evaluate   # test rapide
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import keras
import numpy as np

from config import Config
from data import load_split_arrays
from model import SparseMacroF1, build_model, compile_model, enable_fine_tuning, set_global_seed


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def compute_class_weights(y_train: np.ndarray, num_classes: int = Config.NUM_CLASSES) -> Dict[int, float]:
    """Poids de classes équilibrés (sklearn, normalisés par effectif)."""
    from sklearn.utils.class_weight import compute_class_weight

    classes_present = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes_present, y=y_train)
    return {int(c): float(w) for c, w in zip(classes_present, weights)}


def _history_to_dict(history) -> Dict[str, list]:
    return {k: [float(x) for x in v] for k, v in history.history.items()}


def _load_keras_model(path: Path) -> keras.Model:
    return keras.models.load_model(path, custom_objects={"SparseMacroF1": SparseMacroF1})


# --------------------------------------------------------------------------- #
# Entraînement
# --------------------------------------------------------------------------- #
def train(
    epochs_head: int = Config.EPOCHS_HEAD,
    epochs_finetune: int = Config.EPOCHS_FINETUNE,
    fine_tune: bool = True,
    use_augmentation: bool = True,
    weights: Optional[str] = "imagenet",
    evaluate: bool = True,
    model_name: Optional[str] = None,
    output_dir: Optional[Path] = None,
    verbose: int = 2,
) -> dict:
    """Entraîne le modèle V2 et retourne l'historique complet."""
    from utils import enable_utf8_console

    enable_utf8_console()
    set_global_seed(Config.RANDOM_SEED)
    Config.ensure_dirs()
    output_dir = Path(output_dir or Config.RESULTS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # -------- Données -------- #
    print("=" * 70)
    print("ENTRAÎNEMENT V2 — EfficientNetB0 + tête Dense")
    print("=" * 70)
    X_train, y_train, _ = load_split_arrays("train")
    X_val, y_val, _ = load_split_arrays("val")
    X_test, y_test, _ = load_split_arrays("test")
    print(f"Train : {X_train.shape} | Val : {X_val.shape} | Test : {X_test.shape}")
    print("Effectifs train :", {cls: int((y_train == i).sum()) for i, cls in enumerate(Config.CLASSES)})
    print(f"Plage des pixels : [{X_train.min():.3f}, {X_train.max():.3f}] (attendu ≈ [0, 1])")

    class_weights = compute_class_weights(y_train) if Config.USE_CLASS_WEIGHTS else None
    if class_weights:
        print("Class weights :", {Config.CLASSES[k]: round(v, 3) for k, v in class_weights.items()})

    weights_arg = None if str(weights).lower() in {"none", "null", ""} else weights

    # -------- Phase 1 : tête seule -------- #
    model = build_model(weights=weights_arg, use_augmentation=use_augmentation)
    compile_model(model, Config.LEARNING_RATE_HEAD)
    phase1_path = Config.get_model_path(Config.PHASE1_MODEL_NAME)
    callbacks_phase1 = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(phase1_path), monitor="val_loss", mode="min",
            save_best_only=True, verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=Config.PATIENCE_HEAD,
            restore_best_weights=True, verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", mode="min", factor=Config.REDUCE_LR_FACTOR,
            patience=Config.REDUCE_LR_PATIENCE, min_lr=Config.MIN_LR, verbose=1,
        ),
        keras.callbacks.CSVLogger(str(output_dir / "history_phase1.csv")),
    ]
    print(f"\n--- PHASE 1 : tête seule (backbone gelé), lr={Config.LEARNING_RATE_HEAD}, "
          f"epochs≤{epochs_head} ---")
    h1 = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=int(epochs_head),
        batch_size=int(Config.BATCH_SIZE),
        class_weight=class_weights,
        callbacks=callbacks_phase1,
        verbose=verbose,
    )

    # -------- Phase 2 : fine-tuning -------- #
    h2 = None
    phase2_path = Config.get_model_path(Config.PHASE2_MODEL_NAME)
    if fine_tune and int(epochs_finetune) > 0:
        start_idx, n_trainable = enable_fine_tuning(model)
        compile_model(model, Config.LEARNING_RATE_FINETUNE)
        print(f"\n--- PHASE 2 : fine-tuning depuis {Config.FINE_TUNE_FROM_LAYER} "
              f"(couche {start_idx}/{len(model.get_layer('efficientnetb0').layers)}), "
              f"{n_trainable:,} paramètres entraînables, lr={Config.LEARNING_RATE_FINETUNE} ---")
        callbacks_phase2 = [
            keras.callbacks.ModelCheckpoint(
                filepath=str(phase2_path), monitor="val_loss", mode="min",
                save_best_only=True, verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_loss", mode="min", patience=Config.PATIENCE_FINETUNE,
                restore_best_weights=True, verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", mode="min", factor=Config.REDUCE_LR_FACTOR,
                patience=Config.REDUCE_LR_PATIENCE, min_lr=Config.MIN_LR, verbose=1,
            ),
            keras.callbacks.CSVLogger(str(output_dir / "history_phase2.csv")),
        ]
        h2 = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=int(epochs_finetune),
            batch_size=int(Config.BATCH_SIZE),
            class_weight=class_weights,
            callbacks=callbacks_phase2,
            verbose=verbose,
        )

    # -------- Sélection du meilleur checkpoint (val_loss) -------- #
    candidates = []
    if phase1_path.exists():
        candidates.append(phase1_path)
    if h2 is not None and phase2_path.exists():
        candidates.append(phase2_path)
    selection: Dict[str, dict] = {}
    best_path: Optional[Path] = None
    best_loss = float("inf")
    for path in candidates:
        m = _load_keras_model(path)
        out = m.evaluate(X_val, y_val, batch_size=32, verbose=0)
        loss, acc, mf1 = float(out[0]), float(out[1]), float(out[2])
        selection[path.name] = {"val_loss": loss, "val_accuracy": acc, "val_macro_f1": mf1}
        if loss < best_loss:
            best_loss = loss
            best_path = path
    print("\nSélection du modèle sur la validation (val_loss) :")
    print(json.dumps(selection, indent=2))
    if best_path is None:
        raise RuntimeError("Aucun checkpoint de modèle n'a été sauvegardé.")

    final_path = Config.get_model_path(model_name or Config.MODEL_NAME)
    shutil.copyfile(best_path, final_path)
    print(f"Modèle final : {final_path.name} (issu de {best_path.name})")
    model = _load_keras_model(final_path)

    # -------- Historique fusionné -------- #
    history: dict = {}
    p1 = _history_to_dict(h1)
    p2 = _history_to_dict(h2) if h2 is not None else {}
    history["phase1"] = p1
    history["phase2"] = p2
    history["phase1_epochs"] = len(p1.get("loss", []))
    history["phase2_epochs"] = len(p2.get("loss", []))
    for key, values in p1.items():
        history[key] = list(values)
    for key, values in p2.items():
        history.setdefault(key, []).extend(values)
    history["selection"] = selection
    history["selected_checkpoint"] = best_path.name
    history["class_weights"] = (
        {str(k): v for k, v in class_weights.items()} if class_weights else None
    )
    history["config"] = Config.as_dict()
    history["training_time_sec"] = round(time.time() - t0, 1)

    # -------- Évaluation sur le test -------- #
    metrics = None
    if evaluate:
        from evaluate import (
            evaluate_and_report,
            logistic_regression_baseline,
            majority_baseline,
            plot_training_curves,
        )

        baselines = {
            "majority": majority_baseline(y_train, y_test),
            "logistic_regression_32x32": logistic_regression_baseline(
                X_train, y_train, X_test, y_test
            ),
        }
        extra_info = {
            "architecture": f"{Config.BASE_MODEL} + tête Dense({Config.HEAD_UNITS})",
            "fine_tuning_from": Config.FINE_TUNE_FROM_LAYER if h2 is not None else None,
            "selected_checkpoint": best_path.name,
            "training_time_sec": history["training_time_sec"],
            "config": Config.as_dict(),
        }
        metrics = evaluate_and_report(
            model, X_val, y_val, X_test, y_test, Config.CLASSES,
            output_dir=output_dir, save_gradcam=True,
            extra_info=extra_info, baselines=baselines,
        )
        plot_training_curves(
            history, output_dir / "training_curves.png",
            phase1_epochs=history["phase1_epochs"] if history["phase2_epochs"] else None,
        )
        history["test_metrics_summary"] = {
            k: metrics[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "macro_auroc")
        }

    history["total_time_sec"] = round(time.time() - t0, 1)
    (output_dir / Config.HISTORY_NAME).write_text(
        json.dumps(history, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    print(f"\nTerminé en {history['total_time_sec']:.1f}s — historique : {output_dir / Config.HISTORY_NAME}")
    return history


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[list] = None) -> int:
    from utils import enable_utf8_console

    enable_utf8_console()
    parser = argparse.ArgumentParser(description="Entraînement du modèle ECG V2")
    parser.add_argument("--epochs-head", type=int, default=Config.EPOCHS_HEAD)
    parser.add_argument("--epochs-finetune", type=int, default=Config.EPOCHS_FINETUNE)
    parser.add_argument("--no-finetune", action="store_true", help="Phase 1 seulement")
    parser.add_argument("--no-augmentation", action="store_true", help="Désactive l'augmentation (ablation)")
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet",
                        help="Poids initiaux du backbone (imagenet par défaut)")
    parser.add_argument("--no-evaluate", action="store_true", help="Ne pas évaluer sur le test")
    parser.add_argument("--model-name", type=str, default=None,
                        help="Nom du fichier modèle final (défaut : ecg_classifier.keras)")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--verbose", type=int, default=2)
    args = parser.parse_args(argv)

    train(
        epochs_head=args.epochs_head,
        epochs_finetune=args.epochs_finetune,
        fine_tune=not args.no_finetune,
        use_augmentation=not args.no_augmentation,
        weights=args.weights,
        evaluate=not args.no_evaluate,
        model_name=args.model_name,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        verbose=args.verbose,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
