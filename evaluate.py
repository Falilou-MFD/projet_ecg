# =============================================================================
# EVALUATE.PY — Évaluation rigoureuse du modèle ECG (V2)
# =============================================================================
"""
Évaluation complète et honnête du modèle sur le jeu de test :

- métriques globales : accuracy, balanced accuracy, macro-F1, weighted-F1,
  macro-AUROC (un-vs-reste), macro average precision ;
- métriques par classe : précision, sensibilité (rappel), spécificité, F1,
  AUROC, average precision, support ;
- intervalles de confiance bootstrap (1000 rééchantillonnages) ;
- calibration par température ajustée sur le jeu de validation, ECE, Brier, NLL
  avant/après ;
- analyse de l'abstention (couverture / exactitude sur les cas acceptés) ;
- figures : matrice de confusion, courbes ROC, courbe de fiabilité, courbes
  d'entraînement, exemples Grad-CAM ;
- baselines : classe majoritaire et régression logistique sur pixels réduits.

Usage :
    python evaluate.py [--model models/ecg_classifier.keras] [--no-gradcam]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")  # backend non interactif (scripts / CI)
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

import keras

from config import Config
from model import (
    apply_temperature_to_probs,
    build_gradcam_model,
    compute_gradcam,
    probs_to_logits,
    softmax_np,
)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def negative_log_likelihood(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = probs[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(np.clip(p, 1e-12, 1.0))))


def fit_temperature(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    """Ajuste la température T sur le jeu de validation (minimise la NLL)."""
    logits = probs_to_logits(probs_val)
    y_val = np.asarray(y_val).astype(int)

    def objective(t: float) -> float:
        return negative_log_likelihood(y_val, softmax_np(logits / t))

    res = minimize_scalar(objective, bounds=(0.05, 5.0), method="bounded")
    return float(res.x)


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """ECE (Expected Calibration Error) sur la confiance maximale."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    n_boot: int = Config.BOOTSTRAP_N,
    seed: int = Config.RANDOM_SEED,
    alpha: float = 0.05,
) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    labels = list(range(n_classes))
    values: Dict[str, List[float]] = {
        "accuracy": [], "balanced_accuracy": [], "macro_f1": [],
        **{f"sensitivity_{k}": [] for k in labels},
    }
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        values["accuracy"].append(float((yt == yp).mean()))
        values["balanced_accuracy"].append(float(balanced_accuracy_score(yt, yp)))
        values["macro_f1"].append(float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)))
        for k in labels:
            pos = (yt == k).sum()
            tp = ((yt == k) & (yp == k)).sum()
            values[f"sensitivity_{k}"].append(float(tp / pos) if pos > 0 else np.nan)
    ci = {
        key: [float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))]
        for key, vals in values.items()
    }
    return ci


# --------------------------------------------------------------------------- #
# Calcul des métriques
# --------------------------------------------------------------------------- #
def compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: List[str],
    temperature: float = 1.0,
    n_boot: int = Config.BOOTSTRAP_N,
    seed: int = Config.RANDOM_SEED,
) -> dict:
    """Calcule l'ensemble des métriques et retourne un dictionnaire sérialisable."""
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    probs_cal = apply_temperature_to_probs(probs, temperature)
    y_pred = probs_cal.argmax(axis=1)
    n_classes = len(classes)
    labels = list(range(n_classes))

    accuracy = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {}
    for k, cls in enumerate(classes):
        tp = cm[k, k]
        fn = cm[k, :].sum() - tp
        fp = cm[:, k].sum() - tp
        tn = cm.sum() - tp - fn - fp
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        onehot = (y_true == k).astype(int)
        try:
            auroc = float(roc_auc_score(onehot, probs_cal[:, k]))
        except ValueError:
            auroc = float("nan")
        try:
            ap = float(average_precision_score(onehot, probs_cal[:, k]))
        except ValueError:
            ap = float("nan")
        per_class[cls] = {
            "precision": float(precision[k]),
            "sensitivity_recall": float(recall[k]),
            "specificity": specificity,
            "f1": float(f1[k]),
            "auroc": auroc,
            "average_precision": ap,
            "support": int(support[k]),
        }

    try:
        auroc_macro = float(roc_auc_score(y_true, probs_cal, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        auroc_macro = float(np.nanmean([per_class[c]["auroc"] for c in classes]))
    ap_macro = float(np.nanmean([per_class[c]["average_precision"] for c in classes]))

    # --- Calibration ---
    calibration = {
        "temperature": float(temperature),
        "ece_before": expected_calibration_error(y_true, probs),
        "ece_after": expected_calibration_error(y_true, probs_cal),
        "brier_before": multiclass_brier(y_true, probs),
        "brier_after": multiclass_brier(y_true, probs_cal),
        "nll_before": negative_log_likelihood(y_true, probs),
        "nll_after": negative_log_likelihood(y_true, probs_cal),
    }

    # --- Abstention ---
    confidence = probs_cal.max(axis=1)
    thresholds = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    if float(Config.ABSTENTION_THRESHOLD) not in thresholds:
        thresholds = sorted(set(thresholds + [float(Config.ABSTENTION_THRESHOLD)]))
    abstention = []
    for t in thresholds:
        accept = confidence >= t
        n_acc = int(accept.sum())
        abstention.append({
            "threshold": float(t),
            "coverage": float(n_acc / len(y_true)),
            "n_accepted": n_acc,
            "n_abstained": int(len(y_true) - n_acc),
            "accuracy_accepted": float(accuracy_score(y_true[accept], y_pred[accept])) if n_acc else None,
            "macro_f1_accepted": float(f1_score(y_true[accept], y_pred[accept], labels=labels,
                                                 average="macro", zero_division=0)) if n_acc else None,
        })

    # --- Intervalles de confiance bootstrap ---
    ci = bootstrap_confidence_intervals(y_true, y_pred, n_classes, n_boot=n_boot, seed=seed)
    ci_named = {
        "accuracy": ci["accuracy"], "balanced_accuracy": ci["balanced_accuracy"], "macro_f1": ci["macro_f1"],
        **{cls: ci[f"sensitivity_{k}"] for k, cls in enumerate(classes)},
    }

    return {
        "n_test": int(len(y_true)),
        "class_support": {cls: int(support[k]) for k, cls in enumerate(classes)},
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_auroc": auroc_macro,
        "macro_average_precision": ap_macro,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": list(classes),
        "calibration": calibration,
        "abstention": abstention,
        "bootstrap_ci_95": ci_named,
        "n_boot": int(n_boot),
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(cm, classes: List[str], path: Path, title: str = "Matrice de confusion — test") -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True,
                xticklabels=classes, yticklabels=classes, ax=ax, annot_kws={"size": 12})
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Classe réelle")
    ax.set_xlabel("Classe prédite")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(y_true, probs, classes: List[str], path: Path, suptitle: str = "Courbes ROC (un-vs-reste) — test") -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    for k, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve((y_true == k).astype(int), probs[:, k])
        auc = roc_auc_score((y_true == k).astype(int), probs[:, k])
        ax.plot(fpr, tpr, linewidth=2, label=f"{cls} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Hasard")
    ax.set_xlabel("Taux de faux positifs (1 - spécificité)")
    ax.set_ylabel("Taux de vrais positifs (sensibilité)")
    ax.set_title(suptitle, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_curves(y_true, probs_before, probs_after, path: Path, n_bins: int = 10) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, probs, title in [
        (axes[0], probs_before, "Avant calibration (T = 1)"),
        (axes[1], probs_after, "Après calibration par température"),
    ]:
        conf = probs.max(axis=1)
        pred = probs.argmax(axis=1)
        correct = (pred == y_true).astype(float)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (conf > lo) & (conf <= hi)
            if mask.sum() > 0:
                xs.append(float(conf[mask].mean()))
                ys.append(float(correct[mask].mean()))
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Calibration parfaite")
        ax.plot(xs, ys, "o-", linewidth=2, label="Modèle")
        ece = expected_calibration_error(y_true, probs, n_bins=15)
        ax.set_title(f"{title}\nECE = {ece:.3f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Confiance moyenne de la classe prédite")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)
    axes[0].set_ylabel("Exactitude observée (fraction de prédictions correctes)")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: dict, path: Path, phase1_epochs: Optional[int] = None) -> None:
    """Trace loss, accuracy et macro-F1 (train/val) avec la frontière de phase."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    panels = [("loss", "Loss", "Loss"), ("accuracy", "Accuracy", "Accuracy"), ("macro_f1", "Macro-F1", "Macro-F1")]
    for ax, (key, title, ylabel) in zip(axes, panels):
        if key in history:
            ax.plot(history[key], label="Train", linewidth=2)
        if f"val_{key}" in history:
            ax.plot(history[f"val_{key}"], label="Validation", linewidth=2)
        if phase1_epochs:
            ax.axvline(phase1_epochs - 0.5, color="gray", linestyle="--", linewidth=1, label="Début fine-tuning")
            ax.axhline(1.0 if key == "loss" else 0.25, color="red", linestyle=":", linewidth=1,
                       label="Référence (hasard)" if key != "loss" else "ln(4) ≈ 1,386")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_gradcam_examples(
    model: keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    classes: List[str],
    path: Path,
    probs: Optional[np.ndarray] = None,
    n_examples: int = 8,
    seed: int = Config.RANDOM_SEED,
) -> None:
    """Génère une grille d'exemples Grad-CAM (2 par classe, tirage déterministe)."""
    gradcam_model = build_gradcam_model(model)
    rng = np.random.default_rng(seed)
    indices: List[int] = []
    for k in range(len(classes)):
        candidates = np.where(y == k)[0]
        if len(candidates) == 0:
            continue
        take = min(2, len(candidates))
        indices.extend(rng.choice(candidates, size=take, replace=False).tolist())

    n = len(indices)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = np.asarray(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")

    for ax, idx in zip(axes, indices):
        img_batch = X[idx:idx + 1]
        preds = probs[idx] if probs is not None else model.predict(img_batch, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        heatmap, _ = compute_gradcam(gradcam_model, img_batch, pred_index=pred_idx)
        gray = X[idx, :, :, 0]
        hm = cv2.resize(heatmap, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_CUBIC)
        hm = np.clip(hm, 0, 1)
        jet = plt.colormaps["jet"](hm)[..., :3]
        overlay = np.clip(0.55 * gray[..., None] + 0.45 * jet, 0, 1)
        ax.imshow(overlay)
        ax.set_title(
            f"Vrai : {classes[int(y[idx])]}\nPrédit : {classes[pred_idx]} ({preds[pred_idx]:.2f})",
            fontsize=9, color="green" if pred_idx == int(y[idx]) else "red",
        )
        ax.axis("off")

    fig.suptitle("Grad-CAM — zones du tracé utilisées par le modèle (jeu de test)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def majority_baseline(y_train: np.ndarray, y_test: np.ndarray) -> dict:
    values, counts = np.unique(y_train, return_counts=True)
    majority = int(values[np.argmax(counts)])
    y_pred = np.full_like(y_test, majority)
    return {
        "name": "classe majoritaire",
        "predicted_class_index": majority,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    }


def logistic_regression_baseline(X_train: np.ndarray, y_train: np.ndarray,
                                 X_test: np.ndarray, y_test: np.ndarray,
                                 seed: int = Config.RANDOM_SEED) -> dict:
    """Régression logistique sur images réduites à 32x32 (baseline classique)."""
    from sklearn.linear_model import LogisticRegression

    def flatten(X: np.ndarray) -> np.ndarray:
        small = np.stack([cv2.resize(img[:, :, 0], (32, 32), interpolation=cv2.INTER_AREA) for img in X])
        return small.reshape(len(X), -1).astype(np.float32)

    Xtr, Xte = flatten(X_train), flatten(X_test)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(Xtr, y_train)
    y_pred = clf.predict(Xte)
    return {
        "name": "régression logistique (images 32x32, class_weight=balanced)",
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    }


# --------------------------------------------------------------------------- #
# Évaluation complète + sauvegarde
# --------------------------------------------------------------------------- #
def evaluate_and_report(
    model: keras.Model,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes: List[str],
    output_dir: Optional[Path] = None,
    save_gradcam: bool = True,
    extra_info: Optional[dict] = None,
    baselines: Optional[dict] = None,
) -> dict:
    """Calibre sur validation, évalue sur test, sauvegarde métriques et figures."""
    output_dir = Path(output_dir or Config.RESULTS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    classes = list(classes)

    probs_val = model.predict(X_val, batch_size=32, verbose=0)
    probs_test = model.predict(X_test, batch_size=32, verbose=0)

    temperature = fit_temperature(probs_val, y_val)
    probs_cal = apply_temperature_to_probs(probs_test, temperature)

    metrics = compute_metrics(y_test, probs_test, classes, temperature=temperature)
    metrics["class_labels_fr"] = {c: Config.CLASSES_FR.get(c, c) for c in classes}
    if extra_info:
        metrics["model_info"] = extra_info
    if baselines:
        metrics["baselines"] = baselines

    # Sauvegarde des probabilités (utile pour analyses ultérieures)
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        probs_test=probs_test.astype(np.float32),
        probs_test_calibrated=probs_cal.astype(np.float32),
        y_test=np.asarray(y_test),
        temperature=np.float32(temperature),
    )

    # Calibration (utilisée par predict.py)
    calibration = {
        "temperature": float(temperature),
        "abstention_threshold": float(Config.ABSTENTION_THRESHOLD),
        "fit_on": "validation",
        "n_val": int(len(y_val)),
        "method": "temperature_scaling_nll",
    }
    (output_dir / Config.CALIBRATION_NAME).write_text(
        json.dumps(calibration, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / Config.METRICS_NAME).write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )

    # Rapport texte
    y_pred = probs_cal.argmax(axis=1)
    report = classification_report(
        y_test, y_pred, labels=list(range(len(classes))), target_names=classes,
        digits=4, zero_division=0,
    )
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    # Figures
    plot_confusion_matrix(metrics["confusion_matrix"], classes, output_dir / "confusion_matrix.png")
    plot_roc_curves(np.asarray(y_test), probs_cal, classes, output_dir / "roc_curves.png")
    plot_calibration_curves(np.asarray(y_test), probs_test, probs_cal, output_dir / "calibration_curve.png")
    if save_gradcam:
        try:
            plot_gradcam_examples(model, X_test, np.asarray(y_test), classes,
                                  output_dir / "gradcam_examples.png", probs=probs_cal)
        except Exception as exc:  # noqa: BLE001
            print(f"ATTENTION : Grad-CAM non généré : {exc}")

    # Résumé console
    print("\n" + "=" * 70)
    print("ÉVALUATION SUR LE JEU DE TEST")
    print("=" * 70)
    print(f"n = {metrics['n_test']} | température de calibration T = {temperature:.4f}")
    print(f"Accuracy          : {metrics['accuracy']:.4f}  IC95 {metrics['bootstrap_ci_95']['accuracy']}")
    print(f"Balanced accuracy : {metrics['balanced_accuracy']:.4f}  IC95 {metrics['bootstrap_ci_95']['balanced_accuracy']}")
    print(f"Macro-F1          : {metrics['macro_f1']:.4f}  IC95 {metrics['bootstrap_ci_95']['macro_f1']}")
    print(f"Macro-AUROC       : {metrics['macro_auroc']:.4f}")
    print(f"ECE avant/après   : {metrics['calibration']['ece_before']:.4f} → {metrics['calibration']['ece_after']:.4f}")
    print("\n" + report)
    print(f"Résultats sauvegardés dans : {output_dir}")
    return metrics


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    from utils import enable_utf8_console

    enable_utf8_console()
    parser = argparse.ArgumentParser(description="Évaluation du modèle ECG V2")
    parser.add_argument("--model", type=str, default=str(Config.get_model_path()))
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Dossier de sortie (défaut : results/)")
    parser.add_argument("--no-gradcam", action="store_true")
    parser.add_argument("--baselines", action="store_true", help="Calcule aussi les baselines (nécessite le split train)")
    args = parser.parse_args(argv)

    from data import load_split_arrays

    Config.ensure_dirs()
    print("Chargement des données…")
    X_val, y_val, _ = load_split_arrays("val")
    X_test, y_test, _ = load_split_arrays("test")

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {model_path}")
    model = keras.models.load_model(model_path, custom_objects={"SparseMacroF1": __import__("model").SparseMacroF1})

    output_dir = Path(args.output_dir) if args.output_dir else Path(Config.RESULTS_DIR)
    baselines = None
    if args.baselines:
        X_train, y_train, _ = load_split_arrays("train")
        baselines = {
            "majority": majority_baseline(y_train, y_test),
            "logistic_regression_32x32": logistic_regression_baseline(X_train, y_train, X_test, y_test),
        }

    metrics = evaluate_and_report(
        model, X_val, y_val, X_test, y_test, Config.CLASSES,
        output_dir=output_dir,
        save_gradcam=not args.no_gradcam,
        extra_info={"model_path": str(model_path.name)},
        baselines=baselines,
    )
    if baselines:
        print("Baselines :", json.dumps(baselines, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
