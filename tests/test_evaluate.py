"""Tests des métriques et de la calibration (evaluate.py)."""

from __future__ import annotations

import numpy as np
import pytest

from config import Config
from evaluate import (
    bootstrap_confidence_intervals,
    compute_metrics,
    expected_calibration_error,
    fit_temperature,
    logistic_regression_baseline,
    majority_baseline,
    multiclass_brier,
    negative_log_likelihood,
)
from model import apply_temperature_to_probs


def _perfect_probs(y_true: np.ndarray, conf: float = 0.9, n_classes: int = 4) -> np.ndarray:
    probs = np.full((len(y_true), n_classes), (1.0 - conf) / (n_classes - 1))
    probs[np.arange(len(y_true)), y_true] = conf
    return probs


def test_metriques_predictions_parfaites():
    y_true = np.array([0, 1, 2, 3] * 10)
    probs = _perfect_probs(y_true, conf=0.9)
    m = compute_metrics(y_true, probs, Config.CLASSES, temperature=1.0, n_boot=40)
    assert m["accuracy"] == 1.0
    assert m["balanced_accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["macro_auroc"] == 1.0
    assert m["n_test"] == 40
    assert m["class_support"] == {c: 10 for c in Config.CLASSES}
    # matrice de confusion diagonale
    cm = np.array(m["confusion_matrix"])
    assert cm.shape == (4, 4)
    assert np.trace(cm) == 40 and cm.sum() == 40
    for cls in Config.CLASSES:
        pc = m["per_class"][cls]
        assert pc["sensitivity_recall"] == 1.0
        assert pc["specificity"] == 1.0
        assert pc["precision"] == 1.0
    # IC bootstrap contiennent la valeur ponctuelle
    ci = m["bootstrap_ci_95"]
    for key in ["accuracy", "balanced_accuracy", "macro_f1"]:
        assert ci[key][0] <= m[key] <= ci[key][1] + 1e-9
    # calibration : confiance 0.9 pour une exactitude 1.0 → ECE ≈ 0.1
    assert m["calibration"]["ece_before"] == pytest.approx(0.1, abs=1e-6)
    assert m["calibration"]["temperature"] == 1.0
    # abstention : décroît avec le seuil
    abst = m["abstention"]
    assert abst[0]["coverage"] >= abst[-1]["coverage"]
    assert abst[0]["accuracy_accepted"] == 1.0


def test_metriques_predictions_erronees():
    y_true = np.array([0, 0, 1, 1])
    probs = np.array([[0.4, 0.6, 0.0, 0.0]] * 4)
    m = compute_metrics(y_true, probs, Config.CLASSES, temperature=1.0, n_boot=20)
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["per_class"]["IDM"]["sensitivity_recall"] == 1.0
    assert m["per_class"]["Normal"]["sensitivity_recall"] == 0.0
    # spécificité : pour Normal, les 2 IDM bien classés sont de vrais négatifs
    assert m["per_class"]["Normal"]["specificity"] == 1.0
    # pour IDM, les 2 Normal prédits IDM sont des faux positifs → spécificité nulle
    assert m["per_class"]["IDM"]["specificity"] == 0.0
    cm = np.array(m["confusion_matrix"])
    assert cm.sum() == 4


def test_calibration_fonctions():
    y_true = np.array([0, 1, 2, 3])
    probs = _perfect_probs(y_true, conf=1.0)
    assert expected_calibration_error(y_true, probs) == pytest.approx(0.0, abs=1e-9)
    assert multiclass_brier(y_true, probs) == pytest.approx(0.0, abs=1e-9)
    assert negative_log_likelihood(y_true, probs) == pytest.approx(0.0, abs=1e-9)

    # Probabilités sous-confiantes (0.4 pour la bonne classe, 0.2 pour les autres)
    probs_soft = np.full((4, 4), 0.2)
    probs_soft[np.arange(4), y_true] = 0.4
    assert fit_temperature(probs_soft, y_true) < 1.0  # il faut rendre plus confiant

    # Modèle surconfiant et faux (confiance 0.95 pour une mauvaise classe)
    y_true2 = np.array([0, 1] * 50)
    probs_over = np.full((100, 4), 0.05 / 3)
    probs_over[:, 1] = 0.95  # prédit toujours IDM : 50 % correct
    assert fit_temperature(probs_over, y_true2) > 1.0  # il faut aplatir

    # La température la plus adaptée diminue la NLL sur ce jeu surconfiant
    t = fit_temperature(probs_over, y_true2)
    cal = apply_temperature_to_probs(probs_over, t)
    assert negative_log_likelihood(y_true2, cal) < negative_log_likelihood(y_true2, probs_over)


def test_bootstrap_ci():
    y_true = np.array([0, 1, 2, 3] * 5)
    y_pred = y_true.copy()
    y_pred[0] = 1
    ci = bootstrap_confidence_intervals(y_true, y_pred, 4, n_boot=50, seed=0)
    assert set(ci) == {"accuracy", "balanced_accuracy", "macro_f1",
                       "sensitivity_0", "sensitivity_1", "sensitivity_2", "sensitivity_3"}
    assert all(lo <= hi for lo, hi in ci.values())


def test_baselines():
    y_train = np.array([0, 0, 0, 1, 2, 3])
    y_test = np.array([0, 1, 2, 3])
    maj = majority_baseline(y_train, y_test)
    assert maj["accuracy"] == pytest.approx(0.25)
    assert maj["predicted_class_index"] == 0

    rng = np.random.default_rng(0)
    X_train = rng.random((12, 32, 32, 1), dtype=np.float32)
    X_test = rng.random((6, 32, 32, 1), dtype=np.float32)
    ytr = np.array([0, 1, 2, 3] * 3)
    yte = np.array([0, 1, 2, 3, 0, 1])
    logit = logistic_regression_baseline(X_train, ytr, X_test, yte)
    assert "accuracy" in logit and 0.0 <= logit["accuracy"] <= 1.0
    assert "macro_f1" in logit
