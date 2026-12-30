"""Tests du modèle V2 : architecture, correctif d'échelle, métrique, Grad-CAM."""

from __future__ import annotations

import numpy as np
import pytest
import keras
from keras import layers

from config import Config
from model import (
    SparseMacroF1,
    apply_temperature_to_probs,
    build_gradcam_model,
    build_model,
    compile_model,
    compute_gradcam,
    enable_fine_tuning,
    load_calibration,
    softmax_np,
)

SMALL = 64  # taille réduite pour accélérer les tests


@pytest.fixture(scope="module")
def plain_model():
    """Modèle sans augmentation (déterminisme des tests), backbone non pré-entraîné."""
    m = build_model(img_size=SMALL, weights=None, use_augmentation=False)
    compile_model(m, 1e-3)
    return m


@pytest.fixture(scope="module")
def aug_model():
    return build_model(img_size=SMALL, weights=None, use_augmentation=True)


def test_architecture_sortie_softmax(aug_model):
    assert aug_model.input_shape == (None, SMALL, SMALL, 1)
    assert aug_model.output_shape == (None, Config.NUM_CLASSES)
    names = [layer.name for layer in aug_model.layers]
    for expected in [
        "augmentation", "to_efficientnet_range", "adapt_1_to_3_channels",
        "efficientnetb0", "gap", "dense_head", "predictions",
    ]:
        assert expected in names
    rng = np.random.default_rng(0)
    x = rng.random((2, SMALL, SMALL, 1), dtype=np.float32)
    probs = aug_model(x, training=False).numpy()
    assert probs.shape == (2, Config.NUM_CLASSES)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(np.isfinite(probs))
    # En inférence, l'augmentation est inactive : deux passages identiques
    probs2 = aug_model(x, training=False).numpy()
    assert np.allclose(probs, probs2, atol=1e-6)


def test_correctif_echelle_255_avant_efficientnet(plain_model):
    """Régression V1 : les pixels [0,1] doivent être remis dans [0,255]."""
    layer = plain_model.get_layer("to_efficientnet_range")
    assert isinstance(layer, layers.Rescaling)
    assert float(layer.scale) == 255.0

    probe = keras.Model(plain_model.inputs, layer.output)
    x = np.random.default_rng(1).random((1, SMALL, SMALL, 1), dtype=np.float32)
    out = probe([x], training=False).numpy()
    assert np.allclose(out, x * 255.0, atol=1e-4)
    assert float(out.max()) > 100.0  # et non ~1 comme en V1


def test_backbone_gele_en_phase1(plain_model):
    base = plain_model.get_layer("efficientnetb0")
    assert base.trainable is False
    # Keras 3 : w.path = "couche/weight" (w.name vaut seulement "kernel" ou "bias")
    trainable_paths = [w.path for w in plain_model.trainable_weights]
    assert not any(path.startswith("efficientnetb0") for path in trainable_paths)
    # tête + conv 1x1 d'adaptation entraînables
    assert any(path.startswith("dense_head") for path in trainable_paths)
    assert any(path.startswith("predictions") for path in trainable_paths)


def test_fine_tuning_degel_partiel_et_bn_gelees():
    m = build_model(img_size=SMALL, weights=None, use_augmentation=False)
    compile_model(m, 1e-3)
    n_phase1 = sum(int(np.prod(w.shape)) for w in m.trainable_weights)
    start_idx, n_phase2 = enable_fine_tuning(m, from_layer=Config.FINE_TUNE_FROM_LAYER)
    base = m.get_layer("efficientnetb0")
    assert base.trainable is True
    assert n_phase2 > n_phase1
    assert 0 <= start_idx < len(base.layers)
    for layer in base.layers[:start_idx]:
        assert layer.trainable is False
    for layer in base.layers[start_idx:]:
        if isinstance(layer, layers.BatchNormalization):
            assert layer.trainable is False
    assert any(layer.trainable for layer in base.layers[start_idx:]
               if not isinstance(layer, layers.BatchNormalization))
    compile_model(m, 1e-5)  # recompilation après dégel


def test_macro_f1_calcul_exact():
    m = SparseMacroF1(num_classes=4)
    y_true = np.array([0, 1, 1, 2])
    pred_idx = np.array([0, 1, 2, 2])
    y_pred = np.eye(4, dtype=np.float32)[pred_idx]
    m.update_state(y_true, y_pred)
    # F1 : classe0=1 ; classe1=2/3 ; classe2=2/3 ; classe3=0 → moyenne 0,5833
    assert float(m.result().numpy()) == pytest.approx((1 + 2 / 3 + 2 / 3 + 0) / 4, abs=1e-5)
    m.reset_state()
    assert float(m.result().numpy()) == 0.0


def test_gradcam_coherent_avec_le_modele(plain_model):
    gradcam_model = build_gradcam_model(plain_model)
    x = np.random.default_rng(2).random((1, SMALL, SMALL, 1), dtype=np.float32)
    heatmap, probs = compute_gradcam(gradcam_model, x)
    ref = plain_model(x, training=False).numpy()[0]
    assert probs.shape == (Config.NUM_CLASSES,)
    assert np.allclose(probs, ref, atol=1e-4)
    assert heatmap.ndim == 2
    assert heatmap.shape == (SMALL // 32, SMALL // 32)
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0 + 1e-6


def test_temperature_et_calibration(tmp_path):
    probs = np.array([[0.7, 0.1, 0.1, 0.1]])
    assert np.allclose(apply_temperature_to_probs(probs, 1.0), probs, atol=1e-6)
    sharper = apply_temperature_to_probs(probs, 0.5)
    flatter = apply_temperature_to_probs(probs, 2.0)
    assert sharper.max() > probs.max() > flatter.max()
    assert np.allclose(flatter.sum(axis=1), 1.0)

    default = load_calibration(tmp_path / "absent.json")
    assert default["temperature"] == 1.0
    assert default["abstention_threshold"] == Config.ABSTENTION_THRESHOLD

    calib_file = tmp_path / "calibration.json"
    calib_file.write_text('{"temperature": 1.7, "abstention_threshold": 0.65}', encoding="utf-8")
    assert load_calibration(calib_file) == {"temperature": 1.7, "abstention_threshold": 0.65}
