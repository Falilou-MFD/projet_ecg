"""Tests du prétraitement V2."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from config import Config
from preprocessing import (
    ECGPreprocessor,
    PreprocessMeta,
    letterbox_resize,
    preprocess_image,
    preprocess_path,
    to_grayscale,
)
from tests.conftest import make_synthetic_ecg


def test_to_grayscale_bgr_gris_bgra():
    bgr = np.zeros((10, 12, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255
    gray = to_grayscale(bgr)
    assert gray.shape == (10, 12)
    assert gray.dtype == np.uint8

    gray2 = to_grayscale(gray)
    assert np.array_equal(gray, gray2)

    bgra = np.zeros((10, 12, 4), dtype=np.uint8)
    assert to_grayscale(bgra).shape == (10, 12)

    with pytest.raises(ValueError):
        to_grayscale(None)


def test_letterbox_conserve_ratio_et_remplit_en_blanc():
    gray = np.full((200, 100), 30, dtype=np.uint8)
    canvas, scale, (pad_top, pad_left) = letterbox_resize(gray, 224, pad_value=255)
    assert canvas.shape == (224, 224)
    assert canvas.dtype == np.uint8
    # 200x100 → contenu 224x112 centré
    assert scale == pytest.approx(224 / 200)
    assert pad_top == 0
    assert pad_left == (224 - 112) // 2
    # bordures blanches
    assert (canvas[:, :pad_left] == 255).all()
    assert (canvas[:, pad_left + 112:] == 255).all()
    # contenu intact
    assert (canvas[:, pad_left:pad_left + 112] == 30).all()


def test_letterbox_petite_image_agrandie_sans_deformation():
    gray = np.zeros((40, 80), dtype=np.uint8)  # ratio 2:1
    canvas, scale, (pad_top, pad_left) = letterbox_resize(gray, 224)
    assert scale == pytest.approx(224 / 80)
    assert pad_left == 0
    assert pad_top == (224 - 112) // 2
    assert (canvas[:pad_top, :] == 255).all()


def test_pretraitement_sortie_float_0_1_et_canaux():
    img = make_synthetic_ecg(600, 400)
    pre = ECGPreprocessor()
    out, meta = pre.pretraiter_avec_meta(img)
    assert out.shape == (224, 224, 1)
    assert out.dtype == np.float32
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
    # letterbox : bandes blanches (=1.0) à gauche/droite (image 600x400 → contenu 224x149)
    assert float(out[:, 0, 0].mean()) == pytest.approx(1.0, abs=1e-3)
    assert isinstance(meta, PreprocessMeta)
    assert meta.original_shape == (600, 400)
    assert meta.target_size == 224
    assert meta.keep_aspect_ratio is True
    assert meta.use_clahe is False and meta.use_denoise is False
    d = meta.to_dict()
    assert d["original_shape"] == (600, 400)


def test_pretraitement_sans_letterbox_compat_v1():
    img = make_synthetic_ecg(600, 400)
    pre = ECGPreprocessor(keep_aspect_ratio=False)
    out, meta = pre.pretraiter_avec_meta(img)
    assert out.shape == (224, 224, 1)
    assert meta.keep_aspect_ratio is False
    assert meta.pad_top == 0 and meta.pad_left == 0


def test_pretraitement_avec_clahe_et_denoise():
    img = make_synthetic_ecg(300, 300)
    pre = ECGPreprocessor(use_clahe=True, use_denoise=True)
    out, meta = pre.pretraiter_avec_meta(img)
    assert out.shape == (224, 224, 1)
    assert meta.use_clahe is True and meta.use_denoise is True
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


def test_preprocess_image_et_path(synthetic_ecg_path):
    img = cv2.imread(str(synthetic_ecg_path), cv2.IMREAD_COLOR)
    out = preprocess_image(img)
    assert out.shape == (224, 224, 1)

    out_path = preprocess_path(synthetic_ecg_path)
    assert out_path is not None and out_path.shape == (224, 224, 1)

    # Image absente → None
    assert preprocess_path("chemin/inexistant.png") is None


def test_charger_image_absente_retourne_none(tmp_path):
    pre = ECGPreprocessor()
    img, meta = pre.charger_image(tmp_path / "absent.png")
    assert img is None and meta is None
