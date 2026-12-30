"""Tests du prédicteur V2 (sécurité clinique, abstention, CLI)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from config import Config
from predict import DISCLAIMER, ECGPredictor, main

MODEL_PATH = Config.get_model_path()
needs_model = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason=f"Modèle absent ({MODEL_PATH}) — lancer `python train.py`",
)


@pytest.fixture(scope="module")
def predictor():
    return ECGPredictor()


@needs_model
def test_predire_array_structure_et_probabilites(predictor, synthetic_ecg_path):
    img = cv2.imread(str(synthetic_ecg_path), cv2.IMREAD_COLOR)
    res = predictor.predire_array(img)
    assert res["probabilites_array"].shape == (Config.NUM_CLASSES,)
    assert float(res["probabilites_array"].sum()) == pytest.approx(1.0, abs=1e-4)
    assert res["classe_proposee"] in Config.CLASSES
    assert set(res["probabilites"]) == set(Config.CLASSES)
    assert res["temperature"] > 0
    assert res["seuil_abstention"] == predictor.abstention_threshold
    # cohérence de la règle d'abstention
    if res["confiance"] >= predictor.abstention_threshold:
        assert res["abstention"] is False
        assert res["classe"] == res["classe_proposee"]
    else:
        assert res["abstention"] is True
        assert res["classe"] is None
    assert res["confiance"] == pytest.approx(float(max(res["probabilites_array"])))


@needs_model
def test_affichage_sans_terme_trompeur(predictor, synthetic_ecg_path, capsys):
    res = predictor.predire(synthetic_ecg_path, afficher=True)
    out = capsys.readouterr().out
    assert res is not None
    assert DISCLAIMER in out
    assert "fiable" not in out.lower()
    assert "diagnostic médical" in out.lower()
    assert res["classe_proposee"] in out


@needs_model
def test_cli_json_et_avertissement(synthetic_ecg_path, capsys):
    code = main([str(synthetic_ecg_path), "--json", "--no-figure"])
    assert code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["classe_proposee"] in Config.CLASSES
    assert "ne constitue pas un diagnostic" in payload["avertissement"]
    assert set(payload["probabilites"]) == set(Config.CLASSES)


@needs_model
def test_cli_image_absente_retourne_erreur(tmp_path, capsys):
    code = main([str(tmp_path / "absente.png"), "--json", "--no-figure"])
    assert code == 1
    assert "introuvable" in capsys.readouterr().err.lower()


@needs_model
def test_figure_sauvegardee(predictor, synthetic_ecg_path, tmp_path):
    out = tmp_path / "prediction.png"
    res = predictor.predire(synthetic_ecg_path, afficher=False, sauvegarder=out)
    assert res is not None
    assert out.exists() and out.stat().st_size > 1000


@needs_model
def test_batch(predictor, synthetic_ecg_path):
    res = predictor.predire_batch([synthetic_ecg_path, synthetic_ecg_path], afficher=False)
    assert len(res) == 2
    assert [r["index"] for r in res] == [1, 2]
    assert all("chemin" in r for r in res)


def test_modele_absent_leve_erreur(tmp_path):
    with pytest.raises(FileNotFoundError):
        ECGPredictor(tmp_path / "modele_inexistant.keras")
