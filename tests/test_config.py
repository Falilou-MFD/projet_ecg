"""Tests de la configuration V2."""

from __future__ import annotations

import json

from config import Config


def test_classes_et_taxonomie():
    assert Config.CLASSES == ["Normal", "IDM", "Antecedent_IDM", "Arythmie"]
    assert Config.NUM_CLASSES == 4
    assert len(set(Config.CLASSES)) == 4
    # Correction clinique V1 : « MI » = infarctus du myocarde, pas « myocardite »
    joined = " ".join(Config.CLASSES + list(Config.CLASSES_FR.values()))
    assert "Myocardite" not in joined
    assert "myocardite" not in joined
    assert set(Config.CLASSES_FR) == set(Config.CLASSES)
    assert "Infarctus" in Config.CLASSES_FR["IDM"]


def test_mapping_prefixes_source():
    assert Config.SOURCE_PREFIX_TO_CLASS == {
        "Normal": "Normal",
        "MI": "IDM",
        "PMI": "Antecedent_IDM",
        "HB": "Arythmie",
    }
    assert set(Config.SOURCE_PREFIX_TO_CLASS.values()) == set(Config.CLASSES)


def test_effectifs_attendus_coherents():
    assert sum(Config.EXPECTED_COUNTS.values()) == 928
    assert sum(Config.EXPECTED_UNIQUE_COUNTS.values()) == 491
    assert set(Config.EXPECTED_COUNTS) == set(Config.CLASSES)
    assert set(Config.EXPECTED_UNIQUE_COUNTS) == set(Config.CLASSES)
    for cls in Config.CLASSES:
        assert Config.EXPECTED_UNIQUE_COUNTS[cls] <= Config.EXPECTED_COUNTS[cls]


def test_hygiene_clinique_et_technique():
    # Seuil d'abstention raisonnable
    assert 0.5 <= Config.ABSTENTION_THRESHOLD <= 0.95
    # Prétraitement : pixel [0,1] et facteur d'échelle 255 pour EfficientNet
    assert Config.INPUT_RANGE == (0.0, 1.0)
    assert Config.EFFICIENTNET_INPUT_SCALE == 255.0
    assert Config.IMG_SIZE == 224
    # Pas de CLAHE ni de débruitage par défaut (peuvent masquer ST / Q)
    assert Config.USE_CLAHE is False
    assert Config.USE_DENOISE is False
    # Déduplication activée
    assert Config.DEDUPLICATE is True
    # Modèle sauvegardé au format Keras 3
    assert Config.MODEL_NAME.endswith(".keras")


def test_as_dict_serialisable():
    d = Config.as_dict()
    assert d["CLASSES"] == Config.CLASSES
    assert d["IMG_SIZE"] == Config.IMG_SIZE
    json.dumps(d)  # ne doit pas lever


def test_chemins():
    assert Config.get_splits_path().name == Config.SPLITS_FILE
    assert Config.get_model_path().parent == Config.MODELS_DIR
    assert Config.get_results_path("x.json").parent == Config.RESULTS_DIR
