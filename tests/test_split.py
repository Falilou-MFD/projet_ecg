"""Tests du manifeste, de la déduplication et du split V2."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from config import Config
from data import load_manifest, load_splits, sha256_file, thumbnail_vector

SPLITS_PATH = Config.get_splits_path()
MANIFEST_PATH = Config.SPLITS_DIR / Config.MANIFEST_FILE
needs_splits = pytest.mark.skipif(
    not SPLITS_PATH.exists() or not MANIFEST_PATH.exists(),
    reason="splits.csv / dataset_manifest.csv absents (lancer data.py prepare)",
)


def test_thumbnail_vector_copies_et_images_distinctes(synthetic_images_with_copies):
    p1, p2, p3 = synthetic_images_with_copies
    v1, v2, v3 = thumbnail_vector(p1), thumbnail_vector(p2), thumbnail_vector(p3)
    assert v1.shape == (32 * 32,)
    assert np.linalg.norm(v1) == pytest.approx(1.0, abs=1e-4)
    assert float(v1 @ v2) == pytest.approx(1.0, abs=1e-5)       # copies exactes
    assert float(v1 @ v3) < 0.995                              # image différente
    assert sha256_file(p1) == sha256_file(p2) != sha256_file(p3)


@needs_splits
def test_manifeste_deduplication():
    manifest = load_manifest()
    assert len(manifest) == 928
    assert manifest["sha256"].nunique() == 491
    assert int(manifest["is_canonical"].sum()) == 491
    # chaque ligne porte la taille de son groupe ; une ligne canonique par groupe
    sizes = manifest.groupby("group_id")["group_id"].transform("size")
    assert (manifest["group_size"] == sizes).all()
    assert int(manifest.loc[manifest["is_canonical"], "group_size"].sum()) == 928
    assert manifest["group_id"].nunique() == 491
    # aucune image partagée entre classes
    assert manifest.groupby("sha256")["class_name"].nunique().max() == 1
    # effectifs uniques par classe
    counts = manifest[manifest["is_canonical"]].groupby("class_name").size().to_dict()
    assert counts == Config.EXPECTED_UNIQUE_COUNTS


@needs_splits
def test_split_sans_fuite_et_stratifie():
    df = load_splits()
    required = {"path", "filename", "class_name", "label", "sha256", "group_id", "split"}
    assert required.issubset(df.columns)
    assert set(df["split"]) == {"train", "val", "test"}
    assert len(df) == 491
    assert df["sha256"].is_unique
    assert df["path"].is_unique
    # aucun groupe de doublons dans deux splits
    assert df.groupby("group_id")["split"].nunique().max() == 1
    # chaque classe représentée dans chaque split
    for cls in Config.CLASSES:
        present = set(df.loc[df["class_name"] == cls, "split"])
        assert present == {"train", "val", "test"}
    # proportions 70/15/15 (± 2 points)
    props = df["split"].value_counts(normalize=True)
    assert abs(props["train"] - 0.70) < 0.02
    assert abs(props["val"] - 0.15) < 0.02
    assert abs(props["test"] - 0.15) < 0.02
    # le résumé JSON est cohérent
    summary = json.loads((Config.SPLITS_DIR / Config.SPLIT_SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["n_images_split"] == 491
    assert summary["n_excluded_duplicates"] == 437
    assert summary["totals"]["train"] + summary["totals"]["val"] + summary["totals"]["test"] == 491


@needs_splits
def test_images_des_splits_presentes_et_lisibles():
    df = load_splits("test")
    assert len(df) > 0
    sample = df.head(3)
    for rel in sample["path"]:
        assert (Config.PROJECT_ROOT / rel).exists()


@needs_splits
def test_load_split_arrays_forme_et_plage():
    from data import load_split_arrays

    X, y, df = load_split_arrays("test")
    assert X.shape == (len(df), Config.IMG_SIZE, Config.IMG_SIZE, 1)
    assert X.dtype == np.float32
    assert 0.0 <= float(X.min()) and float(X.max()) <= 1.0
    assert y.shape == (len(df),)
    assert set(np.unique(y)) == set(range(Config.NUM_CLASSES))


def test_load_splits_split_inconnu(tmp_path):
    if not SPLITS_PATH.exists():
        pytest.skip("splits.csv absent")
    with pytest.raises(ValueError):
        load_splits("inconnu")
