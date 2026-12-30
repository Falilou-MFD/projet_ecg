# =============================================================================
# SCRIPTS/V1_LEAKAGE_CHECK.PY — Quantification de la fuite de données en V1
# =============================================================================
"""
Reproduit le split aléatoire de la V1 (train_test_split stratifié, seed 42,
15 % test puis 15 % validation) sur les 928 fichiers bruts et quantifie la
fuite : combien d'images du test possèdent un doublon exact (même SHA-256)
dans le train ?

Sortie : docs/v1_leakage_analysis.json (+ affichage console).

Usage :
    python scripts/v1_leakage_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from utils import enable_utf8_console  # noqa: E402


def main() -> int:
    enable_utf8_console()
    manifest_path = Config.SPLITS_DIR / Config.MANIFEST_FILE
    if not manifest_path.exists():
        print(f"Manifeste introuvable : {manifest_path}. Lancez `python data.py manifest`.")
        return 1
    m = pd.read_csv(manifest_path)

    # Ordre V1 : classes dans l'ordre de Config.CLASSES, fichiers triés.
    m["_order"] = m["class_name"].map({c: i for i, c in enumerate(Config.CLASSES)})
    m = m.sort_values(["_order", "filename"]).reset_index(drop=True)
    y = m["label"].to_numpy()

    x_temp, x_test, y_temp, y_test = train_test_split(
        np.arange(len(m)), y, test_size=0.15, random_state=42, stratify=y
    )
    val_ratio = 0.15 / (1 - 0.15)
    x_train, x_val, y_train, y_val = train_test_split(
        x_temp, y_temp, test_size=val_ratio, random_state=42, stratify=y_temp
    )

    train = m.iloc[x_train].copy()
    val = m.iloc[x_val].copy()
    test = m.iloc[x_test].copy()
    train_hashes = set(train["sha256"])

    test["sha_dans_train"] = test["sha256"].isin(train_hashes)
    n_test = len(test)
    n_leak = int(test["sha_dans_train"].sum())

    per_class = {}
    for cls in Config.CLASSES:
        sub = test[test["class_name"] == cls]
        per_class[cls] = {
            "n_test": int(len(sub)),
            "n_test_avec_doublon_dans_train": int(sub["sha_dans_train"].sum()),
            "pct_fuite": round(100.0 * float(sub["sha_dans_train"].mean()), 1) if len(sub) else 0.0,
        }

    # Taille effective du train (images uniques seulement)
    n_train_unique = int(train["sha256"].nunique())
    n_total_unique = int(m["sha256"].nunique())

    result = {
        "description": (
            "Reproduction du split aléatoire V1 (train_test_split stratifié, seed=42, "
            "test=15 %, puis val=15 % du reste) sur les 928 fichiers bruts."
        ),
        "n_raw_files": int(len(m)),
        "n_unique_images": n_total_unique,
        "n_exact_duplicates": int(len(m) - n_total_unique),
        "v1_split_sizes": {
            "train": int(len(train)), "val": int(len(val)), "test": int(n_test)
        },
        "v1_train_unique_images": n_train_unique,
        "v1_test_images_with_exact_duplicate_in_train": n_leak,
        "v1_test_leakage_pct": round(100.0 * n_leak / n_test, 1),
        "v1_per_class": per_class,
        "v2_split": {
            "policy": "déduplication SHA-256 + split stratifié sur images uniques",
            "leakage_pct": 0.0,
        },
    }

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "v1_leakage_analysis.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=" * 70)
    print("FUITE DE DONNÉES DU SPLIT ALÉATOIRE V1")
    print("=" * 70)
    print(f"Fichiers bruts : {len(m)} | images uniques : {n_total_unique} "
          f"| doublons exacts : {len(m) - n_total_unique}")
    print(f"Split V1 : train={len(train)}, val={len(val)}, test={n_test}")
    print(f"Train V1 : {n_train_unique} images uniques seulement "
          f"({len(train) - n_train_unique} doublons redondants)")
    print(f"Images de test ayant un doublon exact dans le train : "
          f"{n_leak}/{n_test} = {result['v1_test_leakage_pct']} %")
    for cls, stats in per_class.items():
        print(f"  {cls:15s} : {stats['n_test_avec_doublon_dans_train']:3d}/{stats['n_test']:3d} "
              f"({stats['pct_fuite']} %)")
    print(f"\nRésultat sauvegardé : {docs / 'v1_leakage_analysis.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
