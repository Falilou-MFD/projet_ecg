# =============================================================================
# DATA.PY — Téléchargement, manifeste, déduplication et split du jeu de données
# =============================================================================
"""
Gestion complète et reproductible du jeu de données ECG (V2).

Source : Khan, A. H., Hussain, M., & Malik, M. K. (2021).
« ECG Images dataset of Cardiac and COVID-19 Patients ».
Data in Brief, 34, 106762. https://doi.org/10.1016/j.dib.2021.106762
Archive ouverte (CC BY 4.0) : https://doi.org/10.17632/gwbz3fsgp8.2

Découverte majeure de l'audit V2 :
    les 928 fichiers du dataset ne contiennent que **491 images uniques**
    (437 doublons exacts, SHA-256 identiques). Sans déduplication, un split
    aléatoire place la même image à la fois dans le train et dans le test
    (fuite de données majeure).

Étapes :
    python data.py download   # télécharge les 928 fichiers + vérifie les SHA-256
    python data.py manifest   # manifeste + déduplication (SHA-256 + quasi-doublons)
    python data.py split      # split stratifié 70/15/15 sur les images uniques
    python data.py prepare    # download + manifest + split
    python data.py summary    # contrôle d'intégrité du split
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from config import Config

API_URL = f"https://data.mendeley.com/public-api/datasets/{Config.DATASET_ID}"
USER_AGENT = "Projet-ECG-V2/2.0 (recherche pedagogique)"
FILENAME_RE = re.compile(r"^(?P<prefix>[A-Za-z]+)\((?P<num>\d+)\)\.(?:jpe?g|png)$", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def _get_json(url: str, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def thumbnail_vector(source, size: int = 32) -> np.ndarray:
    """Vecteur normalisé (moyenne 0, norme 1) d'une vignette 32x32 en niveaux de gris.

    Sert à la détection de quasi-doublons : deux ECG distincts d'une même mise
    en page ont une corrélation ≤ ~0,98 ; deux copies de la même image ≈ 1,0.
    """
    if isinstance(source, (str, Path)):
        with Image.open(source) as im:
            gray = im.convert("L").resize((size, size), Image.Resampling.LANCZOS)
            arr = np.asarray(gray, dtype=np.float32).ravel()
    else:
        gray = Image.fromarray(source).convert("L").resize((size, size), Image.Resampling.LANCZOS)
        arr = np.asarray(gray, dtype=np.float32).ravel()
    arr = arr - arr.mean()
    return arr / (float(np.linalg.norm(arr)) + 1e-8)


# --------------------------------------------------------------------------- #
# Téléchargement
# --------------------------------------------------------------------------- #
def _fetch_remote_files() -> List[dict]:
    """Récupère la liste des fichiers (nom, hash, taille, URL) depuis l'API."""
    meta = _get_json(API_URL)
    version = meta.get("version")
    if str(version) != str(Config.DATASET_VERSION):
        print(f"ATTENTION : version de l'API = {version}, version attendue = {Config.DATASET_VERSION}")
    files = meta.get("files", [])
    records = []
    for item in files:
        filename = item.get("filename") or item.get("name")
        match = FILENAME_RE.match(filename or "")
        if not match:
            continue
        prefix = match.group("prefix")
        if prefix not in Config.SOURCE_PREFIX_TO_CLASS:
            continue
        details = item.get("content_details", {}) or {}
        records.append({
            "filename": filename,
            "prefix": prefix,
            "class_name": Config.SOURCE_PREFIX_TO_CLASS[prefix],
            "sha256": details.get("sha256_hash"),
            "size": int(item.get("size") or details.get("size") or 0),
            "download_url": details.get("download_url"),
        })
    return records


def _download_one(record: dict, force: bool = False, retries: int = 3) -> Tuple[str, bool, str]:
    """Télécharge un fichier avec vérification SHA-256. Retourne (nom, ok, message)."""
    target_dir = Config.DATA_DIR / record["class_name"]
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / record["filename"]

    if target.exists() and not force:
        if record["sha256"] and sha256_file(target) == record["sha256"]:
            return record["filename"], True, "déjà présent (hash OK)"

    url = record.get("download_url")
    if not url:
        return record["filename"], False, "URL de téléchargement absente"

    last_error = ""
    for attempt in range(1, retries + 1):
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            got_sha = sha256_file(tmp)
            if record["sha256"] and got_sha != record["sha256"]:
                raise ValueError(f"SHA-256 invalide ({got_sha[:12]}… ≠ {record['sha256'][:12]}…)")
            tmp.replace(target)
            return record["filename"], True, "téléchargé"
        except Exception as exc:  # noqa: BLE001 - on retente
            last_error = str(exc)
            tmp = target.with_suffix(target.suffix + ".part")
            if tmp.exists():
                tmp.unlink()
            time.sleep(1.5 * attempt)
    return record["filename"], False, f"échec après {retries} essais : {last_error}"


def download_dataset(force: bool = False, workers: int = 8) -> dict:
    """Télécharge le jeu de données complet et contrôle les effectifs."""
    Config.ensure_dirs()
    print("=" * 70)
    print("TÉLÉCHARGEMENT DU JEU DE DONNÉES")
    print("=" * 70)
    print(f"Source : {Config.DATASET_URL} ({Config.DATASET_LICENSE})")
    records = _fetch_remote_files()
    print(f"Fichiers distants retenus : {len(records)}")

    per_class: Dict[str, int] = {}
    for rec in records:
        per_class[rec["class_name"]] = per_class.get(rec["class_name"], 0) + 1
    print(f"Répartition distante      : {per_class}")

    failures: List[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_one, rec, force): rec for rec in records}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Téléchargement"):
            filename, ok, msg = fut.result()
            if not ok:
                failures.append(f"{filename}: {msg}")

    if failures:
        print(f"\nERREUR : {len(failures)} échec(s) :")
        for line in failures[:20]:
            print("   -", line)
    else:
        print("\nOK : tous les fichiers sont présents et vérifiés (SHA-256).")

    counts = count_images()
    print(f"Effectifs locaux : {counts}")
    for cls, expected in Config.EXPECTED_COUNTS.items():
        if counts.get(cls, 0) != expected:
            print(f"ATTENTION : {cls} : {counts.get(cls, 0)} images (attendu {expected})")
    return {"counts": counts, "failures": failures}


# --------------------------------------------------------------------------- #
# Manifeste + déduplication
# --------------------------------------------------------------------------- #
def count_images() -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for cls in Config.CLASSES:
        folder = Config.DATA_DIR / cls
        if folder.exists():
            counts[cls] = sum(
                1 for p in folder.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
    return counts


def build_manifest(
    save: bool = True,
    near_duplicate_threshold: Optional[float] = None,
) -> pd.DataFrame:
    """Construit le manifeste, détecte doublons exacts et quasi-doublons.

    Critères de regroupement :
    - SHA-256 identique (doublon exact) ;
    - corrélation normalisée ≥ seuil (0,995 par défaut) sur vignette 32x32
      (quasi-doublon, ex. ré-encodage JPEG).
    """
    Config.ensure_dirs()
    threshold = float(
        Config.NEAR_DUPLICATE_CORR_THRESHOLD
        if near_duplicate_threshold is None
        else near_duplicate_threshold
    )

    rows = []
    vectors_by_path = {}
    for label, cls in enumerate(Config.CLASSES):
        folder = Config.DATA_DIR / cls
        if not folder.exists():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                with Image.open(path) as im:
                    width, height = im.size
                    mode = im.mode
            except Exception:  # noqa: BLE001 — image corrompue
                print(f"ATTENTION : image illisible ignorée : {path}")
                continue
            rel = path.relative_to(Config.PROJECT_ROOT).as_posix()
            rows.append({
                "path": rel,
                "filename": path.name,
                "class_name": cls,
                "label": label,
                "sha256": sha256_file(path),
                "width": int(width),
                "height": int(height),
                "mode": mode,
                "size_bytes": int(path.stat().st_size),
            })
            vectors_by_path[rel] = thumbnail_vector(path)

    if not rows:
        raise FileNotFoundError(
            f"Aucune image trouvée dans {Config.DATA_DIR}. Lancez d'abord `python data.py download`."
        )

    df = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)
    # Les vecteurs doivent être alignés sur l'ordre (trié) des lignes de df.
    vectors = [vectors_by_path[p] for p in df["path"].tolist()]
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 1) doublons exacts (même SHA-256)
    seen: Dict[str, int] = {}
    n_exact_pairs = 0
    for i, h in enumerate(df["sha256"]):
        if h in seen:
            union(seen[h], i)
            n_exact_pairs += 1
        else:
            seen[h] = i

    # 2) quasi-doublons (corrélation sur vignette 32x32)
    V = np.stack(vectors)
    S = V @ V.T
    np.fill_diagonal(S, 0.0)
    ii, jj = np.where(S >= threshold)
    n_near_pairs = 0
    for a, b in zip(ii.tolist(), jj.tolist()):
        if a < b:
            n_near_pairs += 1
            if df.loc[a, "sha256"] != df.loc[b, "sha256"]:
                print(f"INFO : quasi-doublon : {df.loc[a, 'filename']} ≈ {df.loc[b, 'filename']} "
                      f"(corr={S[a, b]:.4f})")
            union(a, b)

    roots = [find(i) for i in range(n)]
    root_to_id = {root: f"G{idx + 1:04d}" for idx, root in enumerate(sorted(set(roots)))}
    df["group_id"] = [root_to_id[r] for r in roots]
    df["group_size"] = df.groupby("group_id")["group_id"].transform("size")
    df["is_canonical"] = False
    canonical_idx = df.groupby("group_id")["path"].idxmin()
    df.loc[canonical_idx, "is_canonical"] = True

    # Contrôles
    cross = df.groupby("group_id")["class_name"].nunique()
    if (cross > 1).any():
        for gid in cross[cross > 1].index:
            print("ATTENTION : groupe de doublons INTER-CLASSES :",
                  df.loc[df["group_id"] == gid, ["filename", "class_name"]].values.tolist())

    n_unique = int(df["is_canonical"].sum())
    size_counts = df.groupby("group_id").size().value_counts().sort_index().to_dict()
    print("=" * 70)
    print("MANIFESTE ET DÉDUPLICATION")
    print("=" * 70)
    print(f"Fichiers analysés        : {n}")
    print(f"Groupes (images uniques) : {df['group_id'].nunique()}  → {n_unique} images canoniques")
    print(f"Doublons exacts (SHA)    : {n - n_unique} fichiers en double")
    print(f"Paires quasi-identiques  : {n_near_pairs} (seuil corr ≥ {threshold})")
    print(f"Taille des groupes       : {size_counts}")
    for cls in Config.CLASSES:
        sub = df[df["class_name"] == cls]
        print(f"  {cls:15s} : {len(sub):4d} fichiers → {int(sub['is_canonical'].sum()):4d} images uniques")

    if save:
        out = Config.SPLITS_DIR / Config.MANIFEST_FILE
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"OK : manifeste sauvegardé : {out}")
    return df


def load_manifest() -> pd.DataFrame:
    path = Config.SPLITS_DIR / Config.MANIFEST_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Manifeste introuvable : {path}. Lancez `python data.py manifest`."
        )
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# Split stratifié 70/15/15 sur les images uniques
# --------------------------------------------------------------------------- #
def make_splits(seed: Optional[int] = None, save: bool = True) -> pd.DataFrame:
    """Crée un split stratifié 70/15/15 sans fuite de doublons.

    Le split est calculé sur les images **canoniques** (une par groupe de
    doublons). Un groupe n'apparaît donc que dans un seul sous-ensemble.
    """
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    seed = int(Config.RANDOM_SEED if seed is None else seed)
    manifest = load_manifest()
    n_raw = len(manifest)

    if Config.DEDUPLICATE:
        df = manifest[manifest["is_canonical"]].reset_index(drop=True)
    else:
        df = manifest.reset_index(drop=True)
    y = df["label"].to_numpy()
    groups = df["group_id"].to_numpy()

    # 7 folds stratifiés → 1 fold test (~14,3 %)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    fold_idx = np.full(len(df), -1, dtype=int)
    for fold, (_, test_idx) in enumerate(sgkf.split(df, y, groups)):
        fold_idx[test_idx] = fold

    split = np.empty(len(df), dtype=object)
    split[fold_idx == 0] = "test"

    remaining_mask = fold_idx != 0
    rem_df = df.loc[remaining_mask].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed + 1)
    val_fold = np.full(len(rem_df), -1, dtype=int)
    for fold, (_, val_idx) in enumerate(skf.split(rem_df, rem_df["label"].to_numpy())):
        val_fold[val_idx] = fold
    split[remaining_mask] = np.where(val_fold == 0, "val", "train")

    df = df.copy()
    df["split"] = split

    # -------- Contrôles d'intégrité -------- #
    assert set(df["split"]) == {"train", "val", "test"}
    leak = df.groupby("group_id")["split"].nunique()
    if (leak > 1).any():
        raise RuntimeError("Fuite détectée : un groupe de doublons est présent dans plusieurs splits.")
    if df["sha256"].duplicated().any():
        raise RuntimeError("Doublons exacts présents dans le split : déduplication incomplète.")
    for cls in Config.CLASSES:
        counts = df.loc[df["class_name"] == cls, "split"].value_counts().to_dict()
        if min(counts.get(s, 0) for s in ("train", "val", "test")) == 0:
            raise RuntimeError(f"Classe {cls} absente d'un split : {counts}")

    order = {"train": 0, "val": 1, "test": 2}
    df = df.assign(_o=df["split"].map(order)).sort_values(["_o", "class_name", "filename"]).drop(columns="_o")
    df = df.reset_index(drop=True)

    summary = {
        "seed": seed,
        "n_raw_files": int(n_raw),
        "n_excluded_duplicates": int(n_raw - len(df)),
        "n_images_split": int(len(df)),
        "counts_raw": manifest.groupby("class_name").size().reindex(Config.CLASSES).fillna(0).astype(int).to_dict(),
        "counts_unique": df.groupby("class_name").size().reindex(Config.CLASSES).fillna(0).astype(int).to_dict(),
        "counts": {
            sp: {cls: int(((df["split"] == sp) & (df["class_name"] == cls)).sum())
                 for cls in Config.CLASSES}
            for sp in ("train", "val", "test")
        },
        "totals": {sp: int((df["split"] == sp).sum()) for sp in ("train", "val", "test")},
        "proportions": {sp: round(float((df["split"] == sp).mean()), 4)
                        for sp in ("train", "val", "test")},
        "dataset": {
            "id": Config.DATASET_ID, "doi": Config.DATASET_DOI,
            "license": Config.DATASET_LICENSE,
        },
    }

    if save:
        out = Config.get_splits_path()
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        (Config.SPLITS_DIR / Config.SPLIT_SUMMARY_FILE).write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"OK : split sauvegardé : {out}")
        print(json.dumps(summary["counts"], indent=2))
        print(f"Totaux : {summary['totals']}  (proportions : {summary['proportions']})")
    return df


def load_splits(split: Optional[str] = None) -> pd.DataFrame:
    """Charge splits.csv (éventuellement filtré sur train/val/test)."""
    path = Config.get_splits_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Splits introuvables : {path}. Lancez `python data.py split`."
        )
    df = pd.read_csv(path)
    if split:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Split inconnu : {split}")
        df = df[df["split"] == split].reset_index(drop=True)
    return df


def load_split_arrays(split: str, preprocessor=None):
    """Charge les images d'un split et retourne (X, y, dataframe).

    X : float32 (N, 224, 224, 1) dans [0, 1] ; y : int64 (N,).
    """
    import time

    from preprocessing import ECGPreprocessor

    df = load_splits(split)
    preprocessor = preprocessor or ECGPreprocessor()
    size = int(Config.IMG_SIZE)
    X = np.zeros((len(df), size, size, 1), dtype=np.float32)
    start = time.time()
    for i, rel in enumerate(df["path"].tolist()):
        img, _ = preprocessor.charger_image(Config.PROJECT_ROOT / rel)
        if img is None:
            raise FileNotFoundError(f"Image illisible ou introuvable : {rel}")
        X[i] = img
    y = df["label"].to_numpy(dtype=np.int64)
    print(f"Chargement {split} : {X.shape} en {time.time() - start:.1f}s")
    return X, y, df


def print_summary() -> None:
    """Affiche et vérifie le résumé du split."""
    summary_path = Config.SPLITS_DIR / Config.SPLIT_SUMMARY_FILE
    if not summary_path.exists():
        print("Aucun résumé de split. Lancez `python data.py split`.")
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    df = load_splits()
    leak = df.groupby("group_id")["split"].nunique()
    print(f"Groupes présents dans plusieurs splits : {int((leak > 1).sum())}")
    print(f"Doublons exacts dans le split           : {int(df['sha256'].duplicated().sum())}")
    print(f"Total images : {len(df)} | comptes : {df.groupby('split').size().to_dict()}")
    for cls in Config.CLASSES:
        sub = df[df["class_name"] == cls].groupby("split").size().to_dict()
        print(f"  {cls:15s} : {sub}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    from utils import enable_utf8_console

    enable_utf8_console()
    parser = argparse.ArgumentParser(description="Jeu de données ECG : téléchargement, manifeste, split")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Télécharge les données depuis Mendeley Data")
    p_dl.add_argument("--force", action="store_true", help="Retélécharge tout")
    p_dl.add_argument("--workers", type=int, default=8)

    sub.add_parser("manifest", help="Construit le manifeste et détecte les doublons")
    p_sp = sub.add_parser("split", help="Crée le split stratifié 70/15/15")
    p_sp.add_argument("--seed", type=int, default=None)
    sub.add_parser("summary", help="Affiche le résumé du split")
    sub.add_parser("prepare", help="download + manifest + split")

    args = parser.parse_args(argv)
    Config.ensure_dirs()

    if args.command == "download":
        download_dataset(force=args.force, workers=args.workers)
    elif args.command == "manifest":
        build_manifest()
    elif args.command == "split":
        make_splits(seed=args.seed)
    elif args.command == "summary":
        print_summary()
    elif args.command == "prepare":
        download_dataset(workers=8)
        build_manifest()
        make_splits()
    return 0


if __name__ == "__main__":
    sys.exit(main())
