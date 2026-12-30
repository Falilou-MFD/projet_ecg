# =============================================================================
# SCRIPTS/BUILD_NOTEBOOK.PY — Génère ecg_projet_complet.ipynb (V2)
# =============================================================================
"""
Construit le notebook pédagogique V2 à partir des modules du projet.
Le notebook ne ré-entraîne pas le modèle : il charge les artefacts produits
par ``python train.py`` (modèle, historique, métriques, figures).

Usage :
    python scripts/build_notebook.py
    python -m nbconvert --to notebook --execute --inplace ecg_projet_complet.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ecg_projet_complet.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str):
    return nbf.v4.new_code_cell(text.strip("\n"))


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (ECG V2)", "language": "python", "name": "ecg-v2"}
    nb.metadata["language_info"] = {"name": "python"}
    cells = []

    cells.append(md("""
# Projet ECG — Classification d'images ECG (V2)

**Démonstrateur de recherche — ne constitue pas un dispositif médical ni un diagnostic.**

Ce notebook présente le pipeline **V2** corrigé :

1. **Taxonomie clinique corrigée** : `Normal`, `IDM` (infarctus du myocarde, *Myocardial Infarction*), `Antecedent_IDM`, `Arythmie`.
   La V1 traduisait à tort « MI » par « Myocardite ».
2. **Déduplication du jeu de données** : 928 fichiers bruts = **491 images uniques** (437 doublons exacts SHA-256).
   Le split aléatoire V1 plaçait des doublons d'une même image dans le train *et* le test (55,7 % du test V1).
3. **Correctif du bug d'échelle** : prétraitement en `[0, 1]`, puis `Rescaling(255.0)` explicite dans le modèle
   avant EfficientNetB0 (en V1, EfficientNet recevait `[0,1]` et re-divisait par 255 → features constantes).
4. **Prétraitement non destructif** : niveaux de gris, letterbox 224×224 (ratio conservé), ni CLAHE ni débruitage par défaut.
5. **Entraînement en 2 phases** avec augmentation douce, pondération des classes, calibration par température et abstention.
6. **Évaluation honnête** : macro-F1, sensibilité/spécificité par classe, AUROC, IC bootstrap, ECE, baselines, Grad-CAM.

Les résultats complets, les limites et la fiche modèle sont dans `README.md`, `MODEL_CARD.md` et `docs/RAPPORT_V2.md`.
"""))

    cells.append(md("""
## Contexte : projet de Computer Vision

Ce projet est un **projet de vision par ordinateur appliquée à l'imagerie médicale** :
classification d'images d'électrocardiogrammes 12 dérivations (JPEG 2213×1572) en 4 classes
à l'aide d'un **réseau de neurones convolutif** pré-entraîné (EfficientNetB0, transfert
d'apprentissage), avec :

- **déduplication d'images** (SHA-256 + quasi-doublons) et split sans fuite train/val/test ;
- **prétraitement d'images** : niveaux de gris, letterbox, normalisation, augmentation ;
- **évaluation** : macro-F1, AUROC, sensibilité/spécificité, IC bootstrap, calibration, abstention ;
- **explicabilité visuelle** : Grad-CAM ;
- **reproductibilité** : tests, baselines, documentation.

> **Google Colab** : ce notebook est prévu pour être exécuté directement dans Colab. La
> cellule suivante clone automatiquement le dépôt (branche `V2`), installe les quelques
> dépendances manquantes et télécharge les données brutes (~587 Mo, vérifiées SHA-256).
> En cas d'erreur de chargement du modèle liée à une version de Keras différente de celle
> de Colab, exécuter `!pip install -r requirements.txt` puis redémarrer l'environnement.
"""))

    cells.append(code("""
# ==== Bootstrap Colab / environnement ====
import os
import subprocess
import sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/Falilou-MFD/projet_ecg.git"
BRANCH = "V2"
REPO_DIR = Path("/content/projet_ecg")

if IN_COLAB:
    if not REPO_DIR.exists():
        subprocess.run(["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
    os.chdir(REPO_DIR)
    # Colab fournit déjà TensorFlow/Keras, numpy, pandas, matplotlib et Pillow.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "opencv-python-headless", "scikit-learn", "seaborn", "tqdm"],
        check=False,
    )
    if not Path("Datasets_ECG/raw").exists():
        print("Téléchargement des données brutes (~587 Mo, vérifié SHA-256)…")
        subprocess.run([sys.executable, "data.py", "download"], check=True)
else:
    if not Path("config.py").exists() and (Path.cwd().parent / "config.py").exists():
        os.chdir(Path.cwd().parent)

print("Mode :", "Google Colab" if IN_COLAB else "local", "| dossier de travail :", Path.cwd())
"""))

    cells.append(md("""
## 0. Imports et configuration
"""))

    cells.append(code("""
# Dépendances : pip install -r requirements.txt (Python 3.10–3.12 ; testé avec 3.12)
import json
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown

from config import Config
from data import load_manifest, load_splits, load_split_arrays
from preprocessing import ECGPreprocessor

Config.ensure_dirs()
Config.print_config()
"""))

    cells.append(md("""
## 1. Jeu de données : déduplication et split sans fuite

Source : Khan, Hussain & Malik (2021), *Data in Brief* 34:106762 — DOI `10.1016/j.dib.2021.106762`,
archive Mendeley Data DOI `10.17632/gwbz3fsgp8.2`, licence CC BY 4.0.

Le manifeste (`Datasets_ECG/splits/dataset_manifest.csv`) recense les 928 fichiers ; seules les
**491 images canoniques** (une par groupe de doublons) entrent dans le split.
"""))

    cells.append(code("""
manifest = load_manifest()
print(f"Fichiers bruts : {len(manifest)} | images uniques : {int(manifest['is_canonical'].sum())} "
      f"| doublons exacts exclus : {len(manifest) - int(manifest['is_canonical'].sum())}")
display(
    manifest[manifest["is_canonical"]]
    .groupby("class_name").size().reindex(Config.CLASSES)
    .rename("images_uniques").to_frame().T
)

splits = load_splits()
display(pd.crosstab(splits["class_name"], splits["split"]).reindex(Config.CLASSES)[["train", "val", "test"]])
print("Images d'un même groupe présentes dans plusieurs splits :",
      int((splits.groupby("group_id")["split"].nunique() > 1).sum()))
print("Doublons SHA-256 dans le split :", int(splits["sha256"].duplicated().sum()))
"""))

    cells.append(code("""
# Aperçu d'images (2 par classe, depuis le split d'entraînement)
preprocessor = ECGPreprocessor()
fig, axes = plt.subplots(4, 2, figsize=(10, 12))
for row, cls in enumerate(Config.CLASSES):
    subset = splits[(splits["class_name"] == cls) & (splits["split"] == "train")].head(2)
    for col, rel in enumerate(subset["path"].tolist()):
        img = cv2.imread(str(Config.PROJECT_ROOT / rel), cv2.IMREAD_GRAYSCALE)
        axes[row, col].imshow(img, cmap="gray")
        axes[row, col].set_title(f"{cls} — {Path(rel).name}", fontsize=9)
        axes[row, col].axis("off")
plt.suptitle("Exemples d'images ECG brutes par classe", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
"""))

    cells.append(md("""
## 2. Prétraitement V2

- niveaux de gris ;
- **letterbox** : redimensionnement à ratio constant avec bordure blanche (évite la distorsion anisotrope V1) ;
- normalisation en flottants **`[0, 1]`** ;
- **aucune** CLAHE ni débruitage bilatéral par défaut (options d'ablation) ;
- le modèle remet les pixels dans `[0, 255]` via une couche `Rescaling(255.0)` avant EfficientNetB0.
"""))

    cells.append(code("""
exemple_path = Config.PROJECT_ROOT / splits[splits["split"] == "test"]["path"].iloc[0]
original = cv2.imread(str(exemple_path), cv2.IMREAD_GRAYSCALE)
image_v2, meta = preprocessor.charger_image(exemple_path)
print("Image source :", exemple_path.name, "| taille :", original.shape)
print("Métadonnées :", meta.to_dict())
print(f"Sortie prétraitée : shape={image_v2.shape}, dtype={image_v2.dtype}, "
      f"plage=[{image_v2.min():.3f}, {image_v2.max():.3f}]")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].imshow(original, cmap="gray"); axes[0].set_title("Originale"); axes[0].axis("off")
axes[1].imshow(image_v2.squeeze(), cmap="gray")
axes[1].set_title("Prétraitée V2 (letterbox 224×224, [0,1])"); axes[1].axis("off")
plt.tight_layout(); plt.show()
"""))

    cells.append(md("""
## 3. Modèle EfficientNetB0 (poids ImageNet)

`image [0,1]` → augmentation (entraînement seulement) → `Rescaling(255.0)` → `Conv2D(3, 1×1)` →
EfficientNetB0 → `GlobalAveragePooling` → `Dropout` → `Dense(128, ReLU)` → `Dropout` → `Dense(4, softmax)`.
"""))

    cells.append(code("""
import keras
from model import SparseMacroF1

model_path = Config.get_model_path()
model = keras.models.load_model(model_path, custom_objects={"SparseMacroF1": SparseMacroF1})
print("Entrée :", model.input_shape, "| Sortie :", model.output_shape)
print("Facteur Rescaling vers EfficientNet :", model.get_layer("to_efficientnet_range").scale)
print(f"Paramètres totaux : {model.count_params():,}")
"""))

    cells.append(md("""
## 4. Entraînement en 2 phases et historique

L'entraînement est lancé en ligne de commande (`python train.py`) :

- **Phase 1** — backbone gelé, tête `Dense(128)` entraînée avec `lr=1e-3`, pondération des classes équilibrée ;
- **Phase 2** — fine-tuning des derniers blocs d'EfficientNetB0 à partir de `block6a_expand_conv` (`lr=1e-5`),
  BatchNormalization gelées ;
- meilleur checkpoint choisi sur `val_loss`, puis évalué sur le test.
"""))

    cells.append(code("""
history = json.loads(Config.get_results_path(Config.HISTORY_NAME).read_text(encoding="utf-8"))
print("Epochs phase 1 :", history["phase1_epochs"], "| phase 2 :", history["phase2_epochs"])
print("Checkpoint sélectionné :", history["selected_checkpoint"])
rows = []
for phase, n in [("phase1", history["phase1_epochs"]), ("phase2", history["phase2_epochs"])]:
    h = history[phase]
    for i in range(n):
        rows.append({
            "phase": phase, "epoch": i + 1,
            "loss": h.get("loss", [None] * n)[i],
            "val_loss": h.get("val_loss", [None] * n)[i],
            "accuracy": h.get("accuracy", [None] * n)[i],
            "val_accuracy": h.get("val_accuracy", [None] * n)[i],
            "macro_f1": h.get("macro_f1", [None] * n)[i],
            "val_macro_f1": h.get("val_macro_f1", [None] * n)[i],
        })
display(pd.DataFrame(rows).round(4))
"""))

    cells.append(code("""
curves = Config.get_results_path("training_curves.png")
if curves.exists():
    display(Image(filename=str(curves)))
"""))

    cells.append(md("""
## 5. Évaluation sur le jeu de test

- calibration par température ajustée sur la **validation** (NLL minimisée) ;
- métriques globales et par classe, IC bootstrap à 95 % (1000 rééchantillonnages) ;
- baselines : classe majoritaire et régression logistique sur images 32×32.
"""))

    cells.append(code("""
metrics = json.loads(Config.get_results_path(Config.METRICS_NAME).read_text(encoding="utf-8"))
ci = metrics["bootstrap_ci_95"]

display(Markdown(
    f"**Test** : n = {metrics['n_test']} images — température T = {metrics['calibration']['temperature']:.4f}\\n\\n"
    f"| Métrique | Valeur | IC 95 % |\\n|---|---|---|\\n"
    f"| Accuracy | {metrics['accuracy']:.3f} | [{ci['accuracy'][0]:.3f}, {ci['accuracy'][1]:.3f}] |\\n"
    f"| Balanced accuracy | {metrics['balanced_accuracy']:.3f} | [{ci['balanced_accuracy'][0]:.3f}, {ci['balanced_accuracy'][1]:.3f}] |\\n"
    f"| Macro-F1 | {metrics['macro_f1']:.3f} | [{ci['macro_f1'][0]:.3f}, {ci['macro_f1'][1]:.3f}] |\\n"
    f"| Macro-AUROC | {metrics['macro_auroc']:.3f} | — |\\n"
))

display(Markdown(
    f"**Calibration** : ECE {metrics['calibration']['ece_before']:.3f} → {metrics['calibration']['ece_after']:.3f} "
    f"| Brier {metrics['calibration']['brier_before']:.3f} → {metrics['calibration']['brier_after']:.3f}\\n\\n"
    f"**Baselines** : classe majoritaire {metrics['baselines']['majority']['accuracy']:.3f} "
    f"(macro-F1 {metrics['baselines']['majority']['macro_f1']:.3f}) ; "
    f"régression logistique {metrics['baselines']['logistic_regression_32x32']['accuracy']:.3f} "
    f"(macro-F1 {metrics['baselines']['logistic_regression_32x32']['macro_f1']:.3f})"
))

per_class = pd.DataFrame(metrics["per_class"]).T
display(per_class[["precision", "sensitivity_recall", "specificity", "f1", "auroc", "average_precision", "support"]].round(3))

print(Config.get_results_path("classification_report.txt").read_text(encoding="utf-8"))
"""))

    cells.append(code("""
for name in ["confusion_matrix.png", "roc_curves.png", "calibration_curve.png"]:
    p = Config.get_results_path(name)
    if p.exists():
        display(Markdown(f"**{name}**"))
        display(Image(filename=str(p)))
"""))

    cells.append(md("""
## 6. Explicabilité Grad-CAM

Grad-CAM sur la dernière carte convolutive (`top_activation`) d'EfficientNetB0.
Inspection **qualitative** : elle ne prouve pas que le modèle raisonne sur les ondes P-QRS-T
plutôt que sur la mise en page ou des artefacts d'acquisition.
"""))

    cells.append(code("""
p = Config.get_results_path("gradcam_examples.png")
if p.exists():
    display(Image(filename=str(p)))
"""))

    cells.append(md("""
## 7. Prédiction sur une image : calibration et abstention

Le prédicteur applique la température de calibration et **s'abstient** si la probabilité
maximale calibrée est inférieure au seuil `Config.ABSTENTION_THRESHOLD` (0,60 par défaut).
"""))

    cells.append(code("""
from predict import ECGPredictor, DISCLAIMER

predictor = ECGPredictor()
exemple = Config.PROJECT_ROOT / splits[splits["split"] == "test"]["path"].iloc[1]
figure_path = Config.get_results_path("notebook_prediction.png")
resultat = predictor.predire(exemple, afficher=True, sauvegarder=figure_path)
if figure_path.exists():
    display(Image(filename=str(figure_path)))
print("\\nAVERTISSEMENT :", DISCLAIMER)
"""))

    cells.append(md("""
## 8. Limites, sécurité clinique et reproductibilité

- **Taille** : 491 images uniques seulement (IDM : 30 images uniques, dont ~4 en test) → intervalles de confiance larges.
- **Biais de sélection** : dans le jeu source, les groupes proviennent de services différents (Normal = accompagnants/visiteurs,
  IDM = USIC, antécédents/arythmie = consultations) → le modèle peut exploiter la mise en page/acquisition plutôt que la morphologie du tracé.
- **Doublons** : 437 doublons exacts dans la source ; la V1 les laissait fuiter entre train et test (55,7 % du test).
- **Absence de validation externe** et de données patients complètes (âge, sexe, comorbidités, médicaments).
- **Cadre réglementaire** : un usage clinique nécessiterait un marquage CE/dispositif médical (MDR), une conformité RGPD/HDS,
  une validation prospective et une supervision médicale. Ce dépôt est un **démonstrateur de recherche**.
- **Reproductibilité** : `python data.py prepare` → `python train.py` → `python evaluate.py --baselines` → `python -m pytest tests`.

### Changements V1 → V2 (résumé)

| Domaine | V1 | V2 |
|---|---|---|
| Taxonomie | « Myocardite » pour MI | `IDM` (infarctus du myocarde) |
| Échelle pixels | `[0,1]` sans remise à l'échelle → collapse | `Rescaling(255.0)` explicite avant EfficientNetB0 |
| Prétraitement | resize déformant + CLAHE + débruitage | letterbox 224×224, sans CLAHE/débruitage |
| Split | aléatoire sur 928 fichiers (doublons) | dédupliqué (491 images), stratifié, sans fuite |
| Métriques | accuracy seule | macro-F1, sensibilité/spécificité, AUROC, IC bootstrap, calibration, baselines |
| Discours | « Diagnostic fiable » | abstention + avertissement systématique |
| Tests | aucun | suite `pytest` |

### Références

- Khan, A. H., Hussain, M., & Malik, M. K. (2021). *ECG Images dataset of Cardiac and COVID-19 Patients*. Data in Brief, 34, 106762. https://doi.org/10.1016/j.dib.2021.106762
- Mendeley Data, DOI 10.17632/gwbz3fsgp8.2 (CC BY 4.0).
- Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
"""))

    nb.cells = cells
    nb.metadata["title"] = "Projet ECG V2"
    return nb


def main() -> int:
    nb = build()
    nbf.write(nb, str(OUT))
    print(f"Notebook écrit : {OUT} ({len(nb.cells)} cellules)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
