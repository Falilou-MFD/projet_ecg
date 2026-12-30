# Projet ECG — Classification d'images ECG par apprentissage profond (V2)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Falilou-MFD/projet_ecg/blob/V2/ecg_projet_complet.ipynb)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-blue)](https://www.python.org/)
[![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22-FF6F00)](https://www.tensorflow.org/)

> **Démonstrateur de recherche — résultat non validé cliniquement — ne constitue pas un
> dispositif médical ni un diagnostic.**

## Contexte — projet de Computer Vision

Ce projet est un **projet de vision par ordinateur appliquée à l'imagerie médicale** :
classer automatiquement des **images d'électrocardiogrammes 12 dérivations** (photographies
/ scans JPEG de comptes rendus d'ECG, 2213×1572) en 4 classes cliniques (`Normal`, `IDM`,
`Antecedent_IDM`, `Arythmie`). Il couvre la chaîne complète d'un projet de *computer
vision* moderne, avec un souci particulier de rigueur méthodologique :

- **Jeu de données image** : 928 fichiers téléchargés et vérifiés par SHA-256, **déduplication
  par hachage + quasi-doublons** → 491 images uniques, split stratifié sans fuite
  (train 350 / val 70 / test 71) ;
- **Prétraitement d'images** : niveaux de gris, *letterbox* 224×224 à ratio conservé,
  normalisation `[0, 1]`, débruitage/CLAHE en options d'ablation ;
- **Apprentissage profond par transfert** : **EfficientNetB0** pré-entraîné sur ImageNet
  (TensorFlow/Keras), *data augmentation* (rotation, translation, zoom, contraste,
  luminosité), fine-tuning progressif en 2 phases, pondération des classes ;
- **Évaluation rigoureuse** : accuracy, *balanced accuracy*, macro-F1, sensibilité et
  spécificité par classe, AUROC, intervalles de confiance par bootstrap, **calibration**
  (température, ECE, Brier) et **abstention** ;
- **Explicabilité visuelle** : cartes **Grad-CAM** pour visualiser les régions de l'image
  qui influencent la prédiction ;
- **Bonnes pratiques** : baselines (classe majoritaire, régression logistique),
  tests `pytest`, notebook reproductible, fiche modèle et rapport d'audit.

> **Portfolio** : voir la section [Partager sur Colab / portfolio](#partager-sur-colab--portfolio).
> Le notebook `ecg_projet_complet.ipynb` s'ouvre et s'exécute directement dans Google Colab
> (clone du dépôt, installation des dépendances manquantes et téléchargement des données
> automatiques).

Ce dépôt entraîne et évalue un classifieur d'images d'électrocardiogrammes (ECG 12
dérivations) en **4 classes** :

| Classe | Signification | Source (préfixe fichier) |
|---|---|---|
| `Normal` | ECG normal | `Normal(...)` |
| `IDM` | Infarctus du myocarde (*Myocardial Infarction*) | `MI(...)` |
| `Antecedent_IDM` | Antécédent d'infarctus du myocarde | `PMI(...)` |
| `Arythmie` | Arythmie / battement anormal | `HB(...)` |

> **Correction clinique V1 → V2** : la V1 traduisait « MI » par « Myocardite », ce qui est
> faux : MI = *Myocardial Infarction* = infarctus du myocarde.

---

## En bref : ce que corrige la V2

La V1 prédisait la classe majoritaire pour toutes les images (accuracy test 30,71 %,
macro-F1 0,12, rappel 0 sur 3 classes). L'audit (`docs/AUDIT_V1.md`) a identifié deux
causes racines, corrigées ici :

1. **Bug d'échelle** : le prétraitement V1 normalisait dans `[0,1]` alors qu'EfficientNetB0
   (Keras) divise à nouveau par 255 en interne → features quasi constantes. La V2
   applique explicitement `Rescaling(255.0)` avant le backbone.
2. **Doublons et fuite train/test** : les 928 fichiers du jeu source = **491 images
   uniques** (437 doublons exacts SHA-256). Le split aléatoire V1 plaçait un doublon exact
   de **55,7 % des images de test dans le train** (100 % des IDM du test !). La V2
   déduplique et fait un split stratifié 70/15/15 sans fuite sur les 491 images uniques.

Autres améliorations : taxonomie corrigée, prétraitement letterbox non destructif (sans
CLAHE/débruitage), entraînement en 2 phases avec augmentation douce et pondération des
classes, calibration par température, abstention, évaluation complète (macro-F1,
sensibilité/spécificité par classe, AUROC, IC bootstrap, ECE, baselines), Grad-CAM,
tests `pytest`, dépendances Python 3.12, licence et documentation.

### Résultats sur le test V2 (71 images uniques, split sans fuite)

| Métrique | V1 (fuite + bug) | V2 |
|---|---|---|
| Accuracy | 0,307 (= hasard) | **0,577** (IC95 [0,465 ; 0,690]) |
| Balanced accuracy | 0,25 | **0,552** (IC95 [0,387 ; 0,721]) |
| Macro-F1 | 0,12 | **0,540** (IC95 [0,374 ; 0,670]) |
| Macro-AUROC | ~0,50 | **0,862** |
| ECE avant → après calibration (T = 0,8004) | — | 0,132 → 0,142 |
| Classe majoritaire (baseline) | 0,307 | 0,479 (macro-F1 0,162) |
| Régression logistique 32×32 | — | 0,676 (macro-F1 0,549) |

Ces chiffres, **modestes et à larges intervalles de confiance**, sont honnêtes : ils
portent sur 491 images uniques seulement (dont 30 IDM, et 4 IDM dans le test) issues
d'un jeu présentant un biais de sélection. Détail : `docs/RAPPORT_V2.md`, `MODEL_CARD.md`,
`results/test_metrics.json`.

**À retenir sans détour :**

- le réseau profond **ne fait pas mieux** que la régression logistique 32×32 en
  accuracy (0,577 contre 0,676) et à peine mieux en macro-F1 (0,540 contre 0,549) :
  avec 350 images d'entraînement, un CNN pré-entraîné n'apporte pas de gain démontré
  sur ce jeu ;
- sur les 4 images IDM du test, 2 sont bien classées (sensibilité 0,50, IC bootstrap
  [0,00 ; 1,00]) — aucune conclusion fiable n'est possible pour cette classe ;
- la calibration par température (T = 0,80) n'améliore pas l'ECE sur le test
  (0,132 → 0,142) ; le résultat est rapporté tel quel, sans réglage sur le test ;
- au seuil d'abstention 0,60, le modèle accepte 23/71 images (32,4 %) avec une accuracy
  de 0,870 (macro-F1 0,596), mais s'abstient donc sur 67,6 % des cas : la prudence a
  un coût de couverture élevé.

Figures produites : `results/confusion_matrix.png`, `results/roc_curves.png`,
`results/calibration_curve.png`, `results/training_curves.png`,
`results/gradcam_examples.png`.

---

## Partager sur Colab / portfolio

Le dépôt est **public** et le notebook est prêt pour Google Colab :

1. Cliquez sur le badge **Open in Colab** en haut de ce README, ou ouvrez :
   <https://colab.research.google.com/github/Falilou-MFD/projet_ecg/blob/V2/ecg_projet_complet.ipynb>
2. Cliquez sur **Exécuter tout** (*Runtime → Run all*). La première cellule :
   - clone le dépôt (branche `V2`) dans `/content/projet_ecg` ;
   - installe les paquets manquants (`opencv-python-headless`, `scikit-learn`, `seaborn`, `tqdm`) ;
   - télécharge les données brutes (~587 Mo, vérifiées SHA-256) si elles sont absentes ;
   - puis le notebook charge le modèle entraîné, affiche les résultats, les figures,
     les Grad-CAM et lance une prédiction de démonstration.
3. Pour le portfolio, partagez le lien Colab du notebook **ou** le lien GitHub de la
   branche `V2`. Vous pouvez aussi ajouter une capture de `results/gradcam_examples.png`,
   de la matrice de confusion et du tableau de métriques.

Remarques :

- le notebook ne ré-entraîne pas le modèle (il consomme les artefacts versionnés :
  `models/ecg_classifier.keras`, `results/`) ; sur Colab, une ré-exécution complète prend
  environ 1 à 3 minutes, surtout pour le téléchargement des données ;
- pour **ré-entraîner** dans Colab : `!python data.py prepare` puis `!python train.py`
  (long sur CPU ; un GPU Colab accélère nettement, installer alors
  `tensorflow==2.22.1` au lieu de `tensorflow-cpu`) ;
- le dépôt est sous licence MIT (code) et les données sources sous CC BY 4.0 (voir
  `LICENSE` et `README` section Données) : conservez la citation de Khan, Hussain &
  Malik (2021) si vous réutilisez les données ou les figures ;
- rappelez toujours dans votre portfolio qu'il s'agit d'un **démonstrateur de recherche**
  et non d'un dispositif médical.

---

## Installation

Python **3.10 à 3.12** recommandé (testé avec Python 3.12 ; Python 3.14 n'est pas encore
supporté par TensorFlow).

```powershell
# Créer l'environnement virtuel
python -m venv .venv

# Installer les dépendances (versions testées, épinglées)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Note numpy** : `numpy==2.3.5` est épinglé car numpy ≥ 2.6 casse l'import de
> TensorFlow 2.22.1 (`AttributeError: ... '_tf_api_names'`).
> Sans GPU, `tensorflow-cpu` suffit ; sur GPU, remplacer par `tensorflow==2.22.1`.

---

## Démarrage rapide

```powershell
# 1) Télécharger les données (Mendeley Data, ~587 Mo, SHA-256 vérifié),
#    construire le manifeste (déduplication) et le split 70/15/15
.\.venv\Scripts\python.exe data.py prepare

# 2) Entraîner le modèle (2 phases), l'évaluer sur le test, générer les figures
.\.venv\Scripts\python.exe train.py

# 3) Prédire sur une image (calibration + abstention automatiques)
.\.venv\Scripts\python.exe predict.py Datasets_ECG\raw\Normal\Normal(1).jpg

# 4) Expliquer une prédiction (Grad-CAM)
.\.venv\Scripts\python.exe explain.py Datasets_ECG\raw\Normal\Normal(1).jpg

# 5) Tests
.\.venv\Scripts\python.exe -m pytest tests -q
```

Étapes intermédiaires disponibles : `python data.py download|manifest|split|summary`,
`python evaluate.py [--baselines] [--model ...] [--output-dir ...]`.

Le dépôt est livré avec le modèle entraîné (`models/ecg_classifier.keras`), la
calibration (`results/calibration.json`) et les résultats : `predict.py` fonctionne
directement après installation, sans ré-entraînement. Les images brutes ne sont pas
versionnées ; `python data.py download` les restaure à l'identique.

---

## Données

- **Source** : Khan, A. H., Hussain, M., & Malik, M. K. (2021). *ECG Images dataset of
  Cardiac and COVID-19 Patients*. Data in Brief, 34, 106762.
  DOI article : [10.1016/j.dib.2021.106762](https://doi.org/10.1016/j.dib.2021.106762).
- **Archive** : Mendeley Data, DOI [10.17632/gwbz3fsgp8.2](https://doi.org/10.17632/gwbz3fsgp8.2),
  **licence CC BY 4.0**, version 2, 928 fichiers JPEG 2213×1572 (~587 Mo).
- API publique utilisée : `https://data.mendeley.com/public-api/datasets/gwbz3fsgp8`
  (aucune clé requise). Chaque fichier est vérifié par SHA-256 au téléchargement.

### Déduplication et split

| Classe | Fichiers bruts | Images uniques | Train / Val / Test |
|---|---|---|---|
| Normal | 284 | 142 | 102 / 20 / 20 |
| IDM | 239 | 30 | 22 / 4 / 4 |
| Antecedent_IDM | 172 | 86 | 60 / 13 / 13 |
| Arythmie | 233 | 233 | 166 / 33 / 34 |
| **Total** | **928** | **491** | **350 / 70 / 71** |

- Détection : SHA-256 (doublons exacts) + corrélation sur vignette 32×32 ≥ 0,995
  (aucun quasi-doublon supplémentaire détecté ; les ECG distincts d'une même mise en
  page restent ≤ ~0,98).
- Split stratifié sur les images uniques, graine 42, sans partage de groupe entre
  sous-ensembles (contrôles automatiques).
- **Fuite V1 quantifiée** (`scripts/v1_leakage_check.py`) : 78/140 images de test
  (55,7 %) avaient un doublon exact dans le train — 100 % des IDM, 65,4 % des
  antécédents, 58,1 % des Normal, 0 % des Arythmie.

---

## Méthodologie

**Prétraitement** (`preprocessing.py`) : niveaux de gris → letterbox 224×224 (ratio
conservé, bordure blanche) → flottants `[0, 1]`. CLAHE et filtre bilatéral sont
désactivés par défaut (ils peuvent créer ou masquer un sus-décalage ST / une onde Q) et
restent disponibles pour ablation.

**Modèle** (`model.py`) :

```
image [0,1] (224×224×1)
  → augmentation douce (entraînement uniquement : rotation ±7,2°, translation ±4 %,
    zoom ±5 %, contraste ±12 %, luminosité ±8 %, pas de flip)
  → Rescaling(255.0)
  → Conv2D(3, 1×1)
  → EfficientNetB0 (ImageNet, include_top=False)
  → GlobalAveragePooling → Dropout(0,35) → Dense(128, ReLU) → Dropout(0,20) → Dense(4, softmax)
```

**Entraînement** (`train.py`) : Python/NumPy/TF graine 42 ; loss entropie croisée sparse ;
`class_weight` équilibré ; phase 1 tête seule (backbone gelé, `lr=1e-3`, 30 epochs max,
patience 8) ; phase 2 fine-tuning depuis `block6a_expand_conv` (BatchNorm gelées,
`lr=1e-5`, 20 epochs max, patience 6) ; `ReduceLROnPlateau` ; sélection finale sur
`val_loss` entre les meilleurs checkpoints des deux phases.

**Calibration et abstention** : température `T` ajustée sur la validation (minimisation
de la NLL) ; seuil d'abstention 0,60 (`Config.ABSTENTION_THRESHOLD`).

**Évaluation** (`evaluate.py`) : accuracy, balanced accuracy, macro-F1, weighted-F1,
AUROC/AUPRC par classe et macro, matrice de confusion, IC 95 % bootstrap (1000 tirages),
ECE/Brier/NLL avant/après calibration, courbe couverture–exactitude selon le seuil,
baselines (classe majoritaire ; régression logistique sur images 32×32), Grad-CAM.

---

## Structure du dépôt

```
projet_ecg/
├── config.py              # configuration centralisée (chemins, classes, hyperparamètres)
├── preprocessing.py       # prétraitement V2 (letterbox, [0,1], options CLAHE/denoise)
├── data.py                # téléchargement vérifié, manifeste, déduplication, split
├── model.py               # EfficientNetB0, Rescaling(255), métrique macro-F1, Grad-CAM
├── train.py               # entraînement 2 phases + sélection + évaluation
├── evaluate.py            # métriques, IC bootstrap, calibration, figures, baselines
├── predict.py             # prédiction (calibration, abstention, avertissement)
├── explain.py             # Grad-CAM sur une image
├── utils.py               # utilitaires (console UTF-8, formatage)
├── requirements.txt       # dépendances épinglées (Python 3.10–3.12)
├── LICENSE                # MIT (code) + rappel CC BY 4.0 (données)
├── MODEL_CARD.md          # fiche modèle (usage prévu, limites, éthique)
├── README.md
├── ecg_projet_complet.ipynb  # notebook V2 exécuté (démo sans ré-entraînement)
├── docs/
│   ├── AUDIT_V1.md        # audit de la V1
│   ├── RAPPORT_V2.md      # méthodologie et résultats détaillés
│   └── v1_leakage_analysis.json
├── scripts/
│   ├── v1_leakage_check.py
│   └── build_notebook.py
├── tests/                 # suite pytest (config, preprocessing, split, modèle, éval, predict)
├── models/                # ecg_classifier.keras (modèle final versionné)
├── results/               # métriques, calibration, figures, prédictions test
└── Datasets_ECG/
    ├── raw/               # données téléchargées (non versionnées, ~587 Mo)
    └── splits/            # splits.csv, dataset_manifest.csv, split_summary.json
```

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

La suite couvre : configuration et taxonomie, prétraitement (letterbox, plage `[0,1]`),
déduplication et absence de fuite du split, architecture et **test de régression du
correctif d'échelle 255**, macro-F1, Grad-CAM, calibration/température, métriques et
baselines, prédiction (abstention, absence de terme « fiable », avertissement, CLI).

---

## Limites et sécurité clinique

- **491 images uniques** seulement ; **30 IDM uniques** (4 dans le test) : intervalles de
  confiance larges, prudence extrême sur les conclusions par classe.
- **Biais de sélection** : dans le jeu source, les classes proviennent de services
  différents (Normal = accompagnants/visiteurs, IDM = USIC, antécédent/arythmie =
  consultations) → le modèle peut apprendre la mise en page/l'acquisition plutôt que la
  morphologie ECG.
- **Pas de validation externe**, pas de données cliniques patients (âge, sexe,
  comorbidités, traitements).
- **Calibration** ajustée sur 70 images de validation : l'amélioration de l'ECE n'est pas
  garantie sur le test (résultat rapporté honnêtement dans `results/test_metrics.json`).
- **Ce projet est un démonstrateur de recherche** : il ne fournit aucun diagnostic, ne
  remplace pas un cardiologue, n'est pas un dispositif médical. Un usage clinique
  exigerait marquage CE/MDR, conformité RGPD/HDS, validation prospective multi-centrique
  et supervision médicale.

Voir `MODEL_CARD.md` pour la fiche complète.

---

## Licence et citation

- **Code** : licence MIT (`LICENSE`).
- **Jeu de données** : CC BY 4.0 — crédit obligatoire : Khan, A. H., Hussain, M., &
  Malik, M. K. (2021), *Data in Brief* 34:106762, DOI `10.1016/j.dib.2021.106762`.

---

## Références

- Khan, A. H., Hussain, M., & Malik, M. K. (2021). *ECG Images dataset of Cardiac and
  COVID-19 Patients*. Data in Brief, 34, 106762.
- Mendeley Data, DOI 10.17632/gwbz3fsgp8.2 (CC BY 4.0).
- Tan, M., & Le, Q. V. (2019). *EfficientNet*. ICML.
- Guo, C. et al. (2017). *On Calibration of Modern Neural Networks*. ICML.
- Selvaraju, R. R. et al. (2017). *Grad-CAM*. ICCV.
