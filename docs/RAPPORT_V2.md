# Rapport V2 — Correctifs, méthodologie et résultats

> **Démonstrateur de recherche — ne constitue pas un dispositif médical ni un diagnostic.**
> Ce rapport documente la refonte V2 du projet ECG, consécutive à l'audit de la V1
> (`docs/AUDIT_V1.md`).

**Contexte Computer Vision** : ce projet relève de la vision par ordinateur appliquée à
l'imagerie médicale — classification d'images d'ECG 12 dérivations par un CNN
(EfficientNetB0, apprentissage par transfert), avec déduplication d'images, prétraitement
et augmentation, évaluation calibrée (macro-F1, AUROC, IC bootstrap, ECE), abstention,
explicabilité Grad-CAM et baselines. Le notebook `ecg_projet_complet.ipynb` est exécutable
dans Google Colab (badge dans le `README.md`).

---

## 1. Résumé exécutif

La V1 ne fonctionnait pas : le modèle prédisait la classe majoritaire pour toutes les
images (accuracy test = 30,71 % = 43/140, macro-F1 = 0,12, rappel nul sur IDM, arythmie
et antécédent). Deux causes principales ont été identifiées et corrigées :

1. **Bug d'échelle critique** : le prétraitement V1 produisait des pixels dans `[0, 1]`
   alors qu'EfficientNetB0 (Keras) applique en interne `Rescaling(1/255)` et une
   normalisation ImageNet ; le réseau recevait donc des valeurs ~255 fois trop petites.
   En V2, le prétraitement reste dans `[0, 1]` (pratique standard) et le modèle applique
   explicitement `Rescaling(255.0)` avant le backbone.
2. **Jeu de données dupliqué et split fuyant** : les 928 fichiers de la source ne
   contiennent que **491 images uniques** (437 doublons exacts SHA-256 : Normal ×2,
   Antécédent ×2, IDM ×8 environ, Arythmie ×1). Le split aléatoire V1 plaçait un doublon
   exact de **78 des 140 images de test (55,7 %) dans le train**, dont **36/36 images
   IDM (100 %)**. La V2 déduplique et réalise un split stratifié 70/15/15 sur les
   491 images uniques.

Autres corrections majeures :

- **taxonomie clinique** : `MI` = *Myocardial Infarction* = **IDM** (infarctus du
  myocarde), et non « Myocardite » ; `PMI` = antécédent d'IDM ; `HB` = arythmie ;
- **prétraitement non destructif** : letterbox 224×224 (ratio conservé), sans CLAHE ni
  filtre bilatéral par défaut ;
- **évaluation honnête** : déduplication, split sans fuite, macro-F1, sensibilité et
  spécificité par classe, AUROC, intervalles de confiance bootstrap, calibration,
  analyse d'abstention, baselines ;
- **sécurité clinique** : suppression de « Diagnostic fiable », abstention lorsque la
  confiance est insuffisante, avertissement systématique ;
- **ingénierie** : code modulaire, reproductible, testé (`pytest`), dépendances
  compatibles Python 3.12, données téléchargeables avec vérification SHA-256.

**Résultats honnêtes sur le test V2** (71 images uniques, split sans fuite) :

| Métrique | V1 (fuite + bug) | V2 |
|---|---|---|
| Accuracy | 0,307 (hasard) | **0,577** (IC95 [0,465 ; 0,690]) |
| Balanced accuracy | 0,25 | **0,552** (IC95 [0,387 ; 0,721]) |
| Macro-F1 | 0,12 | **0,540** (IC95 [0,374 ; 0,670]) |
| Macro-AUROC | ~0,50 | **0,862** |
| Classe majoritaire (baseline) | 0,307 | 0,479 (macro-F1 0,162) |
| Régression logistique 32×32 | — | 0,676 (macro-F1 0,549) |

> Les performances restent **modestes** et les intervalles de confiance larges :
> c'est le reflet honnête d'un jeu de **491 images uniques** (dont seulement 30 IDM et
> 4 IDM dans le test) et d'un biais de sélection documenté. Ces résultats ne sont pas
> comparables aux chiffres de 85–95 % annoncés en V1 (obtenus sur un split fuyant).
> En particulier, **le réseau profond ne dépasse pas la régression logistique
> baseline** (0,676 d'accuracy, macro-F1 0,549) : voir §5.5.

---

## 2. Rappel de l'audit V1

Le détail est dans `docs/AUDIT_V1.md`. Points saillants :

- effondrement du modèle sur la classe majoritaire (preuve : probabilités quasi identiques
  pour toutes les images, loss ≈ ln(4), rappel 0 sur 3 classes) ;
- confusion « Myocardite » / infarctus du myocarde ;
- absence de déduplication et split aléatoire ;
- prétraitement agressif (CLAHE, filtre bilatéral, resize déformant 2213×1572 → 224×224) ;
- évaluation incomplète (accuracy seule, pas de macro-F1 ni de matrice de confusion) ;
- messages cliniquement dangereux (« Diagnostic très fiable ») ;
- dépendances obsolètes incompatibles Python 3.12 ;
- aucun test, pas de licence, README présentant des performances non reproductibles.

---

## 3. Données

### 3.1 Provenance et licence

- **Jeu de données** : *ECG Images dataset of Cardiac and COVID-19 Patients*,
  Khan, A. H., Hussain, M., & Malik, M. K. (2021), *Data in Brief* 34:106762.
- **DOI** : [10.17632/gwbz3fsgp8.2](https://doi.org/10.17632/gwbz3fsgp8.2) (Mendeley Data, v2).
- **Licence** : CC BY 4.0.
- **Volume** : 928 fichiers JPEG, 2213×1572 px, ~587 Mo.
- **Classes source** : `Normal` (284), `MI` (239), `PMI` (172), `HB` (233).
  (Le jeu source contient aussi des ECG COVID-19, non utilisés ici.)
- Le téléchargement V2 est automatique (`python data.py download`), parallélisé et
  **vérifié par SHA-256** (API publique Mendeley, sans authentification).

### 3.2 Déduplication

Le manifeste (`data.py manifest`) calcule le SHA-256 de chaque fichier et une
corrélation normalisée sur vignette 32×32 (seuil quasi-doublon ≥ 0,995 ; les ECG
distincts d'une même mise en page plafonnent vers 0,98).

Résultat : **928 fichiers → 491 images uniques**.

| Classe | Fichiers bruts | Images uniques | Copies par image | Train / Val / Test |
|---|---|---|---|---|
| Normal | 284 | 142 | 2 | 102 / 20 / 20 |
| IDM | 239 | 30 | 8 (×29) et 7 (×1) | 22 / 4 / 4 |
| Antecedent_IDM | 172 | 86 | 2 | 60 / 13 / 13 |
| Arythmie | 233 | 233 | 1 | 166 / 33 / 34 |
| **Total** | **928** | **491** | | **350 / 70 / 71** |

Aucun doublon exact n'est partagé entre classes. Seules les images canoniques
(une par groupe) entrent dans `splits.csv`.

### 3.3 Fuite de données de la V1 (quantifiée)

`scripts/v1_leakage_check.py` reproduit le split aléatoire V1 (seed 42, 15 % test,
15 % validation, stratifié) sur les 928 fichiers :

- 78 / 140 images de test (55,7 %) ont un **doublon exact dans le train** ;
- IDM : **36/36 (100 %)** ; Antécédent : 17/26 (65,4 %) ; Normal : 25/43 (58,1 %) ;
  Arythmie : 0/35 (0 % — aucune duplication dans cette classe) ;
- le train V1 contient 648 fichiers mais seulement **398 images uniques**.

Détail dans `docs/v1_leakage_analysis.json`.

### 3.4 Biais de sélection (limite intrinsèque)

D'après l'article source, les groupes proviennent de contextes de recueil différents
(Normal = accompagnants/visiteurs, IDM = patients en USIC, antécédent/arythmie =
consultations). Le modèle peut donc exploiter des indices de **mise en page ou
d'acquisition** (en-têtes, type de papier, style de tracé) plutôt que la morphologie
électrocardiographique. C'est une limite majeure, documentée dans `MODEL_CARD.md`.

---

## 4. Protocole V2

### 4.1 Split

- Déduplication SHA-256 puis split stratifié 70 / 15 / 15 par `StratifiedGroupKFold`
  (7 folds → fold 0 = test, ~14,3 % ; sur le reste, 6 folds stratifiés → fold 0 = val ;
  reste = train), graine 42.
- **Contrôles automatiques** dans `data.py make_splits` : un groupe n'apparaît que dans
  un split, aucun doublon exact dans le split, chaque classe présente dans chaque split.
- Manifeste persistant : `Datasets_ECG/splits/splits.csv` (+ `split_summary.json`).

### 4.2 Prétraitement (`preprocessing.py`)

1. Niveaux de gris ;
2. **letterbox** 224×224 : redimensionnement à ratio constant (INTER_AREA) et
   rembourrage blanc (255) centré — pas de distorsion du rapport durée/amplitude ;
3. pas de CLAHE ni de filtre bilatéral par défaut (options `use_clahe`/`use_denoise`
   disponibles pour des ablations) ;
4. normalisation flottante **`[0, 1]`**, un canal.

Le modèle applique ensuite `Rescaling(255.0)` avant EfficientNetB0.

### 4.3 Architecture (`model.py`)

```
Entrée (224, 224, 1) ∈ [0, 1]
  → Bloc d'augmentation (entraînement uniquement, inactif en inférence)
        rotation ±7,2° | translation ±4 % | zoom ±5 %
        contraste ±12 % | luminosité ±8 % | remplissage blanc | pas de flip
  → Rescaling(255.0)                  # correctif du bug d'échelle V1
  → Conv2D(3, 1×1)                    # adaptation 1 → 3 canaux
  → EfficientNetB0 (ImageNet, include_top=False)
  → GlobalAveragePooling2D
  → Dropout(0,35) → Dense(128, ReLU) → Dropout(0,20) → Dense(4, softmax)
```

- Phase 1 : backbone gelé (164 490 paramètres entraînables : conv 1×1 + tête).
- Phase 2 : dégel à partir de `block6a_expand_conv` (3 294 374 paramètres
  entraînables), **BatchNormalization gelées**, appel `training=False` au backbone.

### 4.4 Entraînement (`train.py`)

- Graine 42 (Python/NumPy/TensorFlow).
- Loss : entropie croisée catégorielle sparse.
- **Pondération des classes équilibrée** (`class_weight` sklearn) pour la phase 1 et 2.
- Métriques suivies : accuracy et macro-F1 (métrique Keras custom `SparseMacroF1`).
- Phase 1 : Adam `lr=1e-3`, batch 16, 30 epochs max, `EarlyStopping` patience 8,
  `ReduceLROnPlateau` (×0,5, patience 4, min 1e-7).
- Phase 2 : Adam `lr=1e-5`, 20 epochs max, `EarlyStopping` patience 6,
  `ReduceLROnPlateau`.
- Checkpoints : `ModelCheckpoint` sur `val_loss` ; sélection finale entre le meilleur
  checkpoint de phase 1 et celui de phase 2 sur `val_loss`.
- Temps d'entraînement mesuré : **35.8 min (2146 s)** sur CPU (Intel i7-1185G7, 4 cœurs),
  epochs exécutés : phase 1 = 30, phase 2 = 20 ;
  checkpoint retenu : `phase2_finetuned.keras`.

### 4.5 Calibration et abstention

- Calibration par **température** (`T`), ajustée sur la validation en minimisant la
  log-loss (NLL) ; appliquée aux probabilités softmax (`log p / T` puis softmax) ;
- seuil d'abstention : **0,60** (`Config.ABSTENTION_THRESHOLD`) : en dessous, le
  démonstrateur affiche « ABSTENTION » ;
- ces paramètres sont enregistrés dans `results/calibration.json` et utilisés par
  `predict.py`.

### 4.6 Évaluation (`evaluate.py`)

- Métriques globales : accuracy, balanced accuracy, macro-F1, weighted-F1,
  macro-AUROC (one-vs-rest), macro average precision ;
- par classe : précision, sensibilité (rappel), spécificité, F1, AUROC, average
  precision, support ;
- **IC 95 % bootstrap** (1000 rééchantillonnages, graine 42) ;
- calibration : ECE, Brier multiclasse, NLL avant/après température ;
- abstention : couverture et exactitude sur les cas acceptés pour plusieurs seuils ;
- **baselines** : classe majoritaire et régression logistique sur images 32×32
  (`class_weight=balanced`) ;
- figures : matrice de confusion, courbes ROC, courbe de fiabilité, courbes
  d'entraînement, exemples Grad-CAM ;
- Prédictions test sauvegardées : `results/test_predictions.npz`.

---

## 5. Résultats

### 5.1 Métriques globales (test, 71 images)

| Métrique | Valeur | IC 95 % bootstrap |
|---|---|---|
| Accuracy | 0,577 | [0,465 ; 0,690] |
| Balanced accuracy | 0,552 | [0,387 ; 0,721] |
| Macro-F1 | 0,540 | [0,374 ; 0,670] |
| Weighted-F1 | 0,598 | — |
| Macro-AUROC | 0,862 | — |
| Macro average precision | 0,682 | — |
| ECE avant calibration | 0,132 | — |
| ECE après calibration (T = 0,8004) | 0,142 | — |
| Brier avant / après | 0,534 / 0,535 | — |

**Baselines** : classe majoritaire accuracy 0,479 (macro-F1 0,162),
régression logistique 32×32 accuracy 0,676 (macro-F1 0,549).

### 5.2 Métriques par classe

| Classe | Précision | Sensibilité (rappel) | Spécificité | F1 | AUROC | Average precision | Support |
|---|---|---|---|---|---|---|---|
| Normal | 0,500 | 0,550 | 0,784 | 0,524 | 0,787 | 0,584 | 20 |
| IDM (infarctus du myocarde) | 0,500 | 0,500 | 0,970 | 0,500 | 0,937 | 0,562 | 4 |
| Antécédent d'IDM | 0,333 | 0,538 | 0,759 | 0,412 | 0,794 | 0,666 | 13 |
| Arythmie | 0,875 | 0,618 | 0,919 | 0,724 | 0,928 | 0,914 | 34 |

Matrice de confusion (lignes = classe réelle, colonnes = classe prédite) :

| Réel \ Prédit | Normal | IDM | Antecedent_IDM | Arythmie |
|---|---|---|---|---|
| **Normal** | 11 | 1 | 8 | 0 |
| **IDM** | 0 | 2 | 1 | 1 |
| **Antecedent_IDM** | 4 | 0 | 7 | 2 |
| **Arythmie** | 7 | 1 | 5 | 21 |

### 5.3 Calibration et abstention

La calibration par température (T = 0,8004, estimée sur les 70 images de validation) **n'améliore pas** l'ECE sur le test : 0,132 → 0,142 (Brier 0,534 → 0,535). Avec un jeu de validation aussi réduit, l'estimation de la température est instable ; le résultat est rapporté tel quel sans ajustement sur le test. Ici T < 1 rend les probabilités plus tranchées, alors que le modèle était déjà surconfiant sur le test.

Analyse d'abstention (seuil par défaut 0,60) :

| Seuil | Couverture | Acceptés | Abstentions | Accuracy (acceptés) | Macro-F1 (acceptés) |
|---|---|---|---|---|---|
| 0,40 | 0,915 | 65 | 6 | 0,585 | 0,527 |
| 0,50 | 0,662 | 47 | 24 | 0,702 | 0,671 |
| 0,60 | 0,324 | 23 | 48 | 0,870 | 0,596 |
| 0,70 | 0,239 | 17 | 54 | 0,882 | 0,400 |
| 0,80 | 0,197 | 14 | 57 | 0,857 | 0,396 |
| 0,90 | 0,099 | 7 | 64 | 1,000 | 0,500 |

Interprétation : au seuil 0,60, le modèle accepte 23/71 images (couverture 32,4 %) avec
une accuracy de 0,870 et un macro-F1 de 0,596, soit +29,2 points d'accuracy par rapport
à l'ensemble du test (0,577). L'abstention écarte donc préférentiellement des cas mal
classés, mais elle s'abstient sur 48/71 images (67,6 %) : le gain d'accuracy se paie par
une couverture faible, et la macro-F1 des cas acceptés reste limitée (0,596). À seuil
0,50, la couverture remonte à 66,2 % pour une accuracy de 0,702 et un macro-F1 de 0,671.
Le choix du seuil relève d'un compromis couverture/fiabilité, à valider cliniquement.

### 5.4 Explicabilité Grad-CAM

La figure `results/gradcam_examples.png` montre les cartes Grad-CAM pour 8 images de
test (2 par classe).

- Les zones d'activation se concentrent majoritairement **sur les tracés ECG** et non
  sur les en-têtes administratifs des comptes rendus ; pour l'arythmie, la carte pointe
  nettement la partie droite du tracé où se trouvent les complexes irréguliers.
- Sur les deux exemples `Normal` (mal classés en `Antecedent_IDM`), l'attention porte
  sur la partie supérieure gauche des dérivations, pas sur un motif discriminatif clair.
- Quelques activations apparaissent **hors du tracé** (coins ou bords de l'image, par
  exemple en bas à droite) : indice possible de raccourcis liés au cadrage ou à la mise
  en page, à surveiller.
- Grad-CAM reste une inspection **qualitative** : il ne démontre pas que le modèle
  s'appuie sur les ondes P-QRS-T ni qu'il serait cliniquement pertinent.

### 5.5 Discussion clinique

- Le modèle **n'est pas un outil de diagnostic** : il s'agit d'un démonstrateur
  pédagogique de vision par ordinateur sur images ECG.
- Les performances sont **très inférieures** à ce qu'exigerait un usage clinique
  (sensibilité IDM élevée, spécificité maîtrisée, validation externe multi-centrique,
  données patients complètes).
- L'AUROC indique que le modèle classe partiellement les classes, mais les erreurs
  entre classes adjacentes (Normal ↔ Antécédent ↔ Arythmie) et la faible taille de
  l'échantillon (4 IDM en test) rendent toute conclusion fragile.
- Le jeu source, avec ses doublons massifs et son biais de recrutement, ne permet pas
  de prétendre à des performances de l'ordre de 90 % sans fuite de données.
- **Le réseau profond ne bat pas la baseline simple** : la régression logistique sur
  images 32×32 obtient une accuracy de 0,676 (macro-F1 0,549) contre 0,577 (0,540) pour
  EfficientNetB0. Avec 350 images d'entraînement, le transfert d'ImageNet n'apporte pas
  de gain démontré ; c'est un argument fort pour considérer toute performance de deep
  learning sur ce jeu avec prudence et toujours rapporter une baseline classique.
- **IDM** : 2/4 images détectées (sensibilité 0,50, spécificité 0,97, AUROC 0,94) ;
  l'IC bootstrap de la sensibilité est [0,00 ; 1,00] compte tenu de n = 4. L'AUROC
  élevée suggère un bon ordonnancement des scores mais un seuil de décision inadapté
  et un échantillon trop petit pour conclure.
- **Abstention** : le seuil 0,60 améliore l'accuracy des cas acceptés (0,870) au prix
  d'une couverture de 32,4 % ; ce compromis n'est pas un dispositif de sécurité suffisant.
- **Déséquilibre** : les classes IDM (6,1 % des images uniques) et Antécédent (17,5 %)
  restent sous-représentées malgré la pondération des classes et l'augmentation.

---

## 6. Limites

1. **Taille** : 491 images uniques ; IDM = 30 images uniques (4 en test) → IC très larges.
2. **Biais de sélection** : services de recueil différents selon les classes.
3. **Pas de validation externe** ni de test sur un autre centre / appareil.
4. **Pas de données cliniques associées** (âge, sexe, traitements, comorbidités).
5. **Images de rapports ECG complets** (12 dérivations + en-têtes) : le modèle peut
   exploiter la mise en page ; Grad-CAM aide à inspecter mais ne prouve rien.
6. **Duplication** : la déduplication SHA-256 élimine les copies exactes ; des
   quasi-doublons plus subtils (recadrage, rotation) pourraient subsister.
7. **Calibration** : ajustée sur 70 images de validation ; l'amélioration de l'ECE
   n'est pas garantie sur le test (voir §5.3).
8. **Cadre réglementaire** : tout usage clinique exigerait un dispositif médical
   (MDR 2017/745), une conformité RGPD/HDS, une validation prospective et une
   supervision médicale. L'AI Act classe les dispositifs médicaux à haut risque.

---

## 7. Recommandations

- **Court terme** : obtenir davantage d'images uniques par classe (surtout IDM), idéalement
  depuis plusieurs centres ; refaire une validation externe.
- **Méthode** : privilégier une approche sur le signal (extraction des 12 dérivations,
  segmentation, features ST/Q/onde P) ou des modèles adaptés aux séries temporelles,
  en complément de l'image ; envisager une calibration sur prédictions out-of-fold.
- **Évaluation** : rapporter systématiquement métriques par classe, IC, calibration et
  matrice de confusion ; ne jamais sélectionner le modèle sur le test.
- **Sécurité** : conserver le positionnement « démonstrateur de recherche », le seuil
  d'abstention et l'avertissement systématique ; ne pas exposer de données patients
  non anonymisées ; audit des biais.
- **Avant tout usage clinique** : essai prospectif, marquage CE, validation par des
  cardiologues, analyses de sous-groupes, gestion des dérives.

---

## 8. Reproductibilité et tests

```powershell
# 1) Environnement (Python 3.10–3.12 ; testé 3.12)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2) Données (téléchargement + SHA-256 + manifeste + split)
.\.venv\Scripts\python.exe data.py prepare

# 3) Entraînement + évaluation + figures
.\.venv\Scripts\python.exe train.py

# 4) Évaluation seule (avec baselines)
.\.venv\Scripts\python.exe evaluate.py --baselines

# 5) Prédiction / Grad-CAM
.\.venv\Scripts\python.exe predict.py chemin/vers/image.jpg
.\.venv\Scripts\python.exe explain.py chemin/vers/image.jpg

# 6) Tests
.\.venv\Scripts\python.exe -m pytest tests -q
```

- Graine 42 ; versions épinglées dans `requirements.txt` ;
- artefacts versionnés : `splits.csv`, `dataset_manifest.csv`, `split_summary.json`,
  `models/ecg_classifier.keras`, `results/*` (métriques, figures, calibration) ;
- données brutes (~587 Mo) non versionnées : `python data.py download`.

---

## 9. Références

- Khan, A. H., Hussain, M., & Malik, M. K. (2021). *ECG Images dataset of Cardiac and
  COVID-19 Patients*. Data in Brief, 34, 106762.
  https://doi.org/10.1016/j.dib.2021.106762
- Mendeley Data, DOI [10.17632/gwbz3fsgp8.2](https://doi.org/10.17632/gwbz3fsgp8.2)
  (CC BY 4.0).
- Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for
  Convolutional Neural Networks*. ICML.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern
  Neural Networks*. ICML.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).
  *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
- Règlement (UE) 2017/745 (MDR), Règlement (UE) 2024/1689 (AI Act), RGPD.
