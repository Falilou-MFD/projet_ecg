# Fiche modèle — Classifieur d'images ECG V2 (`ecg_classifier.keras`)

> **Démonstrateur de recherche — résultat non validé cliniquement — ne constitue pas un
> dispositif médical ni un diagnostic.**

## 1. Détails du modèle

| Élément | Valeur |
|---|---|
| Nom | Classifieur d'images ECG V2 — `models/ecg_classifier.keras` |
| Version | 2.0 (branche `V2`) |
| Architecture | EfficientNetB0 (ImageNet, `include_top=False`) + tête Dense(128)-ReLU-Dropout |
| Entrée | Image ECG 12 dérivations, niveaux de gris, **224×224×1**, pixels `[0, 1]` |
| Prétraitement intégré | `Rescaling(255.0)` → `Conv2D(3, 1×1)` → EfficientNetB0 |
| Augmentation (entraînement) | rotation ±7,2°, translation ±4 %, zoom ±5 %, contraste ±12 %, luminosité ±8 %, pas de flip |
| Sortie | 4 probabilités softmax : `Normal`, `IDM`, `Antecedent_IDM`, `Arythmie` |
| Paramètres | ~4,1 M (EfficientNetB0) + tête ; phase 1 : 164 490 entraînables ; fine-tuning : 3 294 374 |
| Entraînement | 2 phases (tête gelée lr 1e-3 ; fine-tuning depuis `block6a_expand_conv`, BN gelées, lr 1e-5), pondération des classes, sélection sur `val_loss` |
| Checkpoint retenu | `phase2_finetuned.keras` |
| Temps d'entraînement | 35.8 min (2146 s) (CPU Intel i7-1185G7, 4 cœurs) |
| Calibration | Température T = 0,8004 (ajustée sur validation, NLL) |
| Seuil d'abstention | 0,60 (probabilité maximale calibrée) |
| Framework | TensorFlow 2.22.1 / Keras 3.16.0 / Python 3.12 |

## 2. Usage prévu

- **Usage prévu** : démonstration pédagogique et recherche sur la classification
  d'images d'ECG ; support de cours sur la méthodologie d'évaluation (déduplication,
  split sans fuite, métriques, calibration, explicabilité).
- **Usage non prévu** : toute aide à la décision clinique, tout diagnostic, tout usage
  chez un patient réel, toute utilisation comme dispositif médical, toute utilisation sur
  des données non anonymisées.
- **Population** : images ECG de patients/adultes du jeu source Khan et al. (2021),
  hétérogènes (rapports 12 dérivations 2213×1572). Aucune donnée pédiatrique dédiée.

## 3. Données d'entraînement

- **Source** : Khan, A. H., Hussain, M., & Malik, M. K. (2021), *ECG Images dataset of
  Cardiac and COVID-19 Patients*, Data in Brief 34:106762, licence CC BY 4.0
  (Mendeley Data DOI 10.17632/gwbz3fsgp8.2).
- **Effectifs** : 928 fichiers bruts → **491 images uniques** après déduplication
  SHA-256 ; split stratifié 70/15/15 : **350 train / 70 val / 71 test**.
  Par classe (unique) : Normal 142, IDM 30, Antecedent_IDM 86, Arythmie 233.
- **Prétraitement** : niveaux de gris, letterbox 224×224 (ratio conservé, fond blanc),
  `[0, 1]`. Ni CLAHE ni débruitage par défaut.
- **Biais connus** :
  - classes recueillies dans des services différents (Normal = accompagnants/visiteurs,
    IDM = USIC, antécédent/arythmie = consultations) → risque d'apprentissage de la mise
    en page ou de l'acquisition ;
  - 437 doublons exacts dans la source (exclus en V2) ;
  - forte prévalence IDM dans le brut (239 fichiers) mais seulement 30 images uniques.

## 4. Performances (jeu de test V2, 71 images uniques)

| Métrique | Valeur | IC 95 % |
|---|---|---|
| Accuracy | 0,577 | [0,465 ; 0,690] |
| Balanced accuracy | 0,552 | [0,387 ; 0,721] |
| Macro-F1 | 0,540 | [0,374 ; 0,670] |
| Macro-AUROC | 0,862 | — |
| ECE avant / après calibration | 0,132 / 0,142 | — |

Baselines : classe majoritaire 0,479 (macro-F1 0,162) ; régression
logistique 32×32 0,676 (macro-F1 0,549).

> **Point d'honnêteté** : la régression logistique 32×32 **dépasse** le réseau profond en
> accuracy (0,676 > 0,577) et fait jeu égal en macro-F1 (0,549 ≈ 0,540). Avec 350 images
> d'entraînement, EfficientNetB0 n'apporte pas de bénéfice démontré sur ce jeu. La classe
> IDM ne compte que 4 images de test (2 correctement classées, IC bootstrap de la
> sensibilité [0,00 ; 1,00]).

- **Test-set** : 71 images uniques, issus du même centre et du même jeu source que
  l'entraînement (pas de validation externe).
- **Rapport par classe, matrice de confusion, calibration, abstention, Grad-CAM** :
  `docs/RAPPORT_V2.md`, `results/test_metrics.json`, `results/*.png`.
- **Résultats de l'audit V1** (pour mémoire, non comparables) : accuracy 30,71 %,
  macro-F1 0,12 sur un split fuyant (55,7 % du test dupliqué dans le train).

## 5. Limites et considérations éthiques

- **Fiabilité** : échantillon très réduit (30 IDM uniques, 4 en test) → intervalles de
  confiance larges ; ne pas interpréter une probabilité comme une probabilité clinique.
- **Généralisation** : aucune validation externe ; domain shift probable sur d'autres
  appareils, pays, formats de tracé ou populations.
- **Explicabilité** : Grad-CAM est qualitatif ; il ne garantit pas que le modèle utilise
  les ondes P-QRS-T plutôt que des artefacts de mise en page.
- **Équité / biais** : pas de métadonnées démographiques ; aucune analyse de sous-groupes
  possible ; risque de biais de recrutement.
- **Sécurité** : le prédicteur s'abstient si la confiance calibrée < 0,60 et affiche un
  avertissement systématique ; aucun message de type « diagnostic fiable ».
- **Données personnelles** : ne jamais soumettre d'image ECG identifiable à ce
  démonstrateur ; les images du jeu source sont supposées anonymisées par les auteurs.
- **Réglementation** : tout usage clinique impliquerait marquage CE/MDR 2017/745,
  conformité RGPD/HDS, classification AI Act (haut risque), validation prospective et
  supervision cardiologique.

## 6. Maintenance et reproductibilité

- Code et commandes : voir `README.md` (`python data.py prepare`, `python train.py`,
  `python evaluate.py --baselines`, `python -m pytest tests`).
- Graine 42 ; dépendances épinglées (`requirements.txt`) ; données téléchargées avec
  vérification SHA-256.
- **Ne pas ré-entraîner ni ajuster le modèle sur le jeu de test** : le test ne doit servir
  qu'à l'évaluation finale.
- Toute modification de prétraitement, d'architecture ou de seuil doit être documentée
  et re-validée (tests + évaluation complète).

## 7. Références

- Khan et al. (2021), DOI 10.1016/j.dib.2021.106762 ; Mendeley Data DOI 10.17632/gwbz3fsgp8.2 (CC BY 4.0).
- Tan & Le (2019), EfficientNet, ICML.
- Guo et al. (2017), On Calibration of Modern Neural Networks, ICML.
- Selvaraju et al. (2017), Grad-CAM, ICCV.
- Mitchell et al. (2019), Model Cards for Model Reporting.
