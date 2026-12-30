# Audit technique, méthodologique et clinique — Projet ECG

**Dépôt audité :** `https://github.com/Falilou-MFD/projet_ecg.git` (branche `master`, commit `35c15ab`, 17/02/2026, « Add files via upload »)
**Auditeur :** Data Scientist senior (15 ans, santé numérique / imagerie médicale), en posture de revue conjointe avec un cardiologue
**Date de l'audit :** 30/12/2026
**Périmètre :** `README.md`, `config.py`, `preprocessing.py`, `train.py`, `predict.py`, `requirements.txt`, `ecg_projet_complet.ipynb` (code **et sorties exécutées**), source documentaire du jeu de données et source Keras 2.15.

---

## 0. Verdict exécutif

**Projet pédagogique correctement emballé (structure claire, README soigné, pipeline lisible), mais le modèle livré ne fonctionne pas et les résultats annoncés sont contredits par les sorties du notebook.**

| Point clé | Constat |
|---|---|
| Performance réelle (test, 140 images) | **Accuracy 30,71 %** (IC 95 % de Wilson : 23,7–38,8 %) — soit exactement la **classe majoritaire** (43/140 « Normal »). Hasard à 4 classes = 25 %. |
| Performance annoncée (README) | **« Accuracy attendue 85–95 % »**, sans aucune mesure à l'appui. Écart de +55 à +64 points avec la réalité. |
| Comportement du modèle | **Effondré (collapse)** : il prédit « Normal » pour 100 % des images (36/36 Myocardite, 35/35 Arrythmie, 26/26 Ancienne faux négatifs). Rappel par classe : 1,00 / **0,00 / 0,00 / 0,00**. Macro-F1 = **0,12**. |
| Cause racine identifiée | **Bug d'échelle d'entrée** : `EfficientNetB0` de Keras attend des pixels dans **[0, 255]** (prétraitement intégré au modèle), or le pipeline fournit **[0, 1]**. Le backbone gelé produit des features quasi constantes → la tête n'apprend que le **prior des classes**. |
| Sorties de prédiction | Probabilités **quasi identiques pour toutes les images** (≈ 28,0 / 26,3 / 25,4 / 20,4 %), y compris pour des IDM, troubles du rythme et antécédents d'IDM → sortie indépendante de l'entrée. |
| Sécurité clinique | **Inacceptable en l'état** : 0 % de sensibilité sur les 3 classes pathologiques, formulation « Diagnostic fiable » dès 75 % de softmax non calibrée, confusion terminologique **« Myocardite » = infarctus du myocarde (MI)**. |
| Reproductibilité | **Repo non exécutable** : ni dataset, ni modèle, ni résultats, ni licence, ni script de téléchargement ; sorties du notebook exécutées sur des chemins locaux `c:\Users\DELL\...`. |
| Conclusion | **À ne pas présenter comme une aide au diagnostic.** Utilisable comme exercice académique **après corrections P0** et mise en transparence des vrais résultats. |

---

## 1. Fiche d'identité et méthode d'audit

| Élément | Valeur |
|---|---|
| Fichiers versionnés | 7 (`README.md`, `config.py`, `preprocessing.py`, `train.py`, `predict.py`, `requirements.txt`, `ecg_projet_complet.ipynb`) |
| Historique git | 1 seul commit, pas de `.gitignore`, pas de `LICENSE`, pas de tests, pas de CI |
| Code Python | ~1 200 lignes (hors notebook), 14 cellules de code dans le notebook (32 cellules) |
| Dataset présent dans le dépôt | **Non** (dossier `Datasets_ECG/` absent) |
| Modèle entraîné présent | **Non** (`models/*.h5` absents) |
| Résultats présents | **Non** (`results/` absent) |
| Notebook exécuté | Oui, sur Windows, Python 3.10.11, TensorFlow/Keras 2.15 (warnings visibles dans les sorties) |

**Ce que l'audit a pu faire :** lecture intégrale du code, extraction et analyse des sorties du notebook (logs d'entraînement, matrice de confusion, classification report, images), identification de la source du dataset, vérification de la documentation Keras 2.15.
**Ce que l'audit n'a pas pu faire :** ré-exécuter le pipeline (dataset et modèle absents ; TensorFlow 2.15 n'existe pas pour Python 3.12+ et l'environnement d'audit est en Python 3.14). Les conclusions reposent donc sur le code, les **sorties réellement exécutées** du notebook et la documentation des dépendances. Aucune conclusion ne dépend d'une supposition non vérifiable.

---

## 2. Constat central : le modèle est effondré, le README le masque

### 2.1 Faits mesurés dans le notebook (deux entraînements successifs, cellules « Option 1 » et « Option 2 »)

| Métrique | Run 1 (auto) | Run 2 (manuel) | Interprétation |
|---|---|---|---|
| Train accuracy | 0,3056 en plateau (198/648) | 0,3056 | = part de la classe majoritaire dans le train |
| Val accuracy | 0,3071 (dès l'epoch 1) | 0,3071 | = part de la classe majoritaire dans la val (43/140) |
| Val loss | 1,3710 | 1,3711 | ≈ ln(4) = 1,386 (perte d'une prédiction uniforme) |
| Test accuracy | **0,3071** | **0,3071** | = part de la classe majoritaire dans le test (43/140) |
| Test loss | 1,3710 | 1,3711 | aucune information apprise |

**Rapport de classification (test, 140 images) :**

| Classe | Support | Précision | Rappel | F1 |
|---|---|---|---|---|
| Normal | 43 | 0,31 | **1,00** | 0,47 |
| Myocardite | 36 | **0,00** | **0,00** | **0,00** |
| Arrythmie | 35 | **0,00** | **0,00** | **0,00** |
| Ancienne | 26 | **0,00** | **0,00** | **0,00** |
| **Accuracy** | 140 | | | **0,31** |
| **Macro avg** | 140 | 0,08 | 0,25 | **0,12** |

La matrice de confusion (image produite dans le notebook) est unaire : la totalité des 97 images pathologiques est prédite « Normal ».

### 2.2 Preuves d'une sortie indépendante de l'image

Les prédictions du notebook sur des images de **quatre classes différentes** (`Normal(3).png`, `Normal(56).png`, `Normal(79).jpg`, `MI(71).jpg`, `HB(213).jpg`, `PMI(20).jpg`) retournent **les mêmes probabilités à 0,01 % près** :

```
Normal 28.00 % | Myocardite 26.25 % | Arrythmie 25.39 % | Ancienne 20.36 %
Normal 27.99 % | Myocardite 26.26 % | Arrythmie 25.39 % | Ancienne 20.36 %
```

Ces valeurs reproduisent presque exactement le **prior du train** (Normal 30,6 % ; Myocardite 25,8 % ; Arrythmie 25,2 % ; Ancienne 18,5 %) : le réseau a uniquement appris les biais de sortie.

### 2.3 Contradictions documentaires à corriger

| Affirmation README / notebook | Réalité |
|---|---|
| « Accuracy (Test) attendue : 85–95 % » (README l. 184–186) | 30,71 %, IC 95 % [23,7–38,8] |
| « Dataset : ~240 images par classe (960 images total) » (README l. 35) | 928 images : 284 / 239 / 233 / 172 |
| « Test rapide sur Images du Test Set » (cellule notebook) | Échantillonne dans `Datasets_ECG/raw/` (tout le dataset, dont le train), **pas** le test set |
| README : « Résultats Attendus » présentés comme tableau de performances | Ce sont des **espérances**, jamais mesurées ni nuancées ; le lecteur peut croire à des résultats |
| « Le modèle est automatiquement sauvegardé dans models/ » | Aucun modèle, aucun résultat, aucun dataset dans le dépôt public |

---

## 3. Cause racine technique du collapse (P0)

### 3.1 Le bug d'échelle [0, 1] vs [0, 255]

- `preprocessing.py` l. 132 : `img = img.astype(np.float32) / 255.0` → entrées dans **[0, 1]**.
- `train.py` l. 97–115 : `EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224,224,3))` est alimenté par un `Conv2D(3, (1,1))`, sans aucune remise à l'échelle.
- Documentation officielle Keras 2.15 (`keras/applications/efficientnet.py`, source vérifiée) : *« EfficientNet models expect their inputs to be float tensors of pixels with values in the [0-255] range »* ; le prétraitement est **intégré au modèle** (`Rescaling(1/255)` + `Normalization` ImageNet + `Rescaling`).
- Conséquence : `[0, 1] → ×(1/255) → [0 ; 0,0039]` avant la normalisation ImageNet. L'écart entre deux images devient négligeable (≈ 0,03 après normalisation), le backbone **gelé** produit des activations quasi constantes quelle que soit l'image, et seule la tête (biais + rares résidus) s'entraîne → elle converge vers le prior des classes.
- Ce mécanisme explique **tous** les symptômes simultanément : loss ≈ ln 4, accuracy = classe majoritaire, probabilités identiques pour des images de classes différentes, courbes plates.

### 3.2 Test de confirmation à exécuter (5 minutes)

```python
import numpy as np, tensorflow as tf
base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", pooling="avg")

x01  = np.repeat(np.random.rand(8, 224, 224, 1).astype("float32"), 3, axis=-1)  # ce que voit le modèle aujourd'hui
x255 = x01 * 255.0                                                              # ce qu'EfficientNet attend
f01  = base.predict(x01,  verbose=0)
f255 = base.predict(x255, verbose=0)
print("écart-type inter-images des features — entrée [0,1]   :", f01.std(0).mean())
print("écart-type inter-images des features — entrée [0,255] :", f255.std(0).mean())
```

Si le premier écart-type est proche de zéro (ou très inférieur au second), le diagnostic est confirmé. À intégrer comme **test de non-régression** dans le dépôt.

### 3.3 Correctif immédiat (minimum vital)

**Option A (recommandée) — conserver l'entrée dans [0, 255] :**

```python
# preprocessing.py — supprimer la division par 255
img = img.astype(np.float32)      # reste dans [0, 255] ; EfficientNet normalise en interne
img = np.expand_dims(img, axis=-1)
```

**Option B — expliciter la remise à l'échelle dans le modèle :**

```python
inputs = layers.Input(shape=(224, 224, 1))
x = layers.Rescaling(255.0)(inputs)                 # remet l'entrée dans [0, 255] pour EfficientNet
x = layers.Conv2D(3, (1, 1), padding="same")(x)
x = base_model(x, training=False)
```

Comme `predict.py` réutilise `ECGPreprocessor.pretraiter_image`, **un seul point de correction** suffit pour l'entraînement et l'inférence — à condition de ré-entraîner.

### 3.4 Facteurs aggravants (pas la cause première, mais à corriger)

1. **Base 100 % gelée**, aucun fine-tuning, pas de décongélation progressive des derniers blocs.
2. **Adaptateur 1×1 aléatoire** (1 canal → 3 canaux) qui mélange arbitrairement les canaux pour un backbone pré-entraîné RGB.
3. **Early stopping / ModelCheckpoint sur `val_accuracy` uniquement** : avec un modèle effondré, le meilleur checkpoint est sauvegardé dès l'epoch 1–3 (30,71 %) et le pipeline affiche « ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS ». Aucun garde-fou de qualité (ex. : exiger `val_loss < ln 4`, `macro-F1 > 0.5`).
4. **Aucune métrique adaptée au déséquilibre** (macro-F1, balanced accuracy, sensibilité par classe) : l'accuracy récompense la prédiction de la classe majoritaire.
5. **Aucun test de sanité** : label-shuffle (attendu ≈ 25 %), sortie sur image constante, variance inter-images des features.

---

## 4. Données : provenance, qualité, éthique

### 4.1 Jeu de données identifié (et non cité par le projet)

Le jeu de données n'est pas dans le dépôt, mais les noms de fichiers vus dans le notebook (`Normal(3).png`, `MI(71).jpg`, `HB(213).jpg`, `PMI(20).jpg`) et les effectifs (284 / 239 / 233 / 172 = 928) correspondent au dataset public :

- **Khan, A. H., Hussain, M., & Malik, M. K. (2021).** *ECG Images dataset of Cardiac and COVID-19 Patients.* **Data in Brief, 34, 106762.** DOI : `10.1016/j.dib.2021.106762` (CC BY 4.0 pour l'article).
- Version hébergée sur Mendeley Data / Kaggle : « ECG Images dataset of Cardiac Patients » (V2, DOI `10.17632/gwbz3fsgp8.2`), 4 classes : *Normal Person* (284), *Myocardial Infarction* (≈ 240), *Abnormal Heartbeat* (233), *History of MI* (172).
- **Le README ne cite ni la source, ni le DOI, ni la version, ni la licence.** C'est un manquement à l'attribution (et potentiellement à la licence) et un défaut de traçabilité.

### 4.2 Table de correspondance des classes : erreurs terminologiques et cliniques

| Dossier source | Nom dans le projet | Réalité clinique | Problème |
|---|---|---|---|
| `Normal Person` | `Normal` | Témoins (accompagnants / visiteurs selon l'article) | Biais de sélection : population non hospitalière vs patients cardiaques |
| `MI` (Myocardial Infarction) | **`Myocardite`** | **Infarctus du myocarde (IDM / STEMI-NSTEMI)** | **Erreur médicale grave** : la myocardite est une inflammation du muscle cardiaque, l'IDM est une nécrose ischémique. Physiopathologie, urgence et traitement totalement différents (reperfusion en urgence vs prise en charge médicale). Le nom « Myocardite » est également repris dans le README (« Inflammation du muscle cardiaque ») |
| `HB` (Abnormal Heartbeat) | `Arrythmie` (mal orthographié ; correct : **Arythmie**) | Groupe « battement anormal » ; dans l'article : patients récemment sortis de COVID/IDM avec dyspnée | Groupe **hétérogène**, pas une arythmie élective ; étiquette cliniquement floue ; co-occurrence possible avec IDM/antécédent |
| `PMI` (Previous / History of MI) | `Ancienne` | **Antécédent d'infarctus du myocarde** | Nom inadéquat (« Ancienne » de quoi ?) ; chevauchement avec « Myocardite »/IDM ; un ECG peut être normalisé après IDM |

**Conséquences :** en plus d'être inexacte, la taxonomie est **non mutuellement exclusive** (un patient avec antécédent d'IDM peut avoir une arythmie ; l'IDM aigu et l'antécédent d'IDM sont des stades d'une même maladie). Une couche softmax à 4 classes impose une exclusivité que la réalité clinique ne respecte pas → modélisation à revoir (multi-label / hiérarchique, ou au minimum documentation honnête des limites).

### 4.3 Biais de sélection et de recueil (risque de raccourcis)

D'après l'article source : les images « Normal » proviennent des **accompagnants et visiteurs**, les IDM du **service de soins intensifs cardiologiques**, les antécédents d'IDM et les « battements anormaux » des **consultations externes**, sur plusieurs hôpitaux du Pakistan avec des appareils **EDAN SERIES-3**. Les classes diffèrent donc par le lieu, le moment et le type de patients, pas seulement par l'ECG. Le modèle peut apprendre des **raccourcis** (mise en page, en-tête, fréquence cardiaque imprimée, qualité d'impression) plutôt que la morphologie du tracé. Aucun test d'ablation (masquage de l'en-tête / des marges) ni Grad-CAM n'est fourni pour le vérifier.

### 4.4 Données personnelles (PHI) et conformité RGPD

- Les images sont des **comptes rendus 12 pistes EDAN (1572×2213)** dont l'en-tête contient des champs nominatifs : *patient name, age/sex, weight, height, BP, « Race », Registration No., Physician, Reported by, Reviewed by* (visibles en agrandissant les échantillons du notebook).
- À 224 px les valeurs sont illisibles, mais les **images originales sont affichées dans les sorties du notebook** et le dataset est redistribué. L'affirmation d'anonymisation de l'article doit être **vérifiée image par image**, avec caviardage systématique de l'en-tête avant toute diffusion.
- Données de santé = **catégorie particulière (RGPD art. 9)** : base légale, minimisation, durée de conservation, analyse d'impact (DPIA), information des personnes. Rien de tout cela n'est documenté.

### 4.5 Taille, déséquilibre, unicité patient

- **928 images** au total ; test = **140 images** (26 à 43 par classe). IC 95 % de l'accuracy observée : **[23,7 ; 38,8] %**. Sensibilité 0/36 : borne haute de Clopper-Pearson ≈ **9,7 %**. Une telle taille de test ne permet de démontrer **aucune** performance cliniquement utile.
- Déséquilibre modéré (30,6 % vs 18,5 %) non traité (pas de `class_weight`, pas de sur-échantillonnage, pas de perte pondérée).
- **Aucune vérification d'unicité** : ni contrôle de doublons (hash perceptuel), ni groupement par patient, ni conservation des chemins/IDs dans le split (`np.save` de tableaux seuls). Si un patient ou une image quasi identique se retrouve dans train et test, la mesure est faussée — impossible à auditer en l'état.
- Le split stratifié 70/15/15 est correct en soi et l'augmentation n'est appliquée qu'au train (bon point), mais **aucune validation croisée**, **aucun split répété**, **aucun test externe** (autre hôpital, autre appareil, autre population).

---

## 5. Prétraitement : ce qu'un cardiologue refuse pour du diagnostic

Pipeline actuel (`preprocessing.py` l. 107–137) : redimensionnement 224×224 → niveaux de gris → filtre bilatéral → CLAHE → division par 255 → canal unique.

| Étape | Critique |
|---|---|
| **Resize 2213×1572 → 224×224** | Écrasement anisotrope : facteur **0,101** en horizontal (temps) contre **0,142** en vertical (amplitude) → **40 % de distorsion** du rapport durée/amplitude. Un petit carreau (0,04 s) ne fait plus que **≈ 0,9 pixel** ; un QRS (≈ 0,08–0,10 s) ≈ 2 px ; un sus-décalage ST de 1 mm ≈ 0,9 px horizontal / 1,4 px vertical. Ondes P, Q pathologiques, segment ST, QT : **non résolus**. `INTER_AREA` moyenne en outre les traits fins avec le fond. |
| **Filtre bilatéral** | Lisse les déflexions fines et érode les composantes de haute fréquence du QRS ; un filtre de débruitage conçu pour photos naturelles n'a pas sa place sur un tracé calibré. |
| **CLAHE** | Égalisation adaptative locale du contraste : **amplifie ou invente** des hétérogénéités locales → peut créer un pseudo-sus-décalage ST, accentuer une onde Q ou en masquer une. Pour l'IDM (diagnostic sur le segment ST et les Q), c'est **cliniquement inacceptable**. |
| **Normalisation [0, 1]** | **Bug bloquant** avec EfficientNetB0 (voir §3). |
| **Grayscale avant resize** | Détail : le resize est fait en couleur puis converti ; sans impact majeur mais inutile. |
| **Data augmentation** | Rotation ±10°, décalage ±10 %, zoom ±10 %, `fill_mode='nearest'` sur un tracé **calibré** : peut rogner les dérivations, le papier de calibration (1 mV / 25 mm/s) ou remplir les bords avec du contenu synthétique. L'absence de flip horizontal/vertical est en revanche un **bon réflexe** (orientation anatomique). Manquent : variations de contraste/luminosité/qualité d'impression, flou, artefacts de scan. |

**Ce qu'il faudrait :** soit travailler sur le **signal** (digitalisation des courbes + calibration, ou bases de signaux bruts type PTB-XL, CPSC 2018, PhysioNet), soit sur des **images haute résolution** (≥ 512–1024 px, ratio conservé avec padding, ROI « tracé » recadrée, sans CLAHE ni bilatéral, normalisation [0, 255]). Pour un usage clinique, la démarche de référence est : mesurer (FC, PR, QRS, QT/QTc, axe, déviation ST) puis classifier sur ces variables + morphologie, pas une classification « texture » d'une vignette de 224 px.

---

## 6. Modélisation et évaluation

### 6.1 Ce qui est correct

- Architecture de transfer learning cohérente (EfficientNetB0 + GAP + Dense/Dropout + softmax), code lisible, paramètres centralisés dans `config.py`, pipeline en modules + notebook.
- Split stratifié 70/15/15, `random_state=42` pour le split, augmentation uniquement sur le train, jeux sauvés en `.npy`.
- Évaluation sur un test set tenu à l'écart, rapport de classification + matrice de confusion générés automatiquement.
- Avertissement médical présent dans le README (« outil d'aide au diagnostic, ne remplace pas un médecin »).

### 6.2 Ce qui manque ou est faux

| Thème | Constat |
|---|---|
| **Métriques** | Accuracy seule pendant l'entraînement. Aucune : macro-F1, balanced accuracy, AUROC/AUPRC par classe, sensibilité/spécificité/VPP/VPN par classe, rapport de vraisemblance, matrice de coûts (un faux négatif d'IDM ≠ un faux positif). |
| **Calibration** | Aucune (Brier, ECE, courbe de fiabilité, température/isotonic). Les « confiances » affichées sont des softmax brutes. |
| **Incertitude** | Aucune (IC bootstrap, ensembles, MC dropout), aucun seuil d'abstention/rejet explicite. |
| **Validation** | Split unique, pas de k-fold, pas de validation externe, pas de comparaison à un lecteur humain (2 cardiologues + adjudication, kappa). |
| **Baselines / ablation** | Pas de baseline « classe majoritaire » (30,7 %) ni de régression logistique ; le CNN simple codé dans `train.py` n'est jamais évalué ; aucune ablation du prétraitement (avec/sans CLAHE, avec/sans augmentation) ; aucun test de label-shuffle. |
| **Explicabilité** | Aucune (Grad-CAM / Score-CAM) permettant de vérifier que le modèle regarde le tracé et non l'en-tête ou le format. |
| **Sélection de modèle** | `ModelCheckpoint` sur `val_accuracy` et `EarlyStopping` restaurant la meilleure epoch → deux fichiers « best » pas strictement identiques ; pas de seuil minimal de performance ; le pipeline déclare « succès » avec un modèle à 30,7 %. |
| **Sauvegarde** | Format `.h5` hérité (Keras 3 recommande `.keras` / SavedModel) ; pas de versionnage de modèle, pas de model card. |
| **Bug mineur** | `datagen.fit(X_train)` inutile ; `predict.py` avale silencieusement les erreurs de chargement (`self.model = None`) ; `config.py` crée des dossiers à l'import ; pas de gestion EXIF/DICOM/PDF ; accents/emojis dans les `print` peuvent casser sur certains terminaux Windows. |

### 6.3 Reproductibilité et ingénierie

- **Non exécutable en l'état** : `Datasets_ECG/raw/`, `Datasets_ECG/processed/`, `models/`, `results/` sont absents. `predict.py` charge par défaut `models/best_ecg_classifier.h5` qui n'existe pas.
- **Chemins incohérents** : le notebook utilise `ecg/Normal Person/Normal(3).png` puis `Datasets_ECG/raw/...` ; le README documente `Datasets_ECG/raw/{Normal,Myocardite,Arrythmie,Ancienne}`. La procédure de renommage des dossiers source n'est nulle part documentée.
- **Dépendances** : `tensorflow==2.15.0` + `keras==2.15.0` + `numpy==1.24.3` + `pandas==2.1.0` ne s'installent que sur **Python 3.9–3.11**. Le README annonce « Python 3.8 ou supérieur » : faux pour 3.12/3.13/3.14 (échec `pip install`). Aucun `environment.yml`, aucun lockfile, aucune version CUDA/cuDNN documentée, `pandas`/`seaborn`/`pillow` déclarés mais peu ou pas utilisés.
- **Aléa** : seul le split est seedé ; pas de `tf.random.set_seed`/`np.random.seed`, pas de `PYTHONHASHSEED`, pas de mode déterministe.
- **Notebook** : les cellules « Option 1 » et « Option 2 » ré-entraînent **deux fois** le modèle (~18 min + ~25 min) et écrasent les mêmes fichiers ; sorties non nettoyées avec chemins personnels `c:\Users\DELL\...`.
- **Qualité logicielle** : pas de tests, pas de CI, pas de linting, pas de typage, pas de logging structuré, pas de CLI/`argparse` (seulement `sys.argv[1]`), pas de gestion d'erreurs robuste, pas de `LICENSE` (le README écrit « usage éducatif uniquement » sans fichier de licence), 1 seul commit « Add files via upload ».

---

## 7. Sécurité clinique et cadre réglementaire (lecture cardiologue + IA santé)

1. **Profil d'erreur catastrophique si déployé** : sensibilité 0 % sur IDM, arythmie et antécédent d'IDM → tout patient pathologique étiqueté « Normal » avec 28 % de « confiance ». En dépistage, c'est le pire scénario (faux négatifs à 100 %).
2. **Discours de « confiance » dangereux** (`predict.py` l. 108–117) : « ≥ 90 % : Diagnostic très fiable », « ≥ 75 % : Diagnostic fiable ». Une softmax non calibrée n'est **pas** une probabilité de maladie ; un score de 87 % ne veut pas dire 87 % de chances d'avoir la maladie. À supprimer, au profit d'un message du type « score non validé cliniquement — ne constitue pas un diagnostic » et d'un seuil d'abstention (« cas incertain → avis cardiologique »).
3. **Confusion terminologique « Myocardite » / IDM** : à corriger partout (README, `config.py`, notebook, figures). C'est le type d'erreur qui disqualifie immédiatement un projet aux yeux d'un clinicien.
4. **Taxonomie inadaptée** : le diagnostic d'IDM (aigu vs ancien) ou de myocardite ne repose jamais sur une image d'ECG seule ; il exige le contexte clinique, la biologie (troponine), l'ECG sérié et parfois l'imagerie. Une classe « Arythmie » fourre-tout (et selon l'article, des patients post-COVID/post-IDM dyspnéiques) n'est pas une catégorie diagnostique exploitable. Classes non exclusives → softmax inadaptée.
5. **Absence totale de validation clinique** : pas de protocole, pas de gold standard documenté (lecture experte ? critères ?), pas de comparaison aux cardiologues, pas de validation externe/prospective, pas de suivi des performances ni des dérives. Aucun respect des référentiels de rapport : **TRIPOD+AI (2024), CLAIM, STARD, MI-CLAIM, DECIDE-AI**.
6. **Cadre réglementaire si usage réel** (France/UE) : un logiciel destiné à l'aide au diagnostic est un **dispositif médical** (Règlement UE 2017/745, classe IIa a minima), soumis à **ISO 13485, IEC 62304, ISO 14971, IEC 82304-1**, évaluation clinique (MEDDEV 2.7/1 rev. 4), marquage CE, et à l'**AI Act** (système d'IA à haut risque en santé : gestion des risques, qualité des données, documentation technique, supervision humaine). Côté données : RGPD art. 9, DPIA, CNIL. La mention « usage éducatif » ne neutralise pas la qualification de DM dès lors que le produit revendique « aide au diagnostic médical » et affiche « Diagnostic fiable ».
7. **Recommandation immédiate** : requalifier le README en « **démonstrateur pédagogique de classification d'images — ne pas utiliser pour des patients** », retirer « aide au diagnostic médical » et tous les libellés « fiable », ne publier aucune prédiction non validée, caviarder les en-têtes des images avant diffusion.

---

## 8. Plan d'action priorisé

### P0 — Bloquant (avant toute autre chose)
1. **Corriger le bug d'entrée [0, 1] → [0, 255]** (§3.3), ré-entraîner, et ajouter un test de sanité : la loss doit quitter ln 4, les probabilités doivent **varier selon l'image**, et un label-shuffle doit donner ≈ 25 %.
2. **Renommer les classes correctement** (IDM, antécédent d'IDM, arythmie/rythme anormal, normal) et documenter le mapping exact dossiers source → classes, avec DOI, version et licence du dataset (Khan et al., 2021, `10.1016/j.dib.2021.106762`).
3. **Rendre le dépôt reproductible** : script de téléchargement + vérification sha256, split persisté (indices + chemins), seeds globaux, versions compatibles (ou `environment.yml`), résultats et modèle publiés (release/DVC), README avec les **vrais** chiffres et IC.
4. **Retirer du README** les « 85–95 % attendus » et toute formulation de fiabilité ; ajouter un encadré « résultats réels » et les limites.

### P1 — Méthodologie et qualité
5. **Pipeline image non destructif** : ratio conservé (padding), recadrage ROI tracé, résolution ≥ 512, suppression de CLAHE/bilatéral, normalisation [0, 255] ; augmentation adaptée (contraste/luminosité/flou/bruit, petites transformations après recadrage) ; **caviardage PHI** vérifié.
6. **Évaluation robuste** : k-fold stratifiée répétée, split par patient si applicable, macro-F1, balanced accuracy, sensibilité/spécificité par classe, AUROC/AUPRC, calibration (Brier/ECE), IC bootstrap ; baselines (majoritaire, régression logistique, CNN simple) ; **validation externe** (autre centre/appareil/population) ; test d'ablation de l'en-tête ; Grad-CAM.
7. **Entraînement** : fine-tuning progressif des derniers blocs, class weights, early stopping sur macro-F1/val loss, LR adapté, calibration de température, seuil d'abstention, courbes et matrices sauvegardées avec les métriques.

### P2 — Recherche clinique (avec cardiologues)
8. Définir **l'usage visé** (dépistage ? triage ? aide à la lecture ?), le gold standard et la population cible ; privilégier les **signaux bruts** (PTB-XL, CPSC 2018, PhysioNet) ou la digitalisation calibrée ; protocole de lecture comparée vs cardiologues ; analyse d'erreurs ; rapport **TRIPOD+AI/CLAIM** ; évaluation prospective (DECIDE-AI) ; démarche MDR/AI Act/RGPD/DPIA/comité d'éthique **avant** toute donnée patient.

---

## 9. Points positifs à conserver

- Structure claire et pédagogique (config centralisée, modules séparés, docstrings en français, notebook guidé).
- Bonnes pratiques déjà présentes : split stratifié, augmentation limitée au train, pas de flip horizontal/vertical (orientation anatomique respectée), test set tenu à l'écart, rapport de classification et matrice de confusion générés, avertissement médical dans le README, RGPD mentionné.
- Les sorties du notebook sont présentes et exploitables : elles ont permis de diagnostiquer objectivement le collapse — c'est une force pour l'auditabilité, à condition de ne pas les contredire dans le README.

---

## 10. Références utiles

- Khan, A. H., Hussain, M., & Malik, M. K. (2021). *ECG Images dataset of Cardiac and COVID-19 Patients.* Data in Brief, 34, 106762. https://doi.org/10.1016/j.dib.2021.106762
- Keras 2.15 — `keras.applications.efficientnet` : prétraitement intégré, entrées attendues dans [0, 255]. https://github.com/keras-team/keras/blob/v2.15.0/keras/applications/efficientnet.py
- Collins et al. (2024). *TRIPOD+AI statement*. BMJ.
- Mongan et al. (2020). *Checklist for Artificial Intelligence in Medical Imaging (CLAIM)*. Radiology: AI.
- Bossuyt et al. (2015). *STARD 2015*. BMJ.
- Norgeot et al. (2020). *Minimum information about clinical artificial intelligence modeling (MI-CLAIM)*. Nature Medicine.
- Vasey et al. (2022). *Reporting guideline for the early clinical evaluation of AI-driven decision support systems (DECIDE-AI)*. Nature Medicine.
- Règlement (UE) 2017/745 (MDR) ; Règlement (UE) 2024/1689 (AI Act) ; RGPD art. 9 ; IEC 62304 ; ISO 14971 ; ISO 13485.
- Wagner et al. (2020). *PTB-XL, a large publicly available electrocardiography dataset*. Scientific Data.
