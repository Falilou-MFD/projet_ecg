# 🏥 Projet ECG - Classification par Vision par Ordinateur

Système de classification automatique d'électrocardiogrammes (ECG) utilisant le Deep Learning pour l'aide au diagnostic médical.

## 📋 Table des Matières

- [Description](#description)
- [Installation](#installation)
- [Structure du Projet](#structure-du-projet)
- [Utilisation](#utilisation)
- [Résultats Attendus](#résultats-attendus)
- [Architecture](#architecture)

---

## 🎯 Description

Ce projet implémente un système complet de classification d'images ECG en 4 catégories :
- **Normal** : ECG sain
- **Myocardite** : Inflammation du muscle cardiaque
- **Arrythmie** : Troubles du rythme cardiaque
- **Ancienne** : Infarctus ancien

### Fonctionnalités

✅ **Pipeline de prétraitement** complète (7 étapes)  
✅ **Entraînement** avec Transfer Learning (EfficientNetB0)  
✅ **Data Augmentation** pour améliorer la généralisation  
✅ **Prédiction** sur nouvelles images avec visualisation  
✅ **Notebook Jupyter** pour exécution interactive  

### Performance

- **Accuracy attendue** : 85-95%
- **Dataset** : ~240 images par classe (960 images total)
- **Temps d'entraînement** : 15-30 minutes (GPU)

---

## 🚀 Installation

### 1. Prérequis

- Python 3.8 ou supérieur
- GPU recommandé (mais non obligatoire)

### 2. Cloner le projet

```bash
cd ECG_par_Vision
```

### 3. Créer un environnement virtuel

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/Mac
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## 📁 Structure du Projet

```
ECG_par_Vision/
│
├── config.py                    # Configuration centralisée
├── preprocessing.py             # Pipeline de prétraitement
├── train.py                     # Entraînement du modèle
├── predict.py                   # Prédiction sur nouvelles images
├── ecg_projet_complet.ipynb    # Notebook Jupyter complet
├── requirements.txt             # Dépendances
├── README.md                    # Ce fichier
│
├── Datasets_ECG/
│   ├── raw/                     # Images brutes
│   │   ├── Normal/
│   │   ├── Myocardite/
│   │   ├── Arrythmie/
│   │   └── Ancienne/
│   └── processed/               # Données prétraitées (.npy)
│
├── models/                      # Modèles entraînés (.h5)
│   ├── ecg_classifier.h5
│   └── best_ecg_classifier.h5
│
└── results/                     # Résultats et visualisations
    ├── training_curves.png
    ├── confusion_matrix.png
    └── training_history.json
```

---

## 💻 Utilisation

### Option 1 : Notebook Jupyter (Recommandé pour débutants)

```bash
jupyter notebook ecg_projet_complet.ipynb
```

Suivez les instructions dans le notebook pour :
1. Prétraiter les données
2. Entraîner le modèle
3. Faire des prédictions

### Option 2 : Scripts Python (Pour utilisateurs avancés)

#### Étape 1 : Prétraitement

```bash
python preprocessing.py
```

Cette commande :
- Charge toutes les images depuis `Datasets_ECG/raw/`
- Applique le prétraitement (redimensionnement, grayscale, débruitage, CLAHE, normalisation)
- Split en train/val/test (70%/15%/15%)
- Sauvegarde dans `Datasets_ECG/processed/`

#### Étape 2 : Entraînement

```bash
python train.py
```

Cette commande :
- Charge les données prétraitées
- Construit le modèle (Transfer Learning avec EfficientNetB0)
- Entraîne avec data augmentation
- Sauvegarde le modèle dans `models/`
- Génère les graphiques de résultats

#### Étape 3 : Prédiction

```bash
python predict.py chemin/vers/image_ecg.jpg
```

Cette commande :
- Charge le modèle entraîné
- Prétraite l'image
- Affiche la prédiction avec probabilités
- Génère une visualisation

### Option 3 : Utilisation Programmatique

```python
from predict import ECGPredictor

# Créer le prédicteur
predictor = ECGPredictor()

# Prédire sur une image
resultat = predictor.predire('mon_ecg.jpg')

# Résultat
print(resultat['classe'])      # 'Myocardite'
print(resultat['confiance'])   # 0.87 (87%)
```

---

## 📊 Résultats Attendus

### Performance du Modèle

Avec Transfer Learning (EfficientNetB0) :

| Métrique | Valeur Attendue |
|----------|----------------|
| **Accuracy (Train)** | 90-98% |
| **Accuracy (Validation)** | 85-95% |
| **Accuracy (Test)** | 85-95% |

### Exemple de Prédiction

```
🎯 RÉSULTAT :
   Classe prédite : Myocardite
   Confiance      : 87.34%

📊 PROBABILITÉS PAR CLASSE :
   → Myocardite      : 87.34% ████████████████████████████████████
     Normal          :  5.12% ████
     Arrythmie       :  6.23% █████
     Ancienne        :  1.31% █

💡 INTERPRÉTATION :
   ✅ Haute confiance - Diagnostic fiable
```

---

## 🏗️ Architecture

### Pipeline de Prétraitement

1. **Redimensionnement** : 224×224 pixels
2. **Conversion Grayscale** : RGB → Niveaux de gris
3. **Débruitage** : Filtre bilatéral
4. **Amélioration Contraste** : CLAHE
5. **Normalisation** : Pixels [0, 255] → [0.0, 1.0]
6. **Split** : Train (70%) / Val (15%) / Test (15%)
7. **Data Augmentation** : Rotation ±10°, Translation ±10%, Zoom ±10%

### Architecture du Modèle

**Transfer Learning avec EfficientNetB0** :

```
Input (224, 224, 1)
    ↓
Conv2D (1→3 canaux)
    ↓
EfficientNetB0 (pré-entraîné ImageNet, gelé)
    ↓
GlobalAveragePooling2D
    ↓
Dense(256, ReLU) + Dropout(0.5)
    ↓
Dense(128, ReLU) + Dropout(0.3)
    ↓
Dense(4, Softmax)
```

**Paramètres** :
- Optimizer : Adam (lr=0.001)
- Loss : Sparse Categorical Crossentropy
- Batch Size : 16
- Epochs : 50 (avec Early Stopping)

---

## 🔧 Configuration

Tous les paramètres sont configurables dans `config.py` :

```python
class Config:
    # Chemins
    DATA_DIR = "Datasets_ECG/raw"
    PROCESSED_DIR = "Datasets_ECG/processed"
    
    # Paramètres images
    IMG_SIZE = 224
    
    # Classes
    CLASSES = ['Normal', 'Myocardite', 'Arrythmie', 'Ancienne']
    
    # Entraînement
    BATCH_SIZE = 16
    EPOCHS = 50
    LEARNING_RATE = 0.001
    
    # Split
    TEST_RATIO = 0.15
    VAL_RATIO = 0.15
```

---

## 🐛 Dépannage

### Problème : "TensorFlow not found"
```bash
pip install tensorflow
```

### Problème : "OpenCV not found"
```bash
pip install opencv-python
```

### Problème : "Out of memory"
- Réduire `BATCH_SIZE` dans `config.py` (essayer 8 ou 4)
- Utiliser un modèle plus petit (CNN simple au lieu de Transfer Learning)

### Problème : "No images found"
- Vérifier que les dossiers `Normal/`, `Myocardite/`, etc. existent dans `Datasets_ECG/raw/`
- Vérifier que les images sont en `.jpg`, `.png`, ou `.jpeg`

---

## 📝 Notes Importantes

### ⚠️ Avertissement Médical

Ce système est un **outil d'aide au diagnostic** et ne remplace pas l'expertise d'un médecin. 
Les prédictions doivent toujours être vérifiées par un professionnel de santé.

### 🔒 Données Médicales

- Les données ECG sont sensibles et confidentielles
- Ne partagez pas de données réelles sans anonymisation
- Respectez le RGPD et les réglementations locales

---

## 🎓 Pour Aller Plus Loin

### Améliorations Possibles

1. **Augmenter le dataset** : Plus d'images = meilleure performance
2. **Tester d'autres architectures** : ResNet, VGG, DenseNet
3. **Fine-tuning** : Débloquer certaines couches d'EfficientNet
4. **Ensemble learning** : Combiner plusieurs modèles
5. **Interface web** : Flask, Streamlit, ou Gradio
6. **Déploiement** : Docker, AWS, GCP, Azure

### Ressources

- [Documentation TensorFlow](https://www.tensorflow.org/)
- [EfficientNet Paper](https://arxiv.org/abs/1905.11946)
- [OpenCV Documentation](https://docs.opencv.org/)

---

## 📄 Licence

Ce projet est à usage éducatif uniquement.

---

## 👤 Auteur

Projet développé dans le cadre du cours de Computer Vision - L3 Big Data.

---

**Bon diagnostic ! 🏥**
