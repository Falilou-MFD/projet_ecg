# =============================================================================
# CONFIG.PY — Configuration centralisée du projet ECG (V2)
# =============================================================================
"""
Configuration unique du projet.

Principes (V2) :
- aucun effet de bord à l'import (les dossiers sont créés par ``ensure_dirs``) ;
- taxonomie cliniquement correcte et documentée ;
- constantes de prétraitement, d'entraînement, de calibration et d'évaluation
  regroupées ici pour être traçables dans les résultats.
"""

from __future__ import annotations

import os
from pathlib import Path


class Config:
    """Configuration globale du projet."""

    # =========================================================================
    # CHEMINS
    # =========================================================================
    PROJECT_ROOT = Path(__file__).resolve().parent

    DATA_DIR = PROJECT_ROOT / "Datasets_ECG" / "raw"
    SPLITS_DIR = PROJECT_ROOT / "Datasets_ECG" / "splits"
    PROCESSED_DIR = PROJECT_ROOT / "Datasets_ECG" / "processed"
    MODELS_DIR = PROJECT_ROOT / "models"
    RESULTS_DIR = PROJECT_ROOT / "results"

    # =========================================================================
    # JEU DE DONNÉES SOURCE (Khan, Hussain & Malik, 2021 — données ouvertes)
    # =========================================================================
    DATASET_ID = "gwbz3fsgp8"
    DATASET_VERSION = 2
    DATASET_DOI = "10.17632/gwbz3fsgp8.2"
    DATASET_URL = "https://data.mendeley.com/datasets/gwbz3fsgp8/2"
    DATASET_LICENSE = "CC BY 4.0"

    # Correspondance préfixe de fichier source -> nom de classe du projet.
    # ATTENTION : « MI » = Myocardial Infarction = infarctus du myocarde (IDM),
    # et NON « myocardite » (erreur de la V1).
    SOURCE_PREFIX_TO_CLASS = {
        "Normal": "Normal",
        "MI": "IDM",
        "PMI": "Antecedent_IDM",
        "HB": "Arythmie",
    }

    # Classes du projet (ordre = index de sortie du modèle).
    CLASSES = ["Normal", "IDM", "Antecedent_IDM", "Arythmie"]
    NUM_CLASSES = len(CLASSES)

    # Libellés lisibles (affichage, rapports).
    CLASSES_FR = {
        "Normal": "Normal",
        "IDM": "Infarctus du myocarde (IDM)",
        "Antecedent_IDM": "Antécédent d'infarctus du myocarde",
        "Arythmie": "Arythmie / battement anormal",
    }

    # Effectifs attendus du jeu de données source (contrôle d'intégrité).
    EXPECTED_COUNTS = {
        "Normal": 284,
        "IDM": 239,
        "Antecedent_IDM": 172,
        "Arythmie": 233,
    }

    # L'audit V2 a mis en évidence 437 doublons exacts (SHA-256 identiques) :
    # 928 fichiers = 491 images uniques. Les doublons sont exclus de
    # l'entraînement et du test (sinon fuite train/test massive).
    EXPECTED_UNIQUE_COUNTS = {
        "Normal": 142,
        "IDM": 30,
        "Antecedent_IDM": 86,
        "Arythmie": 233,
    }

    # =========================================================================
    # IMAGES ET PRÉTRAITEMENT
    # =========================================================================
    IMG_SIZE = 224
    IMG_CHANNELS = 1

    # Le prétraitement produit des flottants dans [0, 1].
    # EfficientNet (Keras) attend en interne des pixels dans [0, 255] : le
    # modèle applique explicitement Rescaling(255.0) en première couche.
    INPUT_RANGE = (0.0, 1.0)
    EFFICIENTNET_INPUT_SCALE = 255.0

    # Recadrage « letterbox » : conserve le ratio d'aspect du tracé (pas de
    # distorsion durée/amplitude), complète avec une bordure blanche.
    KEEP_ASPECT_RATIO = True
    PAD_VALUE = 255

    # Options volontairement désactivées par défaut (voir README, §Prétraitement) :
    # le filtre bilatéral et la CLAHE dégradent la morphologie du tracé
    # (segment ST, ondes Q). Conservées pour ablation uniquement.
    USE_CLAHE = False
    USE_DENOISE = False
    CLAHE_CLIP_LIMIT = 2.0
    CLAHE_TILE_GRID_SIZE = (8, 8)
    BILATERAL_D = 9
    BILATERAL_SIGMA_COLOR = 30
    BILATERAL_SIGMA_SPACE = 30

    # =========================================================================
    # DÉDUPLICATION ET SPLIT
    # =========================================================================
    TEST_RATIO = 0.15
    VAL_RATIO = 0.15
    RANDOM_SEED = 42

    # Déduplication : doublons exacts (SHA-256) + quasi-doublons détectés par
    # corrélation normalisée sur vignette 32x32 (seuil strict : ≥ 0,995 ;
    # les ECG distincts d'une même mise en page plafonnent vers 0,98).
    DEDUPLICATE = True
    NEAR_DUPLICATE_CORR_THRESHOLD = 0.995

    SPLITS_FILE = "splits.csv"
    MANIFEST_FILE = "dataset_manifest.csv"
    SPLIT_SUMMARY_FILE = "split_summary.json"

    # =========================================================================
    # MODÈLE
    # =========================================================================
    BASE_MODEL = "EfficientNetB0"
    DROPOUT_HEAD_1 = 0.35
    DROPOUT_HEAD_2 = 0.20
    HEAD_UNITS = 128

    # Couches dégelées lors du fine-tuning (à partir de cette couche incluse).
    FINE_TUNE_FROM_LAYER = "block6a_expand_conv"

    # =========================================================================
    # ENTRAÎNEMENT
    # =========================================================================
    BATCH_SIZE = 16
    EPOCHS_HEAD = 30
    EPOCHS_FINETUNE = 20
    LEARNING_RATE_HEAD = 1e-3
    LEARNING_RATE_FINETUNE = 1e-5
    PATIENCE_HEAD = 8
    PATIENCE_FINETUNE = 6
    REDUCE_LR_PATIENCE = 4
    REDUCE_LR_FACTOR = 0.5
    MIN_LR = 1e-7
    USE_CLASS_WEIGHTS = True

    # Data augmentation « douce », cohérente avec un tracé calibré.
    # Pas de flip (orientation anatomique), pas de cisaillement.
    AUGMENTATION = {
        "rotation_factor": 0.02,        # ±7,2°
        "translation_factor": 0.04,     # ±4 % (≈ 9 px)
        "zoom_factor": 0.05,            # ±5 %
        "contrast_factor": 0.12,
        "brightness_factor": 0.08,
    }

    # =========================================================================
    # CALIBRATION / DÉCISION
    # =========================================================================
    # Seuil en dessous duquel le modèle s'abstient (avis médical requis).
    ABSTENTION_THRESHOLD = 0.60
    BOOTSTRAP_N = 1000

    # =========================================================================
    # FICHIERS DE SORTIE
    # =========================================================================
    MODEL_NAME = "ecg_classifier.keras"          # modèle final sélectionné (servi)
    PHASE1_MODEL_NAME = "phase1_head.keras"      # meilleur checkpoint phase 1 (tête)
    PHASE2_MODEL_NAME = "phase2_finetuned.keras" # meilleur checkpoint phase 2 (fine-tuning)
    CALIBRATION_NAME = "calibration.json"
    HISTORY_NAME = "training_history.json"
    METRICS_NAME = "test_metrics.json"
    SPLIT_MANIFEST_NAME = "splits.csv"

    # =========================================================================
    # UTILITAIRES
    # =========================================================================
    @classmethod
    def ensure_dirs(cls) -> None:
        """Crée les dossiers de travail s'ils n'existent pas."""
        for path in (cls.DATA_DIR, cls.SPLITS_DIR, cls.PROCESSED_DIR,
                     cls.MODELS_DIR, cls.RESULTS_DIR):
            Path(path).mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_model_path(cls, filename: str | None = None) -> Path:
        """Retourne le chemin complet d'un fichier de modèle."""
        return cls.MODELS_DIR / (filename or cls.MODEL_NAME)

    @classmethod
    def get_results_path(cls, filename: str) -> Path:
        """Retourne le chemin complet d'un fichier de résultats."""
        return cls.RESULTS_DIR / filename

    @classmethod
    def get_splits_path(cls, filename: str | None = None) -> Path:
        """Retourne le chemin du manifeste de split."""
        return cls.SPLITS_DIR / (filename or cls.SPLIT_MANIFEST_NAME)

    @classmethod
    def as_dict(cls) -> dict:
        """Retourne les paramètres principaux (traçabilité dans les résultats)."""
        keys = [
            "DATASET_ID", "DATASET_VERSION", "DATASET_DOI", "CLASSES",
            "IMG_SIZE", "KEEP_ASPECT_RATIO", "USE_CLAHE", "USE_DENOISE",
            "RANDOM_SEED", "DEDUPLICATE", "NEAR_DUPLICATE_CORR_THRESHOLD", "BASE_MODEL",
            "FINE_TUNE_FROM_LAYER", "BATCH_SIZE", "EPOCHS_HEAD",
            "EPOCHS_FINETUNE", "LEARNING_RATE_HEAD", "LEARNING_RATE_FINETUNE",
            "PATIENCE_HEAD", "PATIENCE_FINETUNE", "USE_CLASS_WEIGHTS",
            "AUGMENTATION", "ABSTENTION_THRESHOLD",
        ]
        out = {}
        for key in keys:
            value = getattr(cls, key)
            out[key] = str(value) if isinstance(value, Path) else value
        return out

    @classmethod
    def print_config(cls) -> None:
        """Affiche la configuration actuelle."""
        print("=" * 70)
        print("CONFIGURATION DU PROJET ECG (V2)")
        print("=" * 70)
        print(f"Données brutes    : {cls.DATA_DIR}")
        print(f"Splits            : {cls.SPLITS_DIR}")
        print(f"Modèles           : {cls.MODELS_DIR}")
        print(f"Résultats         : {cls.RESULTS_DIR}")
        print(f"Dataset source    : {cls.DATASET_URL} ({cls.DATASET_LICENSE})")
        print(f"Classes           : {cls.CLASSES}")
        print(f"Taille images     : {cls.IMG_SIZE}x{cls.IMG_SIZE} "
              f"(canal {cls.IMG_CHANNELS}, letterbox={cls.KEEP_ASPECT_RATIO})")
        print(f"Split             : Train 70% / Val 15% / Test 15% "
              f"(seed={cls.RANDOM_SEED})")
        print(f"Modèle            : {cls.BASE_MODEL} + tête {cls.HEAD_UNITS}")
        print(f"Batch size        : {cls.BATCH_SIZE}")
        print(f"Epochs            : {cls.EPOCHS_HEAD} (tête) + "
              f"{cls.EPOCHS_FINETUNE} (fine-tuning)")
        print("=" * 70)


if __name__ == "__main__":
    Config.print_config()
