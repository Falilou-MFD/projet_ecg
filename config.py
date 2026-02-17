# =============================================================================
# CONFIG.PY - Configuration Centralisée du Projet ECG
# =============================================================================

import os

class Config:
    """Configuration globale du projet"""
    
    # =========================================================================
    # CHEMINS DES DONNÉES
    # =========================================================================
    # Chemin racine du projet
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    
    # Chemins des datasets
    DATA_DIR = os.path.join(PROJECT_ROOT, "Datasets_ECG", "raw")
    PROCESSED_DIR = os.path.join(PROJECT_ROOT, "Datasets_ECG", "processed")
    
    # Chemins pour les modèles et résultats
    MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
    RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
    
    # Créer les dossiers s'ils n'existent pas
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # =========================================================================
    # PARAMÈTRES DES IMAGES
    # =========================================================================
    IMG_SIZE = 224  # Taille cible des images
    IMG_CHANNELS = 1  # Grayscale
    
    # =========================================================================
    # CLASSES DU PROJET
    # =========================================================================
    CLASSES = ['Normal', 'Myocardite', 'Arrythmie', 'Ancienne']
    NUM_CLASSES = len(CLASSES)
    
    # =========================================================================
    # PARAMÈTRES DE SPLIT
    # =========================================================================
    TEST_RATIO = 0.15    # 15% pour test
    VAL_RATIO = 0.15     # 15% pour validation
    RANDOM_SEED = 42     # Pour reproductibilité
    
    # =========================================================================
    # PARAMÈTRES D'ENTRAÎNEMENT
    # =========================================================================
    BATCH_SIZE = 16
    EPOCHS = 50
    LEARNING_RATE = 0.001
    PATIENCE = 10  # Early stopping
    
    # =========================================================================
    # PARAMÈTRES DE PRÉTRAITEMENT
    # =========================================================================
    # Débruitage
    BILATERAL_D = 9
    BILATERAL_SIGMA_COLOR = 30
    BILATERAL_SIGMA_SPACE = 30
    
    # CLAHE
    CLAHE_CLIP_LIMIT = 2.0
    CLAHE_TILE_GRID_SIZE = (8, 8)
    
    # Data Augmentation
    AUGMENTATION = {
        'rotation_range': 10,
        'width_shift_range': 0.1,
        'height_shift_range': 0.1,
        'zoom_range': 0.1,
        'horizontal_flip': False,
        'vertical_flip': False,
        'fill_mode': 'nearest'
    }
    
    # =========================================================================
    # NOMS DES FICHIERS
    # =========================================================================
    MODEL_NAME = 'ecg_classifier.h5'
    BEST_MODEL_NAME = 'best_ecg_classifier.h5'
    HISTORY_NAME = 'training_history.json'
    
    @classmethod
    def get_model_path(cls, filename=None):
        """Retourne le chemin complet du modèle"""
        if filename is None:
            filename = cls.MODEL_NAME
        return os.path.join(cls.MODELS_DIR, filename)
    
    @classmethod
    def get_results_path(cls, filename):
        """Retourne le chemin complet d'un fichier de résultats"""
        return os.path.join(cls.RESULTS_DIR, filename)
    
    @classmethod
    def print_config(cls):
        """Affiche la configuration actuelle"""
        print("=" * 70)
        print("CONFIGURATION DU PROJET ECG")
        print("=" * 70)
        print(f"📁 Données brutes    : {cls.DATA_DIR}")
        print(f"📁 Données traitées  : {cls.PROCESSED_DIR}")
        print(f"📁 Modèles           : {cls.MODELS_DIR}")
        print(f"📁 Résultats         : {cls.RESULTS_DIR}")
        print(f"\n🏷️  Classes          : {cls.CLASSES}")
        print(f"📐 Taille images     : {cls.IMG_SIZE}x{cls.IMG_SIZE}")
        print(f"📊 Split             : Train {(1-cls.TEST_RATIO-cls.VAL_RATIO)*100:.0f}% / "
            f"Val {cls.VAL_RATIO*100:.0f}% / Test {cls.TEST_RATIO*100:.0f}%")
        print(f"🔧 Batch size        : {cls.BATCH_SIZE}")
        print(f"🔁 Epochs max        : {cls.EPOCHS}")
        print("=" * 70)


if __name__ == "__main__":
    # Test de la configuration
    Config.print_config()
