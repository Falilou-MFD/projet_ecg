# =============================================================================
# PREPROCESSING.PY - Pipeline Complète de Prétraitement ECG
# =============================================================================

import numpy as np
import cv2
import os
from tqdm import tqdm
from collections import Counter
from sklearn.model_selection import train_test_split
from config import Config

class ECGPreprocessor:
    """
    Classe complète pour le prétraitement des images ECG
    """
    
    def __init__(self):
        self.config = Config
        self.stats = {
            'images_chargees': 0,
            'images_corrompues': 0,
            'images_traitees': 0
        }
    
    # =========================================================================
    # ÉTAPE 1 : CHARGEMENT DES DONNÉES
    # =========================================================================
    
    def charger_donnees(self):
        """
        Charge toutes les images depuis le dossier raw
        
        Returns:
            images: Liste des images brutes
            labels: Array numpy des labels (0, 1, 2, 3)
            chemins: Liste des chemins des images
        """
        print("\n" + "=" * 70)
        print("ÉTAPE 1 : CHARGEMENT DES DONNÉES")
        print("=" * 70)
        
        images = []
        labels = []
        chemins = []
        
        for idx_classe, nom_classe in enumerate(self.config.CLASSES):
            chemin_classe = os.path.join(self.config.DATA_DIR, nom_classe)
            
            if not os.path.exists(chemin_classe):
                print(f"⚠️  Dossier introuvable : {chemin_classe}")
                continue
            
            # Lister tous les fichiers image
            fichiers = [f for f in os.listdir(chemin_classe) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            print(f"\n📂 Classe '{nom_classe}' : {len(fichiers)} images")
            
            for nom_fichier in tqdm(fichiers, desc=f"Chargement {nom_classe}"):
                chemin_complet = os.path.join(chemin_classe, nom_fichier)
                
                try:
                    # Charger l'image
                    img = cv2.imread(chemin_complet)
                    
                    if img is None:
                        print(f"⚠️  Image corrompue : {nom_fichier}")
                        self.stats['images_corrompues'] += 1
                        continue
                    
                    images.append(img)
                    labels.append(idx_classe)
                    chemins.append(chemin_complet)
                    self.stats['images_chargees'] += 1
                    
                except Exception as e:
                    print(f"❌ Erreur : {nom_fichier} - {e}")
                    self.stats['images_corrompues'] += 1
        
        print(f"\n✅ Chargement terminé : {len(images)} images")
        print(f"📊 Distribution : {dict(Counter(labels))}")
        
        return images, np.array(labels), chemins
    
    # =========================================================================
    # ÉTAPE 2 : PRÉTRAITEMENT D'UNE IMAGE
    # =========================================================================
    
    def pretraiter_image(self, image):
        """
        Applique toutes les étapes de prétraitement à une image
        
        Pipeline :
        1. Redimensionnement
        2. Grayscale
        3. Débruitage
        4. Amélioration contraste (CLAHE)
        5. Normalisation
        
        Args:
            image: Image brute (BGR)
        
        Returns:
            Image prétraitée (224, 224, 1) normalisée [0, 1]
        """
        # 1. Redimensionnement
        img = cv2.resize(image, 
                        (self.config.IMG_SIZE, self.config.IMG_SIZE),
                        interpolation=cv2.INTER_AREA)
        
        # 2. Conversion grayscale
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 3. Débruitage (filtre bilatéral)
        img = cv2.bilateralFilter(
            img,
            d=self.config.BILATERAL_D,
            sigmaColor=self.config.BILATERAL_SIGMA_COLOR,
            sigmaSpace=self.config.BILATERAL_SIGMA_SPACE
        )
        
        # 4. Amélioration du contraste (CLAHE)
        clahe = cv2.createCLAHE(
            clipLimit=self.config.CLAHE_CLIP_LIMIT,
            tileGridSize=self.config.CLAHE_TILE_GRID_SIZE
        )
        img = clahe.apply(img)
        
        # 5. Normalisation [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # 6. Ajouter dimension canal (H, W) -> (H, W, 1)
        img = np.expand_dims(img, axis=-1)
        
        return img
    
    # =========================================================================
    # ÉTAPE 3 : PRÉTRAITEMENT DU DATASET COMPLET
    # =========================================================================
    
    def pretraiter_dataset(self, images):
        """
        Applique le prétraitement à toutes les images
        
        Args:
            images: Liste des images brutes
        
        Returns:
            Array numpy (N, 224, 224, 1) des images prétraitées
        """
        print("\n" + "=" * 70)
        print("ÉTAPE 2 : PRÉTRAITEMENT DES IMAGES")
        print("=" * 70)
        
        images_traitees = []
        
        for img in tqdm(images, desc="Prétraitement"):
            img_traitee = self.pretraiter_image(img)
            images_traitees.append(img_traitee)
            self.stats['images_traitees'] += 1
        
        X = np.array(images_traitees)
        
        print(f"\n✅ Prétraitement terminé")
        print(f"📊 Shape : {X.shape}")
        print(f"📊 Type  : {X.dtype}")
        print(f"📊 Range : [{X.min():.3f}, {X.max():.3f}]")
        
        return X
    
    # =========================================================================
    # ÉTAPE 4 : SPLIT TRAIN/VAL/TEST
    # =========================================================================
    
    def split_dataset(self, X, y):
        """
        Divise le dataset en train/val/test avec stratification
        
        Args:
            X: Images prétraitées
            y: Labels
        
        Returns:
            (X_train, y_train), (X_val, y_val), (X_test, y_test)
        """
        print("\n" + "=" * 70)
        print("ÉTAPE 3 : DIVISION TRAIN / VALIDATION / TEST")
        print("=" * 70)
        
        # Split 1 : Séparer test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=self.config.TEST_RATIO,
            random_state=self.config.RANDOM_SEED,
            stratify=y
        )
        
        # Split 2 : Séparer validation
        val_ratio = self.config.VAL_RATIO / (1 - self.config.TEST_RATIO)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_ratio,
            random_state=self.config.RANDOM_SEED,
            stratify=y_temp
        )
        
        # Afficher les statistiques
        total = len(X)
        print(f"\n📊 RÉPARTITION :")
        print(f"   Train      : {len(X_train):4d} images ({len(X_train)/total*100:.1f}%)")
        print(f"   Validation : {len(X_val):4d} images ({len(X_val)/total*100:.1f}%)")
        print(f"   Test       : {len(X_test):4d} images ({len(X_test)/total*100:.1f}%)")
        
        print(f"\n📊 DISTRIBUTION DES CLASSES :")
        for nom, y_set in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
            dist = Counter(y_set)
            dist_str = ', '.join([f"{self.config.CLASSES[k]}:{v}" 
                                for k, v in sorted(dist.items())])
            print(f"   {nom:10s} : {dist_str}")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    # =========================================================================
    # ÉTAPE 5 : SAUVEGARDE
    # =========================================================================
    
    def sauvegarder_donnees(self, X_train, y_train, X_val, y_val, X_test, y_test):
        """
        Sauvegarde les données prétraitées
        
        Args:
            X_train, y_train: Données d'entraînement
            X_val, y_val: Données de validation
            X_test, y_test: Données de test
        """
        print("\n" + "=" * 70)
        print("ÉTAPE 4 : SAUVEGARDE DES DONNÉES")
        print("=" * 70)
        
        # Sauvegarder les données
        np.save(os.path.join(self.config.PROCESSED_DIR, 'X_train.npy'), X_train)
        np.save(os.path.join(self.config.PROCESSED_DIR, 'y_train.npy'), y_train)
        np.save(os.path.join(self.config.PROCESSED_DIR, 'X_val.npy'), X_val)
        np.save(os.path.join(self.config.PROCESSED_DIR, 'y_val.npy'), y_val)
        np.save(os.path.join(self.config.PROCESSED_DIR, 'X_test.npy'), X_test)
        np.save(os.path.join(self.config.PROCESSED_DIR, 'y_test.npy'), y_test)
        
        print(f"✅ Données sauvegardées dans : {self.config.PROCESSED_DIR}")
        print(f"   - X_train.npy : {X_train.shape}")
        print(f"   - y_train.npy : {y_train.shape}")
        print(f"   - X_val.npy   : {X_val.shape}")
        print(f"   - y_val.npy   : {y_val.shape}")
        print(f"   - X_test.npy  : {X_test.shape}")
        print(f"   - y_test.npy  : {y_test.shape}")
    
    # =========================================================================
    # PIPELINE COMPLÈTE
    # =========================================================================
    
    def executer_pipeline_complete(self):
        """
        Exécute toute la pipeline de prétraitement
        
        Returns:
            dict avec 'train', 'val', 'test'
        """
        print("\n" + "╔" + "=" * 68 + "╗")
        print("║" + " " * 15 + "PIPELINE DE PRÉTRAITEMENT ECG" + " " * 23 + "║")
        print("╚" + "=" * 68 + "╝")
        
        # Afficher la config
        self.config.print_config()
        
        # 1. Charger les données
        images, labels, chemins = self.charger_donnees()
        
        if len(images) == 0:
            print("\n❌ ERREUR : Aucune image chargée !")
            return None
        
        # 2. Prétraiter
        X = self.pretraiter_dataset(images)
        
        # 3. Split
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = self.split_dataset(X, labels)
        
        # 4. Sauvegarder
        self.sauvegarder_donnees(X_train, y_train, X_val, y_val, X_test, y_test)
        
        # Statistiques finales
        print("\n" + "=" * 70)
        print("✅ PIPELINE TERMINÉE AVEC SUCCÈS !")
        print("=" * 70)
        print(f"📊 Statistiques :")
        print(f"   Images chargées   : {self.stats['images_chargees']}")
        print(f"   Images corrompues : {self.stats['images_corrompues']}")
        print(f"   Images traitées   : {self.stats['images_traitees']}")
        
        return {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }


# =============================================================================
# FONCTION UTILITAIRE : CHARGER LES DONNÉES PRÉTRAITÉES
# =============================================================================

def charger_donnees_preprocessed():
    """
    Charge les données déjà prétraitées depuis le dossier processed
    
    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test)
    """
    processed_dir = Config.PROCESSED_DIR
    
    try:
        X_train = np.load(os.path.join(processed_dir, 'X_train.npy'))
        y_train = np.load(os.path.join(processed_dir, 'y_train.npy'))
        X_val = np.load(os.path.join(processed_dir, 'X_val.npy'))
        y_val = np.load(os.path.join(processed_dir, 'y_val.npy'))
        X_test = np.load(os.path.join(processed_dir, 'X_test.npy'))
        y_test = np.load(os.path.join(processed_dir, 'y_test.npy'))
        
        print("✅ Données prétraitées chargées avec succès")
        print(f"   Train : {X_train.shape}")
        print(f"   Val   : {X_val.shape}")
        print(f"   Test  : {X_test.shape}")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    except FileNotFoundError:
        print("❌ Données prétraitées non trouvées.")
        print("   Exécutez d'abord la pipeline de prétraitement.")
        return None


if __name__ == "__main__":
    # Test de la pipeline
    preprocessor = ECGPreprocessor()
    resultats = preprocessor.executer_pipeline_complete()
