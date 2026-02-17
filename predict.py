# =============================================================================
# PREDICT.PY - Prédiction sur Nouvelles Images ECG
# =============================================================================

import numpy as np
import cv2
import matplotlib.pyplot as plt
from config import Config
from preprocessing import ECGPreprocessor

try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    print("❌ TensorFlow n'est pas installé !")
    print("   Installez avec : pip install tensorflow")
    exit(1)


class ECGPredictor:
    """
    Classe pour faire des prédictions sur de nouvelles images ECG
    """
    
    def __init__(self, chemin_modele=None):
        """
        Initialise le prédicteur
        
        Args:
            chemin_modele: Chemin vers le modèle .h5
                          Si None, charge le meilleur modèle par défaut
        """
        self.config = Config
        self.preprocessor = ECGPreprocessor()
        
        # Charger le modèle
        if chemin_modele is None:
            chemin_modele = self.config.get_model_path(self.config.BEST_MODEL_NAME)
        
        try:
            self.model = keras.models.load_model(chemin_modele)
            print(f"✅ Modèle chargé : {chemin_modele}")
        except Exception as e:
            print(f"❌ Erreur lors du chargement du modèle : {e}")
            print(f"   Chemin attendu : {chemin_modele}")
            self.model = None
    
    # =========================================================================
    # PRÉDICTION SUR UNE IMAGE
    # =========================================================================
    
    def predire(self, chemin_image, afficher=True):
        """
        Prédit la classe d'une image ECG
        
        Args:
            chemin_image: Chemin vers l'image à classifier
            afficher: Si True, affiche les résultats visuellement
        
        Returns:
            dict avec 'classe', 'confiance', 'probabilites'
        """
        if self.model is None:
            print("❌ Aucun modèle chargé !")
            return None
        
        print("\n" + "=" * 70)
        print("🔮 PRÉDICTION SUR NOUVELLE IMAGE ECG")
        print("=" * 70)
        print(f"📷 Image : {chemin_image}")
        
        # 1. Charger l'image
        image_originale = cv2.imread(chemin_image)
        if image_originale is None:
            print(f"❌ Impossible de charger l'image : {chemin_image}")
            return None
        
        print(f"   Shape originale : {image_originale.shape}")
        
        # 2. Prétraiter (MÊME PIPELINE que l'entraînement !)
        image_traitee = self.preprocessor.pretraiter_image(image_originale)
        
        # Ajouter dimension batch
        image_batch = np.expand_dims(image_traitee, axis=0)
        
        print(f"   Shape prétraitée : {image_batch.shape}")
        
        # 3. Prédiction
        probabilites = self.model.predict(image_batch, verbose=0)[0]
        
        # Résultats
        idx_classe = np.argmax(probabilites)
        classe_predite = self.config.CLASSES[idx_classe]
        confiance = probabilites[idx_classe]
        
        # 4. Affichage
        print(f"\n🎯 RÉSULTAT :")
        print(f"   Classe prédite : {classe_predite}")
        print(f"   Confiance      : {confiance:.2%}")
        
        print(f"\n📊 PROBABILITÉS PAR CLASSE :")
        for i, (classe, prob) in enumerate(zip(self.config.CLASSES, probabilites)):
            barre = "█" * int(prob * 40)
            symbole = "→" if i == idx_classe else " "
            print(f"   {symbole} {classe:15s} : {prob:6.2%} {barre}")
        
        # Interprétation
        print(f"\n💡 INTERPRÉTATION :")
        if confiance >= 0.90:
            print(f"   ✅ Très haute confiance - Diagnostic très fiable")
        elif confiance >= 0.75:
            print(f"   ✅ Haute confiance - Diagnostic fiable")
        elif confiance >= 0.60:
            print(f"   ⚠️  Confiance modérée - Vérification recommandée")
        else:
            print(f"   ⚠️  Faible confiance - Diagnostic incertain")
            print(f"      → Consulter un médecin pour confirmation")
        
        # 5. Visualisation
        if afficher:
            self._visualiser_resultat(
                image_originale, image_traitee,
                classe_predite, confiance, probabilites
            )
        
        # Résultat
        return {
            'classe': classe_predite,
            'confiance': confiance,
            'probabilites': {classe: float(prob) 
                           for classe, prob in zip(self.config.CLASSES, probabilites)},
            'probabilites_array': probabilites
        }
    
    # =========================================================================
    # VISUALISATION
    # =========================================================================
    
    def _visualiser_resultat(self, img_originale, img_traitee,
                            classe_predite, confiance, probabilites):
        """Visualise les résultats de la prédiction"""
        
        fig = plt.figure(figsize=(16, 5))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.2])
        
        # 1. Image originale
        ax1 = fig.add_subplot(gs[0, 0])
        img_rgb = cv2.cvtColor(img_originale, cv2.COLOR_BGR2RGB)
        ax1.imshow(img_rgb)
        ax1.set_title('Image ECG Originale', fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # 2. Image prétraitée
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(img_traitee.squeeze(), cmap='gray')
        ax2.set_title('Image Prétraitée', fontsize=12, fontweight='bold')
        ax2.axis('off')
        
        # 3. Graphique probabilités
        ax3 = fig.add_subplot(gs[0, 2])
        
        couleurs = ['green' if p == max(probabilites) else 'steelblue' 
                for p in probabilites]
        y_pos = np.arange(len(self.config.CLASSES))
        
        bars = ax3.barh(y_pos, probabilites * 100, color=couleurs)
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(self.config.CLASSES)
        ax3.set_xlabel('Probabilité (%)', fontsize=10)
        ax3.set_xlim(0, 100)
        ax3.set_title('Prédiction du Modèle', fontsize=12, fontweight='bold')
        ax3.grid(axis='x', alpha=0.3)
        
        # Valeurs sur les barres
        for bar, prob in zip(bars, probabilites):
            width = bar.get_width()
            ax3.text(width + 2, bar.get_y() + bar.get_height()/2,
                    f'{prob*100:.1f}%',
                    va='center', fontsize=9)
        
        # Titre global
        fig.suptitle(
            f'DIAGNOSTIC : {classe_predite} (Confiance : {confiance:.1%})',
            fontsize=14, fontweight='bold', y=1.02
        )
        
        plt.tight_layout()
        
        # Sauvegarder
        chemin_resultat = self.config.get_results_path('derniere_prediction.png')
        plt.savefig(chemin_resultat, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"\n💾 Visualisation sauvegardée : {chemin_resultat}")
    
    # =========================================================================
    # PRÉDICTION BATCH
    # =========================================================================
    
    def predire_batch(self, liste_chemins):
        """
        Prédit sur plusieurs images
        
        Args:
            liste_chemins: Liste des chemins d'images
        
        Returns:
            Liste de dictionnaires avec les résultats
        """
        print(f"\n📊 Prédiction sur {len(liste_chemins)} images...")
        
        resultats = []
        
        for i, chemin in enumerate(liste_chemins, 1):
            print(f"\n{'='*70}")
            print(f"Image {i}/{len(liste_chemins)}")
            print(f"{'='*70}")
            
            resultat = self.predire(chemin, afficher=False)
            
            if resultat:
                resultats.append({
                    'chemin': chemin,
                    **resultat
                })
        
        # Résumé
        print("\n" + "=" * 70)
        print("📋 RÉSUMÉ DES PRÉDICTIONS")
        print("=" * 70)
        
        for i, r in enumerate(resultats, 1):
            print(f"\n{i}. {r['chemin']}")
            print(f"   → {r['classe']} ({r['confiance']:.1%})")
        
        return resultats


# =============================================================================
# FONCTION UTILITAIRE : PRÉDICTION RAPIDE
# =============================================================================

def predire_ecg(chemin_image, chemin_modele=None):
    """
    Fonction rapide pour prédire sur une image
    
    Args:
        chemin_image: Chemin vers l'image ECG
        chemin_modele: Chemin vers le modèle (optionnel)
    
    Returns:
        Résultat de la prédiction
    """
    predictor = ECGPredictor(chemin_modele)
    resultat = predictor.predire(chemin_image, afficher=True)
    return resultat


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("""
╔══════════════════════════════════════════════════════════════════════╗
║                    PRÉDICTION ECG - MODE D'EMPLOI                    ║
╚══════════════════════════════════════════════════════════════════════╝

UTILISATION :

    python predict.py chemin/vers/image.jpg

EXEMPLE :

    python predict.py test_ecg.jpg

Le modèle doit avoir été entraîné au préalable.
        """)
    else:
        # Prédire sur l'image fournie
        chemin_image = sys.argv[1]
        resultat = predire_ecg(chemin_image)
        
        if resultat:
            print(f"\n✅ Prédiction terminée !")
            print(f"   📋 Classe : {resultat['classe']}")
            print(f"   📊 Confiance : {resultat['confiance']:.1%}")
