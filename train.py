# =============================================================================
# TRAIN.PY - Entraînement du Modèle de Classification ECG
# =============================================================================

import numpy as np
import os
import json
import matplotlib.pyplot as plt
from datetime import datetime
from config import Config
from preprocessing import charger_donnees_preprocessed

# TensorFlow imports
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import EfficientNetB0
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except ImportError:
    print("❌ TensorFlow n'est pas installé !")
    print("   Installez avec : pip install tensorflow")
    exit(1)


class ECGTrainer:
    """
    Classe pour l'entraînement du modèle de classification ECG
    """
    
    def __init__(self):
        self.config = Config
        self.model = None
        self.history = None
    
    # =========================================================================
    # CONSTRUCTION DU MODÈLE
    # =========================================================================
    
    def construire_modele_simple(self):
        """
        Construit un modèle CNN simple
        
        Architecture :
        - 3 blocs Conv2D + MaxPooling
        - Flatten
        - Dense layers avec Dropout
        - Softmax pour classification
        """
        print("\n" + "=" * 70)
        print("CONSTRUCTION DU MODÈLE CNN SIMPLE")
        print("=" * 70)
        
        model = models.Sequential([
            # Bloc 1
            layers.Conv2D(32, (3, 3), activation='relu', 
                        input_shape=(self.config.IMG_SIZE, 
                                    self.config.IMG_SIZE, 
                                    self.config.IMG_CHANNELS)),
            layers.MaxPooling2D((2, 2)),
            
            # Bloc 2
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            
            # Bloc 3
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            
            # Dense layers
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(self.config.NUM_CLASSES, activation='softmax')
        ])
        
        model.summary()
        return model
    
    def construire_modele_transfer_learning(self):
        """
        Construit un modèle avec Transfer Learning (EfficientNetB0)
        
        RECOMMANDÉ : Meilleurs résultats (85-95% accuracy attendue)
        
        Architecture :
        - EfficientNetB0 pré-entraîné (ImageNet)
        - Adaptation pour grayscale (1 canal → 3 canaux)
        - Dense layers custom
        """
        print("\n" + "=" * 70)
        print("CONSTRUCTION DU MODÈLE AVEC TRANSFER LEARNING")
        print("=" * 70)
        
        # Modèle de base pré-entraîné
        base_model = EfficientNetB0(
            include_top=False,
            weights='imagenet',
            input_shape=(self.config.IMG_SIZE, self.config.IMG_SIZE, 3)
        )
        
        # Geler les poids du modèle de base
        base_model.trainable = False
        
        # Construire le modèle complet
        inputs = layers.Input(shape=(self.config.IMG_SIZE, 
                                    self.config.IMG_SIZE, 
                                    self.config.IMG_CHANNELS))
        
        # Adapter 1 canal → 3 canaux
        x = layers.Conv2D(3, (1, 1), padding='same')(inputs)
        
        # Passer par le modèle de base
        x = base_model(x, training=False)
        
        # Ajouter nos couches
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(self.config.NUM_CLASSES, activation='softmax')(x)
        
        model = models.Model(inputs, outputs)
        
        print(f"\n📊 Paramètres du modèle de base : {base_model.count_params():,}")
        print(f"📊 Paramètres entraînables      : {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")
        
        return model
    
    # =========================================================================
    # DATA AUGMENTATION
    # =========================================================================
    
    def creer_data_augmentation(self):
        """
        Crée le générateur de data augmentation
        
        Transformations :
        - Rotation ±10°
        - Translation ±10%
        - Zoom ±10%
        - PAS de flip (orientation médicale importante)
        """
        datagen = ImageDataGenerator(**self.config.AUGMENTATION)
        return datagen
    
    # =========================================================================
    # CALLBACKS
    # =========================================================================
    
    def creer_callbacks(self):
        """
        Crée les callbacks pour l'entraînement
        
        Callbacks :
        - EarlyStopping : Arrêt si pas d'amélioration
        - ModelCheckpoint : Sauvegarde du meilleur modèle
        - ReduceLROnPlateau : Réduit le learning rate si plateau
        """
        callbacks = [
            # Early stopping
            EarlyStopping(
                monitor='val_loss',
                patience=self.config.PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpoint
            ModelCheckpoint(
                self.config.get_model_path(self.config.BEST_MODEL_NAME),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            
            # Reduce learning rate
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        return callbacks
    
    # =========================================================================
    # ENTRAÎNEMENT
    # =========================================================================
    
    def entrainer(self, X_train, y_train, X_val, y_val, 
                use_transfer_learning=True, use_augmentation=True):
        """
        Entraîne le modèle
        
        Args:
            X_train, y_train: Données d'entraînement
            X_val, y_val: Données de validation
            use_transfer_learning: Si True, utilise EfficientNet (RECOMMANDÉ)
            use_augmentation: Si True, utilise data augmentation
        
        Returns:
            history: Historique de l'entraînement
        """
        print("\n" + "╔" + "=" * 68 + "╗")
        print("║" + " " * 20 + "ENTRAÎNEMENT DU MODÈLE" + " " * 26 + "║")
        print("╚" + "=" * 68 + "╝")
        
        # 1. Construire le modèle
        if use_transfer_learning:
            self.model = self.construire_modele_transfer_learning()
        else:
            self.model = self.construire_modele_simple()
        
        # 2. Compiler le modèle
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config.LEARNING_RATE),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("\n✅ Modèle compilé")
        
        # 3. Callbacks
        callbacks = self.creer_callbacks()
        
        # 4. Data augmentation
        if use_augmentation:
            print("\n🔄 Data augmentation activée")
            datagen = self.creer_data_augmentation()
            datagen.fit(X_train)
            
            # Entraîner avec augmentation
            self.history = self.model.fit(
                datagen.flow(X_train, y_train, batch_size=self.config.BATCH_SIZE),
                validation_data=(X_val, y_val),
                epochs=self.config.EPOCHS,
                callbacks=callbacks,
                verbose=1
            )
        else:
            print("\n📊 Entraînement sans augmentation")
            # Entraîner sans augmentation
            self.history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                batch_size=self.config.BATCH_SIZE,
                epochs=self.config.EPOCHS,
                callbacks=callbacks,
                verbose=1
            )
        
        return self.history
    
    # =========================================================================
    # SAUVEGARDE
    # =========================================================================
    
    def sauvegarder_modele(self):
        """Sauvegarde le modèle final"""
        chemin_modele = self.config.get_model_path()
        self.model.save(chemin_modele)
        print(f"\n✅ Modèle sauvegardé : {chemin_modele}")
    
    def sauvegarder_historique(self):
        """Sauvegarde l'historique d'entraînement"""
        if self.history is None:
            return
        
        chemin_historique = self.config.get_results_path(self.config.HISTORY_NAME)
        
        # Convertir l'historique en dict sérialisable
        history_dict = {
            'loss': [float(x) for x in self.history.history['loss']],
            'accuracy': [float(x) for x in self.history.history['accuracy']],
            'val_loss': [float(x) for x in self.history.history['val_loss']],
            'val_accuracy': [float(x) for x in self.history.history['val_accuracy']]
        }
        
        with open(chemin_historique, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        print(f"✅ Historique sauvegardé : {chemin_historique}")
    
    # =========================================================================
    # VISUALISATION
    # =========================================================================
    
    def visualiser_entrainement(self):
        """Visualise les courbes d'entraînement"""
        if self.history is None:
            print("⚠️  Pas d'historique disponible")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy
        ax1.plot(self.history.history['accuracy'], label='Train')
        ax1.plot(self.history.history['val_accuracy'], label='Validation')
        ax1.set_title('Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Loss
        ax2.plot(self.history.history['loss'], label='Train')
        ax2.plot(self.history.history['val_loss'], label='Validation')
        ax2.set_title('Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Sauvegarder
        chemin_graph = self.config.get_results_path('training_curves.png')
        plt.savefig(chemin_graph, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"\n✅ Graphiques sauvegardés : {chemin_graph}")
    
    # =========================================================================
    # ÉVALUATION
    # =========================================================================
    
    def evaluer(self, X_test, y_test):
        """
        Évalue le modèle sur le test set
        
        Args:
            X_test, y_test: Données de test
        
        Returns:
            test_loss, test_accuracy
        """
        print("\n" + "=" * 70)
        print("ÉVALUATION SUR LE TEST SET")
        print("=" * 70)
        
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=1)
        
        print(f"\n📊 RÉSULTATS FINAUX :")
        print(f"   Test Loss     : {test_loss:.4f}")
        print(f"   Test Accuracy : {test_accuracy:.2%}")
        
        # Prédictions détaillées
        y_pred = self.model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Matrice de confusion
        from sklearn.metrics import confusion_matrix, classification_report
        
        print(f"\n📊 RAPPORT DE CLASSIFICATION :")
        print(classification_report(y_test, y_pred_classes, 
                                target_names=self.config.CLASSES))
        
        # Matrice de confusion
        cm = confusion_matrix(y_test, y_pred_classes)
        self._visualiser_matrice_confusion(cm)
        
        return test_loss, test_accuracy
    
    def _visualiser_matrice_confusion(self, cm):
        """Visualise la matrice de confusion"""
        import seaborn as sns
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=self.config.CLASSES,
                yticklabels=self.config.CLASSES)
        plt.title('Matrice de Confusion', fontsize=14, fontweight='bold')
        plt.ylabel('Vraie Classe')
        plt.xlabel('Classe Prédite')
        
        chemin_cm = self.config.get_results_path('confusion_matrix.png')
        plt.savefig(chemin_cm, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"\n✅ Matrice de confusion sauvegardée : {chemin_cm}")


# =============================================================================
# FONCTION PRINCIPALE D'ENTRAÎNEMENT
# =============================================================================

def entrainer_modele_complet():
    """
    Fonction principale pour entraîner le modèle de A à Z
    """
    # 1. Charger les données prétraitées
    print("\n" + "=" * 70)
    print("CHARGEMENT DES DONNÉES PRÉTRAITÉES")
    print("=" * 70)
    
    donnees = charger_donnees_preprocessed()
    
    if donnees is None:
        print("\n❌ Données non trouvées. Exécutez d'abord le prétraitement.")
        return None
    
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = donnees
    
    # 2. Créer le trainer
    trainer = ECGTrainer()
    
    # 3. Entraîner le modèle
    history = trainer.entrainer(
        X_train, y_train,
        X_val, y_val,
        use_transfer_learning=True,  # RECOMMANDÉ
        use_augmentation=True
    )
    
    # 4. Sauvegarder
    trainer.sauvegarder_modele()
    trainer.sauvegarder_historique()
    
    # 5. Visualiser
    trainer.visualiser_entrainement()
    
    # 6. Évaluer
    test_loss, test_accuracy = trainer.evaluer(X_test, y_test)
    
    # 7. Résumé final
    print("\n" + "=" * 70)
    print("✅ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS !")
    print("=" * 70)
    print(f"📊 Accuracy finale : {test_accuracy:.2%}")
    print(f"📁 Modèle : {Config.get_model_path()}")
    print(f"📁 Meilleur modèle : {Config.get_model_path(Config.BEST_MODEL_NAME)}")
    
    return trainer


if __name__ == "__main__":
    # Lancer l'entraînement complet
    trainer = entrainer_modele_complet()
