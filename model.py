# =============================================================================
# MODEL.PY — Construction du modèle, métriques et utilitaires (V2)
# =============================================================================
"""
Architecture V2 :

    image [0, 1] (224x224x1)
      → augmentation (entraînement uniquement, désactivée à l'inférence)
      → Rescaling(255.0)                       ← CORRECTIF V1 : EfficientNet attend [0, 255]
      → Conv2D(3, 1x1)                         ← adaptation 1 canal → 3 canaux
      → EfficientNetB0 (ImageNet, gelé puis partiellement dégelé)
      → GlobalAveragePooling → Dropout → Dense(128, ReLU) → Dropout → Dense(4, softmax)

Le point critique corrigé par rapport à la V1 est le couple
``preprocessing [0,1]`` + ``Rescaling(255.0)`` : la V1 envoyait directement des
valeurs [0,1] à EfficientNetB0, dont le prétraitement interne divise par 255,
ce qui écrasait le signal et produisait un modèle constant (accuracy = classe
majoritaire = 30,71 %).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf
import keras
from keras import layers

from config import Config


# --------------------------------------------------------------------------- #
# Métrique macro-F1 compatible labels sparses
# --------------------------------------------------------------------------- #
class SparseMacroF1(keras.metrics.Metric):
    """Macro-F1 pour une classification multi-classes à labels entiers.

    Utilise une matrice de confusion cumulée (robuste aux classes déséquilibrées)
    et évite ainsi de juger le modèle sur la seule accuracy.
    """

    def __init__(self, num_classes: int = Config.NUM_CLASSES, name: str = "macro_f1", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = int(num_classes)
        self.cm = self.add_weight(
            shape=(self.num_classes, self.num_classes),
            initializer="zeros",
            name="confusion_matrix",
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=self.num_classes, dtype=tf.float32)
        if sample_weight is not None:
            sample_weight = tf.reshape(tf.cast(sample_weight, tf.float32), [-1])
            cm = tf.cast(cm, tf.float32)  # pondération ignorée (métrique non pondérée)
        self.cm.assign_add(cm)

    def result(self):
        cm = self.cm
        tp = tf.linalg.diag_part(cm)
        fp = tf.reduce_sum(cm, axis=0) - tp
        fn = tf.reduce_sum(cm, axis=1) - tp
        f1 = 2.0 * tp / (2.0 * tp + fp + fn + 1e-7)
        return tf.reduce_mean(f1)

    def reset_state(self):
        self.cm.assign(tf.zeros_like(self.cm))

    def get_config(self):
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


# --------------------------------------------------------------------------- #
# Augmentation
# --------------------------------------------------------------------------- #
def build_augmentation(config=Config) -> keras.Sequential:
    """Augmentation douce, adaptée à un tracé ECG calibré.

    - pas de flip (orientation anatomique du cœur) ;
    - pas de cisaillement ;
    - remplissage blanc (fond de la feuille ECG) pour les rotations/translations.
    """
    aug = config.AUGMENTATION
    return keras.Sequential(
        [
            layers.RandomRotation(
                factor=aug["rotation_factor"], fill_mode="constant", fill_value=1.0,
                name="aug_rotation",
            ),
            layers.RandomTranslation(
                height_factor=aug["translation_factor"],
                width_factor=aug["translation_factor"],
                fill_mode="constant", fill_value=1.0,
                name="aug_translation",
            ),
            layers.RandomZoom(
                height_factor=aug["zoom_factor"], width_factor=aug["zoom_factor"],
                fill_mode="constant", fill_value=1.0,
                name="aug_zoom",
            ),
            layers.RandomContrast(
                factor=aug["contrast_factor"], value_range=(0.0, 1.0), name="aug_contrast"
            ),
            layers.RandomBrightness(
                factor=aug["brightness_factor"], value_range=(0.0, 1.0), name="aug_brightness"
            ),
        ],
        name="augmentation",
    )


# --------------------------------------------------------------------------- #
# Construction du modèle
# --------------------------------------------------------------------------- #
def build_model(
    num_classes: int = Config.NUM_CLASSES,
    img_size: int = Config.IMG_SIZE,
    weights: Optional[str] = "imagenet",
    use_augmentation: bool = True,
    head_units: int = Config.HEAD_UNITS,
    dropout_1: float = Config.DROPOUT_HEAD_1,
    dropout_2: float = Config.DROPOUT_HEAD_2,
    name: str = "ecg_classifier",
) -> keras.Model:
    """Construit le modèle V2 (entrée [0,1] → EfficientNetB0)."""
    inputs = keras.Input(shape=(img_size, img_size, 1), name="ecg_input_0_1")

    x = inputs
    if use_augmentation:
        # Les couches d'augmentation sont inactives quand training=False
        # (validation, test, prédiction).
        x = build_augmentation()(x)

    # CORRECTIF CLÉ : EfficientNetB0 (Keras) attend des pixels dans [0, 255]
    # (Rescaling(1/255) et normalisation ImageNet sont intégrés au backbone).
    x = layers.Rescaling(
        scale=float(Config.EFFICIENTNET_INPUT_SCALE),
        name="to_efficientnet_range",
    )(x)
    x = layers.Conv2D(3, kernel_size=(1, 1), padding="same", name="adapt_1_to_3_channels")(x)

    base_model = keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=(img_size, img_size, 3),
    )
    base_model._name = "efficientnetb0"
    base_model.trainable = False  # phase 1 : backbone gelé

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout_1, name="dropout_1")(x)
    x = layers.Dense(head_units, activation="relu", name="dense_head")(x)
    x = layers.Dropout(dropout_2, name="dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name=name)


def compile_model(
    model: keras.Model,
    learning_rate: float,
    num_classes: int = Config.NUM_CLASSES,
) -> None:
    """Compile le modèle avec loss, accuracy et macro-F1."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            SparseMacroF1(num_classes=num_classes, name="macro_f1"),
        ],
    )


def enable_fine_tuning(
    model: keras.Model,
    from_layer: str = Config.FINE_TUNE_FROM_LAYER,
) -> Tuple[int, int]:
    """Dégèle les dernières couches d'EfficientNetB0 à partir de ``from_layer``.

    Les BatchNormalization restent gelées (statistiques ImageNet) : recommandé
    pour le fine-tuning sur petit jeu de données.

    Returns:
        (index de la première couche dégelée, nombre de paramètres entraînables)
    """
    base = model.get_layer("efficientnetb0")
    base.trainable = True
    names = [layer.name for layer in base.layers]
    if from_layer not in names:
        raise ValueError(f"Couche de fine-tuning introuvable dans EfficientNetB0 : {from_layer}")
    start = names.index(from_layer)
    for layer in base.layers[:start]:
        layer.trainable = False
    for layer in base.layers[start:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    trainable = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    return start, trainable


# --------------------------------------------------------------------------- #
# Calibration (température) et abstention
# --------------------------------------------------------------------------- #
def softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    z = logits - np.max(logits, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    return np.log(np.clip(probs, 1e-9, 1.0))


def apply_temperature_to_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Applique la calibration par température à des probabilités softmax."""
    if temperature is None or temperature <= 0:
        return probs
    return softmax_np(probs_to_logits(probs) / float(temperature))


def load_calibration(path: Optional[Path] = None) -> dict:
    """Charge les paramètres de calibration (température, seuil d'abstention)."""
    path = Path(path) if path else Config.get_results_path(Config.CALIBRATION_NAME)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {
                "temperature": float(data.get("temperature", 1.0)),
                "abstention_threshold": float(
                    data.get("abstention_threshold", Config.ABSTENTION_THRESHOLD)
                ),
            }
        except Exception:  # noqa: BLE001
            pass
    return {"temperature": 1.0, "abstention_threshold": float(Config.ABSTENTION_THRESHOLD)}


# --------------------------------------------------------------------------- #
# Grad-CAM
# --------------------------------------------------------------------------- #
def build_gradcam_model(model: keras.Model, conv_layer_name: str = "top_activation"):
    """Construit un modèle qui expose la carte de features et les prédictions.

    Le modèle Grad-CAM reproduit le chemin d'inférence du modèle (sans
    augmentation) : Rescaling(255) → Conv 1x1 → EfficientNetB0 (sous-modèle
    jusqu'à ``top_activation``) → GAP → couches denses.
    """
    base = model.get_layer("efficientnetb0")
    feature_extractor = keras.Model(
        inputs=base.inputs,
        outputs=base.get_layer(conv_layer_name).output,
        name="efficientnetb0_features",
    )
    inp = keras.Input(shape=tuple(model.input_shape[1:]), name="gradcam_input")
    x = model.get_layer("to_efficientnet_range")(inp)
    x = model.get_layer("adapt_1_to_3_channels")(x)
    conv = feature_extractor(x)
    x = layers.GlobalAveragePooling2D(name="gradcam_gap")(conv)
    # Les couches Dropout sont inactives en inférence : on réutilise les poids
    # des couches entraînées.
    x = model.get_layer("dropout_1")(x, training=False)
    x = model.get_layer("dense_head")(x)
    x = model.get_layer("dropout_2")(x, training=False)
    preds = model.get_layer("predictions")(x)
    return keras.Model(inputs=inp, outputs=[conv, preds], name="gradcam_model")


def compute_gradcam(
    gradcam_model: keras.Model,
    img_batch: np.ndarray,
    pred_index: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcule la heatmap Grad-CAM (normalisée [0,1]) et les probabilités."""
    x = tf.convert_to_tensor(img_batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, preds = gradcam_model(x, training=False)
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_score = preds[:, int(pred_index)]
    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise RuntimeError("Gradient nul : impossible de calculer Grad-CAM.")
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv = conv_outputs[0]
    heatmap = tf.reduce_sum(conv * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy().astype(np.float32), preds.numpy()[0].astype(np.float32)


# --------------------------------------------------------------------------- #
# Reproductibilité
# --------------------------------------------------------------------------- #
def set_global_seed(seed: int = Config.RANDOM_SEED) -> None:
    """Fixe les graines Python / NumPy / TensorFlow."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        keras.utils.set_random_seed(seed)
    except Exception:  # noqa: BLE001
        pass


__all__ = [
    "SparseMacroF1",
    "apply_temperature_to_probs",
    "build_augmentation",
    "build_gradcam_model",
    "build_model",
    "compile_model",
    "compute_gradcam",
    "enable_fine_tuning",
    "load_calibration",
    "probs_to_logits",
    "set_global_seed",
    "softmax_np",
]
