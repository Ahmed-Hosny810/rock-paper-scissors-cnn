"""CNN model: MobileNetV2 pretrained on ImageNet, adapted with transfer learning."""

import tensorflow as tf
from keras import layers, models

from config import CLASS_NAMES, INPUT_SHAPE, LEARNING_RATE

NUM_CLASSES = len(CLASS_NAMES)


def build_augmentation() -> tf.keras.Sequential:
    """Random flips, rotations, zoom, shifts, contrast and brightness (training only)."""
    return models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomContrast(0.2),
            layers.RandomBrightness(0.2),
        ],
        name="augmentation",
    )


def compile_model(model: tf.keras.Model, learning_rate: float = LEARNING_RATE) -> tf.keras.Model:
    """Compile with the Adam optimizer and cross-entropy loss."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mobilenet_cnn(learning_rate: float = LEARNING_RATE, weights: str | None = "imagenet") -> tf.keras.Model:
    """MobileNetV2 without its 1000-class top (frozen) plus a new 3-class head."""
    inputs = layers.Input(shape=INPUT_SHAPE, name="image")
    x = build_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale_-1_1")(x)

    base = tf.keras.applications.MobileNetV2(input_shape=INPUT_SHAPE, include_top=False, weights=weights)
    base.trainable = False
    x = base(x, training=False)          # 4 x 4 x 1280

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="class_probabilities")(x)
    return compile_model(models.Model(inputs, outputs, name="mobilenet_cnn"), learning_rate)


def get_mobilenet_base(model: tf.keras.Model) -> tf.keras.Model:
    """Return the MobileNetV2 base inside the full model."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and layer.name.startswith("mobilenetv2"):
            return layer
    raise ValueError("This model has no MobileNetV2 base.")


def unfreeze_top_layers(model: tf.keras.Model, num_layers: int, learning_rate: float) -> tf.keras.Model:
    """Unfreeze the last layers of MobileNetV2 for fine-tuning (BatchNorm stays frozen)."""
    base = get_mobilenet_base(model)
    base.trainable = True
    for layer in base.layers[:-num_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    return compile_model(model, learning_rate)


def count_params(model: tf.keras.Model) -> tuple[int, int]:
    """Return (trainable, total) parameter counts."""
    trainable = int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights))
    total = int(sum(tf.keras.backend.count_params(w) for w in model.weights))
    return trainable, total
