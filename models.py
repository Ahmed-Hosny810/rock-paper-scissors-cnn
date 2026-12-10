"""The two CNNs compared in this project.

Model 1 - Custom CNN: built layer by layer and trained from scratch.
Model 2 - MobileNetV2: a CNN pretrained on ImageNet, reused with transfer learning.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

from config import CLASS_NAMES, INPUT_SHAPE, LEARNING_RATE

NUM_CLASSES = len(CLASS_NAMES)


def build_augmentation() -> tf.keras.Sequential:
    """Random image changes applied only during training (switched off when predicting)."""
    return models.Sequential(
        [
            layers.RandomFlip("horizontal"),       # left hand / right hand
            layers.RandomRotation(0.15),           # tilted hand (+-54 degrees)
            layers.RandomZoom(0.15),               # closer / farther
            layers.RandomTranslation(0.1, 0.1),    # hand not exactly centred
            layers.RandomContrast(0.2),            # different cameras
            layers.RandomBrightness(0.2),          # different lighting
        ],
        name="augmentation",
    )


def compile_model(model: tf.keras.Model, learning_rate: float = LEARNING_RATE) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",   # labels are integers 0, 1, 2
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------- model 1
def conv_block(x, filters: int):
    """Conv(3x3) -> BatchNorm -> ReLU -> MaxPool(2x2).

    No Dropout inside the conv blocks: Dropout placed before a BatchNorm layer makes the
    statistics BatchNorm sees in training differ from those at prediction time
    ("variance shift"), which made validation predictions collapse to one class.
    Dropout is used once, before the final Dense layer, where no BatchNorm follows.
    """
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)  # learn `filters` pattern detectors
    # momentum 0.9 (Keras default 0.99): the running mean/variance used at prediction time
    # catch up with training quickly, so validation is reliable from the first epochs
    x = layers.BatchNormalization(momentum=0.9)(x)                    # keep values in a stable range
    x = layers.Activation("relu")(x)                                  # keep only positive evidence
    return layers.MaxPooling2D(2)(x)                                  # halve width and height


def build_custom_cnn(learning_rate: float = LEARNING_RATE) -> tf.keras.Model:
    """Model 1: custom CNN, 4 convolution blocks (32 -> 64 -> 128 -> 128 filters)."""
    inputs = layers.Input(shape=INPUT_SHAPE, name="image")              # 128 x 128 x 3
    x = build_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255, name="rescale_0_1")(x)            # pixels 0-255 -> 0-1

    x = conv_block(x, 32)          # -> 64 x 64 x 32   edges, colour changes
    x = conv_block(x, 64)          # -> 32 x 32 x 64   curves, corners
    x = conv_block(x, 128)         # -> 16 x 16 x 128  finger / knuckle shapes
    x = conv_block(x, 128)         # ->  8 x  8 x 128  whole-hand patterns

    x = layers.GlobalAveragePooling2D()(x)                             # -> 128 numbers
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)                                         # randomly drop units (less overfitting)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="class_probabilities")(x)
    return compile_model(models.Model(inputs, outputs, name="custom_cnn"), learning_rate)


# ---------------------------------------------------------------- model 2
def build_mobilenet_cnn(learning_rate: float = LEARNING_RATE, weights: str | None = "imagenet") -> tf.keras.Model:
    """Model 2: MobileNetV2 pretrained on ImageNet + a new 3-class head.

    The pretrained convolutional base starts frozen (stage 1 trains only the new head).
    Call unfreeze_top_layers() afterwards for stage 2 (fine-tuning).
    """
    inputs = layers.Input(shape=INPUT_SHAPE, name="image")
    x = build_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale_-1_1")(x)  # MobileNetV2 expects -1..1

    base = tf.keras.applications.MobileNetV2(input_shape=INPUT_SHAPE, include_top=False, weights=weights)
    base.trainable = False                       # freeze the pretrained filters
    x = base(x, training=False)                  # -> 4 x 4 x 1280 features

    x = layers.GlobalAveragePooling2D()(x)       # -> 1280 numbers
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="class_probabilities")(x)
    return compile_model(models.Model(inputs, outputs, name="mobilenet_cnn"), learning_rate)


def get_mobilenet_base(model: tf.keras.Model) -> tf.keras.Model:
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and layer.name.startswith("mobilenetv2"):
            return layer
    raise ValueError("This model has no MobileNetV2 base.")


def unfreeze_top_layers(model: tf.keras.Model, num_layers: int, learning_rate: float) -> tf.keras.Model:
    """Stage 2: unfreeze the last `num_layers` layers so they adapt to hands (small learning rate)."""
    base = get_mobilenet_base(model)
    base.trainable = True
    for layer in base.layers[:-num_layers]:
        layer.trainable = False
    for layer in base.layers:                     # BatchNorm statistics stay frozen
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    return compile_model(model, learning_rate)


def count_params(model: tf.keras.Model) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    trainable = int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights))
    total = int(sum(tf.keras.backend.count_params(w) for w in model.weights))
    return trainable, total
