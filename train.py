"""Trains the MobileNetV2 model, evaluates it on the test set and saves the results.

Usage: python train.py
"""

import tensorflow as tf

from config import (
    FINE_TUNE_LAYERS,
    FINE_TUNE_LEARNING_RATE,
    MOBILENET_FT_EPOCHS,
    MOBILENET_HEAD_EPOCHS,
    MODEL_PATH,
    MODELS_DIR,
    SEED,
)
from data import load_datasets
from evaluate import evaluate_model, plot_history
from models import build_mobilenet_cnn, unfreeze_top_layers


def make_callbacks(model_path, best_so_far=None, patience=8):
    """Checkpoint the best model, stop early and reduce the learning rate on plateaus."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            str(model_path), monitor="val_accuracy", save_best_only=True,
            initial_value_threshold=best_so_far, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    ]


def train_mobilenet(train_ds, val_ds, head_epochs=MOBILENET_HEAD_EPOCHS, ft_epochs=MOBILENET_FT_EPOCHS,
                    weights="imagenet"):
    """Train MobileNetV2 in two stages and return (best model, history, fine-tuning start epoch)."""
    tf.keras.utils.set_random_seed(SEED)

    # Stage 1: train the new head with the base frozen
    print("\n=== Stage 1: training the classifier head ===")
    model = build_mobilenet_cnn(weights=weights)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs,
                   callbacks=make_callbacks(MODEL_PATH, patience=4))
    history = {k: list(v) for k, v in h1.history.items()}
    stage1_epochs = len(history["accuracy"])

    # Stage 2: fine-tune the top layers with a small learning rate
    if ft_epochs > 0:
        print(f"\n=== Stage 2: fine-tuning the top {FINE_TUNE_LAYERS} layers ===")
        model = unfreeze_top_layers(tf.keras.models.load_model(MODEL_PATH), FINE_TUNE_LAYERS, FINE_TUNE_LEARNING_RATE)
        h2 = model.fit(train_ds, validation_data=val_ds,
                       initial_epoch=stage1_epochs, epochs=stage1_epochs + ft_epochs,
                       callbacks=make_callbacks(MODEL_PATH, best_so_far=max(history["val_accuracy"]), patience=3))
        for k, v in h2.history.items():
            history.setdefault(k, []).extend(v)
    return tf.keras.models.load_model(MODEL_PATH), history, stage1_epochs


def main():
    """Train the model, evaluate it and save plots."""
    train_ds, val_ds, test_ds = load_datasets()
    model, history, ft_start = train_mobilenet(train_ds, val_ds)
    plot_history(history, "MobileNetV2", ft_start, save_as="training_history_mobilenet.png")
    evaluate_model(model, test_ds, "mobilenet")
    print("\nModel saved to models/, plots and report saved in outputs/")


if __name__ == "__main__":
    main()
