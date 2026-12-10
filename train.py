"""Train and evaluate the CNNs.

    python train.py                  # train both CNNs and compare them
    python train.py --model custom   # only model 1 (custom CNN)
    python train.py --model mobilenet
    python train.py --webcam-finetune --model mobilenet   # adapt to your own webcam photos

The same functions are used step by step in notebooks/RPS_CNN_Training.ipynb.
"""

import argparse

import numpy as np
import tensorflow as tf

from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    CUSTOM_EPOCHS,
    FINE_TUNE_LAYERS,
    FINE_TUNE_LEARNING_RATE,
    IMG_SIZE,
    MOBILENET_FT_EPOCHS,
    MOBILENET_HEAD_EPOCHS,
    MODEL_PATHS,
    MODELS_DIR,
    SEED,
    TRAIN_DIR,
)
from data import load_datasets
from evaluate import evaluate_model, plot_comparison, plot_history
from models import build_custom_cnn, build_mobilenet_cnn, unfreeze_top_layers


def make_callbacks(model_path, best_so_far=None, patience=8):
    """Save the best model, stop when it stops improving, lower the learning rate on plateaus."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            str(model_path), monitor="val_accuracy", save_best_only=True,
            initial_value_threshold=best_so_far, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    ]


def train_custom(train_ds, val_ds, epochs=CUSTOM_EPOCHS):
    """Model 1: build and train the custom CNN from scratch. Returns (best model, history)."""
    tf.keras.utils.set_random_seed(SEED)
    model = build_custom_cnn()
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                        callbacks=make_callbacks(MODEL_PATHS["custom"], patience=8))
    return tf.keras.models.load_model(MODEL_PATHS["custom"]), history.history


def train_mobilenet(train_ds, val_ds, head_epochs=MOBILENET_HEAD_EPOCHS, ft_epochs=MOBILENET_FT_EPOCHS,
                    weights="imagenet"):
    """Model 2: transfer learning in two stages. Returns (best model, history, stage-2 start epoch)."""
    tf.keras.utils.set_random_seed(SEED)
    path = MODEL_PATHS["mobilenet"]

    # Stage 1 - pretrained base frozen, only the new classifier head learns
    print("\n=== Stage 1: train the new classifier head (MobileNetV2 frozen) ===")
    model = build_mobilenet_cnn(weights=weights)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, callbacks=make_callbacks(path, patience=4))
    history = {k: list(v) for k, v in h1.history.items()}
    stage1_epochs = len(history["accuracy"])

    # Stage 2 - unfreeze the top layers and fine-tune them with a tiny learning rate
    if ft_epochs > 0:
        print(f"\n=== Stage 2: fine-tune the top {FINE_TUNE_LAYERS} layers ===")
        model = unfreeze_top_layers(tf.keras.models.load_model(path), FINE_TUNE_LAYERS, FINE_TUNE_LEARNING_RATE)
        h2 = model.fit(train_ds, validation_data=val_ds,
                       initial_epoch=stage1_epochs, epochs=stage1_epochs + ft_epochs,
                       callbacks=make_callbacks(path, best_so_far=max(history["val_accuracy"]), patience=3))
        for k, v in h2.history.items():
            history.setdefault(k, []).extend(v)
    return tf.keras.models.load_model(path), history, stage1_epochs


def webcam_finetune(model_name: str, epochs: int = 6, batch_size: int = BATCH_SIZE):
    """Adapt a trained model to your own webcam photos (cam_* files from collect_data.py),
    mixed 50/50 with dataset images so it does not forget the original data."""
    rng = np.random.default_rng(SEED)
    xs, ys = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        cam = sorted((TRAIN_DIR / cls).glob("cam_*"))
        if not cam:
            raise SystemExit(f"No webcam photos for '{cls}'. Capture all 3 gestures with collect_data.py first.")
        studio = sorted(p for p in (TRAIN_DIR / cls).iterdir() if p.is_file() and not p.name.startswith("cam_"))
        picked = [studio[i] for i in rng.choice(len(studio), size=min(len(cam), len(studio)), replace=False)]
        for p in cam + picked:
            xs.append(tf.keras.utils.img_to_array(tf.keras.utils.load_img(p, target_size=IMG_SIZE)))
            ys.append(idx)
    x, y = np.asarray(xs, np.float32), np.asarray(ys, np.int32)
    order = rng.permutation(len(x))
    x, y = x[order], y[order]
    split = int(len(x) * 0.85)

    path = MODEL_PATHS[model_name]
    model = tf.keras.models.load_model(path)
    lr = FINE_TUNE_LEARNING_RATE if model_name == "mobilenet" else 3e-4
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    print(f"Fine-tuning {model_name} on {split} images ({len(x) - split} for validation)...")
    model.fit(x[:split], y[:split], validation_data=(x[split:], y[split:]), epochs=epochs, batch_size=batch_size)
    model.save(path)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Train the Rock-Paper-Scissors CNNs.")
    parser.add_argument("--model", choices=["both", "custom", "mobilenet"], default="both")
    parser.add_argument("--webcam-finetune", action="store_true", help="Adapt an already trained model to your webcam photos")
    args = parser.parse_args()

    if args.webcam_finetune:
        for name in (["custom", "mobilenet"] if args.model == "both" else [args.model]):
            webcam_finetune(name)
        return

    train_ds, val_ds, test_ds = load_datasets()
    results = []
    if args.model in ("both", "custom"):
        model, history = train_custom(train_ds, val_ds)
        plot_history(history, "Custom CNN", save_as="training_history_custom.png")
        results.append(evaluate_model(model, test_ds, "custom"))
    if args.model in ("both", "mobilenet"):
        model, history, ft_start = train_mobilenet(train_ds, val_ds)
        plot_history(history, "MobileNetV2", ft_start, save_as="training_history_mobilenet.png")
        results.append(evaluate_model(model, test_ds, "mobilenet"))
    if len(results) > 1:
        plot_comparison(results)
        print("\nModel comparison (test accuracy):")
        for r in results:
            print(f"  {r['name']:<10} {r['accuracy'] * 100:.2f}%")
    print("\nPlots and reports saved in outputs/")


if __name__ == "__main__":
    main()
