"""Plots and evaluation: samples, augmentation, training curves, confusion matrix, comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from config import CLASS_NAMES, OUTPUTS_DIR


def _save(fig, name: str | None):
    if name:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUTS_DIR / name, dpi=130, bbox_inches="tight")
    return fig


def plot_samples(dataset: tf.data.Dataset, title: str = "Samples", n: int = 8, save_as: str | None = None):
    """Show the first n images of a dataset with their labels."""
    images, labels = next(iter(dataset))
    n = min(n, int(images.shape[0]))
    fig, axes = plt.subplots(1, n, figsize=(2 * n, 2.4))
    for i in range(n):
        axes[i].imshow(np.clip(images[i].numpy(), 0, 255).astype("uint8"))
        axes[i].set_title(CLASS_NAMES[int(labels[i])], fontsize=9)
        axes[i].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, save_as)


def plot_augmentation(dataset: tf.data.Dataset, augmentation: tf.keras.Model, n: int = 6, save_as: str | None = None):
    """Show one image and n random augmented versions of it."""
    images, labels = next(iter(dataset))
    image = images[:1]
    fig, axes = plt.subplots(1, n + 1, figsize=(2 * (n + 1), 2.4))
    axes[0].imshow(image[0].numpy().astype("uint8"))
    axes[0].set_title("original", fontsize=9)
    for i in range(1, n + 1):
        axes[i].imshow(np.clip(augmentation(image, training=True)[0].numpy(), 0, 255).astype("uint8"))
        axes[i].set_title(f"augmented {i}", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, save_as)


def plot_history(history: dict, title: str, fine_tune_start: int | None = None, save_as: str | None = None):
    """Accuracy and loss curves for training and validation."""
    epochs = range(1, len(history["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(epochs, history[metric], "o-", label=f"train {metric}")
        ax.plot(epochs, history[f"val_{metric}"], "s-", label=f"validation {metric}")
        if fine_tune_start:
            ax.axvline(fine_tune_start + 0.5, color="grey", linestyle=":", label="fine-tuning starts")
        ax.set_xlabel("epoch")
        ax.set_title(f"{title} - {metric}")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    return _save(fig, save_as)


def evaluate_model(model: tf.keras.Model, test_ds: tf.data.Dataset, name: str) -> dict:
    """Test accuracy, classification report and confusion matrix (also saved to outputs/)."""
    loss, acc = model.evaluate(test_ds, verbose=0)
    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
    report = classification_report(
        y_true, y_pred, labels=range(len(CLASS_NAMES)), target_names=CLASS_NAMES, digits=3, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_NAMES)))

    print(f"=== {name} ===\nTest accuracy: {acc * 100:.2f}%   Test loss: {loss:.4f}\n{report}")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / f"results_{name}.txt").write_text(
        f"{name}\nTest accuracy: {acc * 100:.2f}%\nTest loss: {loss:.4f}\n\n{report}", encoding="utf-8"
    )
    plot_confusion_matrix(cm, f"Confusion matrix - {name}", save_as=f"confusion_matrix_{name}.png")
    return {"name": name, "accuracy": float(acc), "loss": float(loss), "confusion_matrix": cm}


def plot_confusion_matrix(cm: np.ndarray, title: str, save_as: str | None = None):
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
           xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="predicted", ylabel="true", title=title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.tight_layout()
    return _save(fig, save_as)


def plot_comparison(results: list[dict], save_as: str | None = "model_comparison.png"):
    """Bar chart of test accuracy for each model."""
    names = [r["name"] for r in results]
    accs = [r["accuracy"] * 100 for r in results]
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(names, accs, color=["#7F77DD", "#1D9E75"][: len(names)])
    ax.bar_label(bars, fmt="%.1f%%")
    ax.set_ylim(0, 105)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Model comparison")
    fig.tight_layout()
    return _save(fig, save_as)


def plot_predictions(model: tf.keras.Model, dataset: tf.data.Dataset, n: int = 8, save_as: str | None = None):
    """Show test images with the predicted class and confidence (green = correct, red = wrong)."""
    images, labels = next(iter(dataset.unbatch().shuffle(500, seed=1).batch(n)))
    probs = model.predict(images, verbose=0)
    fig, axes = plt.subplots(1, n, figsize=(2 * n, 2.6))
    for i in range(n):
        pred = int(np.argmax(probs[i]))
        ok = pred == int(labels[i])
        axes[i].imshow(images[i].numpy().astype("uint8"))
        axes[i].set_title(f"{CLASS_NAMES[pred]} {probs[i][pred] * 100:.0f}%", fontsize=9,
                          color="green" if ok else "red")
        axes[i].axis("off")
    fig.tight_layout()
    return _save(fig, save_as)
