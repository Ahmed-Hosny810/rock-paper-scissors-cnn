"""Dataset: download, loading with tf.data, and background augmentation."""

import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import tensorflow as tf

from config import (
    BACKGROUND_AUG_PROB,
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_DIR,
    IMG_HEIGHT,
    IMG_SIZE,
    IMG_WIDTH,
    RPS_TEST_URL,
    RPS_TRAIN_URL,
    SEED,
    TEST_DIR,
    TRAIN_DIR,
    VALIDATION_SPLIT,
    WHITE_THRESHOLD,
)


# ---------------------------------------------------------------- download
def count_images(split_dir: Path = TRAIN_DIR) -> dict[str, int]:
    """Number of image files per class in a split folder."""
    return {
        cls: len([p for p in (split_dir / cls).glob("*") if p.is_file()]) if (split_dir / cls).exists() else 0
        for cls in CLASS_NAMES
    }


def _download_and_extract(url: str, target_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "data.zip"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        # find the folder that contains rock/ paper/ scissors/
        source = next(
            d for d in Path(tmp).rglob("*") if d.is_dir() and all((d / c).is_dir() for c in CLASS_NAMES)
        )
        for cls in CLASS_NAMES:
            (target_dir / cls).mkdir(parents=True, exist_ok=True)
            for f in (source / cls).iterdir():
                if f.is_file():
                    shutil.copy2(f, target_dir / cls / f.name)


def download_dataset(force: bool = False) -> None:
    """Download Laurence Moroney's Rock-Paper-Scissors dataset into dataset/train and dataset/test."""
    if not force and all(count_images(TRAIN_DIR).values()) and all(count_images(TEST_DIR).values()):
        print("Dataset already present.")
    else:
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        _download_and_extract(RPS_TRAIN_URL, TRAIN_DIR)
        _download_and_extract(RPS_TEST_URL, TEST_DIR)
    print(f"Train: {count_images(TRAIN_DIR)}")
    print(f"Test:  {count_images(TEST_DIR)}")


# ---------------------------------------------------------------- background augmentation
def random_backgrounds(batch: tf.Tensor) -> tf.Tensor:
    """Random backgrounds: plain colours, smooth gradients, blotchy textures, plus noise."""
    color = tf.random.uniform([batch, 1, 1, 3], 0, 255)
    smooth = tf.image.resize(tf.random.uniform([batch, 4, 4, 3], 0, 255), [IMG_HEIGHT, IMG_WIDTH])
    texture = tf.image.resize(tf.random.uniform([batch, 16, 16, 3], 0, 255), [IMG_HEIGHT, IMG_WIDTH])
    noise = tf.random.normal([batch, IMG_HEIGHT, IMG_WIDTH, 3], 0.0, 8.0)
    a = tf.random.uniform([batch, 1, 1, 1])
    b = tf.random.uniform([batch, 1, 1, 1]) * tf.cast(tf.random.uniform([batch, 1, 1, 1]) < 0.5, tf.float32)
    bg = color * (1 - a) + smooth * a
    bg = bg * (1 - 0.5 * b) + texture * 0.5 * b
    return tf.clip_by_value(bg + noise, 0, 255)


def replace_white_background(images: tf.Tensor, labels: tf.Tensor):
    """Swap the white background of training images for a random one.

    The CNN then cannot use the background as a clue, so it focuses on the hand shape
    and keeps working in a new room.
    """
    images = tf.cast(images, tf.float32)
    batch = tf.shape(images)[0]
    mask = tf.cast(tf.reduce_min(images, axis=-1, keepdims=True) > WHITE_THRESHOLD, tf.float32)
    # morphological opening removes small bright spots on the skin, keeping only the real background
    mask = -tf.nn.max_pool2d(-mask, ksize=7, strides=1, padding="SAME")   # erosion
    mask = tf.nn.max_pool2d(mask, ksize=7, strides=1, padding="SAME")     # dilation
    mask = tf.nn.avg_pool2d(mask, ksize=3, strides=1, padding="SAME")     # soft edges
    mask *= tf.cast(tf.random.uniform([batch, 1, 1, 1]) < BACKGROUND_AUG_PROB, tf.float32)
    return images * (1 - mask) + random_backgrounds(batch) * mask, labels


# ---------------------------------------------------------------- loading
def load_datasets(batch_size: int = BATCH_SIZE, background_aug: bool = True):
    """Return (train_ds, val_ds, test_ds). Images are float 0-255, labels are integers 0-2."""
    if not all(count_images(TRAIN_DIR).values()):
        raise FileNotFoundError("Dataset missing. Run: python download_dataset.py")

    common = dict(class_names=CLASS_NAMES, image_size=IMG_SIZE, batch_size=batch_size)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR, validation_split=VALIDATION_SPLIT, subset="training", seed=SEED, **common
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR, validation_split=VALIDATION_SPLIT, subset="validation", seed=SEED, **common
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(TEST_DIR, shuffle=False, **common)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(512, seed=SEED)
    if background_aug:
        train_ds = train_ds.map(replace_white_background, num_parallel_calls=autotune)
    return train_ds.prefetch(autotune), val_ds.cache().prefetch(autotune), test_ds.cache().prefetch(autotune)
