"""Project settings: paths, image size, training and game parameters."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Folders
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Classes (alphabetical, same order Keras uses for folder labels)
CLASS_NAMES = ["paper", "rock", "scissors"]

# Images
IMG_HEIGHT = 128
IMG_WIDTH = 128
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# Saved model
MODEL_PATH = MODELS_DIR / "mobilenet_cnn.keras"

# Training
SEED = 42
VALIDATION_SPLIT = 0.2
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MOBILENET_HEAD_EPOCHS = 10
MOBILENET_FT_EPOCHS = 6
FINE_TUNE_LAYERS = 40
FINE_TUNE_LEARNING_RATE = 1e-5

# Background augmentation
BACKGROUND_AUG_PROB = 0.8
WHITE_THRESHOLD = 225

# Hand detection (MediaPipe)
USE_HAND_DETECTOR = True
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
HAND_CROP_MARGIN = 0.35

# Game
MIN_CONFIDENCE = 0.50
COUNTDOWN_SECONDS = 3

# Dataset download
RPS_TRAIN_URL = "https://storage.googleapis.com/download.tensorflow.org/data/rps.zip"
RPS_TEST_URL = "https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip"
