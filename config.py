"""Central configuration for the project (paths, image size, training settings)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------- folders
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# ---------------------------------------------------------------- classes
# Alphabetical order = the order Keras assigns labels from folder names
CLASS_NAMES = ["paper", "rock", "scissors"]

# ---------------------------------------------------------------- images
IMG_HEIGHT = 128
IMG_WIDTH = 128
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# ---------------------------------------------------------------- CNN models
#   custom    -> CNN built and trained from scratch (model 1)
#   mobilenet -> MobileNetV2 pretrained on ImageNet + fine-tuned (model 2, transfer learning)
MODEL_PATHS = {
    "custom": MODELS_DIR / "custom_cnn.keras",
    "mobilenet": MODELS_DIR / "mobilenet_cnn.keras",
}
GAME_MODEL = "mobilenet"   # which CNN the game uses (falls back to the other one if missing)

# ---------------------------------------------------------------- training
SEED = 42
VALIDATION_SPLIT = 0.2
BATCH_SIZE = 32
LEARNING_RATE = 1e-3

CUSTOM_EPOCHS = 20            # custom CNN (early stopping usually ends sooner)
MOBILENET_HEAD_EPOCHS = 10    # transfer learning stage 1: train the new classifier head
MOBILENET_FT_EPOCHS = 6       # transfer learning stage 2: fine-tune the top layers
FINE_TUNE_LAYERS = 40         # how many of MobileNetV2's last layers to unfreeze
FINE_TUNE_LEARNING_RATE = 1e-5

# Background augmentation: dataset hands are on a white background. During training
# the white background is replaced with random ones so the CNN learns to ignore it.
BACKGROUND_AUG_PROB = 0.8
WHITE_THRESHOLD = 225

# ---------------------------------------------------------------- hand detection (MediaPipe)
USE_HAND_DETECTOR = True      # False = classify a fixed box instead (no MediaPipe)
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
HAND_CROP_MARGIN = 0.35       # extra space around the hand, as a fraction of its size

# ---------------------------------------------------------------- game
MIN_CONFIDENCE = 0.50         # below this the round is not counted
COUNTDOWN_SECONDS = 3

# ---------------------------------------------------------------- dataset download
RPS_TRAIN_URL = "https://storage.googleapis.com/download.tensorflow.org/data/rps.zip"
RPS_TEST_URL = "https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip"
