"""Downloads the dataset and the MediaPipe hand model."""

from data import download_dataset
from vision import ensure_hand_model

if __name__ == "__main__":
    download_dataset()
    ensure_hand_model()
    print("Ready.")
