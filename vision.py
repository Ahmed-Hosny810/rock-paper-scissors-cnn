"""Camera, hand detection (MediaPipe), cropping, and CNN preprocessing."""

import os
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from config import (
    GAME_MODEL,
    HAND_CROP_MARGIN,
    HAND_MODEL_PATH,
    HAND_MODEL_URL,
    IMG_SIZE,
    MODEL_PATHS,
    USE_HAND_DETECTOR,
)


# ---------------------------------------------------------------- camera
def open_camera(index: int = 0) -> cv2.VideoCapture:
    """Open the webcam at 640x480 (DirectShow first on Windows)."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY, cv2.CAP_MSMF] if os.name == "nt" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if cap.isOpened():
            for _ in range(15):                      # warm-up
                ok, frame = cap.read()
                if ok and frame is not None:
                    return cap
                time.sleep(0.05)
        cap.release()
    raise RuntimeError(f"Could not open webcam {index}. Close other apps using the camera, or try --camera 1.")


def fixed_box(frame_shape) -> tuple[int, int, int, int]:
    """Fixed square on the right side of the frame (used when no hand detector is used)."""
    h, w = frame_shape[:2]
    side = min(int(min(h, w) * 0.65), 340)
    x2, y1 = w - 25, max(0, (h - side) // 2)
    return x2 - side, y1, x2, y1 + side


# ---------------------------------------------------------------- hand detection
def ensure_hand_model(path: Path = HAND_MODEL_PATH) -> Path:
    """Download MediaPipe's hand landmark model (about 8 MB) the first time."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand model -> {path}")
    try:
        urllib.request.urlretrieve(HAND_MODEL_URL, path)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Download failed ({exc}). Get it from {HAND_MODEL_URL} and save it as {path}") from exc
    return path


class HandDetector:
    """MediaPipe Hand Landmarker: finds 21 key points of one hand.

    Used ONLY to locate and crop the hand - the CNN does the classification.
    """

    def __init__(self, video: bool = True, min_confidence: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp, self._video, self._last_ts = mp, video, 0
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_hand_model())),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr: np.ndarray) -> list[tuple[float, float]] | None:
        """Return the 21 landmarks as pixel (x, y) points, or None if no hand is visible."""
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self._video:
            self._last_ts = max(int(time.monotonic() * 1000), self._last_ts + 1)
            result = self._landmarker.detect_for_video(image, self._last_ts)
        else:
            result = self._landmarker.detect(image)
        if not result.hand_landmarks:
            return None
        h, w = bgr.shape[:2]
        return [(p.x * w, p.y * h) for p in result.hand_landmarks[0]]

    def close(self):
        self._landmarker.close()


def hand_box(points, frame_shape, margin: float = HAND_CROP_MARGIN) -> tuple[int, int, int, int]:
    """Square box around the hand landmarks plus a margin, kept inside the frame."""
    h, w = frame_shape[:2]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    side = int(min(max(max(max(xs) - min(xs), max(ys) - min(ys)) * (1 + 2 * margin), 64), h, w))
    x1 = int(min(max(cx - side / 2, 0), w - side))
    y1 = int(min(max(cy - side / 2, 0), h - side))
    return x1, y1, x1 + side, y1 + side


def draw_points(image: np.ndarray, points, color=(0, 255, 180)) -> None:
    for x, y in points:
        cv2.circle(image, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)


class HandLocator:
    """Gives the box to classify: the detected hand (MediaPipe) or a fixed box (no MediaPipe)."""

    def __init__(self, use_detector: bool = USE_HAND_DETECTOR, video: bool = True):
        self.detector = HandDetector(video=video) if use_detector else None

    def locate(self, frame: np.ndarray):
        """Return (box or None, landmark points or None)."""
        if self.detector is None:
            return fixed_box(frame.shape), None
        points = self.detector.detect(frame)
        return (hand_box(points, frame.shape), points) if points else (None, None)

    def close(self):
        if self.detector:
            self.detector.close()


# ---------------------------------------------------------------- CNN input
def preprocess(bgr_crop: np.ndarray) -> np.ndarray:
    """OpenCV BGR crop -> RGB, 128x128, float, batch of 1 (the models rescale pixels themselves)."""
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32)[None, ...]


def load_cnn(name: str | None = None):
    """Load a trained CNN ('custom' or 'mobilenet'); with no name, the game model or whichever exists."""
    order = [name] if name else [GAME_MODEL] + [m for m in MODEL_PATHS if m != GAME_MODEL]
    for n in order:
        if MODEL_PATHS[n].exists():
            print(f"Loading CNN: {MODEL_PATHS[n].name}")
            return tf.keras.models.load_model(MODEL_PATHS[n]), n
    raise FileNotFoundError("No trained model in models/. Run: python train.py (or the notebook)")
