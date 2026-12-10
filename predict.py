"""Classify image files with a trained CNN.

    python predict.py dataset/test/rock/testrock01-00.png
    python predict.py my_photo.jpg --model custom --show
    python predict.py some_folder/            # every image in a folder
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from config import CLASS_NAMES, USE_HAND_DETECTOR
from vision import HandLocator, load_cnn, preprocess

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser(description="Classify rock / paper / scissors images.")
    ap.add_argument("path", type=Path, help="An image file or a folder of images")
    ap.add_argument("--model", choices=["custom", "mobilenet"], default=None)
    ap.add_argument("--no-crop", action="store_true", help="Classify the whole image (no hand detection)")
    ap.add_argument("--show", action="store_true", help="Show each image with its prediction")
    args = ap.parse_args()

    files = sorted(p for p in args.path.iterdir() if p.suffix.lower() in IMAGE_EXT) if args.path.is_dir() else [args.path]
    model, name = load_cnn(args.model)
    locator = HandLocator(video=False) if USE_HAND_DETECTOR and not args.no_crop else None

    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"Cannot read {f}")
            continue
        crop, note = img, "whole image"
        if locator:
            box, _ = locator.locate(img)
            if box:
                x1, y1, x2, y2 = box
                crop, note = img[y1:y2, x1:x2], "hand crop"
        probs = model.predict(preprocess(crop), verbose=0)[0]
        i = int(np.argmax(probs))
        detail = "  ".join(f"{c} {p * 100:5.1f}%" for c, p in zip(CLASS_NAMES, probs))
        print(f"{f.name:<30} -> {CLASS_NAMES[i].upper():<8} ({probs[i] * 100:.1f}%)   [{detail}]  ({note}, {name})")
        if args.show:
            shown = img.copy()
            cv2.putText(shown, f"{CLASS_NAMES[i]} {probs[i] * 100:.0f}%", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
            cv2.imshow("prediction (any key = next)", shown)
            if cv2.waitKey(0) & 0xFF in (ord("q"), 27):
                break
    if locator:
        locator.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
