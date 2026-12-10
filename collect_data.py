"""Capture photos of YOUR hand to adapt the CNN to your camera (optional).

The hand crop (same crop the game uses) is saved to dataset/train/<class>/cam_*.jpg
and every 5th photo to dataset/test/<class>/.
Then run:  python train.py --webcam-finetune

Keys: 1 paper | 2 rock | 3 scissors | SPACE one photo | C auto-capture on/off | Q quit
"""

import time

import cv2

from config import CLASS_NAMES, IMG_SIZE, TEST_DIR, TRAIN_DIR, USE_HAND_DETECTOR
from vision import HandLocator, draw_points, open_camera


def main():
    for split in (TRAIN_DIR, TEST_DIR):
        for cls in CLASS_NAMES:
            (split / cls).mkdir(parents=True, exist_ok=True)

    locator = HandLocator(use_detector=USE_HAND_DETECTOR)
    cap = open_camera()
    keys = {ord("1"): "paper", ord("2"): "rock", ord("3"): "scissors"}
    active, auto, saved, last = "rock", False, 0, 0.0
    print(__doc__)

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        box, points = locator.locate(frame)
        now = time.time()

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in keys:
            active, auto = keys[key], False
        elif key == ord("c"):
            auto = not auto
        save = key == ord(" ") or (auto and now - last >= 0.2)

        if save and box is not None:
            x1, y1, x2, y2 = box
            saved, last = saved + 1, now
            split = TEST_DIR if saved % 5 == 0 else TRAIN_DIR
            cv2.imwrite(str(split / active / f"cam_{active}_{int(now * 1000)}.jpg"),
                        cv2.resize(frame[y1:y2, x1:x2], IMG_SIZE, interpolation=cv2.INTER_AREA))

        view = frame.copy()
        if box is not None:
            x1, y1, x2, y2 = box
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 255) if auto else (0, 255, 0), 2)
            if points:
                draw_points(view, points)
        else:
            cv2.putText(view, "No hand - nothing saved", (20, view.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        counts = {c: len(list((TRAIN_DIR / c).glob("cam_*"))) for c in CLASS_NAMES}
        cv2.rectangle(view, (10, 10), (300, 150), (30, 30, 30), -1)
        cv2.putText(view, f"Active: {active.upper()}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(view, f"Auto-capture: {'ON' if auto else 'OFF'} (C)", (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        for i, c in enumerate(CLASS_NAMES):
            cv2.putText(view, f"{c}: {counts[c]}", (20, 96 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("Collect hand photos", view)

    cap.release()
    locator.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
