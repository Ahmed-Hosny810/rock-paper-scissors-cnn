"""Webcam Rock-Paper-Scissors game against the AI, using the CNN to recognise the player's hand.

Usage: python play.py [--ai smart|random] [--no-hand-detector]
Keys: SPACE play, A switch AI mode, R reset, Q/ESC quit
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from config import CLASS_NAMES, COUNTDOWN_SECONDS, INPUT_SHAPE, MIN_CONFIDENCE, TEST_DIR, USE_HAND_DETECTOR
from game import AIOpponent, decide_winner
from vision import HandLocator, draw_points, fixed_box, load_cnn, open_camera, preprocess

WINDOW = "AI Rock Paper Scissors - CNN"
SHOOT_FRAMES = 3
SHOOT_TIMEOUT = 0.8
PANEL_W = 320
AI_IMG = 200
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FONT = cv2.FONT_HERSHEY_SIMPLEX

WHITE, GREY, YELLOW = (255, 255, 255), (160, 160, 165), (0, 220, 255)
GREEN, RED = (0, 220, 90), (70, 80, 255)
PANEL_BG, BOX_BG = (30, 32, 38), (45, 48, 56)
RESULT_TEXT = {"player": ("YOU WIN!", GREEN), "ai": ("AI WINS!", RED), "draw": ("DRAW!", YELLOW)}


def text_c(img, text, cx, cy, scale, color, thick=2, outline=True):
    """Draw centred text with an optional outline."""
    (w, h), _ = cv2.getTextSize(text, FONT, scale, thick)
    org = (int(cx - w / 2), int(cy + h / 2))
    if outline:
        cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def bottom_bar(img, text, color=WHITE):
    """Draw a message bar at the bottom of the frame."""
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, h - 48), (w, h), (20, 20, 20), -1)
    text_c(img, text, w // 2, h - 24, 0.7, color, 2, outline=False)


def load_ai_images() -> dict:
    """Load one image per class to show the AI's move (assets/ first, then the dataset)."""
    imgs = {}
    for cls in CLASS_NAMES:
        files = [ASSETS_DIR / f"{cls}.png"] if (ASSETS_DIR / f"{cls}.png").is_file() else []
        if not files and (TEST_DIR / cls).exists():
            files = sorted(p for p in (TEST_DIR / cls).glob("*") if p.is_file())
        img = cv2.imread(str(files[0])) if files else None
        imgs[cls] = cv2.resize(img, (AI_IMG, AI_IMG)) if img is not None else None
    return imgs


def draw_icon(panel, move, cx, cy):
    """Draw a simple shape when no dataset image is available."""
    if move == "rock":
        cv2.circle(panel, (cx, cy), 55, (220, 180, 60), -1)
    elif move == "paper":
        cv2.rectangle(panel, (cx - 45, cy - 58), (cx + 45, cy + 58), (60, 200, 120), -1)
    else:
        cv2.line(panel, (cx - 40, cy + 50), (cx + 40, cy - 50), (80, 160, 255), 10)
        cv2.line(panel, (cx + 40, cy + 50), (cx - 40, cy - 50), (80, 160, 255), 10)


def build_panel(h, state, result, scores, ai_imgs, ai_mode):
    """Draw the right-hand panel: AI move, result and score."""
    panel = np.full((h, PANEL_W, 3), PANEL_BG, np.uint8)
    cx = PANEL_W // 2
    text_c(panel, "AI", cx, 28, 0.9, YELLOW, 2, False)

    x0, y0 = (PANEL_W - AI_IMG) // 2, 56
    cv2.rectangle(panel, (x0 - 3, y0 - 3), (x0 + AI_IMG + 3, y0 + AI_IMG + 3), (90, 95, 110), 2)
    ai_move = result["ai"] if state == "result" and result and result["ok"] else None
    if ai_move:
        if ai_imgs.get(ai_move) is not None:
            panel[y0:y0 + AI_IMG, x0:x0 + AI_IMG] = ai_imgs[ai_move]
        else:
            draw_icon(panel, ai_move, cx, y0 + AI_IMG // 2)
        text_c(panel, f"AI: {ai_move.upper()}", cx, y0 + AI_IMG + 26, 0.75, WHITE, 2, False)
    else:
        cv2.rectangle(panel, (x0, y0), (x0 + AI_IMG, y0 + AI_IMG), BOX_BG, -1)
        text_c(panel, "?", cx, y0 + AI_IMG // 2, 3.0, GREY, 5, False)
        label = "AI is ready..." if state in ("countdown", "shoot") else "AI is waiting..."
        text_c(panel, label, cx, y0 + AI_IMG + 26, 0.6, GREY, 1, False)

    by = y0 + AI_IMG + 48
    cv2.rectangle(panel, (16, by), (PANEL_W - 16, by + 50), BOX_BG, -1)
    if state == "result" and result:
        if result["ok"]:
            t, c = RESULT_TEXT[result["winner"]]
            text_c(panel, t, cx, by + 25, 1.0, c, 2, False)
        else:
            text_c(panel, "Round not counted", cx, by + 25, 0.7, GREY, 2, False)
    else:
        text_c(panel, "-", cx, by + 25, 0.9, GREY, 2, False)

    sy = by + 74
    text_c(panel, f"YOU {scores['player']}   DRAW {scores['draw']}   AI {scores['ai']}", cx, sy, 0.6, WHITE, 2, False)
    text_c(panel, f"AI mode: {ai_mode.upper()}", cx, sy + 28, 0.45, GREY, 1, False)
    text_c(panel, "SPACE play  A mode  R reset  Q quit", cx, h - 16, 0.45, GREY, 1, False)
    return panel


def main():
    """Run the game loop."""
    ap = argparse.ArgumentParser(description="Play Rock-Paper-Scissors against the AI.")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-hand-detector", action="store_true", help="Use a fixed box instead of MediaPipe")
    ap.add_argument("--ai", choices=["smart", "random"], default="smart")
    args = ap.parse_args()

    model = load_cnn()

    @tf.function(input_signature=[tf.TensorSpec([1, *INPUT_SHAPE], tf.float32)])
    def infer(x):
        return model(x, training=False)

    infer(tf.zeros([1, *INPUT_SHAPE]))   # warm-up

    locator = HandLocator(use_detector=USE_HAND_DETECTOR and not args.no_hand_detector)
    ai = AIOpponent(mode=args.ai)
    ai_imgs = load_ai_images()
    cap = open_camera(args.camera)

    scores = {"player": 0, "draw": 0, "ai": 0}
    state, result = "idle", None   # idle -> countdown -> shoot -> result
    t_count = t_shoot = 0.0
    shoot_probs, frozen, frozen_box = [], None, None
    fails = 0
    print("Keys: SPACE play, A switch AI mode, R reset, Q/ESC quit")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            fails += 1
            if fails > 30:
                print("Lost camera feed.")
                break
            time.sleep(0.03)
            continue
        fails = 0
        frame = cv2.flip(frame, 1)
        now = time.time()

        box, points = locator.locate(frame) if state != "result" else (None, None)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            scores = {"player": 0, "draw": 0, "ai": 0}
            ai.reset()
            state, result = "idle", None
        elif key == ord("a"):
            ai.toggle_mode()
        elif key == ord(" ") and state in ("idle", "result"):
            state, t_count, result = "countdown", now, None

        if state == "countdown" and now - t_count >= COUNTDOWN_SECONDS:
            state, t_shoot, shoot_probs, frozen_box = "shoot", now, [], None

        if state == "shoot":
            if box is not None:
                x1, y1, x2, y2 = box
                shoot_probs.append(infer(preprocess(frame[y1:y2, x1:x2])).numpy()[0])
                frozen_box = box
            if len(shoot_probs) >= SHOOT_FRAMES or now - t_shoot > SHOOT_TIMEOUT:
                result = {"ok": False, "player": None, "conf": 0.0, "ai": None, "winner": None}
                if shoot_probs:
                    probs = np.mean(shoot_probs, axis=0)
                    idx = int(np.argmax(probs))
                    result.update(player=CLASS_NAMES[idx], conf=float(probs[idx]))
                    if result["conf"] >= MIN_CONFIDENCE:
                        ai_move = ai.choose()
                        winner = decide_winner(result["player"], ai_move)
                        ai.observe(result["player"])
                        scores[winner] += 1
                        result.update(ok=True, ai=ai_move, winner=winner)
                frozen, state = frame.copy(), "result"

        # Draw
        view = frozen.copy() if state == "result" else frame
        fh, fw = view.shape[:2]
        shown_box = frozen_box if state == "result" else box
        color = YELLOW if state in ("countdown", "shoot") else GREEN
        if shown_box is not None:
            x1, y1, x2, y2 = shown_box
            cv2.rectangle(view, (x1, y1), (x2, y2), color, 3)
            if points:
                draw_points(view, points)
        else:
            x1, y1, x2, y2 = fixed_box(view.shape)
            cv2.rectangle(view, (x1, y1), (x2, y2), GREY, 1)
        bcx, bcy = (x1 + x2) // 2, (y1 + y2) // 2
        label_y = y1 - 18 if y1 > 40 else min(y2 + 24, fh - 70)

        if state == "idle":
            if shown_box is None:
                text_c(view, "Show your hand", bcx, bcy, 0.8, GREY, 2)
            else:
                text_c(view, "Hand found", bcx, label_y, 0.6, GREEN, 2)
            bottom_bar(view, "Press SPACE to play")
        elif state == "countdown":
            n = max(1, COUNTDOWN_SECONDS - int(now - t_count))
            text_c(view, str(n), fw // 2, fh // 2 - 20, 5.0, YELLOW, 10)
            bottom_bar(view, "Get ready...", YELLOW)
        elif state == "shoot":
            text_c(view, "SHOOT!", fw // 2, fh // 2 - 20, 2.0, YELLOW, 5)
        elif state == "result" and result:
            if result["ok"]:
                text_c(view, f"You: {result['player'].upper()} ({result['conf'] * 100:.0f}%)", bcx, label_y, 0.7, WHITE, 2)
                t, c = RESULT_TEXT[result["winner"]]
                text_c(view, t, fw // 2, 40, 1.3, c, 3)
            elif result["player"] is None:
                text_c(view, "No hand detected", fw // 2, 40, 1.0, RED, 2)
            else:
                text_c(view, f"Not sure ({result['player']} {result['conf'] * 100:.0f}%)", fw // 2, 40, 0.9, RED, 2)
            bottom_bar(view, "Press SPACE for the next round")

        panel = build_panel(fh, state, result, scores, ai_imgs, ai.mode)
        cv2.imshow(WINDOW, np.hstack([view, panel]))

    cap.release()
    locator.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
