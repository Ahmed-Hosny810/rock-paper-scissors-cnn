# AI Rock-Paper-Scissors — CNN Image Classification & Hand Gesture Recognition

Computer Vision practical project:

1. **Image classification with CNNs** — classify hand images as *rock*, *paper* or *scissors*, comparing
   - **Model 1:** a custom CNN built and trained from scratch
   - **Model 2:** MobileNetV2 with transfer learning (pretrained on ImageNet, then fine-tuned)
2. **AI Rock-Paper-Scissors game** — play against the computer through the webcam; your gesture is recognised by the CNN.

```
webcam frame ─► MediaPipe finds the hand ─► crop ─► CNN ─► rock / paper / scissors ─► game vs AI
```
MediaPipe is used only to **locate** the hand. **The CNN does the classification.**

## Project structure

| File | Purpose |
|---|---|
| `notebooks/RPS_CNN_Training.ipynb` | Step-by-step: dataset → augmentation → both CNNs → training → evaluation → comparison |
| `config.py` | All settings (paths, image size, epochs, learning rates) |
| `data.py` | Dataset download, loading (`tf.data`), background augmentation |
| `models.py` | The two CNN architectures |
| `train.py` | Training functions + command line training |
| `evaluate.py` | Accuracy, classification report, confusion matrix, plots |
| `vision.py` | Webcam, MediaPipe hand detection and cropping, CNN preprocessing |
| `game.py` | Game rules and the AI opponent |
| `play.py` | The webcam game |
| `predict.py` | Classify image files |
| `collect_data.py` | (Optional) capture your own hand photos for fine-tuning |
| `download_dataset.py` | Downloads the dataset and the MediaPipe hand model |

## Setup (once, needs internet)

```bash
py -3.13 -m venv .venv
source .venv/Scripts/activate        # Git Bash   (PowerShell: .\.venv\Scripts\Activate.ps1)
pip install -r requirements.txt
python download_dataset.py           # dataset + models/hand_landmarker.task
```

## Train

Either open `notebooks/RPS_CNN_Training.ipynb` and run all cells (recommended for the presentation), or:

```bash
python train.py                      # trains both CNNs and compares them
```

Results go to `outputs/` (training curves, confusion matrices, comparison chart, reports) and the models to `models/`.

## Use

```bash
python play.py                       # game with the MobileNetV2 CNN
python play.py --model custom        # game with the custom CNN
python predict.py dataset/test/rock  # classify every image in a folder
```

**Game:** show your hand (a green box follows it) → press **SPACE** → **3, 2, 1** → you and the AI play at the same moment → result → **SPACE** for the next round.
Keys: `SPACE` play · `A` AI mode (smart / random) · `R` reset · `Q` / `Esc` quit.

**AI opponent:** in *random* mode it picks uniformly. In *smart* mode it learns your habits — it counts which move you usually play after each move (a Markov chain), predicts your next move and plays what beats it (with 20% randomness).

## Main techniques

- **CNN layers:** Conv2D, BatchNormalization, ReLU, MaxPooling, Dropout, GlobalAveragePooling, Dense, Softmax
- **Data augmentation:** flip, rotation, zoom, shift, contrast, brightness + **random background replacement**
- **Transfer learning:** frozen pretrained base → train new head → fine-tune top 40 layers with a small learning rate
- **Training control:** validation split, early stopping, learning-rate reduction, best-model checkpoint
- **Evaluation:** test accuracy, precision / recall / F1, confusion matrix, model comparison
- **Real-time inference:** MediaPipe hand localisation + CNN classification, averaged over 3 frames

## Optional: adapt to a new camera / room

```bash
python collect_data.py               # 1 paper, 2 rock, 3 scissors, C auto-capture, Q quit
python train.py --webcam-finetune --model mobilenet
```

Without MediaPipe (fixed box instead): set `USE_HAND_DETECTOR = False` in `config.py`, or run `python play.py --no-hand-detector`.
