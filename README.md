# Rock-Paper-Scissors Hand Gesture Recognition with CNNs

Image classification of hand gestures (rock, paper, scissors) with a Convolutional Neural Network, and a webcam game against an AI opponent.

## Setup

### Requirements

- [Python 3.13](https://www.python.org/downloads/) (3.10–3.13 also work). On Windows, tick **"Add Python to PATH"** during installation.
- [Git](https://git-scm.com/downloads) (only needed for `git clone`)
- A webcam

### 1. Get the project

**Option A — with Git:**

```bash
git clone https://github.com/<username>/rps-hand-gesture-cnn.git
cd rps-hand-gesture-cnn
```

**Option B — without Git:** on the GitHub page click **Code → Download ZIP**, extract it, then open a terminal inside the extracted folder.

### 2. Create a virtual environment and install the libraries

Windows (Git Bash):

```bash
py -3.13 -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The installation downloads TensorFlow and takes a few minutes. When the environment is active, the terminal prompt starts with `(.venv)`. Activate it again every time you open a new terminal.

If PowerShell says that running scripts is disabled, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 3. Play

```bash
python play.py
```

The trained model (`models/mobilenet_cnn.keras`) and the hand detection model (`models/hand_landmarker.task`) are included, so no training or downloads are needed.

## Playing

Show your hand to the camera and press **SPACE**. After the 3-2-1 countdown, you and the AI play at the same time.

| Key | Action |
|---|---|
| SPACE | Play a round |
| A | Switch AI mode (smart / random) |
| R | Reset the score |
| Q / ESC | Quit |

In smart mode, the AI learns which move you tend to play next and plays the move that beats it.

## Predicting images

```bash
python predict.py photo.jpg --show       # one image
python predict.py my_photos/             # every image in a folder
```

## Retraining (optional)

Only needed to train the model again. This replaces `models/mobilenet_cnn.keras`.

```bash
python download_dataset.py           # downloads the dataset (needs internet)
python train.py                      # or run all cells in notebooks/RPS_CNN_Training.ipynb
```

## Model

**MobileNetV2 with transfer learning** — test accuracy **98.1%** (365 of 372 test images).

- MobileNetV2 pretrained on ImageNet, without its original 1000-class classifier
- New head: GlobalAveragePooling → Dropout(0.3) → Dense(3, softmax)
- Stage 1: base frozen, only the new head is trained (learning rate 1e-3)
- Stage 2: the top 40 layers are fine-tuned (learning rate 1e-5)
- Data augmentation: flip, rotation, zoom, shift, contrast, brightness and random background replacement

## How it works

```
Webcam frame → MediaPipe locates the hand → hand crop → CNN → rock / paper / scissors → game
```

MediaPipe only finds where the hand is. The classification is done by the CNN.

## Project files

| File | Purpose |
|---|---|
| `config.py` | Settings: paths, image size, training and game parameters |
| `download_dataset.py` | Downloads the dataset (only needed for retraining) |
| `data.py` | Loads the dataset and applies background augmentation |
| `models.py` | Builds the MobileNetV2 model |
| `train.py` | Retrains the model and saves it to `models/` |
| `evaluate.py` | Accuracy, classification report, confusion matrix and plots |
| `vision.py` | Webcam, hand detection and image preprocessing |
| `game.py` | Game rules and the AI opponent |
| `play.py` | The webcam game |
| `predict.py` | Classifies image files |
| `notebooks/RPS_CNN_Training.ipynb` | Step-by-step training and evaluation |
| `models/` | Trained model and the hand detection model |
| `assets/` | The three images shown for the AI's move |
| `outputs/` | Training curves, confusion matrix and report |

## Dataset

[Rock Paper Scissors dataset](https://laurencemoroney.com/datasets.html) by Laurence Moroney: 2,520 training images and 372 test images.
