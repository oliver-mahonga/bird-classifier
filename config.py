"""Shared settings so every script agrees on paths and sizes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

TRAIN_DIR = ROOT / "training_dataset"
TEST_DIR = ROOT / "test_dataset"
OUT_DIR = ROOT / "outputs"

# Xception wants at least 71x71 pixels. Our pictures are 64x64, so we
# scale them up slightly to 73x73 (this is what the exercise specifies).
IMG_SIZE = (73, 73)

# Class names -> numeric label. Folder names must match these.
CLASSES = {"not_birds": 0, "birds": 1}

# Output files
FEATURES_FILE = OUT_DIR / "x_train.dat"
LABELS_FILE = OUT_DIR / "y_train.dat"
MODEL_FILE = OUT_DIR / "bird_feature_classifier_model.keras"
HISTORY_PLOT = OUT_DIR / "training_curves.png"
CONFUSION_PLOT = OUT_DIR / "confusion_matrix.png"
REPORT_FILE = OUT_DIR / "evaluation_report.txt"

# Training settings
EPOCHS = 10
VAL_SPLIT = 0.15
SEED = 42
