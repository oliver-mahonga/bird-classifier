"""Step 3: score the trained model on images it has never seen."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from common import build_feature_extractor, load_folder, prepare
from config import CONFUSION_PLOT, MODEL_FILE, REPORT_FILE, TEST_DIR


def plot_confusion(cm):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(cm, cmap="Greens")
    names = ["not bird", "bird"]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title("Confusion matrix (test set)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "#222")
    fig.tight_layout()
    fig.savefig(CONFUSION_PLOT, dpi=150)
    plt.close(fig)


def main():
    if not MODEL_FILE.exists():
        raise SystemExit("No trained model yet. Run extract_features.py and train_model.py first.")

    x_test, y_test = load_folder(TEST_DIR)
    x_test = prepare(x_test)
    print(f"Loaded {len(x_test)} test images")

    extractor = build_feature_extractor()
    model = keras.models.load_model(MODEL_FILE)

    features = extractor.predict(x_test, batch_size=64, verbose=0)
    probs = model.predict(features, verbose=0).ravel()
    preds = (probs > 0.5).astype(int)  # more than 50% sure -> call it a bird

    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()
    report = classification_report(y_test, preds, target_names=["not bird", "bird"], digits=3)
    accuracy = (tp + tn) / len(y_test)

    text = (
        f"True positives : {tp}\n"
        f"True negatives : {tn}\n"
        f"False positives: {fp}  (not-birds called birds)\n"
        f"False negatives: {fn}  (birds missed)\n\n"
        f"Accuracy: {accuracy:.1%}\n\n{report}"
    )
    print(text)

    REPORT_FILE.write_text(text)
    plot_confusion(cm)
    print("Saved outputs/evaluation_report.txt and outputs/confusion_matrix.png")


if __name__ == "__main__":
    main()
