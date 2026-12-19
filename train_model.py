"""Step 2: train a small classifier on top of the saved Xception features."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
from keras import layers
from sklearn.model_selection import train_test_split

from config import (EPOCHS, FEATURES_FILE, HISTORY_PLOT, LABELS_FILE,
                    MODEL_FILE, SEED, VAL_SPLIT)


def build_model(input_shape):
    model = keras.Sequential([
        keras.Input(shape=input_shape),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),  # randomly drops half the units so it can't just memorise
        layers.Dense(1, activation="sigmoid"),  # one number: P(bird)
    ])
    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def plot_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    epochs = range(1, len(history["loss"]) + 1)

    ax1.plot(epochs, history["loss"], label="train", color="#2f6f5e", lw=2)
    ax1.plot(epochs, history["val_loss"], label="validation", color="#c8643b", lw=2)
    ax1.set_title("Loss")
    ax1.set_xlabel("epoch")

    ax2.plot(epochs, history["accuracy"], label="train", color="#2f6f5e", lw=2)
    ax2.plot(epochs, history["val_accuracy"], label="validation", color="#c8643b", lw=2)
    ax2.set_title("Accuracy")
    ax2.set_xlabel("epoch")

    for ax in (ax1, ax2):
        ax.grid(alpha=0.25)
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(HISTORY_PLOT, dpi=150)
    plt.close(fig)


def main():
    x = joblib.load(FEATURES_FILE)
    y = joblib.load(LABELS_FILE)

    # The images were loaded folder by folder (all birds, then all not-birds).
    # Keras' validation_split just chops off the end of the data, which would
    # give a validation set of only one class. So we split ourselves, shuffled
    # and balanced between the two classes.
    x_tr, x_val, y_tr, y_val = train_test_split(
        x, y, test_size=VAL_SPLIT, stratify=y, random_state=SEED
    )
    print(f"Training on {len(x_tr)} samples, validating on {len(x_val)}")

    keras.utils.set_random_seed(SEED)
    model = build_model(x.shape[1:])
    model.summary()

    history = model.fit(
        x_tr, y_tr,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=32,
        shuffle=True,
        verbose=2,
    )

    model.save(MODEL_FILE)
    plot_history(history.history)
    best = np.max(history.history["val_accuracy"])
    print(f"\nBest validation accuracy: {best:.1%}")
    print(f"Model saved to outputs/{MODEL_FILE.name}")


if __name__ == "__main__":
    main()
