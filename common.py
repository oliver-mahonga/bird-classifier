"""Helpers used by more than one script."""
import os

# TensorFlow is chatty. Keep the console readable.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from keras.applications import xception
from keras.utils import img_to_array, load_img

from config import CLASSES, IMG_SIZE


def load_folder(folder):
    """Read every png in `folder/<class_name>/` and return (images, labels).

    The label comes from the sub-folder name (birds -> 1, not_birds -> 0),
    so it doesn't depend on how the individual files are named.
    """
    images, labels = [], []
    for class_name, label in CLASSES.items():
        files = sorted((folder / class_name).glob("*.png"))
        if not files:
            raise SystemExit(f"No images found in {folder / class_name}")
        for path in files:
            img = load_img(path, target_size=IMG_SIZE)
            images.append(img_to_array(img))
            labels.append(label)
    return np.array(images), np.array(labels)


def prepare(images):
    """Scale pixels the way Xception was trained (values end up in -1..1)."""
    return xception.preprocess_input(images.copy())


def build_feature_extractor():
    """Xception without its classifier head, frozen, with ImageNet weights.

    We never train this part. It just turns a picture into a stack of
    feature maps that our small classifier can learn from.
    """
    base = xception.Xception(
        weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3)
    )
    base.trainable = False
    return base


def load_single_image(path):
    """Load one image file as a batch of one, ready for the extractor."""
    img = load_img(path, target_size=IMG_SIZE)
    arr = np.expand_dims(img_to_array(img), axis=0)
    return prepare(arr)
