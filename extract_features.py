"""Step 1: run every training image through Xception and save the features.

Doing this once and caching the result means training the classifier in
step 2 takes seconds instead of minutes.
"""
import joblib

from common import build_feature_extractor, load_folder, prepare
from config import FEATURES_FILE, LABELS_FILE, OUT_DIR, TRAIN_DIR


def main():
    OUT_DIR.mkdir(exist_ok=True)

    print("Loading training images...")
    x_train, y_train = load_folder(TRAIN_DIR)
    print(f"  {len(x_train)} images, {int(y_train.sum())} birds, "
          f"{int((y_train == 0).sum())} not birds")

    x_train = prepare(x_train)

    print("Extracting features with Xception (pre-trained on ImageNet)...")
    extractor = build_feature_extractor()
    features = extractor.predict(x_train, batch_size=64, verbose=1)
    print(f"  feature shape per image: {features.shape[1:]}")

    joblib.dump(features, FEATURES_FILE)
    joblib.dump(y_train, LABELS_FILE)
    print(f"Saved features to {FEATURES_FILE.relative_to(FEATURES_FILE.parents[1])}")


if __name__ == "__main__":
    main()
