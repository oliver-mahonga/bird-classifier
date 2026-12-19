"""Step 4: ask the model about any picture.

    python use_model.py                         # the six sample images
    python use_model.py my_photo.png other.jpg  # your own files
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras

from common import build_feature_extractor, load_single_image
from config import MODEL_FILE, ROOT


def main():
    if not MODEL_FILE.exists():
        raise SystemExit("No trained model yet. Run train_model.py first.")

    paths = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "sample_images").glob("*.png"))

    extractor = build_feature_extractor()
    model = keras.models.load_model(MODEL_FILE)

    print(f"\n{'image':<22}{'P(bird)':>9}   verdict")
    print("-" * 46)
    for path in paths:
        features = extractor.predict(load_single_image(path), verbose=0)
        p = float(model.predict(features, verbose=0)[0][0])
        verdict = "BIRD" if p > 0.5 else "not a bird"
        print(f"{path.name:<22}{p:>8.1%}   {verdict}")


if __name__ == "__main__":
    main()
