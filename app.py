"""Web demo for the bird classifier.

    python app.py      then open http://127.0.0.1:5000
"""
import base64
import io
import os
import random
import re

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from keras.utils import img_to_array
from PIL import Image, UnidentifiedImageError

from common import build_feature_extractor, prepare
from config import CLASSES, IMG_SIZE, MODEL_FILE, OUT_DIR, REPORT_FILE, ROOT, TEST_DIR

if not MODEL_FILE.exists():
    raise SystemExit("No trained model yet. Run ./run_all.sh (or train_model.py) first.")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload cap

# Load both networks once at start-up, not on every request.
extractor = build_feature_extractor()
classifier = keras.models.load_model(MODEL_FILE)

SAMPLE_DIR = ROOT / "sample_images"


def score(pil_image):
    """P(bird) for one PIL image."""
    # nearest-neighbour matches how Keras load_img resized the training images
    img = pil_image.convert("RGB").resize(IMG_SIZE, Image.NEAREST)
    batch = prepare(np.expand_dims(img_to_array(img), axis=0))
    features = extractor.predict(batch, verbose=0)
    return float(classifier.predict(features, verbose=0)[0][0])


def read_stats():
    """Pull the numbers out of the report written by evaluate_model.py."""
    if not REPORT_FILE.exists():
        return None
    text = REPORT_FILE.read_text()
    grab = lambda label: int(re.search(label + r"\s*:\s*(\d+)", text).group(1))
    # anchor to line start so "bird" doesn't match the "not bird" row
    row = lambda name: [float(x) for x in re.search(
        r"^\s*" + name + r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)", text, re.M).groups()[:3]]
    tp, tn, fp, fn = (grab(k) for k in
                      ("True positives", "True negatives", "False positives", "False negatives"))
    total = tp + tn + fp + fn
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "total": total,
        "accuracy": (tp + tn) / total,
        "bird": dict(zip(("precision", "recall", "f1"), row("bird"))),
        "not_bird": dict(zip(("precision", "recall", "f1"), row("not bird"))),
    }


def data_uri(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


@app.get("/")
def index():
    return render_template(
        "index.html",
        stats=read_stats(),
        samples=sorted(p.name for p in SAMPLE_DIR.glob("*.png")),
        has_curves=(OUT_DIR / "training_curves.png").exists(),
    )


@app.get("/sample/<name>")
def sample(name):
    return send_from_directory(SAMPLE_DIR, name)


@app.get("/outputs/<name>")
def output_file(name):
    return send_from_directory(OUT_DIR, name)


@app.post("/predict")
def predict():
    upload = request.files.get("image")
    if upload is None or upload.filename == "":
        return jsonify(error="No image received."), 400
    try:
        img = Image.open(io.BytesIO(upload.read()))
    except (UnidentifiedImageError, OSError):
        return jsonify(error="That file doesn't look like an image."), 400
    p = score(img)
    return jsonify(p_bird=p, is_bird=p > 0.5)


@app.get("/api/random-test")
def random_test():
    """Classify a random handful of the held-out test images."""
    n = min(int(request.args.get("n", 12)), 24)
    files = [(f, label) for name, label in CLASSES.items()
             for f in (TEST_DIR / name).glob("*.png")]
    if not files:
        abort(404)
    out = []
    for path, truth in random.sample(files, min(n, len(files))):
        p = score(Image.open(path))
        out.append({"src": data_uri(path), "truth": truth, "p_bird": p,
                    "correct": (p > 0.5) == bool(truth)})
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)