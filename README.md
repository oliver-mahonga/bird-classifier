# Bird or Not: transfer learning with Xception

**Unit:** Neural Networks

A binary image classifier that answers one question: *is this picture a bird?*

Instead of training a deep network from scratch (slow, and 2,000 pictures isn't much data),
this project borrows **Xception**, a large convolutional network already trained on
ImageNet's 1.2 million photos. Its convolutional layers have already learned to see edges,
textures, shapes and parts. We keep those frozen, use them to turn each image into a set
of features, and train only a tiny classifier on top. That idea is called **transfer learning**.

```
 64x64 image -> resize 73x73 -> Xception (frozen) -> features 3x3x2048
             -> Flatten -> Dense 128 (ReLU) -> Dropout 0.5 -> Dense 1 (sigmoid) -> P(bird)
```

## Results (what I got on a CPU)

| | |
|---|---|
| Training images | 2,000 (1,000 birds, 1,000 not birds) |
| Held-out validation | 15% of training, stratified |
| Test set (never seen) | 200 images, 100 per class |
| **Test accuracy** | **80%** (86/100 birds found, 74/100 non-birds correct) |

Your numbers will move by a point or two from run to run. That is normal with a small dataset.
Charts are saved to `outputs/` (training curves and confusion matrix).

## Folder layout

```
bird-classifier/
├── config.py             paths and settings in one place
├── common.py             image loading + the Xception feature extractor
├── extract_features.py   step 1: images -> Xception features (cached)
├── train_model.py        step 2: train the small classifier
├── evaluate_model.py     step 3: score on the test set, save charts
├── use_model.py          step 4: classify any images from the terminal
├── app.py + templates/   optional browser demo (drag and drop)
├── setup.sh              one-time environment setup
├── run_all.sh            runs steps 1 to 4
├── training_dataset/     birds/ and not_birds/ (1,000 each)
├── test_dataset/         birds/ and not_birds/ (100 each)
├── sample_images/        bird_1..3.png, not_bird_1..3.png
└── outputs/              model, charts, report (created when you run it)
```

## Run it on Pop!_OS

Open a terminal in the project folder, then:

```bash
# 1. system packages (once)
sudo apt update
sudo apt install -y python3 python3-venv python3-pip

# 2. environment + libraries (once, takes a few minutes: TensorFlow is big)
chmod +x setup.sh run_all.sh
./setup.sh

# 3. everything in one go
./run_all.sh
```

The first run downloads the Xception weights (about 80 MB) automatically, so you need
internet that one time. After that it works offline.

Run the steps one by one if you prefer:

```bash
source .venv/bin/activate
python extract_features.py
python train_model.py
python evaluate_model.py
python use_model.py                      # the 6 sample images
python use_model.py ~/Pictures/robin.jpg # your own picture
```

Browser demo:

```bash
python app.py
# open http://127.0.0.1:5000
```

## Things I changed from the starter code

- **Stratified, shuffled validation split.** The starter used Keras' `validation_split=0.05`,
  which takes the *last* 5% of the data. The images load birds first, then not-birds, so
  that validation set would contain only one class and the accuracy would be meaningless.
- **Labels come from the folder name**, not from checking if "not_bird" is in the file name.
- Model saved as `.keras` (the `.h5` format is legacy in current Keras).
- Fixed a wrong comment: Xception's `preprocess_input` scales pixels to **-1..1**, not 0..1.
- Seeds are fixed so runs are repeatable.

## Troubleshooting

- `No module named 'tensorflow'`: run `source .venv/bin/activate` first.
- `ensurepip is not available` / venv error: `sudo apt install python3-venv`.
- TensorFlow messages about CUDA or "could not find GPU" are harmless; it falls back to CPU.
  The whole pipeline takes a couple of minutes on a normal laptop CPU.
- Weights download fails: check your connection, then re-run `python extract_features.py`.

## Ideas to push accuracy higher

- Fine-tune the last Xception block instead of freezing everything.
- Add data augmentation (flips, small rotations).
- Swap in a bigger input size if you have larger source images.
