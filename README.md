# Airbus vs Boeing Aircraft Classifier

Binary image classifier (Airbus vs Boeing airliners) built with TensorFlow/Keras, comparing a custom CNN against ImageNet transfer learning (ResNet50, MobileNetV2) on a small dataset. Best result: **69.4% test accuracy** (ResNet50 transfer learning) against 50% chance level on a balanced test set.

## Problem

Distinguish Airbus from Boeing commercial aircraft from a single photo. The task is hard with little data: both manufacturers have many visually similar variants, and the discriminating cues (winglets, engine size and placement, nose and window shape) are fine-grained.

## Data

- 600 photos in total, balanced across the two classes: **240 train / 180 validation / 180 test** (found by `image_dataset_from_directory`), resized to 224×224.
- The images are **not included** in this repository. Expected layout: `data/{train,val,test}/{airbus,boeing}/*.jpg` (see [`data/README.md`](data/README.md)).

## Approach

1. **Baseline CNN:** conv/pool stack, then a final configuration with batch normalisation, dropout and a reduced learning rate.
2. **Data augmentation:** flip, rotation, zoom, translation and contrast layers.
3. **Transfer learning:** frozen ResNet50 base with a sigmoid head, then partial fine-tuning of the top 30 layers; MobileNetV2 for comparison.
4. **Shortcut check:** Boeing 737s in Ryanair livery are over-represented, so colour/brightness/saturation augmentation was tried to test whether the model relies on livery. (See known issues below.)
5. **Evaluation:** held-out test set (180 images) plus a qualitative check on 10 unseen photos.

## Results

Test accuracy on the 180-image held-out set (from the notebook outputs):

| Model | Test accuracy |
|---|---|
| Baseline CNN | 60.6% |
| CNN + data augmentation | 51.7% |
| **ResNet50 transfer learning** (saved model) | **69.4%** |
| MobileNetV2 transfer learning | 54.4% |

On 10 unseen example photos the saved model classified 7/10 correctly (see below). The ResNet50 model's validation accuracy plateaued around 0.7–0.75.

![ResNet50 training curves](reports/figures/resnet50_frozen_curves.png)

![Predictions on unseen photos](reports/figures/demo_predictions.png)

## Known issues (as recorded in the notebook)

- Results are modest and from a small dataset; training accuracy reaches ~1.0 for the transfer models, i.e. they overfit. The test set (180 images) gives a wide confidence interval (roughly ±7 percentage points).
- The saved ResNet50 model is the one that was additionally fine-tuned (top 30 layers) in the notebook before evaluation.
- The "ResNet50 + colour augmentation" experiment in the notebook does not train its own model (the training call re-fits the earlier model), so its reported accuracy (53.9%) is not a meaningful result and is excluded from the table above.

## Key learnings and next steps

- Pre-trained features beat a from-scratch CNN by ~9 points on this data, but augmentation alone did not help the scratch model.
- Next: more data and per-model/variant labels, class-balanced sourcing across airlines, k-fold evaluation, confusion-matrix and Grad-CAM analysis, and a corrected augmentation experiment.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# add images under data/ (layout above), then
jupyter lab notebooks/01_model_training.ipynb   # trains and saves models/transfer_convnet.keras
jupyter lab notebooks/02_inference_demo.ipynb   # loads the model; put example photos in data/examples/
```

A GPU is recommended for training. The notebooks were originally run on a hosted GPU runtime; the saved outputs are retained.

## Tech stack

Python, TensorFlow/Keras, NumPy, pandas, Matplotlib, Jupyter.

---
© Darragh O'Keeffe. All rights reserved.
