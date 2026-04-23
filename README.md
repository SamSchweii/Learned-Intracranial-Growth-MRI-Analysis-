# Brain Tumor Classification from MRI Slices

Python project for classifying brain MRI slices into four categories:

- `glioma`
- `meningioma`
- `pituitary`
- `notumor`

The project uses PyTorch and the Kaggle dataset by Masoud Nickparvar:
[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

## Overview

This repository includes:

- supervised MRI slice classification with ResNet-based models
- automatic train/validation/test handling
- command-line scripts for training, evaluation, and single-image prediction
- Grad-CAM heatmaps for model interpretability
- Jupyter notebooks for local use and Google Colab

Grad-CAM is included as an interpretation aid only. It is not a segmentation model and should not be treated as pixel-accurate tumor outlining.

## Repository Structure

```text
.
├── README.md
├── pyproject.toml
├── requirements.txt
├── notebooks/
│   ├── brain_tumor_classification.ipynb
│   └── brain_tumor_classification_colab.ipynb
└── src/brain_tumor_classifier/
    ├── config.py
    ├── data.py
    ├── download.py
    ├── engine.py
    ├── evaluate.py
    ├── gradcam.py
    ├── model.py
    ├── predict.py
    ├── train.py
    └── utils.py
```

## Dataset

Expected extracted dataset layout:

```text
data/raw/brain_tumor_mri/
  Training/
    glioma/
    meningioma/
    pituitary/
    notumor/
  Testing/
    glioma/
    meningioma/
    pituitary/
    notumor/
```

The Kaggle page currently describes the dataset as a balanced four-class MRI image dataset with predefined `Training/` and `Testing/` folders.

### Download Options

If you want the project to download the dataset from Kaggle:

```bash
brain-tumor-download-data --data-dir data/raw/brain_tumor_mri
```

Kaggle authentication can be provided with either:

- `~/.kaggle/kaggle.json`
- `KAGGLE_USERNAME` and `KAGGLE_KEY`

If you prefer a public direct zip URL:

```bash
brain-tumor-download-data \
  --data-dir data/raw/brain_tumor_mri \
  --zip-url https://your-host.example.com/brain_tumor_mri.zip
```

## Installation

Option 1, editable install:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
python -m pip install notebook
```

Option 2, requirements file:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Notebooks

- Local notebook: [`notebooks/brain_tumor_classification.ipynb`](notebooks/brain_tumor_classification.ipynb)
- Google Colab notebook: [`notebooks/brain_tumor_classification_colab.ipynb`](notebooks/brain_tumor_classification_colab.ipynb)

## Training

```bash
brain-tumor-train \
  --data-dir data/raw/brain_tumor_mri \
  --output-dir artifacts \
  --epochs 15 \
  --batch-size 32
```

Useful options:

- `--architecture resnet18`
- `--architecture efficientnet_b0`
- `--pretrained`
- `--val-split 0.15`
- `--device cpu` or `--device cuda`

Training creates a timestamped run directory under `artifacts/` with:

- `best_model.pt`
- `last_model.pt`
- `config.json`
- `history.json`
- `training_curves.png`

## Evaluation

Run evaluation on the held-out test set:

```bash
brain-tumor-evaluate \
  --checkpoint artifacts/<run_timestamp>/best_model.pt \
  --data-dir data/raw/brain_tumor_mri
```

This writes:

- `test_metrics.json`
- `confusion_matrix.png`

## Prediction And Visualization

Predict one MRI slice and optionally save a Grad-CAM visualization:

```bash
brain-tumor-predict \
  --checkpoint artifacts/<run_timestamp>/best_model.pt \
  --image-path path/to/mri_slice.jpg \
  --overlay-path artifacts/prediction_overlay.png
```

The prediction command prints:

- predicted class
- confidence for the top class
- probabilities for all four classes

If `--overlay-path` is provided, it also saves a Grad-CAM overlay that highlights the image regions that most influenced the model.

## Main Scripts

The core analysis and visualization code lives in these modules:

- `src/brain_tumor_classifier/download.py`: dataset download helpers for Kaggle or direct zip URLs
- `src/brain_tumor_classifier/data.py`: dataset loading, transforms, train/validation splitting, and test loader creation
- `src/brain_tumor_classifier/model.py`: ResNet-18 and EfficientNet-B0 model setup
- `src/brain_tumor_classifier/engine.py`: train and evaluation loops
- `src/brain_tumor_classifier/train.py`: end-to-end training entry point
- `src/brain_tumor_classifier/evaluate.py`: test-set metrics and confusion matrix generation
- `src/brain_tumor_classifier/predict.py`: single-image prediction and probability reporting
- `src/brain_tumor_classifier/gradcam.py`: Grad-CAM heatmap generation and overlay visualization

## Notes And Limitations

- This is a 2D MRI slice classifier, not a full 3D volumetric diagnostic system.
- The model predicts dataset categories, not full clinical diagnoses or tumor grade.
- Grad-CAM improves interpretability but does not guarantee clinically meaningful attention.
- A stronger backbone or pretrained weights may improve performance, especially on the glioma class.
- Do not use this project for clinical decision-making.
