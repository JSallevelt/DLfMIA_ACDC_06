# Automated Cardiac Diagnosis Challenge (ACDC)

**Course:** Deep Learning for Medical Image Analysis  
**Institution:** University of Twente, The Netherlands  
**Date:** March 2026

**Authors:**
- Witek M. Bosman (2392259) — M-BME
- Mara L. van der Kuij (2736934) — M-TM
- Ruvarashe Hungwe (3425428) — M-BME
- Joppe C.J. Sallevelt (3072363) — M-BME

---

## Overview

This project implements an automated cardiac diagnosis pipeline for the [ACDC challenge](https://www.creatis.insa-lyon.fr/Challenge/acdc/). It consists of two sequential tasks:

1. **Segmentation** — A 3D U-Net that segments cardiac structures (Right Ventricle, Myocardium, and Left Ventricle) from MRI volumes.
2. **Classification** — A Random Forest classifier that predicts a patient's cardiac condition (NOR, DCM, HCM, MINF, RV) based on features extracted from the segmentation output.

---

## Project Structure

```
DLfMIA/
├── configs/
│   └── config.yaml                        # Central configuration file
├── data/
│   └── preprocessing.py                   # Data loading and augmentation
├── database/
│   ├── metrics/
│   │   ├── classification/
│   │   │   └── baseline_classification/
│   │   │       └── classification_metrics.csv
│   │   └── segmentation/
│   │       └── final_model/
│   │           └── segmentation_metrics.csv
│   ├── models/
│   │   ├── classification/
│   │   │   └── baseline_classification.pkl
│   │   └── segmentation/
│   │       ├── base_model.pth
│   │       ├── final_model.pth
│   │       ├── improved_augmentations.pth
│   │       ├── improved_augmentations_500_epochs.pth
│   │       ├── More Channels.pth
│   │       ├── only_ED.pth
│   │       ├── only_ES.pth
│   │       └── run2.pth
│   ├── output/
│   │   ├── classification/
│   │   │   └── baseline_classification/
│   │   │       └── baseline_classification_predictions.csv
│   │   └── segmentation/
│   │       ├── base_model/
│   │       ├── final_model/
│   │       ├── improved_augmentations/
│   │       ├── improved_augmentations_500_epochs/
│   │       ├── More Channels/
│   │       ├── only_ED/
│   │       └── run2/
│   ├── testing/
│   │   ├── patient101/ ... patient150/
│   └── training/
│       ├── patient001/ ... patient100/
├── inference/
│   └── inferences.py                      # Inference logic for both tasks
├── models/
│   └── models.py                          # Model definitions
├── training/
│   └── trainers.py                        # Training loops for both tasks
└── utils/
    ├── accuracy_calc_classification.py    # Post-hoc classification metrics
    ├── accuracy_calc_segmentation.py      # Post-hoc segmentation metrics
    ├── losses.py                          # Loss function definitions
    └── wandb_logger.py                    # Weights & Biases logging
```

---

## Getting Started

### Requirements

Install all dependencies in a new environment with:

```bash
pip install -r requirements.txt
```

### Dataset

The ACDC dataset should be placed in the `database/` directory. Training data (patients 001–100) goes in `database/training/` and test data (patients 101–150) goes in `database/testing/`. Each patient folder should follow the standard ACDC structure with `.nii.gz` MRI volumes and ground truth segmentation files.

---

## Configuration

All settings are controlled through `configs/config.yaml`. The two top-level keys that must be set before running are:

```yaml
mode: train   # "train" or "run"
task: segmentation  # "segmentation" or "classification"
```

The remaining settings are split into `segmentation:` and `classification:` sections. Key parameters include:

**Segmentation**
- `model.channels` / `model.strides` — U-Net architecture
- `training.epochs`, `training.learning_rate`, `training.batch_size`
- `augmentation.augmentation_version` — `"baseline"` or `"improved"`
- `data.training_dir` / `data.inference_dir` / `data.output_dir`

**Classification**
- `model.n_estimators`, `model.max_depth` — Random Forest hyperparameters
- `data.inference_dir` — should point to the segmentation output folder used as input features

---

## Running the Pipeline

All tasks are launched through `main.py`:

```bash
python main.py
```

The behaviour depends on the `task` and `mode` values in `config.yaml`.

### Step 1 — Train the segmentation model

```yaml
task: segmentation
mode: train
```

This trains the 3D U-Net on the training set, logs metrics to Weights & Biases, and saves the model to `database/models/segmentation/`.

### Step 2 — Run segmentation inference

```yaml
task: segmentation
mode: run
```

This loads the saved model and generates segmentation masks (`.nii.gz`) for the test set. Output is saved to `database/output/segmentation/<model_name>/`.

### Step 3 — Train the classification model

```yaml
task: classification
mode: train
```

This extracts features from the segmentation output and trains a Random Forest classifier. The model is saved to `database/models/classification/`.

### Step 4 — Run classification inference

```yaml
task: classification
mode: run
```

This runs the classifier on the test set and saves predictions to `database/output/classification/<model_name>/<model_name>_predictions.csv`.

---

## Evaluating Results

Two standalone utility scripts are provided for computing evaluation metrics after inference. Both use a file browser window for selecting input paths.

### Segmentation metrics

```bash
python utils/accuracy_calc_segmentation.py
```

A window will ask you to select the ground truth directory, followed by the predictions directory. The script matches files by name, computes Dice, Sensitivity, and Specificity per label (RV, MYO, LV) for every patient frame, and saves a summary CSV to:

```
database/metrics/segmentation/<model_name>/segmentation_metrics.csv
```

### Classification metrics

```bash
python utils/accuracy_calc_classification.py
```

A window will ask you to select the predictions CSV produced during inference. The script computes per-class and binary (Disease vs. NOR) Sensitivity, Specificity, and Precision, and saves the results to:

```
database/metrics/classification/<model_name>/classification_metrics.csv
```

---

## Models

| Model file | Description |
|---|---|
| `base_model.pth` | Initial U-Net baseline |
| `run2.pth` | Second training run |
| `improved_augmentations.pth` | Baseline with improved augmentation |
| `improved_augmentations_500_epochs.pth` | Improved augmentation, 500 epochs |
| `More Channels.pth` | Wider U-Net architecture |
| `only_ED.pth` | Trained on end-diastolic frames only |
| `only_ES.pth` | Trained on end-systolic frames only |
| `final_model.pth` | Best-performing segmentation model |
| `baseline_classification.pkl` | Random Forest classification model |

To switch between models, update `model.name` in `config.yaml` to match the desired filename (without extension).

---

## Weights & Biases Logging

Training runs are automatically logged to [Weights & Biases](https://wandb.ai). Configure the project name and run name under the `wandb:` section of `config.yaml`:

```yaml
wandb:
  project: ACDC-segmentation
  run_name: my_run_name
```

Make sure you are logged in to W&B before training:

```bash
wandb login
```

---

## Labels

| Value | Structure |
|---|---|
| 0 | Background |
| 1 | Right Ventricle (RV) |
| 2 | Myocardium (MYO) |
| 3 | Left Ventricle (LV) |

| Class ID | Diagnosis |
|---|---|
| 0 | NOR — Normal |
| 1 | DCM — Dilated Cardiomyopathy |
| 2 | HCM — Hypertrophic Cardiomyopathy |
| 3 | MINF — Myocardial Infarction |
| 4 | RV — Right Ventricular Abnormality |