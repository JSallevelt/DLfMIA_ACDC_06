"""
Segmentation Evaluation Script

This script calculates three evaluation metrics for medical image segmentations:
Dice coefficient, Sensitivity, and Specificity.

How the script works:
1. When the script starts, a window will appear asking you to select the
   Ground Truth directory. This folder should contain the manually created
   segmentation files.

2. A second window will then ask you to select the Prediction directory.
   This folder should contain the segmentation results produced by a model.

3. The script will automatically search through both directories, including
   all subfolders. It selects files that contain "_gt" in their name for
   ground truth and "_prediction" for model predictions.

4. Files are matched if they have the same name, except for the suffix
   "_gt.nii.gz" or "_prediction.nii.gz".

5. For every matching pair of segmentations, the script calculates the
   following metrics for each label:
   - RV (Right Ventricle)
   - MYO (Myocardium)
   - LV (Left Ventricle)

6. The results are printed in a table in the console and are also saved
   to a CSV file.

Output:
The results are stored in:
    ./database/metrics/

The output file is named after the selected prediction folder:
    [model_name]_segmentation_metrics.csv

Each row in the CSV file contains:
    patient, frame, label, dice, sensitivity, specificity
"""

import nibabel as nib
import numpy as np
import tkinter as tk
from tkinter import filedialog
import csv
import os
import statistics

# -------------------------------
# GUI directory selection
# -------------------------------

def select_directory(title):
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askdirectory(title=title)
    return path

gt_root = select_directory("Select Ground Truth directory (testing)")
pred_root = select_directory("Select Prediction directory (model output)")



# -------------------------------
# Metrics
# -------------------------------

def calculate_dice(gt, pred, label):
    gt_label = (gt == label)
    pred_label = (pred == label)

    intersection = np.sum(gt_label & pred_label)
    total = np.sum(gt_label) + np.sum(pred_label)

    if total == 0:
        return 1.0
    
    return (2.0 * intersection) / total

def calculate_sensitivity(gt, pred, label):
    gt_label = (gt == label)
    pred_label = (pred == label)

    TP = np.sum(gt_label & pred_label)
    FN = np.sum(gt_label & (~pred_label))

    if TP + FN == 0:
        return 0

    return TP / (TP + FN)

def calculate_specificity(gt, pred, label):
    gt_label = (gt == label)
    pred_label = (pred == label)

    TN = np.sum((~gt_label) & (~pred_label))
    FP = np.sum((~gt_label) & pred_label)

    if TN + FP == 0:
        return 0

    return TN / (TN + FP)



# -------------------------------
# Label definitions
# -------------------------------

labels = {
    1: "RV",
    2: "MYO",
    3: "LV"
}



# -------------------------------
# Find all GT files
# -------------------------------

gt_files = {}

for root, dirs, files in os.walk(gt_root):
    for file in files:
        if "_gt" in file and file.endswith(".nii.gz"):
            full_path = os.path.join(root, file)
            base_name = file.replace("_gt.nii.gz", "")
            gt_files[base_name] = full_path



# -------------------------------
# Find all prediction files
# -------------------------------

pred_files = {}

for root, dirs, files in os.walk(pred_root):
    for file in files:
        if "_prediction" in file and file.endswith(".nii.gz"):
            full_path = os.path.join(root, file)
            base_name = file.replace("_prediction.nii.gz", "")
            pred_files[base_name] = full_path



# -------------------------------
# Matching pairs
# -------------------------------

pairs = sorted(set(gt_files.keys()) & set(pred_files.keys()))
print(f"\nFound {len(pairs)} matching segmentation pairs\n")



# -------------------------------
# Output storage
# -------------------------------

results = []



# -------------------------------
# Console header
# -------------------------------

header = (
    f"{'Patient/Frame':20}"
    f"{'LV Dice':>10}{'LV Sens':>10}{'LV Spec':>10}"
    f"{'MYO Dice':>10}{'MYO Sens':>10}{'MYO Spec':>10}"
    f"{'RV Dice':>10}{'RV Sens':>10}{'RV Spec':>10}"
)

print(header)
print("-" * len(header))



# -------------------------------
# Process pairs
# -------------------------------

for key in pairs:

    gt_path = gt_files[key]
    pred_path = pred_files[key]

    seg_gt = nib.load(gt_path).get_fdata().astype(np.int32)
    seg_pred = nib.load(pred_path).get_fdata().astype(np.int32)

    patient_frame = key

    row_metrics = {}

    for label, name in labels.items():
        dice = calculate_dice(seg_gt, seg_pred, label)
        sens = calculate_sensitivity(seg_gt, seg_pred, label)
        spec = calculate_specificity(seg_gt, seg_pred, label)

        row_metrics[name] = (dice, sens, spec)

        results.append([
            patient_frame.split("_frame")[0],
            patient_frame.split("_frame")[1],
            name,
            dice,
            sens,
            spec
        ])

    # console row
    print(
        f"{patient_frame:20}"
        f"{row_metrics['LV'][0]:10.4f}{row_metrics['LV'][1]:10.4f}{row_metrics['LV'][2]:10.4f}"
        f"{row_metrics['MYO'][0]:10.4f}{row_metrics['MYO'][1]:10.4f}{row_metrics['MYO'][2]:10.4f}"
        f"{row_metrics['RV'][0]:10.4f}{row_metrics['RV'][1]:10.4f}{row_metrics['RV'][2]:10.4f}"
    )



# -------------------------------
# Save CSV
# -------------------------------

model_name = os.path.basename(os.path.normpath(pred_root))
os.makedirs(f"./database/metrics/segmentation/{model_name}", exist_ok=True)
output_file = f"./database/metrics/segmentation/{model_name}/segmentation_metrics.csv"

with open(output_file, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "patient",
        "frame",
        "label",
        "dice",
        "sensitivity",
        "specificity"
    ])

    writer.writerows(results)

    # -------------------------------
    # Calculate mean and std per label
    # -------------------------------
    writer.writerow([])
    writer.writerow(["Summary per label"])
    writer.writerow(["Label", "Dice +- Std", "Sensitivity +- Std", "Specificity +- Std"])

    all_labels = list(labels.values())
    metrics_names = ["dice", "sensitivity", "specificity"]

    label_metrics = {label: {metric: [] for metric in metrics_names} for label in all_labels}

    for row in results:
        _, _, label, dice, sens, spec = row
        label_metrics[label]["dice"].append(dice)
        label_metrics[label]["sensitivity"].append(sens)
        label_metrics[label]["specificity"].append(spec)

    for label in all_labels:
        row = [label]
        for metric in metrics_names:
            values = label_metrics[label][metric]
            mean_val = sum(values) / len(values) if values else 0
            std_val = statistics.stdev(values) if len(values) > 1 else 0
            row.append(f"{mean_val:.4f} +- {std_val:.4f}")
        writer.writerow(row)

    # -------------------------------
    # Calculate overall mean and std (all labels together)
    # -------------------------------
    writer.writerow([])
    writer.writerow(["Overall metrics (all labels)"])
    writer.writerow(["Metric", "Mean +- Std"])
    for metric in metrics_names:
        all_values = []
        for label in all_labels:
            all_values.extend(label_metrics[label][metric])
        mean_val = sum(all_values) / len(all_values) if all_values else 0
        std_val = statistics.stdev(all_values) if len(all_values) > 1 else 0
        writer.writerow([metric.capitalize(), f"{mean_val:.4f} +- {std_val:.4f}"])


print(f"\nResults saved to: {output_file}")