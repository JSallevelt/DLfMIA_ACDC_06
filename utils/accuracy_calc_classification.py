import tkinter as tk
from tkinter import filedialog
import pandas as pd
import os

def select_file(title):
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(title=title, filetypes=[("CSV files", "*.csv")])
    return file_path

# Select input csv
input_file = select_file("Select classification output file (CSV)")

# Get model name
model_name = os.path.basename(os.path.dirname(input_file))

# Define output directory
output_dir = os.path.join(".", "database", "metrics", "classification", model_name)

# Make directory if it does not exist
os.makedirs(output_dir, exist_ok=True)

# Define output file
output_file = os.path.join(output_dir, "classification_metrics.csv")

# Read CSV
df = pd.read_csv(input_file)

# =========================
# Helper functions
# =========================
def is_disease(label):
    return label != "NOR"

def compute_metrics(tp, fn, fp, tn):
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    return sensitivity, specificity, precision

# =========================
# Per-class metrics
# =========================
classes = sorted(df["ground_truth"].unique())

rows = []

for cls in classes:
    tp = ((df["predicted_class"] == cls) & (df["ground_truth"] == cls)).sum()
    fn = ((df["predicted_class"] != cls) & (df["ground_truth"] == cls)).sum()
    fp = ((df["predicted_class"] == cls) & (df["ground_truth"] != cls)).sum()
    tn = ((df["predicted_class"] != cls) & (df["ground_truth"] != cls)).sum()

    sensitivity, specificity, precision = compute_metrics(tp, fn, fp, tn)

    rows.append({
        "class": cls,
        "sensitivity (TP / TP+FN)": f"{round(sensitivity, 2)} ({tp} / {tp + fn})",
        "specificity (TN / TN+FP)": f"{round(specificity, 2)} ({tn} / {tn + fp})",
        "precision (TP / TP+FP)": f"{round(precision, 2)} ({tp} / {tp + fp})",
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn
    })


# =========================
# Binary disease vs NOR
# =========================
df["gt_disease"] = df["ground_truth"].apply(is_disease)
df["pred_disease"] = df["predicted_class"].apply(is_disease)

tp = ((df["pred_disease"] == True) & (df["gt_disease"] == True)).sum()
fn = ((df["pred_disease"] == False) & (df["gt_disease"] == True)).sum()
fp = ((df["pred_disease"] == True) & (df["gt_disease"] == False)).sum()
tn = ((df["pred_disease"] == False) & (df["gt_disease"] == False)).sum()

sensitivity, specificity, precision = compute_metrics(tp, fn, fp, tn)

rows.append({
    "class": "Disease_vs_NOR",
    "sensitivity (TP / TP+FN)": f"{round(sensitivity, 2)} ({tp} / {tp + fn})",
    "specificity (TN / TN+FP)": f"{round(specificity, 2)} ({tn} / {tn + fp})",
    "precision (TP / TP+FP)": f"{round(precision, 2)} ({tp} / {tp + fp})",
    "TP": tp,
    "FN": fn,
    "FP": fp,
    "TN": tn
})


# =========================
# Save results
# =========================
results = pd.DataFrame(rows)

results.to_csv(output_file, index=False)

print("Metrics saved as:", output_file)