import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
from matplotlib import rcParams

# -----------------------------
# User settings
# -----------------------------
DPI = 300  # Set the desired DPI for saving the figure  


# -----------------------------
# Set CMU Serif font
# -----------------------------
# This sets the font for all text in the plot
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['CMU Serif']


# -----------------------------
# Ask user to select a CSV file
# -----------------------------
root = Tk()
root.withdraw()  # Hide the main window

file_path = filedialog.askopenfilename(
    title="Select a CSV file",
    filetypes=[("CSV files", "*.csv")]
)

if not file_path:
    print("No file selected. The program will stop.")
    exit()


# -----------------------------
# Load the CSV file
# -----------------------------
# The CSV file should contain:
# patientID, predicted_class, ground_truth
df = pd.read_csv(file_path)


# -----------------------------
# Define label order
# -----------------------------
# Use a fixed order to keep the heatmap consistent
labels = ["DCM", "HCM", "MINF", "NOR", "RV"]


# -----------------------------
# Create confusion matrix
# -----------------------------
# Count how often each combination appears
conf_matrix = pd.crosstab(
    df["predicted_class"],
    df["ground_truth"],
    rownames=["Predicted"],
    colnames=["Ground Truth"],
    dropna=False
)

# Make sure all labels are present (even if count = 0)
conf_matrix = conf_matrix.reindex(index=labels, columns=labels, fill_value=0)

# -----------------------------
# Normalise values (0-1)
# -----------------------------
# Each row is divided by its total to get values between 0 and 1
conf_matrix_normalised = conf_matrix.div(conf_matrix.sum(axis=1), axis=0)

# Replace NaN values (if a row sum is zero)
conf_matrix_normalised = conf_matrix_normalised.fillna(0)


# -----------------------------
# Create heatmap
# -----------------------------

plt.figure(figsize=(6, 5))

ax = sns.heatmap(
    conf_matrix_normalised,
    annot=True,
    cmap='Blues',
    fmt=".2f",
    xticklabels=labels,
    yticklabels=labels,
    vmin=0,
    vmax=1
)

# Axis labels -> CMU Serif (regular)
ax.set_xlabel("Ground Truth", fontfamily='serif', fontname='CMU Serif')
ax.set_ylabel("Predicted", fontfamily='serif', fontname='CMU Serif')

# Tick labels -> CMU Serif
for label in ax.get_xticklabels():
    label.set_fontname('CMU Serif')

for label in ax.get_yticklabels():
    label.set_fontname('CMU Serif')

# Title -> CMU Serif Extra (bold)
ax.set_title("Normalised Confusion Matrix", fontname='CMU Serif Extra')

# Annotated numbers -> CMU Serif (regular)
for text in ax.texts:
    text.set_fontname('CMU Serif')

plt.tight_layout()


# -----------------------------
# Create output directory
# -----------------------------
# The folder 'Figures' will be created in the same directory as the CSV file
output_dir = os.path.join(os.path.dirname(file_path), "Figures")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)


# -----------------------------
# Adjust filename
# -----------------------------
file_name = os.path.splitext(os.path.basename(file_path))[0]

# Remove "_prediction" if present
file_name = file_name.replace("_prediction", "")

# Add "_heatmap"
file_name = f"{file_name}_heatmap"

output_path = os.path.join(output_dir, f"{file_name}.png")


# -----------------------------
# Save the figure
# -----------------------------
plt.savefig(output_path, dpi=DPI)
plt.close()

print(f"Figure saved at: {output_path}")