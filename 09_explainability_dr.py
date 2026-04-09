# Diabetic Retinopathy Feature Extraction & Statistical Analysis
# Converted from DR_FEATURES.ipynb — VS Code compatible

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Save plots without displaying a window
import matplotlib.pyplot as plt
import seaborn as sns
from skimage.filters import frangi
from skimage import morphology
from tqdm import tqdm
from scipy.stats import shapiro, spearmanr

# ============================================================
# CONFIGURATION — Update these paths before running
# ============================================================
image_folder     = r"C:\Users\hp\Downloads\Research work\archivee\dataset\dataset\diabetic_retinopathy"                       # <-- change this
single_image_path = r"C:\Users\hp\Downloads\Research work\archivee\dataset\dataset\diabetic_retinopathy\117_left.jpeg"     # <-- change this
output_folder    = r"C:\Users\hp\Downloads\Research work\archivee\dataset\dataset\output"                             # <-- change this

# ============================================================
# Create output folders
# ============================================================
os.makedirs(output_folder, exist_ok=True)
output_csv   = os.path.join(output_folder, "dr_quantitative_features.csv")
plots_folder = os.path.join(output_folder, "plots")
os.makedirs(plots_folder, exist_ok=True)

print(f"Outputs will be saved to: {output_folder}")

# ============================================================
# Helper Functions
# ============================================================
def preprocess_image(img):
    return cv2.resize(img, (512, 512))

def get_retinal_mask(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    return mask

def detect_microaneurysms(img):
    green = img[:, :, 1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (12, 12))
    top_hat = cv2.morphologyEx(green, cv2.MORPH_TOPHAT, kernel)
    _, th = cv2.threshold(top_hat, 15, 255, cv2.THRESH_BINARY)
    th = morphology.remove_small_objects(th.astype(bool), min_size=10).astype(np.uint8) * 255
    num_labels, _ = cv2.connectedComponents(th)
    return num_labels - 1

def detect_hemorrhage(img, retinal_area):
    clahe = cv2.createCLAHE(2.0, (8, 8))
    enhanced = clahe.apply(img[:, :, 1])
    _, th = cv2.threshold(enhanced, 30, 255, cv2.THRESH_BINARY_INV)
    return np.sum(th > 0) / retinal_area

def detect_exudates(img, retinal_area):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([15, 40, 150]), np.array([35, 255, 255]))
    return np.sum(mask > 0) / retinal_area

def compute_vessel_density(img, retinal_area):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    vessels = (frangi(gray) > 0.1).astype(np.uint8)
    return np.sum(vessels) / retinal_area

# ============================================================
# MAIN LOOP — Extract features from all images
# ============================================================
data = []
print("\nExtracting features from images...")
for file in tqdm(os.listdir(image_folder)):
    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.tif')):
        img = cv2.imread(os.path.join(image_folder, file))
        if img is None:
            continue
        img = preprocess_image(img)
        mask = get_retinal_mask(img)
        retinal_area = np.sum(mask > 0)
        data.append([
            file,
            detect_microaneurysms(img),
            detect_hemorrhage(img, retinal_area),
            detect_exudates(img, retinal_area),
            compute_vessel_density(img, retinal_area),
            retinal_area
        ])

# ============================================================
# Save CSV
# ============================================================
columns = ["Image_Name", "Microaneurysm_Count", "Hemorrhage_Area_Ratio",
           "Exudate_Area_Ratio", "Vessel_Density", "Retinal_Area"]
df = pd.DataFrame(data, columns=columns)
df.to_csv(output_csv, index=False)
print(f"\nCSV saved: {output_csv}")
print(df.head())

# ============================================================
# Severity Index Score (SIS)
# ============================================================
features = ["Microaneurysm_Count", "Hemorrhage_Area_Ratio", "Exudate_Area_Ratio", "Vessel_Density"]

for col in features:
    col_min, col_max = df[col].min(), df[col].max()
    df[col + "_norm"] = (df[col] - col_min) / (col_max - col_min) if col_max != col_min else 0

df["SIS"] = (
    0.30 * df["Microaneurysm_Count_norm"] +
    0.25 * df["Hemorrhage_Area_Ratio_norm"] +
    0.20 * df["Exudate_Area_Ratio_norm"] +
    0.25 * df["Vessel_Density_norm"]
)

def get_severity(score):
    if score <= 0.20: return "No DR"
    elif score <= 0.40: return "Mild NPDR"
    elif score <= 0.60: return "Moderate NPDR"
    elif score <= 0.80: return "Severe NPDR"
    else: return "PDR"

df["Predicted_Severity"] = df["SIS"].apply(get_severity)
df.to_csv(output_csv, index=False)
print(f"CSV updated with SIS scores: {output_csv}")

# ============================================================
# Feature Visualization on Single Image
# ============================================================
print(f"\nGenerating feature overlay for: {single_image_path}")
img = cv2.imread(single_image_path)

if img is not None:
    img = cv2.resize(img, (512, 512))
    original = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, retinal_mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    retinal_area = np.sum(retinal_mask > 0)

    clahe = cv2.createCLAHE(2.0, (8, 8))
    enhanced = clahe.apply(img[:, :, 1])
    _, he_mask = cv2.threshold(enhanced, 30, 255, cv2.THRESH_BINARY_INV)
    he_ratio = np.sum(he_mask > 0) / retinal_area

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ex_mask = cv2.inRange(hsv, np.array([15, 40, 150]), np.array([35, 255, 255]))
    ex_ratio = np.sum(ex_mask > 0) / retinal_area

    vessels = frangi(gray)
    vessel_mask = (vessels > 0.1).astype(np.uint8) * 255
    vessel_density = np.sum(vessel_mask > 0) / retinal_area

    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    _, faz_mask = cv2.threshold(blur, 40, 255, cv2.THRESH_BINARY_INV)
    faz_ratio = np.sum(faz_mask > 0) / retinal_area

    overlay = original.copy()
    overlay[he_mask > 0]     = [0, 0, 255]     # RED
    overlay[ex_mask > 0]     = [0, 255, 255]   # YELLOW
    overlay[vessel_mask > 0] = [0, 255, 0]     # GREEN
    overlay[faz_mask > 0]    = [255, 0, 0]     # BLUE
    final = cv2.addWeighted(original, 0.6, overlay, 0.4, 0)

    for text, y_pos in [
        (f"Hemorrhage Ratio: {he_ratio:.4f}", 20),
        (f"Exudate Ratio: {ex_ratio:.4f}", 40),
        (f"Vessel Density: {vessel_density:.4f}", 60),
        (f"FAZ Ratio: {faz_ratio:.4f}", 80),
    ]:
        cv2.putText(final, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    plt.figure(figsize=(8, 8))
    plt.imshow(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
    plt.title("DR Feature Visualization")
    plt.axis("off")
    viz_path = os.path.join(plots_folder, "feature_overlay.png")
    plt.savefig(viz_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Feature overlay saved: {viz_path}")
else:
    print(f"Warning: Could not load {single_image_path}. Skipping overlay.")

# ============================================================
# Statistical Analysis
# ============================================================
all_features = ["Microaneurysm_Count", "Hemorrhage_Area_Ratio",
                "Exudate_Area_Ratio", "Vessel_Density", "Retinal_Area"]

print("\n--- Descriptive Statistics ---")
print(df[all_features].describe())

print("\n--- Shapiro-Wilk Normality Test ---")
for feature in all_features:
    stat, p = shapiro(df[feature])
    print(f"{feature} -> p={p:.4f} ({'Normally Distributed' if p > 0.05 else 'Not Normally Distributed'})")

# Correlation Heatmap
corr_matrix = df[all_features].corr(method='pearson')
print("\n--- Pearson Correlation Matrix ---")
print(corr_matrix)

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix of Retinal Features")
corr_path = os.path.join(plots_folder, "correlation_heatmap.png")
plt.savefig(corr_path, bbox_inches='tight', dpi=150)
plt.close()
print(f"Correlation heatmap saved: {corr_path}")

# Spearman Correlation
print("\n--- Spearman Correlation Results ---")
for i in range(len(all_features)):
    for j in range(i + 1, len(all_features)):
        r, p = spearmanr(df[all_features[i]], df[all_features[j]])
        print(f"{all_features[i]} vs {all_features[j]} -> r={r:.4f}, p={p:.4f}")

# Distribution Plots
print("\nSaving distribution plots...")
for feature in all_features:
    plt.figure()
    sns.histplot(df[feature], kde=True)
    plt.title(f"{feature} Distribution")
    plt.xlabel(feature)
    plt.ylabel("Frequency")
    dist_path = os.path.join(plots_folder, f"dist_{feature}.png")
    plt.savefig(dist_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  Saved: {dist_path}")

# Pairplot
print("Saving pairplot...")
pairplot_fig = sns.pairplot(df[all_features])
pairplot_path = os.path.join(plots_folder, "pairplot.png")
pairplot_fig.savefig(pairplot_path, dpi=150)
plt.close()
print(f"Pairplot saved: {pairplot_path}")

# ============================================================
print("\n✅ All outputs saved successfully!")
print(f"   CSV   -> {output_csv}")
print(f"   Plots -> {plots_folder}")
