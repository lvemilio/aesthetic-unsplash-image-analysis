import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from ava_predictor import AvaModels
import shutil

# 1. Load your Unsplash raw features (must contain: photo_id, clip_embedding, structural_features)
photos = pd.read_parquet("unsplash_features.parquet")

# 2. Load all exported AVA models and generate predictions
models = AvaModels(".")
preds = models.predict_dataframe(photos)

# ==============================================================================
# PART 1: Inspect the K-Means Models (Folds 1, 2, 3)
# ==============================================================================
kmeans_score_cols = [
    "kmeans_fold_1_score",
    "kmeans_fold_2_score",
    "kmeans_fold_3_score",
]
kmeans_cluster_cols = [
    "kmeans_fold_1_cluster",
    "kmeans_fold_2_cluster",
    "kmeans_fold_3_cluster",
]

print("--- K-MEANS SUMMARY STATS ---")
print(preds[kmeans_score_cols].describe().round(3))

print("\n--- K-MEANS FOLD 1 CLUSTER SIZES & MEAN SCORES ---")
f1_clusters = (
    preds.groupby("kmeans_fold_1_cluster")["kmeans_fold_1_score"]
    .agg(count="count", assigned_score="first")
    .sort_values(by="assigned_score", ascending=False)
)
print(f1_clusters.head(10))

# ==============================================================================
# PART 2: Inspect the Ridge Models (Folds 1, 2, 3)
# ==============================================================================
ridge_score_cols = [
    "ridge_fold_1_score",
    "ridge_fold_2_score",
    "ridge_fold_3_score",
]

print("\n--- RIDGE SUMMARY STATS ---")
print(preds[ridge_score_cols].describe().round(3))

# ==============================================================================
# PART 3: Direct Comparison (K-Means vs. Ridge)
# ==============================================================================
# Compare Fold 1 against Fold 1 (and optionally compare fold-averages, though keep fold-level metrics primary)
km_f1 = preds["kmeans_fold_1_score"]
rg_f1 = preds["ridge_fold_1_score"]

r_pearson, _ = pearsonr(km_f1, rg_f1)
r_spearman, _ = spearmanr(km_f1, rg_f1)
mae_diff = np.mean(np.abs(km_f1 - rg_f1))
rmse_diff = np.sqrt(np.mean((km_f1 - rg_f1) ** 2))

print("\n--- K-MEANS vs. RIDGE COMPARISON (FOLD 1) ---")
print(f"Pearson correlation (linear agreement):  {r_pearson:.4f}")
print(f"Spearman correlation (rank agreement):   {r_spearman:.4f}")
print(f"Mean Absolute Disagreement (MAE):        {mae_diff:.4f}")
print(f"Root Mean Squared Disagreement (RMSE):   {rmse_diff:.4f}")

# Check Top-100 overlap (Jaccard similarity of top-ranked Unsplash images)
top_k = 100
top_km = set(preds.nlargest(top_k, "kmeans_fold_1_score")["photo_id"])
top_rg = set(preds.nlargest(top_k, "ridge_fold_1_score")["photo_id"])
overlap = len(top_km & top_rg)
print(
    f"Top-{top_k} Overlap: {overlap}/{top_k} photos"
    f" ({overlap / top_k * 100:.1f}%)"
)

# ==============================================================================
# PART 4: Visualization (Distribution & Scatter Comparison)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Plot 1: Score Distributions
axes[0].hist(
    rg_f1, bins=40, alpha=0.6, label="Ridge (Fold 1)", color="steelblue"
)
axes[0].hist(
    km_f1, bins=40, alpha=0.6, label="K-Means (Fold 1)", color="darkorange"
)
axes[0].set_title("Predicted Aesthetic Score Distributions on Unsplash")
axes[0].set_xlabel("Predicted Score")
axes[0].set_ylabel("Photo Count")
axes[0].legend()

# Plot 2: Fold 1 Scatter Agreement
axes[1].scatter(rg_f1, km_f1, alpha=0.15, s=8, color="teal")
min_val = min(rg_f1.min(), km_f1.min())
max_val = max(rg_f1.max(), km_f1.max())
axes[1].plot(
    [min_val, max_val],
    [min_val, max_val],
    "r--",
    linewidth=1.5,
    label="y = x (Perfect Agreement)",
)
axes[1].set_title(
    f"Ridge vs. K-Means Score Agreement (r = {r_pearson:.2f}, ρ ="
    f" {r_spearman:.2f})"
)
axes[1].set_xlabel("Ridge Predicted Score")
axes[1].set_ylabel("K-Means Predicted Score")
axes[1].legend()

plt.tight_layout()
plt.savefig("kmeans_vs_ridge_comparison.png", dpi=200)
plt.show()

# Save predictions for downstream Apriori/PCY basket mining
preds.to_parquet("unsplash_model_comparison.parquet", index=False)
shutil.copy(
    "unsplash_model_comparison.parquet",
    "../data/unsplash_model_comparison.parquet",
)
print(f"Saved {len(preds)} rows to unsplash_model_comparison.parquet!")

plt.show()