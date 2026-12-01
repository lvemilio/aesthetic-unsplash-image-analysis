# Archive — Superseded Prototypes, Drafts & Redundant Exports

Nothing in this directory is part of the active pipeline. Files here are preserved for reference and provenance without deleting any team work.

## 1. Outdated 20,420-Row AVA Ward / CURE-like Prototypes

The following notebooks used the **older 20,420-row 10% AVA subset** (`data/ava_cleaned_features.parquet`), concatenated **`std_score` as a 525th input feature** (voter disagreement not available at Unsplash test time), and approximated CURE via **SciPy/scikit-learn Ward linkage** (`AgglomerativeClustering(linkage="ward")`) rather than genuine CURE:

- `ava_hierarchical_cure_clustering.ipynb` — Early 3,000-sample Ward prototype with 500-row dendrogram (`p=15`) and no CV evaluation.
- `ava_cure_vs_kmeans_evaluation_final_2042.ipynb` — 10% (2,042-row) sample, `p=15` dendrogram, hardcoded `best_k=10` in CV.
- `ava_cure_vs_kmeans_evaluation_final_10040.ipynb` — 10,040-row sample, `p=15` dendrogram, hardcoded `best_k=10` in CV.
- `ava_cure_vs_kmeans_evaluation_final_20420.ipynb` — Full 20,420-row Ward dendrogram (`p=15`), hardcoded `best_k=10` in CV.
- `CURE vs K-Means/ava_cure_vs_kmeans_evaluation_2042.ipynb` — 10% (2,042-row) sample, `p=90` dendrogram, dynamic `best_k=5`.
- `CURE vs K-Means/ava_cure_vs_kmeans_evaluation_10210.ipynb` — 50% (10,210-row) sample, `p=90` dendrogram, dynamic `best_k=10`.
- `CURE vs K-Means/ava_cure_vs_kmeans_evaluation_20420.ipynb` — Full 20,420-row Ward dendrogram (`p=90`), dynamic `best_k=10`.
- `cure_vs_kmeans_upstream/ava_cure_vs_kmeans_evaluation_2042.ipynb` — Upstream GitHub variant (`7` cells) with hardcoded local user path.
- `cure_vs_kmeans_upstream/hierarchical_dendrogram.png` — Dendrogram figure from the 20k prototype run.

**Superseded by:** `notebooks/ava_full_nested_cv_colab.ipynb` (and Stage 2 of `notebooks/00_unified_pipeline.ipynb`), which run leak-free **3x3 nested CV on all 255,293 AVA images** (524 features without `std_score`) using **genuine `pyclustering` C++ CURE (`ccore=True`)** on a 10,000-image sample alongside K-Means and Ridge.

## 2. Earlier Notebook Drafts & Export Mirrors

- `cure_vs_kmeans_upstream/ava_full_nested_cv_colab_v1.ipynb` — Older unexecuted 80 KB version of the nested CV notebook from `main`; superseded by `notebooks/ava_full_nested_cv_colab.ipynb` (1.58 MB executed version with Section 9, Section 10 `AvaModels` ZIP exporter, and Section 11 playground).
- `frequent_items_analysis_for_unsplash.ipynb` — v1 PCY+Apriori notebook on 24,993 single-Ridge predictions (`data/unsplash_scored_predictions.parquet`); superseded by `notebooks/pcy.ipynb` (and `notebooks/pcy.html`) using the 3-fold K-Means ensemble and tie-aware binning on `data/unsplash_model_comparison.parquet`.
- `photo_aesthetic_explorer_unified_draft.ipynb` — Intermediate unified draft superseded by `notebooks/00_unified_pipeline.ipynb`.
- `exported_py_mirrors/` — Plain `.py` `nbconvert` mirrors (`ava_full_nested_cv_colab.py`, `clustering_unsplash_imola.py`, `predict_scores_for_unsplashed.py`) of active `.ipynb` notebooks.
