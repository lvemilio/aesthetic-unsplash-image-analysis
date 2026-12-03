# Photo Aesthetic Explorer — Aesthetic Prediction & Visual Pattern Analysis on AVA and Unsplash

**DTU 02807 — Computational Tools for Data Science (Group 11)**  
Imola Szin (`s263337`), Mao Jiangnan (`s263809`), Emils Vigants (`s262995`), Prithvi Kumar Malarvizhi (`s252617`)

End-to-end unified pipeline training CLIP ViT-B/32 + structural aesthetic models on the **AVA dataset (255,293 images)** via 3x3 nested cross-validation, transferring all 9 fold models (**Ridge**, **K-Means**, **genuine `pyclustering` CURE 10k**) to **Unsplash Lite (25k photos)**, and mining aesthetic patterns via **Visual/EXIF Clustering** and **PCY + Apriori Association Rule Mining**.

---

## Entry Point

Open the single consolidated master notebook:

- [`notebooks/00_unified_pipeline.ipynb`](notebooks/00_unified_pipeline.ipynb)

All environment paths, GitHub Release dataset auto-fetch (`large-data-files`), and runtime toggle flags live in **Section 0** at the top of the notebook (`IN_COLAB = "google.colab" in sys.modules`), using **GitHub + local repository paths only**.

---

## Repository Directory Tree (GitHub vs. Large Binary Assets)

Large binary artifacts (`.parquet`, `.tsv000`, `.pkl`, `.joblib`, `.zip`) are excluded by `.gitignore` so branch `final` stays under GitHub's 100 MB per-file Git push limit while small result CSVs, figures, logs, scripts, and notebooks stay tracked.

```text
aesthetic-unsplash-image-analysis/
├── README.md
├── .env.example                                  # Optional local/GitHub Release overrides
├── .gitignore                                    # Ignores .parquet, .tsv000, .pkl, .joblib, .zip, .venv
├── requirements.txt                              # Dependencies across Stages 1-5 + Jupyter tooling
│
├── notebooks/
│   ├── 00_unified_pipeline.ipynb                 # ★ Master 5-stage pipeline (Sections 0-6)
│   ├── ava_cleaning_and_feature_extraction.ipynb # Stage 1 source (255,293-row AVA CLIP extraction)
│   ├── ava_full_nested_cv_colab.ipynb            # Stage 2 source (3x3 CV: CURE 10k, K-Means, Ridge + ZIP export)
│   ├── ava_ratings_and_nested_cv.ipynb           # Standalone 20k-subset Ridge CV reference
│   ├── Unsplash_External_Model_Evaluation_Complete_EN-2.ipynb  # 9-model Unsplash inference & stability audit
│   ├── predict_scores_for_unsplashed.ipynb       # Standalone legacy Ridge Unsplash scorer -> unsplash_scored_predictions.parquet
│   ├── unsplashed_prediction.py           # Score Unsplash based on K-means model
│   ├── clustering_unsplash.ipynb           # Stage 4 source (50D PCA Visual + 30D SVD/EXIF Clustering; outputs cleared; rendered run preserved on main@1e9e6d2)
│   ├── pcy.ipynb                                 # Stage 5 executable notebook (reconstructed from pcy.html + pcy_clean.py)
│   ├── frequency_analysis_on_unsplash.ipynb       # Static executed HTML export of PCY + Apriori (N=24,996) (more detailed than pcy.ipynb)
│   ├── pcy.html                                  # Static executed HTML export of PCY + Apriori (N=24,996)
│   ├── model_building_from_ava.ipynb             # Helper notebook exporting standalone 20k Ridge .pkl
│   └── model_clustering_from_ava.ipynb           # Helper notebook exporting 32-cluster CLIP K-Means .pkl
│
├── scripts/
│   ├── build_unsplash_model_comparison.py        # Stage 3 builder/reconciler -> data/unsplash_model_comparison.parquet
│   └── pcy_clean.py                              # Clean standalone Python version of Stage 5 PCY + Apriori
│
├── logs/
│   └── ava_full_nested_cv_initial_results.txt    # Checkpointed 360 inner-CV + 6 outer-fold 255k CV results
│
├── results/
│   ├── figures/                                  # Verified summary figures (PNG)
│   └── reports/                                  # Verified summary & published team-run CSVs for zero-binary reproduction
│
├── docs/                                         # Course project PDFs & report outline
│
├── archive/                                      # Superseded 20k Ward/CURE (525-feat + std_score) prototypes & drafts
│   └── README.md
│
├── data/                                         # [GITIGNORED / LOCAL OR GITHUB RELEASE `large-data-files`]
│   ├── ava_cleaned_features.parquet              # (Full: 255,293 rows | local sample: 20,420 rows)
│   ├── unsplash-research-dataset-lite-latest/    # (.tsv000 metadata: photos, keywords, colors, ...)
│   ├── unsplash_model_comparison.parquet         # Canonical Stage 3 -> Stages 4 & 5 table
│   └── ...
│
└── models/                                       # [`ava_unsplash_cv_models.zip` (3.6 MiB) tracked; heavy/legacy `.pkl` gitignored]
    ├── ava_unsplash_cv_models.zip                # ★ Tracked 9-model 3x3 CV bundle (K-Means, CURE, Ridge x 3 folds)
    ├── aesthetic_ridge_model.pkl                 # Optional legacy standalone Ridge model
    └── aesthetic_cluster_model.pkl               # Optional standalone 32-cluster CLIP model
```

> **One-Click "Run All" Design (GitHub-Only + Optional Release `large-data-files`):** GitHub rejects Git commits containing files over **100 MB** (such as the full 255,293-row AVA `.parquet`, raw `.tsv000` datasets, and `.joblib` checkpoints). Therefore, `notebooks/00_unified_pipeline.ipynb` runs **100% from GitHub (`final` branch) with zero cloud-storage mounts**: Section 0 automatically clones `final` when opened standalone in Colab, optionally pulls large binaries from GitHub Release tag **`large-data-files`** if published (`AUTO_FETCH_RELEASE = True`), executes Stages 1–5 live whenever `.parquet`/`.tsv000` files exist locally, and cleanly falls back to verified tracked CSV tables in `results/reports/published_*.csv` + `logs/` when running solely from tracked Git files. Outputs in `notebooks/clustering_unsplash_imola.ipynb` were cleared (~31 KiB; original embedded galleries remain preserved in `main` commit `1e9e6d2`).

---

## Optional Large-Dataset Upload via GitHub Releases (`large-data-files`)

Because GitHub blocks Git pushes over **100 MB**, attach heavy binary artifacts (`>= 50–100 MB` or gitignored datasets) to a **GitHub Release** tagged **`large-data-files`** on `lvemilio/aesthetic-unsplash-image-analysis`. When `AUTO_FETCH_RELEASE = True`, Section 0 automatically downloads matching release assets into `data/`, `models/`, and `results/`:

- `ava_cleaned_features.parquet` → downloaded to `data/ava_cleaned_features.parquet`
- `unsplash_model_comparison.parquet` (or `unsplash_scored_predictions.parquet`) → `data/`
- `ava_unsplash_cv_models.zip` → already tracked in `models/ava_unsplash_cv_models.zip` (`3.6 MiB`) on `final` (and auto-fetched if absent)
- `unsplash-research-dataset-lite-latest.zip` (or `photos.tsv000` + `keywords.tsv000`) → `data/unsplash-research-dataset-lite-latest/`
- `ava_3x3_cure10k_single_sample_v2.zip` (or `fold_scores.csv`, `tuning_scores.csv`, `rating_bin_errors.csv`) → `results/ava_3x3_cure10k_single_sample_v2/`
- `aesthetic_ridge_model.pkl` (optional legacy standalone Ridge) → `models/`

In Colab, Section 0 automatically clones this repository when needed (`AUTO_CLONE_REPO = True`), or you can clone it manually:

```bash
!git clone -b final https://github.com/lvemilio/aesthetic-unsplash-image-analysis.git
%cd aesthetic-unsplash-image-analysis
```

---

## Runtime Guide & Toggle Flags (`notebooks/00_unified_pipeline.ipynb`)

Edit the toggle block in **Section 0** before clicking **Run All**:

| Mode | Flags | Recommended Runtime | Behavior |
|---|---|---|---|
| **One-Click Default Reproduction** | `RUN_AVA_EXTRACTION = False`<br>`RUN_CLUSTER_CV = False`<br>`RUN_UNSPLASH_SCORING = False`<br>`AUTO_FETCH_RELEASE = True` | **Standard Colab CPU (12 GB RAM)** or Local Laptop | Runs 100% from GitHub (`final` + optional `large-data-files` release): validates local AVA `.parquet` if present, loads 255k 3x3 CV tables & inner-CV logs, and executes Stages 3–5 live if `unsplash_model_comparison.parquet` exists or cleanly renders verified tracked summaries (`results/reports/published_*.csv`). |
| **Re-run Stage 1 (CLIP Extraction)** | `RUN_AVA_EXTRACTION = True` | **Google Colab GPU (T4 / L4 / A100)** | Streams `trojblue/AVA-Huggingface`, filters `total_votes >= 50`, trims uniform borders, extracts 12-D structural + 512-D `openai/clip-vit-base-patch32` features, and writes `part-*.parquet` + `ava_cleaned_features.parquet`. |
| **Re-run Stage 2 (3x3 Nested CV)** | `RUN_CLUSTER_CV = True` | **Google Colab High-RAM CPU (25–32 GB RAM, Linux)** | Refits 3x3 nested CV on **524 leak-free features** (`std_score` strictly excluded) with Mean baseline, Ridge, full-train K-Means, and genuine C++ `pyclustering` CURE (`sample_cap = 10,000`). |
| **Re-run Stage 3 (Unsplash Scoring)** | `RUN_UNSPLASH_SCORING = True` | **Colab GPU / Multi-Core CPU** | Downloads Unsplash `?w=400&q=80` thumbnails (or loads cached `unsplash_features_25000.parquet`), scores all 9 AVA CV fold models (+ optional legacy `aesthetic_ridge_model.pkl`), and writes `data/unsplash_model_comparison.parquet`. |

Additional convenience flags in Section 0:
- `FAST_DEMO_MODE = False`: Set `True` for lightweight subsampled smoke execution.
- `RENDER_GALLERIES = False`: Set `True` to fetch live Unsplash `?w=400&q=80` thumbnails when available.
- `STRICT_DATA_CHECKS = False`: Set `True` to raise `FileNotFoundError` immediately if external datasets are missing.

---

## Local Setup & Commands

```powershell
# 1. Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Optional: configure GitHub Release tag or local path overrides
Copy-Item .env.example .env

# 3. Verify legacy Ridge .pkl or rebuild canonical Unsplash table (when checkpoints/features exist)
python scripts/build_unsplash_model_comparison.py --verify-ridge
python scripts/build_unsplash_model_comparison.py --data-dir data --models-dir models

# 4. Execute the master notebook non-interactively
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 notebooks/00_unified_pipeline.ipynb
```

---

## Data-Contract Reconciliation & Key Findings

1. **AVA 3x3 Nested CV (255,293 images, 524 leak-free features):**
   - **Ridge (`lsqr`)**: Mean held-out MSE **0.2800**, RMSE **0.5291**, $R^2$ **0.4759**
   - **K-Means Cluster Mean (`k = 3400`)**: MSE **0.4126**, RMSE **0.6424**, $R^2$ **0.2276**
   - **Genuine CURE 10k Cluster Mean (`k = 4200, n_reps = 3, shrink = 0.5`)**: MSE **0.4346**, RMSE **0.6593**, $R^2$ **0.1864**
   - **Mean Baseline**: MSE **0.5342**, RMSE **0.7309**, $R^2$ **0.0000**
2. **Unsplash Row Count & Filename Reconciliation (`24,993` vs. `24,995` vs. `24,996`):**
   - All variants originate from the 25,000-row `photos.tsv000` manifest; the 4–7 missing rows per file came from transient HTTP failures during independent live CDN download runs (`predict_scores_for_unsplashed.ipynb`: `24,993`; `Unsplash_External_Model_Evaluation_Complete_EN-2.ipynb`: `24,995`; `pcy.html`: `24,996`).
   - All downstream notebooks (`00_unified_pipeline.ipynb`, `clustering_unsplash_imola.ipynb`, `pcy.ipynb`) and `scripts/build_unsplash_model_comparison.py` now standardize on **`data/unsplash_model_comparison.parquet`** (with `predicted_aesthetic_score` mapped cleanly from `kmeans_mean_score` alongside all 9 `{kmeans,cure,ridge}_fold_{1,2,3}_score` columns and tie-aware ~25%/50%/25% `aesthetic_bin` labels).
