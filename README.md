# Photo Aesthetic Explorer — Aesthetic Prediction & Visual Pattern Analysis on AVA and Unsplash

**DTU 02807 — Computational Tools for Data Science (Group 11)**  
Imola Szin (`s263337`), Mao Jiangnan (`s263809`), Emils Vigants (`s262995`), Prithvi Kumar Malarvizhi (`s252617`)

End-to-end unified pipeline training CLIP ViT-B/32 + structural aesthetic models on the **AVA dataset (255,293 images)** via 3x3 nested cross-validation, transferring all 9 fold models (**Ridge**, **K-Means**, **genuine `pyclustering` CURE 10k**) to **Unsplash Lite (25k photos)**, and mining aesthetic patterns via **Visual/EXIF Clustering** and **PCY + Apriori Association Rule Mining**.

---

## Entry Point

Open the single consolidated master notebook:

- [`notebooks/00_unified_pipeline.ipynb`](notebooks/00_unified_pipeline.ipynb)

All environment paths, Google Drive mounts, and runtime toggle flags live in **Section 0** at the top of the notebook (`IN_COLAB = "google.colab" in sys.modules`), with zero hardcoded `/content/drive/...` paths in downstream stages.

---

## Repository Directory Tree (GitHub vs. Google Drive)

Large binary artifacts (`.parquet`, `.tsv000`, `.pkl`, `.joblib`, `.zip`) are excluded by `.gitignore` so the repository remains under GitHub's 100 MB file-size limit while small result CSVs, figures, logs, scripts, and notebooks stay tracked.

```text
aesthetic-unsplash-image-analysis/
├── README.md
├── .env.example                                  # Optional local/Colab path overrides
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
│   ├── clustering_unsplash_imola.ipynb           # Stage 4 source (50D PCA Visual + 30D SVD/EXIF Clustering; outputs cleared; rendered run preserved on main@1e9e6d2)
│   ├── pcy.ipynb                                 # Stage 5 executable notebook (reconstructed from pcy.html + pcy_clean.py)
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
│   └── reports/                                  # Verified summary & published team-run CSVs for zero-Drive reproduction
│
├── docs/                                         # Course project PDFs & report outline
│
├── archive/                                      # Superseded 20k Ward/CURE (525-feat + std_score) prototypes & drafts
│   └── README.md
│
├── data/                                         # [LOCAL GITIGNORED / OPTIONAL GOOGLE DRIVE OR GITHUB RELEASE]
│   ├── ava_cleaned_features.parquet              # (Colab Drive: 255,293 rows | local: 20,420-row sample)
│   ├── unsplash-research-dataset-lite-latest/    # (.tsv000 metadata: photos, keywords, colors, ...)
│   ├── unsplash_model_comparison.parquet         # Canonical Stage 3 -> Stages 4 & 5 table
│   └── ...
│
└── models/                                       # [LOCAL GITIGNORED / OPTIONAL GOOGLE DRIVE]
    ├── aesthetic_ridge_model.pkl                 # Optional legacy standalone Ridge model
    └── aesthetic_cluster_model.pkl               # Optional standalone 32-cluster CLIP model
```

> **One-Click "Run All" Design (GitHub vs. Google Drive):** GitHub rejects individual files over **100 MB** (the full 255,293-row AVA `.parquet`, raw `.tsv000` datasets, and `.joblib` checkpoints exceed git repo size limits). Therefore, `notebooks/00_unified_pipeline.ipynb` sets **`USE_GOOGLE_DRIVE = False` by default** so any grader/professor opening the notebook alone can click **Run All** (locally or in Colab) with **zero Drive OAuth popups**: Section 0 automatically clones this repository cleanly from GitHub, Stages 1–5 execute live whenever raw `.parquet`/`.tsv000` files are attached locally, and cleanly fall back to verified tracked CSV tables in `results/reports/published_*.csv` + `logs/` when running solely from the GitHub repo. Outputs in `notebooks/clustering_unsplash_imola.ipynb` were also cleared (~31 KiB; original embedded galleries remain preserved in `main` commit `1e9e6d2`).

---

## Optional Google Drive Structure (Only When `USE_GOOGLE_DRIVE = True`)

If you want to re-run or re-validate directly against the full heavy raw `.parquet` / checkpoint files stored on personal Google Drive in Colab, set **`USE_GOOGLE_DRIVE = True`** in Section 0 and organize Drive as follows:

```text
/content/drive/MyDrive/
├── ava_full_features/
│   ├── ava_cleaned_features.parquet              # Full 255,293-row AVA CLIP + 12-D structural parquet
│   └── part-*.parquet                            # Stage 1 crash-safe extraction checkpoints (if re-running)
│
├── ava_nested_cv_results/
│   └── ava_3x3_cure10k_single_sample_v2/
│       ├── fold_scores.csv                       # Outer-fold CV table (Stage 2 checkpoint)
│       ├── tuning_scores.csv                     # Inner-CV tuning table
│       ├── rating_bin_errors.csv                 # Optional AVA tail-bin error audit
│       ├── ava_unsplash_cv_models.zip            # Exported 9-model AvaModels bundle
│       └── checkpoints/models/
│           ├── outer_{1,2,3}_{k_means,cure,ridge}.joblib
│           └── final_ridge.joblib / ridge_final.joblib
│
└── unsplash_data/                                # Or fallback: /content/drive/MyDrive/unsplash_external_testing/
    ├── data/
    │   ├── unsplash-research-dataset-lite-latest/
    │   │   ├── photos.tsv000
    │   │   └── keywords.tsv000
    │   └── unsplash_model_comparison.parquet     # Canonical Stage 3 output for Stages 4 & 5
    ├── models/
    │   ├── ava_unsplash_cv_models.zip            # Optional location for Stage 3 bundle
    │   └── aesthetic_ridge_model.pkl             # Optional legacy standalone Ridge model
    └── results/                                  # Figures & CSV tables written here in Colab
```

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
| **One-Click Default Reproduction** | `RUN_AVA_EXTRACTION = False`<br>`RUN_CLUSTER_CV = False`<br>`RUN_UNSPLASH_SCORING = False`<br>`USE_GOOGLE_DRIVE = False` | **Standard Colab CPU (12 GB RAM)** or Local Laptop | Runs with zero Drive OAuth popups: validates local AVA `.parquet` if present, loads 255k 3x3 CV tables & inner-CV logs, and executes Stages 3–5 live if `unsplash_model_comparison.parquet` exists or cleanly renders verified tracked summaries (`results/reports/published_*.csv`). |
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

# 2. Optional: configure Drive or local path overrides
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
