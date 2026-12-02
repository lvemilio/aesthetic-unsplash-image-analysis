"""Stage 3: Build & Reconcile Canonical Unsplash Model Comparison Parquet.

Resolves the missing Stage 3 link between the AVA 3x3 nested CV fold checkpoints
(`ava_3x3_cure10k_single_sample_v2` / `ava_unsplash_cv_models.zip`) and the
downstream Unsplash stages:
  - Stage 4: Visual Style & Metadata Clustering (`clustering_unsplash_imola.ipynb`)
  - Stage 5: PCY & Apriori Association Rule Mining (`pcy.ipynb` / `pcy_clean.py`)

Canonical output: `data/unsplash_model_comparison.parquet` containing:
  - `photo_id`
  - 9 CV fold scores: `{kmeans,cure,ridge}_fold_{1,2,3}_score`
  - 6 model-local clusters: `{kmeans,cure}_fold_{1,2,3}_cluster`
  - Ensemble means: `kmeans_mean_score`, `cure_mean_score`, `ridge_mean_score`
  - `predicted_aesthetic_score` (canonical alias to `kmeans_mean_score`)
  - `aesthetic_bin` (tie-aware ~25% Low / 50% Average / 25% High quantile split)
  - Optional `legacy_ridge_score` if legacy `models/aesthetic_ridge_model.pkl` exists
  - `clip_embedding` (512-D float32) & `structural_features` (12-D raw float32)
  - Unsplash `photos.tsv000` EXIF & URL metadata

Also supports reconciling pre-existing legacy `.parquet` files
(`unsplash_predictions_25000.parquet`, `unsplash_scored_predictions.parquet`,
`unsplash_scored_25k.parquet`) and verifying/re-exporting Ridge checkpoints.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import io
import json
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageChops
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# ClusterMeanRegressor matching ava_full_nested_cv_colab.ipynb checkpoints.
# Supports both unpickling raw outer_*.joblib checkpoints and fitting locally.
# ---------------------------------------------------------------------------
class ClusterMeanRegressor(RegressorMixin, BaseEstimator):  # pragma: no cover
    """Cluster-mean regressor supporting K-Means and pyclustering CURE."""

    def __init__(
        self,
        method: str = "kmeans",
        n_clusters: int = 396,
        n_reps: int = 5,
        shrink: float = 0.2,
        sample_cap: int = 10_000,
        sample_seed: int = 11,
        n_init: int = 5,
        random_state: int = 42,
    ) -> None:
        self.method = method
        self.n_clusters = n_clusters
        self.n_reps = n_reps
        self.shrink = shrink
        self.sample_cap = sample_cap
        self.sample_seed = sample_seed
        self.n_init = n_init
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClusterMeanRegressor":
        X, y = check_X_y(X, y, y_numeric=True)
        self.n_features_in_ = X.shape[1]
        if self.method == "kmeans":
            self.clusterer_ = KMeans(
                n_clusters=self.n_clusters,
                n_init=self.n_init,
                algorithm="lloyd",
                random_state=self.random_state,
            ).fit(X)
        elif self.method == "cure":
            if not hasattr(np, "warnings"):
                np.warnings = warnings
            from pyclustering.cluster.cure import cure
            from pyclustering.core.wrapper import ccore_library

            if not ccore_library.workable():
                raise RuntimeError("CURE C++ backend unavailable; run on Linux x86-64 Colab.")
            cap = min(self.sample_cap, len(X))
            seed_seq = np.random.SeedSequence([self.random_state, self.sample_seed])
            self.sample_indices_ = np.random.default_rng(seed_seq).choice(len(X), cap, replace=False)
            fitted = cure(
                X[self.sample_indices_].astype(np.float64).tolist(),
                self.n_clusters,
                self.n_reps,
                self.shrink,
                ccore=True,
            ).process()
            groups = fitted.get_representors()
            self.representatives_ = np.vstack(groups).astype(np.float64)
            self.representative_labels_ = np.repeat(
                np.arange(self.n_clusters), [len(g) for g in groups]
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")

        labels = self._assign(X)
        counts = np.bincount(labels, minlength=self.n_clusters)
        if (counts == 0).any():
            raise ValueError("Empty cluster encountered during training assignment.")
        self.cluster_means_ = np.bincount(labels, weights=y, minlength=self.n_clusters) / counts
        return self

    def _assign(self, X: np.ndarray) -> np.ndarray:
        if self.method == "kmeans":
            return self.clusterer_.predict(X)
        reps = self.representatives_
        rep_labels = self.representative_labels_
        labels = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 512):
            block = X[start : start + 512]
            dists = cdist(block, reps, metric="sqeuclidean")
            labels[start : start + len(block)] = rep_labels[dists.argmin(axis=1)]
        return labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "cluster_means_")
        X = check_array(X)
        return self.cluster_means_[self._assign(X)]


def trim_uniform_borders(img: Image.Image, tolerance: int = 15) -> Image.Image:
    """Trim solid black/white contest borders (exact AVA preprocessing spec)."""
    img = img.convert("RGB")
    bg = Image.new(img.mode, img.size, img.getpixel((0, 0)))
    diff = ImageChops.difference(img, bg)
    diff = ImageChops.add(diff, diff, 2.0, -tolerance)
    bbox = diff.getbbox()
    return img.crop(bbox) if bbox else img


def extract_structural_features_raw(img: Image.Image) -> list[float]:
    """Extract 12 raw structural features matching AVA extraction order."""
    trimmed = trim_uniform_borders(img)
    w, h = trimmed.size
    arr = np.asarray(trimmed.resize((128, 128)), dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    contrast = float(np.std(lum))
    brightness = float(np.mean(lum))
    center_ratio = float(np.std(lum[32:96, 32:96])) / (contrast + 1e-5)
    return [
        brightness,
        contrast,
        center_ratio,
        float(np.mean(r)),
        float(np.mean(g)),
        float(np.mean(b)),
        float(np.std(r)),
        float(np.std(g)),
        float(np.std(b)),
        w / max(h, 1),
        float(w),
        float(h),
    ]


def compute_tie_aware_bins(scores: pd.Series) -> pd.Series:
    """Assign ~25% Low / 50% Average / 25% High tiers without splitting ties."""
    rounded = pd.to_numeric(scores, errors="coerce").astype(np.float64).round(10)
    vc = rounded.value_counts().sort_index()
    cum = vc.cumsum() / len(rounded)
    low_cut = (cum - 0.25).abs().idxmin()
    high_cut = (cum - 0.75).abs().idxmin()
    return pd.Series(
        np.where(
            rounded <= low_cut,
            "Low_Aesthetic",
            np.where(rounded > high_cut, "High_Aesthetic", "Average_Aesthetic"),
        ),
        index=scores.index,
    )


def verify_legacy_ridge_pkl(pkl_path: Path) -> dict:
    """Check whether legacy models/aesthetic_ridge_model.pkl exists and loads."""
    status = {
        "path": str(pkl_path),
        "exists": pkl_path.is_file(),
        "loadable": False,
        "format": None,
        "error": None,
    }
    if not pkl_path.is_file():
        status["error"] = "File not found locally."
        return status
    try:
        obj = joblib.load(pkl_path)
        if isinstance(obj, dict) and "model" in obj and "scaler" in obj:
            status["loadable"] = True
            status["format"] = "legacy_dict_12d_scaler_524d_ridge"
        elif hasattr(obj, "predict"):
            status["loadable"] = True
            status["format"] = "sklearn_pipeline_524d"
        else:
            status["error"] = f"Unexpected object type: {type(obj).__name__}"
    except Exception as exc:  # pragma: no cover
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def reexport_ridge_from_cv_run(cv_run_dir: Path, out_path: Path) -> Path:
    """Re-export Ridge from ava_3x3_cure10k_single_sample_v2/ridge_final.joblib."""
    candidates = [
        cv_run_dir / "ridge_final.joblib",
        cv_run_dir / "checkpoints" / "models" / "final_ridge.joblib",
        cv_run_dir / "checkpoints" / "models" / "outer_1_ridge.joblib",
    ]
    source = next((p for p in candidates if p.is_file()), None)
    if source is None:
        raise FileNotFoundError(
            f"No Ridge checkpoint found under {cv_run_dir}. "
            "Expected ridge_final.joblib or checkpoints/models/final_ridge.joblib."
        )
    loaded = joblib.load(source)
    pipeline = loaded["model"] if isinstance(loaded, dict) and "model" in loaded else loaded
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_path, compress=3)
    return out_path


def _predict_with_checkpoint_dir(
    cv_run_dir: Path, clip_embeddings: np.ndarray, structural_features: np.ndarray, photo_ids: np.ndarray
) -> pd.DataFrame:
    """Run all 9 outer-fold checkpoints directly from ava_3x3_cure10k_single_sample_v2."""
    # Ensure unpickler can resolve __main__.ClusterMeanRegressor
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "ClusterMeanRegressor"):
        setattr(main_mod, "ClusterMeanRegressor", ClusterMeanRegressor)

    raw_features = np.hstack([clip_embeddings, structural_features]).astype(np.float32)
    result = pd.DataFrame({"photo_id": photo_ids.astype(str)})
    model_specs = [
        ("kmeans", "k_means"),
        ("cure", "cure"),
        ("ridge", "ridge"),
    ]
    for fold in (1, 2, 3):
        for method_key, slug in model_specs:
            ckpt_path = cv_run_dir / "checkpoints" / "models" / f"outer_{fold}_{slug}.joblib"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing AVA CV fold checkpoint: {ckpt_path}")
            payload = joblib.load(ckpt_path)
            pipeline = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
            if method_key == "ridge":
                scores = pipeline.predict(raw_features)
                result[f"ridge_fold_{fold}_score"] = scores.astype(np.float32)
            else:
                preproc = pipeline[:-1]
                reg = pipeline.steps[-1][1]
                transformed = preproc.transform(raw_features)
                labels = reg._assign(transformed)
                scores = reg.cluster_means_[labels]
                result[f"{method_key}_fold_{fold}_score"] = scores.astype(np.float32)
                result[f"{method_key}_fold_{fold}_cluster"] = labels.astype(np.int32)
    return result


def _predict_with_ava_bundle_dir(
    bundle_dir: Path,
    clip_arr: np.ndarray,
    struct_arr: np.ndarray,
    photo_ids: np.ndarray,
    batch_size: int = 1024,
) -> pd.DataFrame:
    """Run all 9 models from an extracted ava_unsplash_cv_models directory."""
    sys.path.insert(0, str(bundle_dir))
    try:
        from ava_predictor import AvaModels, _features, predict_state  # type: ignore

        try:
            models = AvaModels(bundle_dir)
            return models.predict(clip_arr, struct_arr, photo_ids=photo_ids, batch_size=batch_size)
        except RuntimeError as exc:
            if "Install this bundle's requirements.txt" not in str(exc):
                raise
            warnings.warn(
                f"AvaModels strict package-version check triggered ({exc}); "
                "falling back to direct manifest + joblib inference.",
                RuntimeWarning,
                stacklevel=2,
            )
            manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("format_version") != 1:
                raise
            features = _features(clip_arr, struct_arr)
            result = pd.DataFrame({"photo_id": np.asarray(photo_ids)})
            for entry in manifest["models"]:
                filename = entry["file"]
                if Path(filename).name != filename:
                    raise ValueError("Model filenames must be local to the bundle.")
                state = joblib.load(bundle_dir / filename)
                scores, labels = predict_state(state, features, batch_size)
                if not np.isfinite(scores).all():
                    raise RuntimeError(f"Non-finite predictions from {entry['name']}.")
                result[f"{entry['name']}_score"] = scores
                if labels is not None:
                    result[f"{entry['name']}_cluster"] = labels
            return result
    finally:
        if str(bundle_dir) in sys.path:
            sys.path.remove(str(bundle_dir))


def score_from_features(
    features_df: pd.DataFrame,
    cv_bundle_path: Path | None = None,
    cv_run_dir: Path | None = None,
    legacy_ridge_pkl: Path | None = None,
    batch_size: int = 1024,
) -> pd.DataFrame:
    """Score extracted (clip_embedding, structural_features) with all 9 AVA CV models."""
    required = {"photo_id", "clip_embedding", "structural_features"}
    missing = sorted(required - set(features_df.columns))
    if missing:
        raise ValueError(f"Feature dataframe missing required columns: {missing}")

    photo_ids = features_df["photo_id"].astype(str).to_numpy()
    clip_arr = np.vstack(features_df["clip_embedding"].values).astype(np.float32)
    struct_arr = np.vstack(features_df["structural_features"].values).astype(np.float32)

    scored_df = None
    if cv_bundle_path is not None and cv_bundle_path.exists():
        if cv_bundle_path.is_dir() and (cv_bundle_path / "ava_predictor.py").is_file():
            scored_df = _predict_with_ava_bundle_dir(cv_bundle_path, clip_arr, struct_arr, photo_ids, batch_size=batch_size)
        elif cv_bundle_path.is_file() and cv_bundle_path.suffix == ".zip":
            with tempfile.TemporaryDirectory(prefix="ava-bundle-") as tmp_dir:
                tmp_path = Path(tmp_dir)
                with zipfile.ZipFile(cv_bundle_path) as archive:
                    archive.extractall(tmp_path)
                if (tmp_path / "ava_predictor.py").is_file():
                    scored_df = _predict_with_ava_bundle_dir(tmp_path, clip_arr, struct_arr, photo_ids, batch_size=batch_size)
                elif (tmp_path / "checkpoints" / "models").is_dir():
                    scored_df = _predict_with_checkpoint_dir(tmp_path, clip_arr, struct_arr, photo_ids)

    if scored_df is None:
        if cv_run_dir is None or not cv_run_dir.exists():
            raise FileNotFoundError(
                "Neither an ava_unsplash_cv_models bundle (.zip/dir) nor an "
                "ava_3x3_cure10k_single_sample_v2 checkpoint directory was found."
            )
        scored_df = _predict_with_checkpoint_dir(cv_run_dir, clip_arr, struct_arr, photo_ids)

    # Optionally score legacy standalone Ridge .pkl (uses 12-D scaler + 524-D Ridge)
    if legacy_ridge_pkl is not None and legacy_ridge_pkl.is_file():
        status = verify_legacy_ridge_pkl(legacy_ridge_pkl)
        if status["loadable"]:
            artifacts = joblib.load(legacy_ridge_pkl)
            if status["format"] == "legacy_dict_12d_scaler_524d_ridge":
                struct_scaled = artifacts["scaler"].transform(struct_arr)
                X_legacy = np.hstack([clip_arr, struct_scaled])
                scored_df["legacy_ridge_score"] = artifacts["model"].predict(X_legacy).astype(np.float32)
            else:
                X_524 = np.hstack([clip_arr, struct_arr])
                scored_df["legacy_ridge_score"] = artifacts.predict(X_524).astype(np.float32)

    scored_df["clip_embedding"] = features_df["clip_embedding"].tolist()
    scored_df["structural_features"] = features_df["structural_features"].tolist()
    return finalize_comparison_schema(scored_df)


def extract_unsplash_features_from_urls(
    photos_df: pd.DataFrame,
    max_photos: int | None = None,
    batch_size: int = 64,
    num_workers: int = 16,
    timeout: int = 10,
) -> pd.DataFrame:
    """Download Unsplash ?w=400&q=80 thumbnails and extract 512-D CLIP + 12-D raw structural."""
    import requests
    import torch
    from tqdm.auto import tqdm
    from transformers import CLIPModel, CLIPProcessor

    target = photos_df.head(max_photos) if max_photos else photos_df
    device = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    model_id = "openai/clip-vit-base-patch32"
    clip_model = CLIPModel.from_pretrained(model_id).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id)
    session = requests.Session()

    def _download(rec):
        pid = str(rec["photo_id"])
        base = str(rec["photo_image_url"])
        sep = "&" if "?" in base else "?"
        url = f"{base}{sep}w=400&q=80"
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 200:
                with Image.open(io.BytesIO(resp.content)) as im:
                    trimmed = trim_uniform_borders(im)
                    struct_12 = extract_structural_features_raw(trimmed)
                    return {"photo_id": pid, "img": trimmed, "struct": struct_12, "ok": True}
        except Exception:
            pass
        return {"photo_id": pid, "ok": False}

    records = target[["photo_id", "photo_image_url"]].to_dict("records")
    rows = []
    chunk_size = batch_size * 4
    pbar = tqdm(total=len(records), desc="Extracting Unsplash CLIP + Raw Structural")
    for start in range(0, len(records), chunk_size):
        chunk = records[start : start + chunk_size]
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
            ok_items = [r for r in pool.map(_download, chunk) if r["ok"]]
        for b_start in range(0, len(ok_items), batch_size):
            batch = ok_items[b_start : b_start + batch_size]
            imgs = [x["img"] for x in batch]
            with torch.no_grad():
                inputs = processor(images=imgs, return_tensors="pt").to(device)
                vis = clip_model.vision_model(pixel_values=inputs["pixel_values"])
                emb = clip_model.visual_projection(vis.pooler_output)
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1).cpu().numpy().astype(np.float32)
            for item, vec in zip(batch, emb):
                rows.append(
                    {
                        "photo_id": item["photo_id"],
                        "clip_embedding": vec.tolist(),
                        "structural_features": item["struct"],
                    }
                )
        pbar.update(len(chunk))
    pbar.close()
    return pd.DataFrame(rows)


def finalize_comparison_schema(
    df: pd.DataFrame,
    raw_unsplash_dir: Path | None = None,
    features_parquet: Path | None = None,
) -> pd.DataFrame:
    """Normalize columns, ensemble means, tie-aware bins, and metadata joins."""
    out = df.copy()
    out["photo_id"] = out["photo_id"].astype(str)
    out = out.drop_duplicates("photo_id").reset_index(drop=True)

    for alg in ("kmeans", "cure", "ridge"):
        cols = [f"{alg}_fold_{f}_score" for f in (1, 2, 3) if f"{alg}_fold_{f}_score" in out.columns]
        if cols:
            for c in cols:
                out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)
            out[f"{alg}_mean_score"] = out[cols].mean(axis=1).astype(np.float32)

    if "kmeans_mean_score" in out.columns:
        out["predicted_aesthetic_score"] = out["kmeans_mean_score"]
        out["aesthetic_bin"] = compute_tie_aware_bins(out["kmeans_mean_score"])
    elif "predicted_aesthetic_score" in out.columns and "aesthetic_bin" not in out.columns:
        out["aesthetic_bin"] = compute_tie_aware_bins(out["predicted_aesthetic_score"])

    if "clip_embedding" not in out.columns and features_parquet is not None and features_parquet.is_file():
        feat_cols = ["photo_id", "clip_embedding"]
        df_feat = pd.read_parquet(features_parquet, columns=feat_cols)
        df_feat["photo_id"] = df_feat["photo_id"].astype(str)
        out = out.merge(df_feat.drop_duplicates("photo_id"), on="photo_id", how="left")

    if raw_unsplash_dir is not None and raw_unsplash_dir.exists():
        meta_cols = [
            "photo_image_url",
            "exif_camera_make",
            "exif_camera_model",
            "exif_aperture_value",
            "exif_iso",
            "exif_focal_length",
            "exif_exposure_time",
            "photo_width",
            "photo_height",
            "photo_aspect_ratio",
        ]
        missing_meta = [c for c in meta_cols if c not in out.columns]
        if missing_meta:
            photo_files = sorted(glob.glob(str(raw_unsplash_dir / "photos.*sv*")))
            if photo_files:
                avail = pd.read_csv(photo_files[0], sep="\t", nrows=0).columns.tolist()
                use_cols = ["photo_id"] + [c for c in missing_meta if c in avail]
                df_meta = pd.concat(
                    [pd.read_csv(f, sep="\t", usecols=use_cols, low_memory=False) for f in photo_files],
                    ignore_index=True,
                ).drop_duplicates("photo_id")
                df_meta["photo_id"] = df_meta["photo_id"].astype(str)
                out = out.merge(df_meta, on="photo_id", how="left")

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or reconcile data/unsplash_model_comparison.parquet.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--cv-bundle", type=Path, default=None, help="Path to ava_unsplash_cv_models.zip or extracted folder")
    parser.add_argument("--cv-run-dir", type=Path, default=None, help="Path to ava_3x3_cure10k_single_sample_v2 folder")
    parser.add_argument("--features-parquet", type=Path, default=None)
    parser.add_argument("--raw-unsplash-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-photos", type=int, default=None)
    parser.add_argument("--reconcile-only", action="store_true", help="Assemble canonical parquet from existing local parquets without re-scoring")
    parser.add_argument("--verify-ridge", action="store_true", help="Verify models/aesthetic_ridge_model.pkl and exit")
    args = parser.parse_args()

    ridge_path = args.models_dir / "aesthetic_ridge_model.pkl"
    if args.verify_ridge:
        print(json.dumps(verify_legacy_ridge_pkl(ridge_path), indent=2))
        return

    raw_dir = args.raw_unsplash_dir or (args.data_dir / "unsplash-research-dataset-lite-latest")
    out_path = args.output or (args.data_dir / "unsplash_model_comparison.parquet")
    feat_path = args.features_parquet or next(
        (
            p
            for p in [
                args.data_dir / "processed" / "unsplash_features_25000.parquet",
                args.data_dir / "unsplash_features_25k.parquet",
            ]
            if p.is_file()
        ),
        None,
    )

    if args.reconcile_only:
        candidates = [
            args.data_dir / "unsplash_model_comparison.parquet",
            REPO_ROOT / "results" / "predictions" / "unsplash_predictions_25000.parquet",
            args.data_dir / "unsplash_scored_predictions.parquet",
            args.data_dir / "unsplash_scored_25k.parquet",
        ]
        src = next((p for p in candidates if p.is_file()), None)
        if src is None:
            raise FileNotFoundError(
                "No existing Unsplash prediction parquet found to reconcile. Checked: "
                + ", ".join(str(p) for p in candidates)
            )
        df_in = pd.read_parquet(src)
        df_out = finalize_comparison_schema(df_in, raw_unsplash_dir=raw_dir, features_parquet=feat_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_parquet(out_path, index=False)
        print(f"Reconciled {len(df_out):,} rows from {src} -> {out_path}")
        return

    if feat_path is not None and feat_path.is_file():
        features_df = pd.read_parquet(feat_path)
    else:
        photo_files = sorted(glob.glob(str(raw_dir / "photos.*sv*")))
        if not photo_files:
            raise FileNotFoundError(f"No photos.tsv000 found in {raw_dir}")
        photos_df = pd.concat(
            [pd.read_csv(f, sep="\t", low_memory=False) for f in photo_files],
            ignore_index=True,
        ).drop_duplicates("photo_id")
        features_df = extract_unsplash_features_from_urls(photos_df, max_photos=args.max_photos)
        feat_out = args.data_dir / "processed" / "unsplash_features_25000.parquet"
        feat_out.parent.mkdir(parents=True, exist_ok=True)
        features_df.to_parquet(feat_out, index=False)
        print(f"Saved extracted features ({len(features_df):,} rows) -> {feat_out}")

    scored_df = score_from_features(
        features_df,
        cv_bundle_path=args.cv_bundle,
        cv_run_dir=args.cv_run_dir,
        legacy_ridge_pkl=ridge_path if ridge_path.is_file() else None,
    )
    final_df = finalize_comparison_schema(scored_df, raw_unsplash_dir=raw_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_parquet(out_path, index=False)
    print(f"Saved canonical Unsplash model comparison ({len(final_df):,} rows) -> {out_path}")


if __name__ == "__main__":
    main()
