from collections import defaultdict
import glob
from pathlib import Path
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# 1. Load Model Comparison Predictions, EXIF Metadata & Keywords
# -----------------------------------------------------------------------------
data_dir = Path("data")
df_photos = pd.read_parquet(data_dir / "unsplash_model_comparison.parquet")

raw_unsplash_data_dir = Path("data/unsplash-research-dataset-lite-latest")

# Merge missing EXIF columns from photos.tsv000
exif_cols = ["exif_camera_make", "exif_aperture_value", "exif_iso"]
missing_exif = [c for c in exif_cols if c not in df_photos.columns]
if missing_exif:
  photo_files = sorted(
      glob.glob(str(raw_unsplash_data_dir / "photos.*sv*"))
  )
  df_exif = pd.concat(
      [
          pd.read_csv(
              f, sep="\t", usecols=["photo_id"] + missing_exif, low_memory=False
          )
          for f in photo_files
      ],
      ignore_index=True,
  ).drop_duplicates("photo_id")
  df_photos = df_photos.merge(df_exif, on="photo_id", how="inner")

# Create 'aesthetic_bin' from the K-Means ensemble score (mean of folds 1-3)
km_score_cols = [
    c
    for c in df_photos.columns
    if c.startswith("kmeans_fold_") and c.endswith("_score")
]
km_score = df_photos[km_score_cols].mean(axis=1)

# Tie-aware quantile cut (~25% Low / 50% Average / 25% High) so identical cluster scores aren't split
vc = km_score.round(10).value_counts().sort_index()
cum = vc.cumsum() / len(km_score)
low_cut = (cum - 0.25).abs().idxmin()
high_cut = (cum - 0.75).abs().idxmin()

df_photos["aesthetic_bin"] = np.where(
    km_score.round(10) <= low_cut,
    "Low_Aesthetic",
    np.where(
        km_score.round(10) > high_cut, "High_Aesthetic", "Average_Aesthetic"
    ),
)

# Load keywords table
keyword_files = sorted(glob.glob(str(raw_unsplash_data_dir / "keywords.*sv*")))
if keyword_files:
  df_kw = pd.concat(
      [
          pd.read_csv(f, sep="\t", header=0, low_memory=False)
          for f in keyword_files
      ],
      ignore_index=True,
  )
else:
  raise FileNotFoundError("Could not find keywords.tsv000 in data directory")

# Filter keywords for quality
if "confidence" in df_kw.columns:
  df_kw_clean = df_kw[df_kw["confidence"] >= 0.5]
else:
  ai_cols = [
      c
      for c in df_kw.columns
      if c.startswith("ai_service_") and c.endswith("_confidence")
  ]
  if ai_cols:
    conf = df_kw[ai_cols].max(axis=1)
    if "suggested_by_user" in df_kw.columns:
      is_user = (
          df_kw["suggested_by_user"]
          .astype(str)
          .str.lower()
          .isin(["t", "true", "1"])
      )
      conf = np.where(is_user & pd.isna(conf), 1.0, conf)
    df_kw_clean = df_kw[conf >= 0.5]
  else:
    df_kw_clean = df_kw

# Group keywords per photo ID (normalize tokens, skipping NaNs)
df_kw_clean = df_kw_clean.dropna(subset=["keyword"])
df_kw_clean = df_kw_clean.assign(conf=conf).sort_values(
    ["photo_id", "conf"], ascending=[True, False]
)
photo_to_tags = (
    df_kw_clean.groupby("photo_id")["keyword"]
    .apply(
        lambda tags: [
            f"Tag_{str(t).lower().strip().replace(' ', '_')}" for t in tags[:6]
        ]
    )
    .to_dict()
)

# -----------------------------------------------------------------------------
# 2. Build Market Baskets with Discretized Features
# -----------------------------------------------------------------------------
baskets = []

for _, row in df_photos.iterrows():
  basket = set()
  pid = row["photo_id"]

  # 1. Aesthetic Target Tier (from K-Means clustering)
  basket.add(f"Aesthetic_{row['aesthetic_bin']}")

  # 2. Camera Brand (match first word so 'NIKON CORPORATION' -> 'Nikon')
  make_raw = str(row.get("exif_camera_make", "")).strip()
  make = make_raw.split()[0].capitalize() if make_raw else ""
  if make in ["Canon", "Nikon", "Sony", "Fujifilm", "Apple", "Leica"]:
    basket.add(f"Make_{make}")

  # 3. Discretized Aperture (f-stop)
  try:
    ap = float(row.get("exif_aperture_value", np.nan))
    if ap <= 2.0:
      basket.add("Aperture_VeryWide_f1.4-2.0")
    elif ap <= 2.8:
      basket.add("Aperture_Wide_f2.8")
    elif 3.5 <= ap <= 5.6:
      basket.add("Aperture_Standard_f3.5-5.6")
    elif ap >= 8.0:
      basket.add("Aperture_Narrow_f8+")
  except (ValueError, TypeError):
    pass

  # 4. Discretized ISO
  try:
    iso = float(row.get("exif_iso", np.nan))
    if iso <= 100:
      basket.add("ISO_Base_100")
    elif iso <= 400:
      basket.add("ISO_Medium_200-400")
    elif iso >= 1600:
      basket.add("ISO_High_1600+")
  except (ValueError, TypeError):
    pass

  # 5. Semantic Tags
  if pid in photo_to_tags:
    for tag in photo_to_tags[pid]:
      basket.add(tag)

  baskets.append(sorted(list(basket)))

print(f"Total Market Baskets Formed: {len(baskets):,}")
print("Example Basket 1:", baskets[0])
print("Example Basket 2:", baskets[1])

# %%
from collections import Counter
import pandas as pd

# Count all items and isolate Tag_* tokens
item_counts = Counter(item for basket in baskets for item in basket)
tag_counts = {
    item: cnt for item, cnt in item_counts.items() if item.startswith("Tag_")
}

df_tags = (
    pd.DataFrame(
        [
            {"Tag": tag, "Count": cnt, "Support (%)": cnt / len(baskets) * 100}
            for tag, cnt in tag_counts.items()
        ]
    )
    .sort_values("Count", ascending=False)
    .reset_index(drop=True)
)

print(f"Total unique Tag_* tokens across all baskets: {len(df_tags):,}")
print(
    "Tags appearing in >= 0.5% of photos"
    f" ({int(0.005 * len(baskets))}+ photos):"
    f" {(df_tags['Support (%)'] >= 0.5).sum()}"
)
print(
    "Tags appearing in >= 1.5% of photos"
    f" ({int(0.015 * len(baskets))}+ photos):"
    f" {(df_tags['Support (%)'] >= 1.5).sum()}"
)

# Display the top 40 most frequent tags
display(
    df_tags.head(40).style.format(
        {"Count": "{:,}", "Support (%)": "{:.2f}%"}
    )
)

# Optional: uncomment the line below to print the full alphabetical list of all unique tags
# print(sorted(tag_counts.keys()))

# %%
from collections import defaultdict
import itertools
import numpy as np
import pandas as pd


class TagAssociationMiner:
  """PCY (k=2) + Apriori (k=3, 4) miner for 1-, 2-, and 3-tag rules."""

  def __init__(self, min_support_ratio=0.005, num_buckets=100_007):
    self.min_support_ratio = min_support_ratio
    self.num_buckets = num_buckets

  def _hash_pair(self, u, v):
    return (hash(u) ^ hash(v)) % self.num_buckets

  def fit(self, baskets):
    self.N = len(baskets)
    self.s = max(1, int(self.min_support_ratio * self.N))
    print(
        f"Mining on N = {self.N:,} baskets | Min Support = {self.s:,}"
        f" ({self.min_support_ratio*100:.2f}%)"
    )

    # Keep only Aesthetic_* and Tag_* items so rules reflect pure tag combinations
    filtered_baskets = [
        [
            it
            for it in b
            if it.startswith("Tag_") or it.startswith("Aesthetic_")
        ]
        for b in baskets
    ]

    # --- PASS 1 (PCY): Singletons L1 & Pair Hash Buckets ---
    self.item_counts = defaultdict(int)
    bucket_counts = np.zeros(self.num_buckets, dtype=np.int32)

    for b in filtered_baskets:
      for it in b:
        self.item_counts[it] += 1
      for u, v in itertools.combinations(b, 2):
        bucket_counts[self._hash_pair(u, v)] += 1

    self.L1 = {it for it, c in self.item_counts.items() if c >= self.s}
    bitmap = bucket_counts >= self.s

    # --- PASS 2 (PCY): Frequent Pairs L2 ---
    c2_counts = defaultdict(int)
    for b in filtered_baskets:
      surv = [it for it in b if it in self.L1]
      for u, v in itertools.combinations(surv, 2):
        if bitmap[self._hash_pair(u, v)]:
          c2_counts[(u, v)] += 1

    self.L = {
        1: {(it,): self.item_counts[it] for it in self.L1},
        2: {pair: c for pair, c in c2_counts.items() if c >= self.s},
    }
    print(f"  |L1| = {len(self.L[1]):,} | |L2| = {len(self.L[2]):,}")

    # --- PASSES 3 & 4 (Apriori): Frequent Triples L3 & Quadruples L4 ---
    for k in (3, 4):
      prev_L = self.L[k - 1]
      prev_set = set(prev_L.keys())
      if not prev_set:
        self.L[k] = {}
        break

      # Prefix join on sorted (k-1)-tuples + downward-closure subset check
      by_prefix = defaultdict(list)
      for itemset in sorted(prev_set):
        by_prefix[itemset[:-1]].append(itemset[-1])

      candidates = set()
      for prefix, tails in by_prefix.items():
        for a, b_tail in itertools.combinations(tails, 2):
          cand = prefix + (a, b_tail)
          if all(
              sub in prev_set for sub in itertools.combinations(cand, k - 1)
          ):
            candidates.add(cand)

      if not candidates:
        self.L[k] = {}
        break

      cand_items = {it for cand in candidates for it in cand}
      ck_counts = defaultdict(int)
      for b in filtered_baskets:
        surv = [it for it in b if it in cand_items]
        if len(surv) >= k:
          for comb in itertools.combinations(surv, k):
            if comb in candidates:
              ck_counts[comb] += 1

      self.L[k] = {cand: c for cand, c in ck_counts.items() if c >= self.s}
      print(
          f"  |C{k}| = {len(candidates):,} -> |L{k}| = {len(self.L[k]):,}"
      )

    return self

  def get_tag_rules(self, target_tier, n_tags, top_n=15):
    """Extract rules {Tag_1, ..., Tag_n} => target_tier from L_{n+1}."""
    k = n_tags + 1
    y_supp = self.item_counts[target_tier] / self.N
    rows = []

    for itemset, count_xy in self.L.get(k, {}).items():
      if target_tier not in itemset:
        continue
      ant = tuple(it for it in itemset if it != target_tier)
      if not all(it.startswith("Tag_") for it in ant):
        continue

      # Look up antecedent support in L_{n_tags}
      ant_count = self.L[n_tags].get(ant)
      if not ant_count:
        continue

      supp = count_xy / self.N
      conf = count_xy / ant_count
      lift = conf / y_supp

      rows.append({
          f"Tags (n={n_tags})": ", ".join(
              t.replace("Tag_", "") for t in ant
          ),
          "Support": f"{supp*100:.2f}%",
          "Confidence": f"{conf*100:.2f}%",
          "Lift": round(lift, 3),
          "Joint Count": count_xy,
          "Tag Set Count": ant_count,
      })

    df_res = pd.DataFrame(rows)
    if df_res.empty:
      return df_res
    return (
        df_res.sort_values("Lift", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


# Run the miner
miner = TagAssociationMiner(min_support_ratio=0.005, num_buckets=100_007).fit(
    baskets
)

# Display 1-, 2-, and 3-tag rules for both High and Low aesthetic tiers
for tier in ["Aesthetic_High_Aesthetic", "Aesthetic_Low_Aesthetic"]:
  base_rate = miner.item_counts[tier] / miner.N * 100
  print("\n" + "=" * 88)
  print(f"ASSOCIATION RULES FOR: {tier} (Baseline prevalence: {base_rate:.2f}%)")
  print("=" * 88)
  for n_tags in (1, 2, 3):
    print(f"\n--- Top {n_tags}-Tag Rules -> {tier} ---")
    df_rules = miner.get_tag_rules(tier, n_tags=n_tags, top_n=12)
    if df_rules.empty:
      print(
          f"No {n_tags}-tag rules met the support threshold. Try lowering"
          " min_support_ratio."
      )
    else:
      display(df_rules)

# %%
from collections import Counter, defaultdict
import itertools
import numpy as np
import pandas as pd

EXIF_PREFIXES = ("Make_", "Aperture_", "ISO_")

# 1. Inspect EXIF token frequencies across all baskets
exif_counts = Counter(
    item
    for basket in baskets
    for item in basket
    if item.startswith(EXIF_PREFIXES)
)

photos_with_exif = sum(
    1 for b in baskets if any(it.startswith(EXIF_PREFIXES) for it in b)
)
print(
    f"Photos with at least 1 EXIF token: {photos_with_exif:,} /"
    f" {len(baskets):,} ({photos_with_exif/len(baskets)*100:.1f}%)"
)

df_exif_vocab = (
    pd.DataFrame(
        [
            {"EXIF Token": tok, "Count": cnt, "Support (%)": cnt / len(baskets) * 100}
            for tok, cnt in exif_counts.items()
        ]
    )
    .sort_values("Count", ascending=False)
    .reset_index(drop=True)
)
display(
    df_exif_vocab.style.format({"Count": "{:,}", "Support (%)": "{:.2f}%"})
)


# 2. Pure EXIF Association Miner (PCY k=2 + Apriori k=3, 4)
class ExifAssociationMiner:

  def __init__(self, min_support_ratio=0.005, num_buckets=100_007):
    self.min_support_ratio = min_support_ratio
    self.num_buckets = num_buckets

  def _hash_pair(self, u, v):
    return (hash(u) ^ hash(v)) % self.num_buckets

  def fit(self, baskets):
    self.N = len(baskets)
    self.s = max(1, int(self.min_support_ratio * self.N))

    # Keep ONLY Aesthetic_* and EXIF tokens (Make_, Aperture_, ISO_)
    exif_baskets = [
        [
            it
            for it in b
            if it.startswith("Aesthetic_") or it.startswith(EXIF_PREFIXES)
        ]
        for b in baskets
    ]

    # Pass 1 (PCY): Singletons & Pair Buckets
    self.item_counts = defaultdict(int)
    bucket_counts = np.zeros(self.num_buckets, dtype=np.int32)
    for b in exif_baskets:
      for it in b:
        self.item_counts[it] += 1
      for u, v in itertools.combinations(b, 2):
        bucket_counts[self._hash_pair(u, v)] += 1

    self.L1 = {it for it, c in self.item_counts.items() if c >= self.s}
    bitmap = bucket_counts >= self.s

    # Pass 2 (PCY): Frequent Pairs L2
    c2_counts = defaultdict(int)
    for b in exif_baskets:
      surv = [it for it in b if it in self.L1]
      for u, v in itertools.combinations(surv, 2):
        if bitmap[self._hash_pair(u, v)]:
          c2_counts[(u, v)] += 1

    self.L = {
        1: {(it,): self.item_counts[it] for it in self.L1},
        2: {pair: c for pair, c in c2_counts.items() if c >= self.s},
    }

    # Passes 3 & 4 (Apriori): L3 & L4 (up to full {Make, Aperture, ISO} + Aesthetic_Tier)
    for k in (3, 4):
      prev_set = set(self.L[k - 1].keys())
      if not prev_set:
        self.L[k] = {}
        break

      by_prefix = defaultdict(list)
      for itemset in sorted(prev_set):
        by_prefix[itemset[:-1]].append(itemset[-1])

      candidates = set()
      for prefix, tails in by_prefix.items():
        for a, b_tail in itertools.combinations(tails, 2):
          cand = prefix + (a, b_tail)
          if all(
              sub in prev_set for sub in itertools.combinations(cand, k - 1)
          ):
            candidates.add(cand)

      if not candidates:
        self.L[k] = {}
        break

      cand_items = {it for cand in candidates for it in cand}
      ck_counts = defaultdict(int)
      for b in exif_baskets:
        surv = [it for it in b if it in cand_items]
        if len(surv) >= k:
          for comb in itertools.combinations(surv, k):
            if comb in candidates:
              ck_counts[comb] += 1

      self.L[k] = {cand: c for cand, c in ck_counts.items() if c >= self.s}

    print(
        f"\nEXIF Frequent Itemsets (s >= {self.s:,}): |L1|={len(self.L[1])},"
        f" |L2|={len(self.L[2])}, |L3|={len(self.L.get(3, {}))},"
        f" |L4|={len(self.L.get(4, {}))}"
    )
    return self

  def get_exif_rules(self, target_tier, n_items, top_n=15):
    k = n_items + 1
    y_supp = self.item_counts[target_tier] / self.N
    rows = []

    for itemset, count_xy in self.L.get(k, {}).items():
      if target_tier not in itemset:
        continue
      ant = tuple(it for it in itemset if it != target_tier)
      if not all(it.startswith(EXIF_PREFIXES) for it in ant):
        continue

      ant_count = self.L[n_items].get(ant)
      if not ant_count:
        continue

      supp = count_xy / self.N
      conf = count_xy / ant_count
      lift = conf / y_supp

      rows.append({
          f"EXIF Setup (n={n_items})": ", ".join(ant),
          "Support": f"{supp*100:.2f}%",
          "Confidence": f"{conf*100:.2f}%",
          "Lift": round(lift, 3),
          "Joint Count": count_xy,
          "Setup Count": ant_count,
      })

    df_res = pd.DataFrame(rows)
    if df_res.empty:
      return df_res
    return (
        df_res.sort_values("Lift", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


# 3. Run Pure EXIF Miner and Display 1-, 2-, and 3-Attribute Rules
exif_miner = ExifAssociationMiner(
    min_support_ratio=0.005, num_buckets=100_007
).fit(baskets)

for tier in ["Aesthetic_High_Aesthetic", "Aesthetic_Low_Aesthetic"]:
  base_rate = exif_miner.item_counts[tier] / exif_miner.N * 100
  print("\n" + "=" * 92)
  print(f"PURE EXIF RULES FOR: {tier} (Baseline prevalence: {base_rate:.2f}%)")
  print("=" * 92)
  for n_items in (1, 2, 3):
    print(f"\n--- Top {n_items}-EXIF Attribute Rules -> {tier} ---")
    df_exif_rules = exif_miner.get_exif_rules(tier, n_items=n_items, top_n=15)
    if df_exif_rules.empty:
      print(f"No {n_items}-EXIF rules met the support threshold.")
    else:
      display(df_exif_rules)

# %%
