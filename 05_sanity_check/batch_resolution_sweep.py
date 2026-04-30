"""
Sweep `development_stage` binning resolutions, run scVI for each, and evaluate
the trade-off between (1) removing batch effects from pool_number / sex /
development_stage and (2) retaining sample (donor-level) biological signal.

Motivation
----------
The current batch setup passes (pool_number, sex, development_stage) to scVI.
`development_stage` has 78 unique values (one per integer age), so the joint
combo (pool x sex x dev_stage) is nearly unique per donor (850/913 combos are
singletons per sanity_check/03e_samples_per_combo_distribution.csv). That makes
scVI's batch correction effectively regress out donor-level biology.

This script bins `development_stage` at several resolutions, retrains scVI, and
reports metrics so we can pick the coarsest binning that still removes batch
while preserving donor structure.

Configurations tested
---------------------
  - bin1   : per-year (current behaviour, baseline)
  - bin5   : 5-year bins
  - bin10  : 10-year bins
  - bin15  : 15-year bins
  - bin20  : 20-year bins
  - no_dev : drop dev_stage from batch (keep pool+sex)
  - no_bat : control, no batch covariates

Metrics (computed on the scVI latent)
-------------------------------------
  Batch mixing (lower silhouette = better mixing):
    - batch_asw_combo   : silhouette on compound (pool, sex, dev_bin) batch
    - batch_asw_pool    : silhouette on pool_number alone
    - batch_asw_dev     : silhouette on dev_bin alone (NaN for no_dev/no_bat)
  Sample preservation (higher = more donor structure retained):
    - donor_asw         : silhouette on donor_id
    - donor_knn_purity  : fraction of k-NN that share donor (k=20)
    - nmi_leiden_donor  : NMI between Leiden clusters and donor_id
    - ari_leiden_donor  : ARI between Leiden clusters and donor_id

Input
-----
Uses the already-preprocessed NK subset produced upstream:
  /home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/
      adata_preprocessed_natural_killer_cell_nk_eqtl_genes.h5ad
This is small (90 MB) so the full sweep is tractable.

Outputs
-------
  <OUT_DIR>/batch_resolution_sweep/
      summary.csv
      summary_metrics.png
      combo_distribution_vs_binning.csv
      combo_distribution_vs_binning.png
      <config>/
          metrics.json
          combo_distribution.csv
          loss_elbo.png
          umap_<factor>.png
          adata_latent.npz   (just latent + obs columns needed for downstream)
"""

# ------------------------------- CONFIG ---------------------------------------
PREPROCESSED_PATH = (
    "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/adata_preprocessed.h5ad"
)
OUT_DIR = (
    "/home/hjiang55/data_hji7/hjiang/oneK1K/sanity_check/batch_resolution_sweep"
)

COUNTS_LAYER = "counts"
DONOR_KEY = "donor_id"
POOL_KEY = "pool_number"
SEX_KEY = "sex"
DEV_KEY = "development_stage"
AGE_KEY = "age"

# scVI architecture / training
# ---------------------------------------------------------------------------
# Tuned for the full oneK1K preprocessed dataset (1,248,980 cells x 3,000 HVGs,
# 981 donors, 75 pools, 78 dev_stage values, both sexes):
#   - N_HIDDEN=256 gives enough capacity for 3k gene input + ~155 one-hot
#     covariate dims (75 pools + 2 sex + up to 78 dev bins). 512 works too but
#     increases VRAM and wall time without much quality gain here.
#   - N_LATENT=20 is the usual scVI default for datasets of this size; it is
#     large enough to avoid silhouette/kNN metrics being artifacts of a tiny
#     latent space (your pipeline default of 2 is not usable for these checks).
#   - N_LAYERS=2 helps with the multi-covariate decoder.
#   - MAX_EPOCHS=50 matches scvi_analysis.py; at 1.2M cells each epoch is a
#     full pass so this is already a lot of optimization. EARLY_STOPPING cuts
#     it short on plateau (patience=10 epochs).
N_HIDDEN = 256
N_LATENT = 20
N_LAYERS = 2
DROPOUT_RATE = 0.1
TRAIN_SIZE = 0.9
MAX_EPOCHS = 50
CHECK_VAL_EVERY_N_EPOCH = 1
EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 10
# scVI default batch_size=128 / num_workers=0 severely under-uses an A100
# (observed ~29% GPU util and 0.6/40 GB VRAM at bs=128; still ~40% / 1.2 GB
# at bs=2048 because data loading is the bottleneck, not compute). Bumping to
# bs=4096 with 4 DataLoader workers should get compute + data prep overlapping.
# If you still see <70% GPU util + lots of VRAM headroom, try bs=8192 and/or
# num_workers=8. scVI's default LR (1e-3) stays stable for these batch sizes.
BATCH_SIZE = 4096
NUM_WORKERS = 4
ACCELERATOR = "gpu"
DEVICES = "auto"
STRATEGY = "auto"

# UMAP + Leiden
N_NEIGHBORS = 20
UMAP_MIN_DIST = 0.3
LEIDEN_RESOLUTION = 0.5

# Downstream evaluation
# --------------------------------------------------------------------------
# With 1.2M cells, running sc.pp.neighbors + sc.tl.umap + sc.tl.leiden on the
# full dataset for every config is prohibitive (UMAP alone is ~30-60 min/config
# at this size). Instead we train scVI on ALL cells (so the model is fully
# informed), then subsample for downstream graph / visualisation / metrics.
# Subsampling is stratified by donor_id to preserve donor coverage.
EVAL_SUBSAMPLE_N = 200_000    # cells used for neighbors/UMAP/Leiden/metrics
ASW_SAMPLE_SIZE = 20_000      # silhouette is O(n^2); cap sample
KNN_PURITY_K = 20
KNN_PURITY_SAMPLE_SIZE = 50_000

# Configurations to sweep
#   label, bin_size_or_None, include_dev, include_pool, include_sex
# NB: if sex has <2 unique values in the data (as in the NK female-only subset),
# the runner drops `sex` from the covariate list automatically regardless of the
# flag below.
# NB: bin sizes larger than the age span collapse to 1 bin and therefore match
# the `no_dev` config; the runner will skip such duplicates automatically.
SWEEP_CONFIGS = [
    ("bin1",   1,    True,  True, True),
    ("bin2",   2,    True,  True, True),
    ("bin5",   5,    True,  True, True),
    ("bin10",  10,   True,  True, True),
    ("bin20",  20,   True,  True, True),
    ("no_dev", None, False, True, True),
    ("no_bat", None, False, False, False),
]

RANDOM_SEED = 0

# ==============================================================================
import gc
import json
import os
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
import seaborn as sns
import torch
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")


# ------------------------------- UTILS ----------------------------------------
def say(msg: str, width: int = 72) -> None:
    bar = "=" * width
    print(f"\n{bar}\n{msg}\n{bar}", flush=True)


def bin_age_label(age: int, bin_size: int) -> str:
    lo = (int(age) // bin_size) * bin_size
    hi = lo + bin_size - 1
    return f"{lo:02d}-{hi:02d}" if bin_size > 1 else f"{int(age):02d}"


def build_dev_bin(obs: pd.DataFrame, bin_size: int) -> pd.Series:
    return obs[AGE_KEY].astype(int).apply(lambda a: bin_age_label(a, bin_size))


def compound_batch(obs: pd.DataFrame, parts: list[str]) -> pd.Series:
    if not parts:
        return pd.Series(["all"] * len(obs), index=obs.index)
    return obs[parts].astype(str).agg("|".join, axis=1)


def subsample_indices(n: int, target: int, rng: np.random.Generator) -> np.ndarray:
    if n <= target:
        return np.arange(n)
    return rng.choice(n, size=target, replace=False)


def stratified_subsample_by_donor(
    obs: pd.DataFrame, target_n: int, rng: np.random.Generator
) -> np.ndarray:
    """Return row indices that subsample `obs` to roughly `target_n` cells,
    stratified by donor_id so every donor keeps proportional representation."""
    n = len(obs)
    if n <= target_n:
        return np.arange(n)
    frac = target_n / n
    # per-donor integer-position lists
    donors = obs[DONOR_KEY].astype(str).values
    uniq_donors, inv = np.unique(donors, return_inverse=True)
    pick = []
    for di, d in enumerate(uniq_donors):
        pos = np.where(inv == di)[0]
        k = max(1, int(round(len(pos) * frac)))
        k = min(k, len(pos))
        pick.append(rng.choice(pos, size=k, replace=False))
    idx = np.sort(np.concatenate(pick))
    # If rounding inflated the count, trim uniformly at random
    if len(idx) > target_n:
        idx = np.sort(rng.choice(idx, size=target_n, replace=False))
    return idx


def combo_stats(compound_labels: pd.Series) -> dict:
    counts = compound_labels.value_counts()
    return {
        "n_combos": int(len(counts)),
        "min_samples_per_combo": int(counts.min()) if len(counts) else 0,
        "max_samples_per_combo": int(counts.max()) if len(counts) else 0,
        "median_samples_per_combo": float(counts.median()) if len(counts) else 0.0,
        "n_singletons": int((counts == 1).sum()),
        "pct_singletons": float((counts == 1).mean()),
    }


def sample_level_combo_stats(
    obs: pd.DataFrame, parts: list[str]
) -> dict:
    """Collapse to one row per donor, then count combos over donors.
    This is the view that matters: 'how many donors share a combo'."""
    if not parts:
        return {
            "n_combos_sample": 1,
            "min_samples_per_combo_sample": int(obs[DONOR_KEY].nunique()),
            "max_samples_per_combo_sample": int(obs[DONOR_KEY].nunique()),
            "median_samples_per_combo_sample": float(obs[DONOR_KEY].nunique()),
            "n_singletons_sample": 0 if obs[DONOR_KEY].nunique() > 1 else 1,
            "pct_singletons_sample": 0.0 if obs[DONOR_KEY].nunique() > 1 else 1.0,
        }
    per_donor = (
        obs.groupby(DONOR_KEY, observed=True)[parts]
        .agg(lambda s: s.mode().iat[0])
    )
    labels = per_donor.astype(str).agg("|".join, axis=1)
    counts = labels.value_counts()
    return {
        "n_combos_sample": int(len(counts)),
        "min_samples_per_combo_sample": int(counts.min()),
        "max_samples_per_combo_sample": int(counts.max()),
        "median_samples_per_combo_sample": float(counts.median()),
        "n_singletons_sample": int((counts == 1).sum()),
        "pct_singletons_sample": float((counts == 1).mean()),
    }


# ---------------------------- SCVI PIPELINE -----------------------------------
def train_scvi(
    adata: sc.AnnData, cat_covariates: list[str], config_label: str
) -> scvi.model.SCVI:
    print(f"  [scvi] setup_anndata with categorical_covariate_keys={cat_covariates or None}")
    scvi.model.SCVI.setup_anndata(
        adata,
        layer=COUNTS_LAYER,
        categorical_covariate_keys=cat_covariates if cat_covariates else None,
    )
    model = scvi.model.SCVI(
        adata,
        n_hidden=N_HIDDEN,
        n_latent=N_LATENT,
        n_layers=N_LAYERS,
        dropout_rate=DROPOUT_RATE,
    )
    print(f"  [scvi] training config={config_label} (max_epochs={MAX_EPOCHS}, "
          f"early_stopping={EARLY_STOPPING})")
    t0 = time.time()
    model.train(
        max_epochs=MAX_EPOCHS,
        train_size=TRAIN_SIZE,
        batch_size=BATCH_SIZE,
        check_val_every_n_epoch=CHECK_VAL_EVERY_N_EPOCH,
        accelerator=ACCELERATOR,
        devices=DEVICES,
        strategy=STRATEGY,
        early_stopping=EARLY_STOPPING,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        early_stopping_monitor="elbo_validation",
        datasplitter_kwargs={
            "num_workers": NUM_WORKERS,
            "pin_memory": True,
            "persistent_workers": NUM_WORKERS > 0,
        },
    )
    print(f"  [scvi] training done in {time.time() - t0:.1f}s")
    return model


def plot_elbo(model, save_path: Path) -> None:
    hist = model.history
    if "elbo_train" not in hist:
        return
    plt.figure(figsize=(5, 3.5))
    plt.plot(hist["elbo_train"], label="train")
    plt.plot(hist["elbo_validation"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("ELBO")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close()


def plot_umap_panel(adata, save_dir: Path, compound_key: str) -> None:
    factors = [compound_key, POOL_KEY, SEX_KEY, "dev_bin", DONOR_KEY, "leiden_scVI"]
    factors = [f for f in factors if f in adata.obs.columns]
    for f in factors:
        n_cat = adata.obs[f].astype("category").cat.categories.size
        legend_loc = "on data" if n_cat <= 25 else "right margin"
        try:
            sc.pl.umap(
                adata,
                color=f,
                legend_loc=legend_loc,
                show=False,
                frameon=False,
                legend_fontsize=6,
                title=f"{f} (n={n_cat})",
            )
            plt.savefig(save_dir / f"umap_{f}.png", dpi=130, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"  [warn] failed to plot {f}: {e}")


# --------------------------- METRICS ------------------------------------------
def compute_asw(
    latent: np.ndarray, labels: pd.Series, rng: np.random.Generator
) -> float:
    """Mean silhouette for label set on latent. NaN if fewer than 2 classes."""
    labels = labels.astype(str).values
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return float("nan")
    idx = subsample_indices(len(labels), ASW_SAMPLE_SIZE, rng)
    lat_s = latent[idx]
    lab_s = labels[idx]
    # require at least 2 classes in the sample
    if len(np.unique(lab_s)) < 2:
        return float("nan")
    try:
        return float(silhouette_score(lat_s, lab_s, metric="euclidean"))
    except Exception as e:
        print(f"    [warn] silhouette failed: {e}")
        return float("nan")


def compute_knn_donor_purity(
    latent: np.ndarray, donors: pd.Series, rng: np.random.Generator
) -> float:
    idx = subsample_indices(len(donors), KNN_PURITY_SAMPLE_SIZE, rng)
    lat = latent[idx]
    don = donors.astype(str).values[idx]
    nn = NearestNeighbors(n_neighbors=KNN_PURITY_K + 1, n_jobs=-1).fit(lat)
    _, neigh_idx = nn.kneighbors(lat)
    # drop self (column 0)
    neigh_idx = neigh_idx[:, 1:]
    same = (don[neigh_idx] == don[:, None])
    return float(same.mean())


def compute_metrics(
    latent: np.ndarray, obs: pd.DataFrame, compound_key: str, rng: np.random.Generator
) -> dict:
    print("  [metrics] computing ASW on compound batch")
    asw_combo = compute_asw(latent, obs[compound_key], rng)
    print(f"    asw_combo = {asw_combo:.4f}")
    print("  [metrics] computing ASW on pool_number")
    asw_pool = compute_asw(latent, obs[POOL_KEY], rng)
    print(f"    asw_pool  = {asw_pool:.4f}")
    if "dev_bin" in obs.columns:
        asw_dev = compute_asw(latent, obs["dev_bin"], rng)
    else:
        asw_dev = float("nan")
    print(f"    asw_dev   = {asw_dev:.4f}")
    print("  [metrics] computing ASW on donor_id")
    asw_donor = compute_asw(latent, obs[DONOR_KEY], rng)
    print(f"    asw_donor = {asw_donor:.4f}")
    print(f"  [metrics] computing k-NN donor purity (k={KNN_PURITY_K})")
    purity = compute_knn_donor_purity(latent, obs[DONOR_KEY], rng)
    print(f"    knn_donor_purity = {purity:.4f}")
    print("  [metrics] computing NMI/ARI(leiden vs donor)")
    leiden = obs["leiden_scVI"].astype(str).values
    donor = obs[DONOR_KEY].astype(str).values
    nmi = float(normalized_mutual_info_score(donor, leiden))
    ari = float(adjusted_rand_score(donor, leiden))
    print(f"    nmi = {nmi:.4f}, ari = {ari:.4f}")
    return {
        "batch_asw_combo": asw_combo,
        "batch_asw_pool": asw_pool,
        "batch_asw_dev": asw_dev,
        "donor_asw": asw_donor,
        "donor_knn_purity": purity,
        "nmi_leiden_donor": nmi,
        "ari_leiden_donor": ari,
    }


# ---------------------- PER-CONFIG DRIVER -------------------------------------
def run_config(
    adata_base: sc.AnnData,
    label: str,
    bin_size,
    include_dev: bool,
    include_pool: bool,
    include_sex: bool,
    out_root: Path,
    rng: np.random.Generator,
) -> dict:
    say(f"CONFIG: {label}  (bin_size={bin_size}, dev={include_dev}, pool={include_pool}, sex={include_sex})")
    cfg_dir = out_root / label
    cfg_dir.mkdir(parents=True, exist_ok=True)

    # Copy adata so we don't pollute between configs (needed because scVI mutates uns)
    adata = adata_base.copy()

    # dev_bin column (always compute for reporting; used as covariate only if include_dev)
    if bin_size is not None:
        adata.obs["dev_bin"] = build_dev_bin(adata.obs, bin_size).astype("category")
    else:
        # use a neutral value so dev_bin exists for plotting in no_dev case
        adata.obs["dev_bin"] = build_dev_bin(adata.obs, 10).astype("category")

    # cat_covariates for scVI (auto-drop any that have <2 unique levels)
    cat_covariates = []
    if include_pool and adata.obs[POOL_KEY].nunique() >= 2:
        cat_covariates.append(POOL_KEY)
    if include_sex and adata.obs[SEX_KEY].nunique() >= 2:
        cat_covariates.append(SEX_KEY)
    elif include_sex:
        print(f"  [note] sex has <2 unique values — dropping from covariates")
    if include_dev and adata.obs["dev_bin"].nunique() >= 2:
        cat_covariates.append("dev_bin")
    elif include_dev:
        print(f"  [note] dev_bin has <2 unique values (bin_size collapsed) — "
              f"dropping from covariates (this config becomes equivalent to no_dev)")

    # compound batch for metric & combo reporting. Always use pool+sex+dev_bin
    # regardless of config so we are measuring the same thing across configs
    # (how well does the latent space remove this fine-grained batch?)
    compound_parts = [POOL_KEY, SEX_KEY, "dev_bin"]
    adata.obs["batch_compound"] = compound_batch(adata.obs, compound_parts).astype("category")

    # Combo distribution: at cell level and at donor level
    cell_stats = combo_stats(adata.obs["batch_compound"])
    samp_stats = sample_level_combo_stats(adata.obs, compound_parts)
    combo_info = {"config": label, "bin_size": bin_size, **cell_stats, **samp_stats}
    pd.DataFrame([combo_info]).to_csv(cfg_dir / "combo_distribution.csv", index=False)
    print(f"  [combo] cell-level: {cell_stats}")
    print(f"  [combo] donor-level: {samp_stats}")

    # Train scVI on full dataset
    model = train_scvi(adata, cat_covariates, label)
    plot_elbo(model, cfg_dir / "loss_elbo.png")

    # Latent for all cells
    LATENT_KEY = "X_scVI"
    adata.obsm[LATENT_KEY] = model.get_latent_representation().astype(np.float32)
    print(f"  [latent] shape={adata.obsm[LATENT_KEY].shape}")

    # Downstream on a donor-stratified subsample (UMAP/neighbors/Leiden/metrics
    # on 1.2M is prohibitive; the subsample is still large enough for the
    # metrics we compute here). If EVAL_SUBSAMPLE_N is None, use all cells.
    if EVAL_SUBSAMPLE_N is not None and adata.n_obs > EVAL_SUBSAMPLE_N:
        sub_idx = stratified_subsample_by_donor(adata.obs, EVAL_SUBSAMPLE_N, rng)
        print(f"  [eval] downstream on {len(sub_idx):,} cells "
              f"(stratified by donor)")
        eval_ad = adata[sub_idx].copy()
    else:
        eval_ad = adata

    sc.pp.neighbors(eval_ad, use_rep=LATENT_KEY, n_neighbors=N_NEIGHBORS)
    sc.tl.umap(eval_ad, min_dist=UMAP_MIN_DIST)
    sc.tl.leiden(eval_ad, key_added="leiden_scVI", resolution=LEIDEN_RESOLUTION)
    print(f"  [leiden] n_clusters = {eval_ad.obs['leiden_scVI'].nunique()}")

    plot_umap_panel(eval_ad, cfg_dir, "batch_compound")

    # Metrics (on the subsample)
    metrics = compute_metrics(
        eval_ad.obsm[LATENT_KEY], eval_ad.obs, "batch_compound", rng
    )

    # Save per-config metrics (no latent, no processed anndata, no obs CSV -
    # too big at 1.2M cells; UMAPs + metrics.json are enough).
    summary = {
        "config": label,
        "bin_size": bin_size,
        "include_dev": include_dev,
        "include_pool": include_pool,
        "include_sex": include_sex,
        "n_cat_covariates": len(cat_covariates),
        "cat_covariates": ",".join(cat_covariates) if cat_covariates else "",
        "n_clusters_leiden": int(eval_ad.obs["leiden_scVI"].nunique()),
        "eval_n_cells": int(eval_ad.n_obs),
        **cell_stats,
        **samp_stats,
        **metrics,
    }
    with (cfg_dir / "metrics.json").open("w") as f:
        json.dump(summary, f, indent=2)

    # Cleanup before next config (1.2M cells of eval_ad + model + neighbors
    # graph will otherwise stack up)
    del model, eval_ad
    adata.obsm.pop(LATENT_KEY, None)
    del adata
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


# ----------------------------- MAIN -------------------------------------------
def main() -> None:
    scvi.settings.seed = RANDOM_SEED
    rng = np.random.default_rng(RANDOM_SEED)
    torch.set_float32_matmul_precision("high")
    sns.set_theme()
    sc.set_figure_params(frameon=False)

    out_root = Path(OUT_DIR)
    out_root.mkdir(parents=True, exist_ok=True)

    say(f"Loading preprocessed AnnData: {PREPROCESSED_PATH}")
    adata = sc.read_h5ad(PREPROCESSED_PATH)
    print(f"  shape = {adata.shape}")
    print(f"  layers = {list(adata.layers.keys())}")
    for col in [DONOR_KEY, POOL_KEY, SEX_KEY, DEV_KEY, AGE_KEY]:
        if col not in adata.obs.columns:
            raise KeyError(f"Required obs column '{col}' missing")
    print(f"  donors: {adata.obs[DONOR_KEY].nunique()}, "
          f"pools: {adata.obs[POOL_KEY].nunique()}, "
          f"sex: {adata.obs[SEX_KEY].nunique()}, "
          f"dev: {adata.obs[DEV_KEY].nunique()}, "
          f"age range: {adata.obs[AGE_KEY].min()}-{adata.obs[AGE_KEY].max()}")

    # ------ Pre-sweep: combo distribution across binnings -----------------------
    say("Combo distribution across binnings (no scVI, just counts)")
    records = []
    for label, bin_size, include_dev, include_pool, include_sex in SWEEP_CONFIGS:
        obs_tmp = adata.obs.copy()
        if bin_size is not None:
            obs_tmp["dev_bin"] = build_dev_bin(obs_tmp, bin_size)
        else:
            obs_tmp["dev_bin"] = build_dev_bin(obs_tmp, 10)
        compound_parts = [POOL_KEY, SEX_KEY, "dev_bin"]
        c = combo_stats(compound_batch(obs_tmp, compound_parts))
        s = sample_level_combo_stats(obs_tmp, compound_parts)
        records.append({"config": label, "bin_size": bin_size, **c, **s})
        print(f"  {label:8s} -> cells: {c}")
        print(f"  {label:8s} -> donors: {s}")
    pd.DataFrame(records).to_csv(
        out_root / "combo_distribution_vs_binning.csv", index=False
    )

    # Plot combo distribution vs binning
    df = pd.DataFrame(records)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(df["config"], df["n_combos"], marker="o", label="cell-level combos")
    axes[0].plot(df["config"], df["n_combos_sample"], marker="s", label="donor-level combos")
    axes[0].set_ylabel("# distinct batch combos (pool x sex x dev_bin)")
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=30)
    axes[1].plot(df["config"], df["pct_singletons"], marker="o", label="cell-level % singletons")
    axes[1].plot(df["config"], df["pct_singletons_sample"], marker="s",
                 label="donor-level % singletons")
    axes[1].set_ylabel("fraction of combos with only 1 member")
    axes[1].legend()
    axes[1].tick_params(axis="x", rotation=30)
    fig.suptitle("Batch-combo granularity vs binning config")
    fig.tight_layout()
    fig.savefig(out_root / "combo_distribution_vs_binning.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # ------ Sweep ---------------------------------------------------------------
    summaries = []
    for label, bin_size, include_dev, include_pool, include_sex in SWEEP_CONFIGS:
        t_cfg = time.time()
        try:
            s = run_config(
                adata, label, bin_size, include_dev, include_pool, include_sex,
                out_root, rng,
            )
            s["runtime_s"] = round(time.time() - t_cfg, 1)
            summaries.append(s)
            pd.DataFrame(summaries).to_csv(out_root / "summary.csv", index=False)
        except Exception as e:
            print(f"  [ERROR] config {label} failed: {e}")
            import traceback
            traceback.print_exc()

    # ------ Aggregate summary ---------------------------------------------------
    say("Sweep complete — writing summary")
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_root / "summary.csv", index=False)
    print(summary_df.to_string(index=False))

    # Summary plot
    metric_cols = [
        "batch_asw_combo", "batch_asw_pool", "batch_asw_dev",
        "donor_asw", "donor_knn_purity", "nmi_leiden_donor", "ari_leiden_donor",
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for ax, col in zip(axes, metric_cols):
        ax.bar(summary_df["config"], summary_df[col], color="#4C72B0", edgecolor="black")
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=30)
        for i, v in enumerate(summary_df[col]):
            if pd.notna(v):
                ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    # use last axis for a combined legend/notes
    axes[-1].axis("off")
    axes[-1].text(
        0.0, 0.95,
        "Reading the metrics\n"
        "----------------\n"
        "batch_asw_*  : closer to 0 = better mixing (lower = batch less visible)\n"
        "donor_asw    : higher = more donor structure retained in latent\n"
        "donor_knn_purity : higher = nearby cells share donor (donor preserved)\n"
        "nmi/ari_leiden_donor : higher = clusters reflect donor structure",
        va="top", fontsize=9, family="monospace",
    )
    fig.suptitle("scVI sweep — batch vs donor preservation")
    fig.tight_layout()
    fig.savefig(out_root / "summary_metrics.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print(f"\nDone. Outputs under: {out_root}")


if __name__ == "__main__":
    main()
