"""
Donor-level batch distribution sanity check for the oneK1K AnnData.

Step 1: Check whether cells from one donor can appear in more than one pool_number.
        Either way, pool_number is treated as a sample-level batch (the user passes it
        as a batch key). The check just determines the sample definition:
          - if any donor spans >1 pool: sample = (donor_id, pool_number)
          - otherwise:                  sample = donor_id (pool is 1-to-1 with donor)
Step 2: Report the number of samples per combination of (sex, development_stage,
        pool_number). Print tables and save plots, including the distribution of
        samples-per-combo.
"""

import os
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_PATH = "/home/hjiang55/data_hji7/hjiang/oneK1K/oneK1K.h5ad"
OUT_DIR = Path("/home/hjiang55/data_hji7/hjiang/oneK1K/sanity_check")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_obs(path: str) -> pd.DataFrame:
    """Load only .obs from the h5ad file (backed mode — avoids reading .X)."""
    print(f"Loading obs from: {path}")
    adata = ad.read_h5ad(path, backed="r")
    cols = ["donor_id", "pool_number", "sex", "development_stage"]
    obs = adata.obs[cols].copy()
    adata.file.close()
    for c in cols:
        if str(obs[c].dtype) == "category":
            obs[c] = obs[c].astype(str)
    print(f"  n_cells={len(obs):,}  n_donors={obs['donor_id'].nunique()}  "
          f"n_pools={obs['pool_number'].nunique()}  "
          f"n_sex={obs['sex'].nunique()}  n_dev={obs['development_stage'].nunique()}")
    return obs


def check_donor_pool_split(obs: pd.DataFrame) -> pd.DataFrame:
    """For each donor, list the pool_numbers its cells appear in."""
    print("\n" + "=" * 70)
    print("STEP 1: Can one donor's cells live in multiple pool_numbers?")
    print("=" * 70)

    donor_pools = (
        obs.groupby("donor_id", observed=True)["pool_number"]
        .agg(lambda s: sorted(set(s)))
        .rename("pools")
        .reset_index()
    )
    donor_pools["n_pools"] = donor_pools["pools"].str.len()

    multi = donor_pools[donor_pools["n_pools"] > 1].sort_values(
        "n_pools", ascending=False
    )
    n_total = len(donor_pools)
    n_multi = len(multi)

    print(f"  Total donors:                        {n_total}")
    print(f"  Donors spanning >1 pool_number:      {n_multi} "
          f"({n_multi / n_total:.1%})")
    if n_multi > 0:
        print(f"  Max pools per donor:                 {donor_pools['n_pools'].max()}")
        print(f"  Mean pools per donor (multi-pool):   "
              f"{multi['n_pools'].mean():.2f}")
        print("\n  Examples (top 10 most split donors):")
        for _, row in multi.head(10).iterrows():
            print(f"    {row['donor_id']:>12s} -> {row['n_pools']} pools: "
                  f"{row['pools']}")

    # Histogram of n_pools per donor
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = donor_pools["n_pools"].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#4C72B0")
    ax.set_xlabel("Number of distinct pool_numbers per donor")
    ax.set_ylabel("Number of donors")
    ax.set_title("Donor → pool_number multiplicity")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_donor_pool_multiplicity.png", dpi=150)
    plt.close(fig)

    donor_pools.to_csv(OUT_DIR / "01_donor_pool_map.csv", index=False)
    return donor_pools


def build_sample_table(obs: pd.DataFrame, donor_spans_pools: bool) -> pd.DataFrame:
    """Collapse cells to the sample level.

    pool_number is always treated as a sample-level batch. The only question is
    whether a donor maps to a single pool or multiple:
      - if donor_spans_pools: sample key = (donor_id, pool_number)
      - else:                  sample key = donor_id (pool comes along 1-to-1)
    Each sample carries its sex, development_stage, and pool_number.
    """
    print("\n" + "=" * 70)
    print("STEP 2: Build sample-level table")
    print("=" * 70)

    sample_keys = ["donor_id", "pool_number"] if donor_spans_pools else ["donor_id"]
    print(f"  Sample definition: {' + '.join(sample_keys)}")
    print("  pool_number is treated as a sample-level batch either way.")

    # Verify sex / development_stage / pool are constant within a sample
    check_cols = ["sex", "development_stage"]
    if not donor_spans_pools:
        check_cols.append("pool_number")
    for col in check_cols:
        n_per_sample = obs.groupby(sample_keys, observed=True)[col].nunique()
        bad = (n_per_sample > 1).sum()
        if bad:
            print(f"  WARNING: {bad} samples have >1 distinct {col} — taking mode.")

    agg_spec = {
        "n_cells": ("donor_id", "size"),
        "sex": ("sex", lambda s: s.mode().iat[0]),
        "development_stage": ("development_stage", lambda s: s.mode().iat[0]),
    }
    if not donor_spans_pools:
        agg_spec["pool_number"] = ("pool_number", lambda s: s.mode().iat[0])

    agg = (
        obs.groupby(sample_keys, observed=True)
        .agg(**agg_spec)
        .reset_index()
    )

    print(f"  Number of samples: {len(agg)}")
    agg.to_csv(OUT_DIR / "02_sample_table.csv", index=False)
    return agg


def natural_dev_order(values: pd.Series) -> list:
    """Sort development_stage values by the leading integer (e.g. '66-year-old stage')."""
    def key(v):
        try:
            return int(str(v).split("-")[0])
        except (ValueError, IndexError):
            return 10**9

    return sorted(values.unique(), key=key)


def summarize_combos(samples: pd.DataFrame) -> None:
    """Sample counts per batch combo + visualizations."""
    print("\n" + "=" * 70)
    print("STEP 3: Sample distribution across batch combinations")
    print("=" * 70)

    dev_order = natural_dev_order(samples["development_stage"])

    # --- 3a. sex × development_stage ---
    sd = (
        samples.groupby(["sex", "development_stage"], observed=True)
        .size()
        .unstack("development_stage", fill_value=0)
        .reindex(columns=dev_order)
    )
    print("\n[sex × development_stage] — number of samples")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(sd)
    sd.to_csv(OUT_DIR / "03a_samples_sex_x_devstage.csv")

    fig, ax = plt.subplots(figsize=(max(10, 0.25 * len(dev_order)), 3.5))
    sns.heatmap(sd, annot=True, fmt="d", cmap="viridis", ax=ax,
                cbar_kws={"label": "# samples"})
    ax.set_title("Samples per sex × development_stage")
    ax.set_xlabel("development_stage")
    ax.set_ylabel("sex")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03a_samples_sex_x_devstage.png", dpi=150)
    plt.close(fig)

    # Bar chart variant (stacked by sex)
    fig, ax = plt.subplots(figsize=(max(10, 0.25 * len(dev_order)), 4))
    sd.T.plot(kind="bar", stacked=True, ax=ax,
              color=["#E24A33", "#348ABD"])
    ax.set_xlabel("development_stage")
    ax.set_ylabel("# samples")
    ax.set_title("Samples per development_stage, stacked by sex")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03b_samples_devstage_stacked_sex.png", dpi=150)
    plt.close(fig)

    # --- 3b. sex × development_stage × pool_number ---
    spd = (
        samples.groupby(["sex", "development_stage", "pool_number"], observed=True)
        .size()
        .rename("n_samples")
        .reset_index()
    )
    print("\n[sex × development_stage × pool_number] — first 30 rows")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(spd.head(30))
    spd.to_csv(OUT_DIR / "03c_samples_sex_x_devstage_x_pool.csv", index=False)

    # Pool × development_stage heatmap, one panel per sex
    sexes = sorted(samples["sex"].unique())
    try:
        pool_order = sorted(samples["pool_number"].unique(), key=int)
    except ValueError:
        pool_order = sorted(samples["pool_number"].unique())

    fig, axes = plt.subplots(
        len(sexes), 1,
        figsize=(max(12, 0.25 * len(dev_order)), 4 + 4 * (len(sexes) - 1)),
        squeeze=False,
    )
    for ax, sex in zip(axes[:, 0], sexes):
        sub = (
            samples[samples["sex"] == sex]
            .groupby(["pool_number", "development_stage"], observed=True)
            .size()
            .unstack("development_stage", fill_value=0)
            .reindex(index=pool_order, columns=dev_order, fill_value=0)
        )
        sns.heatmap(sub, annot=True, fmt="d", cmap="mako", ax=ax,
                    cbar_kws={"label": "# samples"})
        ax.set_title(f"sex = {sex}: samples per pool × development_stage")
        ax.set_xlabel("development_stage")
        ax.set_ylabel("pool_number")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03d_samples_pool_x_devstage_by_sex.png", dpi=150)
    plt.close(fig)

    # Summary: combo coverage
    n_combos = len(spd)
    mean_n = spd["n_samples"].mean()
    singleton = (spd["n_samples"] == 1).sum()
    print(f"\n  Distinct (sex,dev_stage,pool) combos present: {n_combos}")
    print(f"  Mean samples per combo:                       {mean_n:.2f}")
    print(f"  Median / min / max samples per combo:         "
          f"{spd['n_samples'].median():.1f} / "
          f"{spd['n_samples'].min()} / {spd['n_samples'].max()}")
    print(f"  Combos with only 1 sample:                    {singleton} "
          f"({singleton / n_combos:.1%})")

    # --- 3e. distribution of samples-per-combo ---
    counts_hist = spd["n_samples"].value_counts().sort_index()
    print("\n[distribution of samples-per-combo]  (n_samples -> n_combos)")
    print(counts_hist.to_string())
    counts_hist.rename_axis("n_samples").to_csv(
        OUT_DIR / "03e_samples_per_combo_distribution.csv", header=["n_combos"]
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(counts_hist.index.astype(int), counts_hist.values,
           color="#55A868", edgecolor="black")
    ax.set_xlabel("# samples per (sex, development_stage, pool_number) combo")
    ax.set_ylabel("# combos")
    ax.set_title("Distribution of samples per batch combo")
    ax.axvline(mean_n, color="crimson", linestyle="--", linewidth=1,
               label=f"mean = {mean_n:.2f}")
    ax.axvline(spd["n_samples"].median(), color="navy", linestyle=":",
               linewidth=1, label=f"median = {spd['n_samples'].median():.1f}")
    ax.legend()
    for x, y in zip(counts_hist.index, counts_hist.values):
        ax.text(x, y, str(y), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03e_samples_per_combo_distribution.png", dpi=150)
    plt.close(fig)


def main() -> None:
    obs = load_obs(DATA_PATH)
    donor_pools = check_donor_pool_split(obs)
    donor_spans_pools = (donor_pools["n_pools"] > 1).any()

    print(f"\n--> pool_number is always treated as a sample-level batch.")
    print(f"    Donors span multiple pools: {donor_spans_pools}. "
          f"Sample key = "
          f"{'(donor_id, pool_number)' if donor_spans_pools else 'donor_id'}.")

    samples = build_sample_table(obs, donor_spans_pools)
    summarize_combos(samples)

    print("\nAll outputs written to:", OUT_DIR)


if __name__ == "__main__":
    main()
