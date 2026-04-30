"""
============================================================================
DISTRIBUTION STATISTICS: before vs after donor batch correction
============================================================================
For every (gene, SNP) pair already in the eqtl_filtered_ensembl CSVs,
re-extract raw expression vectors and compute richer distributional stats
describing how dosage-group expression changes between the two scVI models.

One output row per (gene, SNP).  Columns:

  Per dosage group d in {0, 1, 2}, per model m in {no_batch, with_batch}:
    mean_dose{d}_{m}          — mean log1p expression
    std_dose{d}_{m}           — standard deviation
    iqr_dose{d}_{m}           — interquartile range (Q75 - Q25)
    pct_zero_dose{d}_{m}      — fraction of cells with zero raw expression
    n_dose{d}_{m}             — cell count

  Cross-model comparison per dosage group d:
    mean_diff_dose{d}         — mean_no_batch - mean_with_batch
    median_diff_dose{d}       — median_no_batch - median_with_batch
    cohens_d_dose{d}          — Cohen's d (no_batch vs with_batch, pooled SD)
                                positive = no_batch has higher expression

  Dosage separation within each model m:
    median_range_{m}          — max(median_0,1,2) - min(median_0,1,2)
    mean_range_{m}            — max(mean_0,1,2)   - min(mean_0,1,2)
    eta_squared_{m}           — Kruskal-Wallis effect size H/(n_total - 1)
                                (proportion of variance explained by dosage)

  Also carries over from the existing CSV:
    gene, gene_id, stem, cell_type, chr, pos, fdr,
    spearman_rho / pval, kruskal_stat / pval, fisher_z / pval
    (for both models)

Output: {OUTPUT_DIR}/{stem}_distribution_stats.csv  +  combined CSV
============================================================================
"""

# --- DATASETS ---
DATASETS = {
    "no_batch":   "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/adata_processed.h5ad",
    "with_batch": "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output_dornor_as_batch/adata_processed.h5ad",
}

# --- INPUTS ---
ENSEMBL_RESULTS_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/eqtl_filtered_ensembl"
FILTERED_EQTL_DIR   = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/filtered_eqtl"

# --- OUTPUT ---
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/eqtl_filtered_ensembl"
OUTPUT_CSV = f"{OUTPUT_DIR}/distribution_stats.csv"

# --- ADATA COLUMNS ---
CELL_TYPE_COL = "cell_type"
DONOR_COL     = "donor_id"

# --- CELL TYPE MAP ---
CELL_TYPE_MAP = {
    "bin":      "naive B cell",
    "bmem":     "memory B cell",
    "cd4et":    "effector memory CD4-positive, alpha-beta T cell",
    "cd4nc":    "naive thymus-derived CD4-positive, alpha-beta T cell",
    "cd4sox4":  None,
    "cd8et":    "effector memory CD8-positive, alpha-beta T cell",
    "cd8nc":    "naive thymus-derived CD8-positive, alpha-beta T cell",
    "cd8s100b": None,
    "dc":       "conventional dendritic cell",
    "monoc":    "CD14-positive monocyte",
    "mononc":   "CD14-low, CD16-positive monocyte",
    "nk":       "natural killer cell",
    "nkr":      "CD16-negative, CD56-bright natural killer cell, human",
    "plasma":   "plasmablast",
}

MIN_CELLS = 5

# ============================================================================
# CODE
# ============================================================================

import os
import glob
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
import scanpy as sc

warnings.filterwarnings("ignore")

DATASET_LABELS = list(DATASETS.keys())

# Columns to carry over from existing CSV
CARRYOVER_COLS = [
    "gene", "gene_id", "stem", "cell_type", "chr", "pos", "fdr",
    "spearman_rho_no_batch",   "spearman_pval_no_batch",
    "kruskal_stat_no_batch",   "kruskal_pval_no_batch",
    "spearman_rho_with_batch", "spearman_pval_with_batch",
    "kruskal_stat_with_batch", "kruskal_pval_with_batch",
    "fisher_z", "fisher_z_pval",
]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def load_dosages():
    path = os.path.join(FILTERED_EQTL_DIR, "eqtl_dosages.egene_specific.parquet")
    print(f"Loading dosage parquet: {path}", flush=True)
    df = pq.read_table(path).to_pandas()
    sample_cols = [c for c in df.columns if c not in ("CHR", "POS", "REF", "ALT")]
    df["CHR"] = df["CHR"].astype(str)
    df["POS"] = df["POS"].astype(int)
    pos_index = {(r["CHR"], r["POS"]): i for i, r in df[["CHR", "POS"]].iterrows()}
    print(f"  {len(pos_index):,} SNPs x {len(sample_cols)} donors", flush=True)
    return df, sample_cols, pos_index


def load_adatas():
    out = {}
    for label, path in DATASETS.items():
        print(f"Loading [{label}]: {path}", flush=True)
        out[label] = sc.read_h5ad(path)
        print(f"  {out[label].shape[0]:,} cells", flush=True)
    return out


def build_expr_cache(adata, cell_mask, gene_ids):
    found = {gid: adata.var_names.get_loc(gid)
             for gid in gene_ids if gid in adata.var_names}
    if not found:
        return {}
    col_indices = list(found.values())
    sub = adata.layers["scvi_corrected"][cell_mask, :][:, col_indices]
    if sp.issparse(sub):
        sub = sub.toarray()
    log_sub = np.log1p(sub.astype(np.float32))
    return {gid: (log_sub[:, i], sub[:, i]) for i, gid in enumerate(found)}
    # returns: gene_id -> (log1p_expr, raw_expr)


def donor_to_onek1k(d):
    parts = str(d).split("_")
    return f"OneK1K_{parts[-1]}" if len(parts) >= 2 else d


def cell_dosages(donor_ids, donor_to_dose):
    return np.array(
        [donor_to_dose.get(donor_to_onek1k(d), -1) for d in donor_ids],
        dtype=np.int8,
    )


def cohens_d(a, b):
    """Cohen's d: (mean_a - mean_b) / pooled_std.  Returns nan if too few cells."""
    if len(a) < MIN_CELLS or len(b) < MIN_CELLS:
        return np.nan
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
    if pooled_std == 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def eta_squared(groups):
    """
    Kruskal-Wallis effect size: eta^2 = H / (n_total - 1).
    groups: dict {dosage -> expr_array}, only groups with >= MIN_CELLS included.
    Returns nan if fewer than 2 groups.
    """
    valid = {d: g for d, g in groups.items() if len(g) >= MIN_CELLS}
    if len(valid) < 2:
        return np.nan
    all_vals = np.concatenate(list(valid.values()))
    n_total = len(all_vals)
    # Kruskal-Wallis H
    from scipy.stats import kruskal
    try:
        H, _ = kruskal(*valid.values())
    except Exception:
        return np.nan
    return float(H / (n_total - 1)) if n_total > 1 else np.nan


def dist_stats(expr, raw_expr):
    """Summary stats for one expression vector."""
    if expr is None or len(expr) < MIN_CELLS:
        return dict(mean=np.nan, std=np.nan, iqr=np.nan, pct_zero=np.nan,
                    median=np.nan)
    q25, q50, q75 = np.percentile(expr, [25, 50, 75])
    pct_zero = float((raw_expr == 0).mean())
    return dict(
        mean    = float(np.mean(expr)),
        std     = float(np.std(expr, ddof=1)),
        iqr     = float(q75 - q25),
        median  = float(q50),
        pct_zero= pct_zero,
    )


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    dosage_df, sample_cols, pos_index = load_dosages()
    adatas = load_adatas()

    all_results = []

    for stem, ct_label in CELL_TYPE_MAP.items():
        if ct_label is None:
            continue

        csv_path = os.path.join(ENSEMBL_RESULTS_DIR, f"{stem}_eqtl_medians.csv")
        if not os.path.exists(csv_path):
            print(f"[{stem}] no CSV found — skipping", flush=True)
            continue

        existing = pd.read_csv(csv_path)
        # Drop rows where gene was not found in adata (all medians NaN)
        existing = existing[existing["n_dose0_no_batch"] > 0].copy()
        if existing.empty:
            print(f"[{stem}] no rows with expression data — skipping", flush=True)
            continue

        unique_gene_ids = existing["gene_id"].unique().tolist()
        print(f"\n[{stem} -> {ct_label}]  {len(unique_gene_ids)} genes, "
              f"{len(existing)} (gene, SNP) pairs", flush=True)

        # Build caches
        cell_masks   = {}
        donor_arrays = {}
        expr_caches  = {}

        for label, ad in adatas.items():
            mask = (ad.obs[CELL_TYPE_COL].astype(str) == ct_label).values
            cell_masks[label]   = mask
            donor_arrays[label] = ad.obs[DONOR_COL].astype(str).values[mask]
            print(f"  [{label}] {int(mask.sum())} cells — caching...", flush=True)
            expr_caches[label] = build_expr_cache(ad, mask, unique_gene_ids)
            print(f"    cached {len(expr_caches[label])}/{len(unique_gene_ids)} genes",
                  flush=True)

        stem_results = []

        for _, src in existing.iterrows():
            gene_id = src["gene_id"]
            chrom   = str(src["chr"])
            pos     = int(src["pos"])

            if (chrom, pos) not in pos_index:
                continue

            snp_idx       = pos_index[(chrom, pos)]
            donor_to_dose = {s: int(dosage_df.iloc[snp_idx][s]) for s in sample_cols}

            # Carry over scalar columns from existing CSV
            record = {c: src[c] for c in CARRYOVER_COLS if c in src.index}

            # Per-model, per-dosage distribution stats
            expr_log_by_model  = {}   # label -> {dose -> log1p_array}
            expr_raw_by_model  = {}   # label -> {dose -> raw_array}

            for label in DATASET_LABELS:
                donors = donor_arrays[label]
                doses  = cell_dosages(donors, donor_to_dose)
                cached = expr_caches[label].get(gene_id)

                log_expr = cached[0] if cached is not None else None
                raw_expr = cached[1] if cached is not None else None

                log_groups = {}
                raw_groups = {}

                for d in (0, 1, 2):
                    m = doses == d
                    if log_expr is not None and m.sum() > 0:
                        lg = log_expr[m]
                        rg = raw_expr[m]
                    else:
                        lg = np.array([])
                        rg = np.array([])

                    log_groups[d] = lg
                    raw_groups[d] = rg

                    s = dist_stats(lg if len(lg) >= MIN_CELLS else None,
                                   rg if len(rg) >= MIN_CELLS else None)
                    record[f"mean_dose{d}_{label}"]    = s["mean"]
                    record[f"std_dose{d}_{label}"]     = s["std"]
                    record[f"iqr_dose{d}_{label}"]     = s["iqr"]
                    record[f"median_dose{d}_{label}"]  = s["median"]
                    record[f"pct_zero_dose{d}_{label}"]= s["pct_zero"]
                    record[f"n_dose{d}_{label}"]       = int(m.sum())

                expr_log_by_model[label] = log_groups
                expr_raw_by_model[label] = raw_groups

                # Dosage separation within this model
                filled = {d: log_groups[d] for d in (0,1,2) if len(log_groups[d]) >= MIN_CELLS}
                if len(filled) >= 2:
                    medians = [float(np.median(v)) for v in filled.values()]
                    means   = [float(np.mean(v))   for v in filled.values()]
                    record[f"median_range_{label}"] = max(medians) - min(medians)
                    record[f"mean_range_{label}"]   = max(means)   - min(means)
                    record[f"eta_squared_{label}"]  = eta_squared(filled)
                else:
                    record[f"median_range_{label}"] = np.nan
                    record[f"mean_range_{label}"]   = np.nan
                    record[f"eta_squared_{label}"]  = np.nan

            # Cross-model comparison per dosage group
            for d in (0, 1, 2):
                a_log = expr_log_by_model["no_batch"][d]
                b_log = expr_log_by_model["with_batch"][d]

                mean_no  = float(np.mean(a_log)) if len(a_log) >= MIN_CELLS else np.nan
                mean_yes = float(np.mean(b_log)) if len(b_log) >= MIN_CELLS else np.nan
                med_no   = float(np.median(a_log)) if len(a_log) >= MIN_CELLS else np.nan
                med_yes  = float(np.median(b_log)) if len(b_log) >= MIN_CELLS else np.nan

                record[f"mean_diff_dose{d}"]   = (mean_no - mean_yes) if not (np.isnan(mean_no) or np.isnan(mean_yes)) else np.nan
                record[f"median_diff_dose{d}"] = (med_no  - med_yes)  if not (np.isnan(med_no)  or np.isnan(med_yes))  else np.nan
                record[f"cohens_d_dose{d}"]    = cohens_d(a_log, b_log)

            stem_results.append(record)

        stem_df  = pd.DataFrame(stem_results)
        stem_csv = os.path.join(OUTPUT_DIR, f"{stem}_distribution_stats.csv")
        stem_df.to_csv(stem_csv, index=False)
        print(f"  Saved {len(stem_df)} rows -> {stem_csv}", flush=True)
        all_results.extend(stem_results)

    combined = pd.DataFrame(all_results)
    combined.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(combined)} total rows -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
