"""
============================================================================
PSEUDO-BULK eQTL SIGNAL COMPARISON
============================================================================
For each (cell type, marker gene, SNP) eQTL, aggregate scvi_corrected
expression per donor within the cell type, then regress against genotype
dosage. Compares signal strength between:
  - "No donor batch" scVI model
  - "Donor as batch" scVI model

Output:
  pseudobulk_eqtl_results.tsv   -- per-eQTL stats for both models
  pseudobulk_beta_scatter.png   -- beta (No batch) vs beta (Donor batch)
  pseudobulk_r2_scatter.png     -- R² comparison

If scVI donor-batch correction is flushing eQTL signal, betas will shrink
toward 0 and R² will drop in the "Donor as batch" model.
============================================================================
"""

# --- DATASETS ---
DATASETS = {
    "No donor batch": "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/adata_processed.h5ad",
    "Donor as batch": "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output_dornor_as_batch/adata_processed.h5ad",
}

# --- INPUTS ---
DOSAGE_PARQUET  = "/home/hjiang55/data_hji7/hjiang/oneK1K/eqtl_dosages.gene_subset.parquet"
MARKER_GENE_CSV = "/home/hjiang55/data_hji7/hjiang/oneK1K/marker_gene.csv"
GENE_SUBSET_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/subset"

# --- OUTPUT ---
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/pseudobulk_eqtl"

# --- ADATA COLUMNS ---
CELL_TYPE_COL = "cell_type"
DONOR_COL     = "donor_id"
LATENT_KEY    = "X_scVI"

# Minimum donors per dosage group to include an eQTL in regression
MIN_DONORS_PER_GROUP = 3

# --- CELL TYPE MAP (same as visualize script) ---
CELL_TYPE_MAP = {
    "bin":     "naive B cell",
    "bmem":    "memory B cell",
    "cd4et":   "effector memory CD4-positive, alpha-beta T cell",
    "cd4nc":   "naive thymus-derived CD4-positive, alpha-beta T cell",
    "cd4sox4": None,
    "cd8et":   "effector memory CD8-positive, alpha-beta T cell",
    "cd8nc":   "naive thymus-derived CD8-positive, alpha-beta T cell",
    "cd8s100b":None,
    "dc":      "conventional dendritic cell",
    "monoc":   "CD14-positive monocyte",
    "mononc":  "CD14-low, CD16-positive monocyte",
    "nk":      "natural killer cell",
    "nkr":     "CD16-negative, CD56-bright natural killer cell, human",
    "plasma":  "plasmablast",
}

# ============================================================================
# CODE
# ============================================================================

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scanpy as sc
import scipy.sparse as sp
from scipy import stats

warnings.filterwarnings("ignore")

DATASET_LABELS = list(DATASETS.keys())


# ----------------------------------------------------------------------------
# Loading (same helpers as visualize script)
# ----------------------------------------------------------------------------

def load_dosages():
    print(f"Loading dosage parquet: {DOSAGE_PARQUET}", flush=True)
    df = pq.read_table(DOSAGE_PARQUET).to_pandas()
    sample_cols = [c for c in df.columns if c not in ("CHR", "POS", "REF", "ALT")]
    df["CHR"] = df["CHR"].astype(str)
    df["POS"] = df["POS"].astype(int)
    pos_index = {(c, p): i for i, (c, p) in enumerate(zip(df["CHR"], df["POS"]))}
    print(f"  {df.shape[0]:,} SNPs x {len(sample_cols)} donors", flush=True)
    return df, sample_cols, pos_index


def load_adatas():
    out = {}
    for label, path in DATASETS.items():
        print(f"Loading [{label}]: {path}", flush=True)
        ad = sc.read_h5ad(path)
        assert "scvi_corrected" in ad.layers, f"[{label}] missing layer scvi_corrected"
        out[label] = ad
        print(f"  {ad.shape[0]:,} cells", flush=True)
    return out


def load_marker_genes(path):
    df = pd.read_csv(path)
    ct_to_genes = {}
    for _, row in df.iterrows():
        ct = str(row["cell_type"]).strip()
        g  = str(row["gene"]).strip()
        ct_to_genes.setdefault(ct, set()).add(g)
    return ct_to_genes


def load_eqtl_subset(stem):
    fpath = os.path.join(GENE_SUBSET_DIR, f"{stem}_eqtl_subset.tsv.gz")
    if not os.path.exists(fpath):
        return None
    df = pd.read_csv(
        fpath, sep="\t", compression="gzip",
        usecols=["CELL_TYPE", "GENE", "GENE_ID", "CHR", "POS", "FDR"],
        low_memory=False,
    )
    df["CHR"] = df["CHR"].astype(str)
    df["POS"] = df["POS"].astype(float).astype(int)
    return df


# ----------------------------------------------------------------------------
# Resolve eQTLs (marker-gene mode, per-cell-type filtering)
# ----------------------------------------------------------------------------

def resolve_eqtls(pos_index):
    ct_to_genes = load_marker_genes(MARKER_GENE_CSV)
    eqtls = []
    for stem, ct_label in CELL_TYPE_MAP.items():
        if ct_label is None:
            continue
        sub = load_eqtl_subset(stem)
        if sub is None or sub.empty:
            continue

        # Fill CELL_TYPE_MAP from table if needed
        if ct_label is None:
            ct_vals = sub["CELL_TYPE"].dropna().unique()
            if len(ct_vals) == 0:
                continue
            ct_label = str(ct_vals[0])
            CELL_TYPE_MAP[stem] = ct_label

        marker_genes = ct_to_genes.get(ct_label, set())
        sub = sub[sub["GENE"].isin(marker_genes)]
        sub = sub[sub.apply(lambda r: (r["CHR"], int(r["POS"])) in pos_index, axis=1)]
        if sub.empty:
            continue
        sub = sub.sort_values("FDR").drop_duplicates("GENE", keep="first")
        for _, r in sub.iterrows():
            eqtls.append({
                "stem": stem, "ct_label": ct_label,
                "gene": r["GENE"], "gene_id": r["GENE_ID"],
                "chr": r["CHR"], "pos": int(r["POS"]),
                "fdr": float(r["FDR"]),
            })
    print(f"Resolved {len(eqtls)} eQTL(s) to test", flush=True)
    return eqtls


# ----------------------------------------------------------------------------
# Gene expression lookup (handles Ensembl var_names via feature_name)
# ----------------------------------------------------------------------------

def get_gene_index(adata, gene):
    if gene in adata.var_names:
        return adata.var_names.get_loc(gene)
    if "feature_name" in adata.var.columns:
        mask = adata.var["feature_name"] == gene
        if mask.any():
            return int(np.where(mask.values)[0][0])
    return None


def get_donor_pseudobulk(adata, cell_type_label, gene):
    """
    Returns a DataFrame with columns [donor, mean_expr] for cells of the
    given cell type, with expression averaged per donor (log1p of mean raw).
    """
    sub = adata[adata.obs[CELL_TYPE_COL].astype(str) == cell_type_label]
    if sub.shape[0] == 0:
        return None

    j = get_gene_index(adata, gene)
    if j is None:
        return None

    raw = sub.layers["scvi_corrected"][:, j]
    expr = np.asarray(raw.toarray()).ravel() if sp.issparse(raw) else np.asarray(raw).ravel()
    expr = np.log1p(expr.astype(np.float32))

    donors = sub.obs[DONOR_COL].astype(str).values
    df = pd.DataFrame({"donor": donors, "expr": expr})
    return df.groupby("donor")["expr"].mean().reset_index().rename(columns={"expr": "mean_expr"})


# ----------------------------------------------------------------------------
# Donor ID normalisation (OneK1K_<id> format)
# ----------------------------------------------------------------------------

def to_onek1k(d):
    parts = str(d).split("_")
    return f"OneK1K_{parts[-1]}" if len(parts) >= 2 else d


# ----------------------------------------------------------------------------
# Regression
# ----------------------------------------------------------------------------

def run_regression(pb_df, donor_to_dose):
    """
    pb_df: DataFrame with [donor, mean_expr]
    Returns dict of stats, or None if too few data points.
    """
    pb_df = pb_df.copy()
    pb_df["dosage"] = pb_df["donor"].map(
        lambda d: donor_to_dose.get(to_onek1k(d), np.nan)
    )
    pb_df = pb_df.dropna(subset=["dosage"])
    pb_df = pb_df[pb_df["dosage"] >= 0]  # drop missing (-1 sentinel)

    n_donors = len(pb_df)
    if n_donors < 6:
        return None

    # Check each dosage group has enough donors
    counts = pb_df["dosage"].value_counts()
    if (counts < MIN_DONORS_PER_GROUP).all():
        return None

    x = pb_df["dosage"].values.astype(float)
    y = pb_df["mean_expr"].values

    slope, intercept, r, p_lin, _ = stats.linregress(x, y)
    r2 = r ** 2
    rho, p_sp = stats.spearmanr(x, y)

    # Per-group means for reporting
    group_means = pb_df.groupby("dosage")["mean_expr"].mean().to_dict()

    return {
        "n_donors": n_donors,
        "beta": slope,
        "intercept": intercept,
        "r2": r2,
        "pearson_r": r,
        "pearson_p": p_lin,
        "spearman_r": rho,
        "spearman_p": p_sp,
        "mean_ref": group_means.get(0, np.nan),
        "mean_het": group_means.get(1, np.nan),
        "mean_hom": group_means.get(2, np.nan),
    }


# ----------------------------------------------------------------------------
# Scatter plot helpers
# ----------------------------------------------------------------------------

def scatter_comparison(results_df, x_col, y_col, xlabel, ylabel, title, out_path):
    fig, ax = plt.subplots(figsize=(5, 5))

    pivot = results_df.pivot_table(
        index=["stem", "gene", "chr", "pos"],
        columns="model", values=x_col if x_col == y_col else None,
    )

    # Reshape: one row per eQTL, two columns (one per model)
    nb = results_df[results_df["model"] == "No donor batch"].set_index(["stem", "gene", "chr", "pos"])
    db = results_df[results_df["model"] == "Donor as batch"].set_index(["stem", "gene", "chr", "pos"])
    common = nb.index.intersection(db.index)
    if len(common) == 0:
        print(f"  No common eQTLs for {title} scatter — skipping")
        plt.close(fig)
        return

    xv = nb.loc[common, x_col].values
    yv = db.loc[common, y_col].values

    ax.scatter(xv, yv, alpha=0.7, edgecolors="none", s=40)

    # Diagonal reference line
    lim = np.array([min(xv.min(), yv.min()), max(xv.max(), yv.max())])
    ax.plot(lim, lim, "k--", lw=1, alpha=0.5, label="y=x")
    ax.axhline(0, color="grey", lw=0.5, ls=":")
    ax.axvline(0, color="grey", lw=0.5, ls=":")

    # Label each point with gene name
    for idx, (x, y) in zip(common, zip(xv, yv)):
        ax.annotate(idx[1], (x, y), fontsize=6, alpha=0.7,
                    xytext=(3, 3), textcoords="offset points")

    rho, p = stats.spearmanr(xv, yv)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(f"{title}\nSpearman r={rho:.2f}, p={p:.2g}, n={len(common)}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}", flush=True)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    dosage_df, sample_cols, pos_index = load_dosages()
    adatas = load_adatas()
    eqtls  = resolve_eqtls(pos_index)

    rows = []

    for e in eqtls:
        stem     = e["stem"]
        ct_label = e["ct_label"]
        gene     = e["gene"]
        chrom    = e["chr"]
        pos      = e["pos"]
        fdr      = e["fdr"]

        print(f"\n[{stem} -> {ct_label}]  {gene}  {chrom}:{pos}  FDR={fdr:.2g}", flush=True)

        snp_idx      = pos_index[(chrom, pos)]
        row_dos      = dosage_df.iloc[snp_idx]
        donor_to_dose = {s: int(row_dos[s]) for s in sample_cols}

        for label in DATASET_LABELS:
            pb = get_donor_pseudobulk(adatas[label], ct_label, gene)
            if pb is None:
                print(f"  [{label}] could not get expression — skipping", flush=True)
                continue

            stats_d = run_regression(pb, donor_to_dose)
            if stats_d is None:
                print(f"  [{label}] too few donors — skipping", flush=True)
                continue

            print(
                f"  [{label}] n={stats_d['n_donors']}  "
                f"beta={stats_d['beta']:.4f}  R²={stats_d['r2']:.3f}  "
                f"spearman_r={stats_d['spearman_r']:.3f}  p={stats_d['spearman_p']:.3g}",
                flush=True,
            )
            rows.append({
                "stem": stem, "cell_type": ct_label,
                "gene": gene, "chr": chrom, "pos": pos, "fdr": fdr,
                "model": label,
                **stats_d,
            })

    if not rows:
        print("No results to save.")
        return

    results_df = pd.DataFrame(rows)
    tsv_path = os.path.join(OUTPUT_DIR, "pseudobulk_eqtl_results.tsv")
    results_df.to_csv(tsv_path, sep="\t", index=False)
    print(f"\nSaved results table: {tsv_path}", flush=True)

    # --- Scatter: beta comparison ---
    scatter_comparison(
        results_df,
        x_col="beta", y_col="beta",
        xlabel="β  [No donor batch]",
        ylabel="β  [Donor as batch]",
        title="eQTL effect size (β) — pseudo-bulk regression",
        out_path=os.path.join(OUTPUT_DIR, "pseudobulk_beta_scatter.png"),
    )

    # --- Scatter: R² comparison ---
    scatter_comparison(
        results_df,
        x_col="r2", y_col="r2",
        xlabel="R²  [No donor batch]",
        ylabel="R²  [Donor as batch]",
        title="eQTL variance explained (R²) — pseudo-bulk regression",
        out_path=os.path.join(OUTPUT_DIR, "pseudobulk_r2_scatter.png"),
    )

    # --- Scatter: Spearman r comparison ---
    scatter_comparison(
        results_df,
        x_col="spearman_r", y_col="spearman_r",
        xlabel="Spearman r  [No donor batch]",
        ylabel="Spearman r  [Donor as batch]",
        title="eQTL Spearman correlation — pseudo-bulk regression",
        out_path=os.path.join(OUTPUT_DIR, "pseudobulk_spearman_scatter.png"),
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
