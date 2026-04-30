"""
============================================================================
PLOT SIGNIFICANT eQTLs
============================================================================
Reads the per-cell-type CSVs from eqtl_filtered_ensembl, selects significant
(gene, SNP) pairs, and produces a side-by-side violin plot showing
log1p(scvi_corrected) by dosage group for both models.

Layout per figure: 1 row x 2 panels
  [Left]  No donor batch
  [Right] Donor as batch

Significance filters (configurable below):
  - Kruskal-Wallis p < KW_PVAL_THRESH in no_batch  (dosage effect exists)
  - Picks the best SNP per gene (lowest kruskal_pval_no_batch)

For each selected (gene, SNP), expression is re-extracted from adata so
violin shapes are accurate (the CSV only stores medians, not raw values).
============================================================================
"""

# --- INPUTS ---
RESULTS_DIR    = "/home/hjiang55/data_hji7/hjiang/oneK1K/eqtl_filtered_ensembl"  # distribution_stats CSVs
FILTERED_EQTL_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/filtered_eqtl"

DATASETS = {
    "No donor batch": "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/adata_processed.h5ad",
    "Donor as batch": "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output_dornor_as_batch/adata_processed.h5ad",
}

# --- OUTPUT ---
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/eqtl_significant_plots"

# --- FILTERS ---
KW_PVAL_THRESH  = 0.05   # Kruskal-Wallis p-value in no_batch to call significant
MAX_PLOTS       = 50     # safety cap on total figures produced

# --- PLOT ---
PANEL_SIZE = 4
DPI        = 150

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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATASET_LABELS = list(DATASETS.keys())
GENOTYPE_COLORS = {0: "#1f78b4", 1: "#b2df8a", 2: "#e31a1c"}
GENOTYPE_LABEL  = {0: "ref/ref (0)", 1: "het (1)", 2: "hom-alt (2)"}


def donor_to_onek1k(d):
    parts = str(d).split("_")
    return f"OneK1K_{parts[-1]}" if len(parts) >= 2 else d


def get_expr(adata, cell_mask, gene_id):
    if gene_id not in adata.var_names:
        return None
    j = adata.var_names.get_loc(gene_id)
    col = adata.layers["scvi_corrected"][cell_mask, j]
    arr = np.asarray(col.toarray()).ravel() if sp.issparse(col) else np.asarray(col).ravel()
    return np.log1p(arr.astype(np.float32))


def cell_dosages(donor_ids, donor_to_dose):
    return np.array(
        [donor_to_dose.get(donor_to_onek1k(d), -1) for d in donor_ids],
        dtype=np.int8,
    )


def plot_eqtl(gene, gene_id, stem, ct_label, chrom, pos,
              kw_pval_no, kw_pval_yes, fisher_pval,
              data_by_label, out_path):
    """
    data_by_label: {label: {dosage: expr_array}}
    """
    fig, axes = plt.subplots(1, 2, figsize=(2 * PANEL_SIZE, PANEL_SIZE), sharey=True)

    for ax, label in zip(axes, DATASET_LABELS):
        groups = data_by_label[label]
        data, tick_labels, colors = [], [], []
        for d in (0, 1, 2):
            vals = groups.get(d)
            if vals is None or len(vals) < 5:
                continue
            data.append(vals)
            tick_labels.append(f"{GENOTYPE_LABEL[d]}\nn={len(vals)}")
            colors.append(GENOTYPE_COLORS[d])

        if data:
            parts = ax.violinplot(data, showmedians=True, widths=0.8)
            for pc, col in zip(parts["bodies"], colors):
                pc.set_facecolor(col)
                pc.set_alpha(0.7)
            parts["cmedians"].set_color("black")
            ax.set_xticks(range(1, len(tick_labels) + 1))
            ax.set_xticklabels(tick_labels, fontsize=8)
        else:
            ax.text(0.5, 0.5, "insufficient data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)

        kw_p = kw_pval_no if label == DATASET_LABELS[0] else kw_pval_yes
        kw_str = f"KW p={kw_p:.2e}" if not np.isnan(kw_p) else "KW p=n/a"
        ax.set_title(f"{label}\n{kw_str}", fontsize=9)
        ax.set_ylabel("log1p(scvi_corrected)", fontsize=8)
        ax.set_xlabel("Genotype (dosage)", fontsize=8)

    fz_str = f"Fisher z p={fisher_pval:.2e}" if not np.isnan(fisher_pval) else ""
    fig.suptitle(
        f"{gene}  |  {ct_label}\n{chrom}:{pos}   eQTL FDR annotation   {fz_str}",
        fontsize=9, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}", flush=True)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load dosage parquet
    pq_path = os.path.join(FILTERED_EQTL_DIR, "eqtl_dosages.egene_specific.parquet")
    dosage_df = pq.read_table(pq_path).to_pandas()
    sample_cols = [c for c in dosage_df.columns if c not in ("CHR", "POS", "REF", "ALT")]
    dosage_df["CHR"] = dosage_df["CHR"].astype(str)
    dosage_df["POS"] = dosage_df["POS"].astype(int)
    pos_index = {(r["CHR"], r["POS"]): i for i, r in dosage_df[["CHR", "POS"]].iterrows()}

    # Collect significant (gene, SNP) rows across all cell types
    csv_files = glob.glob(os.path.join(RESULTS_DIR, "*_distribution_stats.csv"))
    if not csv_files:
        print(f"No CSV files found in {RESULTS_DIR}. Run the Ensembl script first.")
        return

    sig_rows = []
    for fpath in sorted(csv_files):
        df = pd.read_csv(fpath)
        if "kruskal_pval_no_batch" not in df.columns:
            continue
        sig = df[df["kruskal_pval_no_batch"] < KW_PVAL_THRESH].copy()
        if sig.empty:
            continue
        # Best SNP per gene (lowest KW p in no_batch)
        best = sig.sort_values("kruskal_pval_no_batch").drop_duplicates("gene", keep="first")
        sig_rows.append(best)
        print(f"{os.path.basename(fpath)}: {len(best)} significant genes", flush=True)

    if not sig_rows:
        print("No significant eQTLs found under current thresholds.")
        return

    sig_df = pd.concat(sig_rows, ignore_index=True)
    sig_df = sig_df.sort_values("kruskal_pval_no_batch").head(MAX_PLOTS)
    print(f"\nPlotting {len(sig_df)} eQTL(s)", flush=True)

    # Load adatas
    adatas = {}
    for label, path in DATASETS.items():
        print(f"Loading [{label}]...", flush=True)
        adatas[label] = sc.read_h5ad(path)

    plot_count = 0
    for _, row in sig_df.iterrows():
        gene    = row["gene"]
        gene_id = row["gene_id"]
        stem    = row["stem"]
        ct_label = row["cell_type"]
        chrom   = str(row["chr"])
        pos     = int(row["pos"])
        kw_no   = float(row.get("kruskal_pval_no_batch", np.nan))
        kw_yes  = float(row.get("kruskal_pval_with_batch", np.nan))
        fz_p    = float(row.get("fisher_z_pval", np.nan))

        if (chrom, pos) not in pos_index:
            print(f"  WARN: {gene} {chrom}:{pos} not in dosage parquet — skipping")
            continue

        snp_idx       = pos_index[(chrom, pos)]
        donor_to_dose = {s: int(dosage_df.iloc[snp_idx][s]) for s in sample_cols}

        data_by_label = {}
        for label, ad in adatas.items():
            mask   = (ad.obs[CELL_TYPE_COL].astype(str) == ct_label).values
            donors = ad.obs[DONOR_COL].astype(str).values[mask]
            doses  = cell_dosages(donors, donor_to_dose)
            expr   = get_expr(ad, mask, gene_id)
            groups = {}
            if expr is not None:
                for d in (0, 1, 2):
                    m = doses == d
                    if m.sum() >= 5:
                        groups[d] = expr[m]
            data_by_label[label] = groups

        stem_dir = os.path.join(OUTPUT_DIR, stem)
        os.makedirs(stem_dir, exist_ok=True)
        fname = f"{gene}_{chrom}_{pos}.png"
        plot_eqtl(gene, gene_id, stem, ct_label, chrom, pos,
                  kw_no, kw_yes, fz_p,
                  data_by_label,
                  os.path.join(stem_dir, fname))
        plot_count += 1

    print(f"\nDone. {plot_count} plots saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
