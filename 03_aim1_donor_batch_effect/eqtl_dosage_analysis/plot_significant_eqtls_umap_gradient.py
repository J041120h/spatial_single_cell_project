"""
============================================================================
PLOT SIGNIFICANT eQTLs — EMBEDDINGS COLORED BY DOSAGE WITH DENSITY GRADIENT
============================================================================
Same selection logic as plot_significant_eqtls_umap.py, but each per-dosage
panel colors the highlighted cells by local 2D point density (KDE on UMAP)
using a sequential colormap matched to the dosage's base color, so dense
regions stand out from sparse ones.
============================================================================
"""

# --- INPUTS ---
RESULTS_DIR       = "/home/hjiang55/data_hji7/hjiang/oneK1K/eqtl_filtered_ensembl"
FILTERED_EQTL_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/filtered_eqtl"

DATASETS = {
    "No donor batch": "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/adata_processed.h5ad",
    "Donor as batch": "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output_dornor_as_batch/adata_processed.h5ad",
}

# --- OUTPUT ---
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/eqtl_significant_dosage_umap_gradient"

# --- FILTERS ---
KW_PVAL_THRESH = 0.05
MAX_PLOTS      = 50

# --- ADATA COLUMNS ---
CELL_TYPE_COL = "cell_type"
DONOR_COL     = "donor_id"
LATENT_KEY    = "X_scVI"

# --- SUB-UMAP SETTINGS ---
SUB_N_NEIGHBORS   = 15
SUB_UMAP_MIN_DIST = 0.3

# --- PLOT ---
PANEL_SIZE = 4
DPI        = 150
KDE_MAX_PTS = 5000   # subsample for KDE fitting if more points than this

# ============================================================================
# CODE
# ============================================================================

import os
import glob
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scanpy as sc
import scipy.stats as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATASET_LABELS = list(DATASETS.keys())

DOSAGE_CODES   = (0, 1, 2)
GENOTYPE_LABEL = {0: "ref/ref", 1: "het", 2: "hom-alt", -1: "missing"}
DOSAGE_CMAP    = {0: "Blues", 1: "Greens", 2: "Reds"}
DOSAGE_BASE    = {0: "#1f78b4", 1: "#33a02c", 2: "#e31a1c"}


def safe(s):
    return str(s).replace("/", "_").replace(" ", "_").replace("\\", "_")


def donor_to_onek1k(d):
    parts = str(d).split("_")
    return f"OneK1K_{parts[-1]}" if len(parts) >= 2 else d


def cell_dosages(donor_ids, donor_to_dose):
    return np.array(
        [donor_to_dose.get(donor_to_onek1k(d), -1) for d in donor_ids],
        dtype=np.int8,
    )


def build_sub(adata, cell_type_label):
    sub = adata[adata.obs[CELL_TYPE_COL].astype(str) == cell_type_label].copy()
    if sub.shape[0] == 0:
        return None
    n_neighbors = min(SUB_N_NEIGHBORS, sub.shape[0] - 1)
    sc.pp.neighbors(sub, use_rep=LATENT_KEY, n_neighbors=n_neighbors)
    sc.tl.umap(sub, min_dist=SUB_UMAP_MIN_DIST)
    return sub


def kde_density(xy):
    """Estimate per-point 2D density. Returns 1D array of len(xy).
    Subsamples to KDE_MAX_PTS for speed; evaluates on all points."""
    n = xy.shape[0]
    if n < 3:
        return np.ones(n, dtype=np.float32)
    pts = xy.T  # shape (2, n)
    # Guard against degenerate spread
    if np.ptp(pts[0]) < 1e-9 or np.ptp(pts[1]) < 1e-9:
        return np.ones(n, dtype=np.float32)
    if n > KDE_MAX_PTS:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=KDE_MAX_PTS, replace=False)
        fit_pts = pts[:, idx]
    else:
        fit_pts = pts
    try:
        kde = st.gaussian_kde(fit_pts)
        return kde(pts).astype(np.float32)
    except Exception:
        return np.ones(n, dtype=np.float32)


def plot_dosage_umap(gene, ct_label, chrom, pos,
                     kw_pval_no, kw_pval_yes, fisher_pval,
                     subs, doses, out_path):
    n_cols = len(DOSAGE_CODES)
    n_rows = len(DATASET_LABELS)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * PANEL_SIZE, n_rows * PANEL_SIZE),
        squeeze=False,
    )

    for i, label in enumerate(DATASET_LABELS):
        sub  = subs[label]
        umap = sub.obsm["X_umap"]
        dvec = doses[label]

        kw_p   = kw_pval_no if label == DATASET_LABELS[0] else kw_pval_yes
        kw_str = f"KW p={kw_p:.2e}" if not np.isnan(kw_p) else "KW p=n/a"

        for j, code in enumerate(DOSAGE_CODES):
            ax = axes[i, j]
            m  = (dvec == code)
            other = ~m

            if other.any():
                ax.scatter(
                    umap[other, 0], umap[other, 1],
                    c="#dddddd", s=2, alpha=0.3, rasterized=True,
                )

            n_hi = int(m.sum())
            if n_hi >= 3:
                pts = umap[m]
                dens = kde_density(pts)
                # sort low->high so dense points draw on top
                order = np.argsort(dens)
                sc_plot = ax.scatter(
                    pts[order, 0], pts[order, 1],
                    c=dens[order], cmap=DOSAGE_CMAP[code],
                    s=4, alpha=0.9, rasterized=True,
                    vmin=float(dens.min()), vmax=float(dens.max()),
                )
                cbar = fig.colorbar(sc_plot, ax=ax, shrink=0.7, pad=0.02)
                cbar.set_label("density", fontsize=7)
                cbar.ax.tick_params(labelsize=6)
            elif n_hi > 0:
                ax.scatter(
                    umap[m, 0], umap[m, 1],
                    c=DOSAGE_BASE[code], s=4, alpha=0.9, rasterized=True,
                )

            title = f"{label} | {GENOTYPE_LABEL[code]} (n={n_hi})"
            if j == 0:
                title = f"{title}\n{kw_str}"
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("UMAP1")
            ax.set_ylabel("UMAP2")
            ax.set_aspect("equal", adjustable="datalim")

    fz_str = f"Fisher z p={fisher_pval:.2e}" if not np.isnan(fisher_pval) else ""
    fig.suptitle(
        f"{gene}  |  {ct_label}\n{chrom}:{pos}   {fz_str}",
        fontsize=10, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}", flush=True)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pq_path = os.path.join(FILTERED_EQTL_DIR, "eqtl_dosages.egene_specific.parquet")
    dosage_df = pq.read_table(pq_path).to_pandas()
    sample_cols = [c for c in dosage_df.columns if c not in ("CHR", "POS", "REF", "ALT")]
    dosage_df["CHR"] = dosage_df["CHR"].astype(str)
    dosage_df["POS"] = dosage_df["POS"].astype(int)
    pos_index = {(r["CHR"], r["POS"]): i for i, r in dosage_df[["CHR", "POS"]].iterrows()}

    csv_files = glob.glob(os.path.join(RESULTS_DIR, "*_distribution_stats.csv"))
    if not csv_files:
        print(f"No CSV files found in {RESULTS_DIR}.")
        return

    sig_rows = []
    for fpath in sorted(csv_files):
        df = pd.read_csv(fpath)
        if "kruskal_pval_no_batch" not in df.columns:
            continue
        sig = df[df["kruskal_pval_no_batch"] < KW_PVAL_THRESH].copy()
        if sig.empty:
            continue
        best = sig.sort_values("kruskal_pval_no_batch").drop_duplicates("gene", keep="first")
        sig_rows.append(best)
        print(f"{os.path.basename(fpath)}: {len(best)} significant genes", flush=True)

    if not sig_rows:
        print("No significant eQTLs found under current thresholds.")
        return

    sig_df = pd.concat(sig_rows, ignore_index=True)
    sig_df = sig_df.sort_values("kruskal_pval_no_batch").head(MAX_PLOTS)
    print(f"\nPlotting {len(sig_df)} eQTL(s)", flush=True)

    adatas = {}
    for label, path in DATASETS.items():
        print(f"Loading [{label}]...", flush=True)
        ad = sc.read_h5ad(path)
        assert LATENT_KEY in ad.obsm, f"[{label}] missing obsm['{LATENT_KEY}']"
        for col in (CELL_TYPE_COL, DONOR_COL):
            assert col in ad.obs.columns, f"[{label}] missing obs['{col}']"
        adatas[label] = ad

    sub_cache = {}

    plot_count = 0
    for _, row in sig_df.iterrows():
        gene     = row["gene"]
        stem     = row["stem"]
        ct_label = row["cell_type"]
        chrom    = str(row["chr"])
        pos      = int(row["pos"])
        kw_no    = float(row.get("kruskal_pval_no_batch", np.nan))
        kw_yes   = float(row.get("kruskal_pval_with_batch", np.nan))
        fz_p     = float(row.get("fisher_z_pval", np.nan))

        if (chrom, pos) not in pos_index:
            print(f"  WARN: {gene} {chrom}:{pos} not in dosage parquet — skipping")
            continue

        snp_idx       = pos_index[(chrom, pos)]
        donor_to_dose = {s: int(dosage_df.iloc[snp_idx][s]) for s in sample_cols}

        subs, doses = {}, {}
        skip = False
        for label, ad in adatas.items():
            key = (ct_label, label)
            if key not in sub_cache:
                print(f"  building sub-UMAP [{label} | {ct_label}]...", flush=True)
                sub_cache[key] = build_sub(ad, ct_label)
            sub = sub_cache[key]
            if sub is None:
                print(f"  WARN: 0 cells in [{label}] for {ct_label} — skipping eQTL")
                skip = True
                break
            subs[label]  = sub
            doses[label] = cell_dosages(sub.obs[DONOR_COL].astype(str).values, donor_to_dose)
        if skip:
            continue

        stem_dir = os.path.join(OUTPUT_DIR, safe(stem))
        os.makedirs(stem_dir, exist_ok=True)
        fname = f"{safe(gene)}_{chrom}_{pos}.png"
        plot_dosage_umap(gene, ct_label, chrom, pos,
                         kw_no, kw_yes, fz_p,
                         subs, doses,
                         os.path.join(stem_dir, fname))
        plot_count += 1

    print(f"\nDone. {plot_count} plots saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
