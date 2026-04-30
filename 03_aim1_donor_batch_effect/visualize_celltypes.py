# =============================================================================
# CELL TYPE VISUALIZATION SCRIPT
# =============================================================================
# Loads BOTH scVI-processed datasets simultaneously.
# Each dataset produces its own separate file (named with a dataset suffix).
# Legends and colorbars are always placed outside the axes.
#
# Output structure:
#   OUTPUT_DIR/
#     overview_all_cell_types__No_donor_batch.png
#     overview_all_cell_types__Donor_as_batch.png
#     <CellType>/
#       global_highlight__<dataset>.png       — global UMAP, cell type in red
#       sub_umap_leiden_scVI__<dataset>.png   — sub-UMAP by leiden cluster
#       sub_umap_<covariate>__<dataset>.png   — sub-UMAP by pool/sex/donor/…
#       gene_<GENE>__<dataset>.png            — sub-UMAP by scvi_corrected expression
#
# Gene expression vmax is shared across both datasets for fair comparison.
#
# TO CONFIGURE:
#   1. Adjust DATASETS labels/paths below if paths have changed.
#   2. Fill in GENE_OF_INTEREST for any cell types + genes you want to examine.
#   3. Run: python visualize_celltypes.py
# =============================================================================

# --- DATASETS ---
# Keys become panel titles. Values are paths to adata_processed.h5ad files.
DATASETS = {
    "No donor batch":  "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/adata_processed.h5ad",
    "Donor as batch":  "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output_dornor_as_batch/adata_processed.h5ad",
}

# Output root directory
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/visualizations"

# Column in adata.obs for cell type labels
CELL_TYPE_COL = "cell_type"

# Column for leiden clusters (used in sub-UMAPs)
CLUSTERS_COL = "leiden_scVI"

# --- GENE EXPRESSION OF INTEREST ---
# For each cell type, list genes to visualize on the sub-UMAP.
# Expression is always taken from the scvi_corrected layer (batch-corrected).
# Leave as empty dict {} to skip gene expression plots.
#
# Example:
# GENE_OF_INTEREST = {
#     "CD4 T cell": ["IL7R", "CD4", "CCR7", "FOXP3"],
#     "B cell":     ["MS4A1", "CD19", "CD79A"],
#     "NK cell":    ["GNLY", "NKG7"],
# }
GENE_OF_INTEREST = {
    # "cell_type_name": ["gene1", "gene2"],
}

# --- SUB-UMAP SETTINGS ---
SUB_N_NEIGHBORS = 15
SUB_UMAP_MIN_DIST = 0.3
LATENT_KEY = "X_scVI"

# --- PLOT SETTINGS ---
PANEL_SIZE = 5       # inches per panel (figures are PANEL_SIZE x PANEL_SIZE each)
DPI = 150

# =============================================================================
# CODE BELOW — no need to modify
# =============================================================================

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import scipy.sparse as sp

warnings.filterwarnings("ignore")

DATASET_LABELS = list(DATASETS.keys())


def safe_name(s):
    return s.replace("/", "_").replace(" ", "_").replace("\\", "_")


def label_suffix(label):
    """Turn a dataset label into a short filename suffix."""
    return safe_name(label)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_datasets():
    adatas = {}
    for label, path in DATASETS.items():
        print(f"Loading [{label}]: {path}")
        adata = sc.read_h5ad(path)
        print(f"  Shape: {adata.shape[0]:,} cells x {adata.shape[1]:,} genes")
        print(f"  layers: {list(adata.layers.keys())}")
        assert "X_umap" in adata.obsm, \
            f"[{label}] X_umap not found — run scvi_analysis.py first."
        assert CELL_TYPE_COL in adata.obs.columns, \
            f"[{label}] Column '{CELL_TYPE_COL}' not found in adata.obs."
        assert "scvi_corrected" in adata.layers, \
            f"[{label}] Layer 'scvi_corrected' not found — run scvi_analysis.py first."
        adatas[label] = adata
    return adatas


def get_cell_types(adatas):
    """Return sorted cell types common to all datasets."""
    sets = [set(ad.obs[CELL_TYPE_COL].unique()) for ad in adatas.values()]
    common = sorted(set.intersection(*sets))
    all_types = sorted(set.union(*sets))
    if common != all_types:
        print(f"WARNING: these cell types are not in all datasets: {set(all_types) - set(common)}")
    return common


# ---------------------------------------------------------------------------
# Expression helper — always uses scvi_corrected
# ---------------------------------------------------------------------------

def get_expression(sub, gene, label):
    """Return log1p(scvi_corrected) for `gene`. Returns None if not found."""
    if gene not in sub.var_names:
        print(f"    [{label}] WARNING: gene '{gene}' not in var_names — skipping.")
        return None

    gene_idx = sub.var_names.get_loc(gene)
    raw = sub.layers["scvi_corrected"][:, gene_idx]
    expr = np.asarray(raw.toarray()).flatten() if sp.issparse(raw) else np.asarray(raw).flatten()
    return np.log1p(expr)


# ---------------------------------------------------------------------------
# Sub-UMAP builder
# ---------------------------------------------------------------------------

def build_sub_adata(adata, cell_type, label):
    sub = adata[adata.obs[CELL_TYPE_COL] == cell_type].copy()
    print(f"  [{label}] {sub.shape[0]:,} cells")

    if LATENT_KEY not in sub.obsm:
        print(f"  [{label}] WARNING: '{LATENT_KEY}' not found — sub-UMAP skipped.")
        return sub

    n_neighbors = min(SUB_N_NEIGHBORS, sub.shape[0] - 1)
    sc.pp.neighbors(sub, use_rep=LATENT_KEY, n_neighbors=n_neighbors)
    sc.tl.umap(sub, min_dist=SUB_UMAP_MIN_DIST)
    return sub


# ---------------------------------------------------------------------------
# Plot helpers — one file per dataset, legend always outside the axes
# ---------------------------------------------------------------------------

def _save_fig(fig, path):
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_overview(adatas, out_dir):
    """One overview UMAP per dataset, legend placed to the right of the axes."""
    print("  Generating overview UMAPs...")
    for label in DATASET_LABELS:
        adata = adatas[label]
        fig, ax = plt.subplots(figsize=(PANEL_SIZE, PANEL_SIZE))
        sc.pl.umap(
            adata, color=CELL_TYPE_COL,
            frameon=False, show=False, ax=ax,
            title=f"All cell types [{label}]",
            legend_loc="right margin",
        )
        fname = f"overview_all_cell_types__{label_suffix(label)}.png"
        _save_fig(fig, os.path.join(out_dir, fname))
        print(f"  Saved: {fname}")


def plot_global_highlight(adatas, cell_type, out_dir):
    """One file per dataset: global UMAP with cell type highlighted in red."""
    for label in DATASET_LABELS:
        adata = adatas[label]
        umap = adata.obsm["X_umap"]
        mask = (adata.obs[CELL_TYPE_COL] == cell_type).values

        fig, ax = plt.subplots(figsize=(PANEL_SIZE, PANEL_SIZE))
        ax.scatter(umap[~mask, 0], umap[~mask, 1],
                   s=1, c="lightgrey", alpha=0.3, rasterized=True, label="other")
        ax.scatter(umap[mask, 0], umap[mask, 1],
                   s=2, c="#e63946", alpha=0.7, rasterized=True,
                   label=f"{cell_type}\nn={mask.sum():,}")

        ax.set_title(f"{cell_type} [{label}]", fontsize=10)
        ax.set_xlabel("UMAP1")
        ax.set_ylabel("UMAP2")
        ax.set_aspect("equal", adjustable="datalim")
        # Legend outside, to the right
        ax.legend(markerscale=5, fontsize=8,
                  bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)

        fname = f"global_highlight__{label_suffix(label)}.png"
        _save_fig(fig, os.path.join(out_dir, fname))
        print(f"    Saved: {fname}")


def plot_sub_umap_color(subs, cell_type, color_key, out_dir):
    """One file per dataset: sub-UMAP colored by a categorical obs column."""
    for label in DATASET_LABELS:
        sub = subs[label]
        if "X_umap" not in sub.obsm or color_key not in sub.obs.columns:
            continue

        fig, ax = plt.subplots(figsize=(PANEL_SIZE, PANEL_SIZE))
        sc.pl.umap(
            sub, color=color_key,
            frameon=False, show=False, ax=ax,
            title=f"{cell_type} — {color_key} [{label}]",
            legend_loc="right margin",
        )
        fname = f"sub_umap_{color_key}__{label_suffix(label)}.png"
        _save_fig(fig, os.path.join(out_dir, fname))
        print(f"    Saved: {fname}")


def plot_gene_expression(subs, cell_type, gene, out_dir):
    """
    One file per dataset: sub-UMAP colored by scvi_corrected log1p expression.
    vmax is shared across datasets so color scales are comparable.
    """
    # Gather expressions from all datasets first to compute a shared vmax
    exprs = {}
    for label in DATASET_LABELS:
        sub = subs[label]
        if "X_umap" not in sub.obsm:
            continue
        e = get_expression(sub, gene, label)
        if e is not None:
            exprs[label] = e

    if not exprs:
        return

    all_expr = np.concatenate(list(exprs.values()))
    vmax = float(np.percentile(all_expr, 99)) if all_expr.max() > 0 else 1.0

    for label in DATASET_LABELS:
        if label not in exprs:
            continue

        sub = subs[label]
        umap = sub.obsm["X_umap"]

        fig, ax = plt.subplots(figsize=(PANEL_SIZE, PANEL_SIZE))
        sc_plot = ax.scatter(
            umap[:, 0], umap[:, 1],
            c=exprs[label], cmap="Reds", s=2, alpha=0.8,
            rasterized=True, vmin=0.0, vmax=vmax,
        )
        # Colorbar to the right of the axes (never overlaps the UMAP)
        cbar = fig.colorbar(sc_plot, ax=ax, shrink=0.7, pad=0.02)
        cbar.set_label("log1p(scvi_corrected)", fontsize=8)

        ax.set_title(f"{cell_type} — {gene} [{label}]", fontsize=10)
        ax.set_xlabel("UMAP1")
        ax.set_ylabel("UMAP2")
        ax.set_aspect("equal", adjustable="datalim")

        fname = f"gene_{gene}__{label_suffix(label)}.png"
        _save_fig(fig, os.path.join(out_dir, fname))
        print(f"    Saved: {fname}")


# ---------------------------------------------------------------------------
# Per-cell-type driver
# ---------------------------------------------------------------------------

def process_cell_type(adatas, cell_type):
    print(f"\n{'='*60}\nCell type: {cell_type}")
    out_dir = os.path.join(OUTPUT_DIR, safe_name(cell_type))
    os.makedirs(out_dir, exist_ok=True)

    # 1. Global highlight (uses global UMAP from each dataset)
    plot_global_highlight(adatas, cell_type, out_dir)

    # 2. Build sub-adatas (recompute UMAP on each dataset's subset)
    subs = {label: build_sub_adata(adatas[label], cell_type, label)
            for label in DATASET_LABELS}

    # 3. Sub-UMAPs colored by categorical covariates
    candidate_cols = [CLUSTERS_COL, "pool_number", "sex", "development_stage", "donor"]
    used_cols = set()
    for label in DATASET_LABELS:
        for col in candidate_cols:
            if col in subs[label].obs.columns and col not in used_cols:
                used_cols.add(col)

    for col in candidate_cols:          # keep stable ordering
        if col in used_cols:
            plot_sub_umap_color(subs, cell_type, col, out_dir)

    # 4. Gene expression plots
    genes = GENE_OF_INTEREST.get(cell_type, [])
    if genes:
        print(f"  Gene expression (scvi_corrected): {genes}")
        for gene in genes:
            plot_gene_expression(subs, cell_type, gene, out_dir)
    else:
        print("  No genes specified for this cell type.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    sc.set_figure_params(frameon=False)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    adatas = load_datasets()

    cell_types = get_cell_types(adatas)
    print(f"\nCell types ({len(cell_types)} common):")
    for ct in cell_types:
        counts = " | ".join(
            f"{label}: {(adatas[label].obs[CELL_TYPE_COL] == ct).sum():,}"
            for label in DATASET_LABELS
        )
        print(f"  {ct}  [{counts}]")

    # Overview UMAP
    plot_overview(adatas, OUTPUT_DIR)

    # Per-cell-type
    for cell_type in cell_types:
        process_cell_type(adatas, cell_type)

    print(f"\n{'='*60}")
    print(f"Done! All outputs saved to: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
