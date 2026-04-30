"""
============================================================================
COLOR scVI EMBEDDING BY RAW LOG-NORM EXPRESSION OF A GENE
============================================================================
One scatter panel per gene: cells at their X_scVI coordinates, colored by
ad.X expression of the gene. Genes are looked up by symbol via
ad.var["feature_name"] and fall back to Ensembl id if no match.
============================================================================
"""

# --- INPUTS ---
# Plot each gene on whichever model's adata contains it; filename includes model tag.
ADATA_PATHS = {
    "eQTL":   "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/scvi_output/adata_processed.h5ad",
    "subset": "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/subset/scvi_output/adata_processed.h5ad",
}

# Gene symbols to plot (one PNG each).
# eQTL genes also in subset model HVGs
GENES = ["ACYP2", "B3GNT7", "CCDC146", "CD151", "CD3E", "CD52",
         "EIF3G", "GSAP", "GZMH", "NME8", "RBM6", "SPNS1", "TOX",
         # HVG-only (not NK eQTL): classic NK markers for comparison
         "GNLY", "PRF1", "GZMB", "GZMK", "KLRC1", "NCAM1",
         "KLRG1", "XCL1", "XCL2", "TRDC", "CCL5", "IL7R"]

# --- OUTPUT ---
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/plots/scvi2_drivers"

# --- PLOT ---
PANEL_SIZE = 5
DPI        = 150
VMAX_PCT   = 99    # clip colorbar at this percentile to de-emphasize outliers

# ============================================================================

import os
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


def dense(mat):
    return mat.toarray() if sp.issparse(mat) else np.asarray(mat)


def resolve_gene(ad, symbol):
    """Return (var_idx, resolved_symbol) or (None, None)."""
    if symbol in ad.var_names:
        return ad.var_names.get_loc(symbol), symbol
    if "feature_name" in ad.var.columns:
        mask = ad.var["feature_name"].astype(str).values == symbol
        if mask.any():
            j = int(np.where(mask)[0][0])
            return j, symbol
    return None, None


def _scatter_panel(ax, xy, expr, title, cbar_label, fig):
    vmax = float(np.percentile(expr, VMAX_PCT)) if expr.max() > 0 else 1.0
    order = np.argsort(expr)
    sc_plot = ax.scatter(
        xy[order, 0], xy[order, 1],
        c=expr[order], cmap="viridis",
        s=3, alpha=0.9, rasterized=True,
        vmin=0.0, vmax=vmax,
    )
    cbar = fig.colorbar(sc_plot, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label(cbar_label, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("scVI 1", fontsize=9)
    ax.set_ylabel("scVI 2", fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")


def plot_one(ad, symbol, out_path):
    j, _ = resolve_gene(ad, symbol)
    if j is None:
        print(f"  SKIP {symbol}: not in var_names or feature_name", flush=True)
        return

    xy = ad.obsm["X_scVI"]
    raw = dense(ad.X[:, j]).ravel().astype(np.float32)
    corr_raw_scale = dense(ad.layers["scvi_corrected"][:, j]).ravel().astype(np.float32)
    corr = np.log1p(corr_raw_scale)  # scvi_corrected is stored on raw scale

    fig, axes = plt.subplots(1, 2, figsize=(2 * (PANEL_SIZE + 1), PANEL_SIZE))
    _scatter_panel(axes[0], xy, raw,
                   f"{symbol}  —  raw log-norm (ad.X)",
                   "log-norm expression", fig)
    _scatter_panel(axes[1], xy, corr,
                   f"{symbol}  —  scVI-corrected (log1p)",
                   "log1p(scvi_corrected)", fig)
    fig.suptitle(f"{symbol} on scVI embedding   "
                 f"n={ad.shape[0]:,} cells   colorbar clipped at p{VMAX_PCT}",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}", flush=True)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for tag, path in ADATA_PATHS.items():
        print(f"\n[{tag}] Loading {path}", flush=True)
        ad = sc.read_h5ad(path)
        assert "X_scVI" in ad.obsm, f"[{tag}] missing obsm['X_scVI']"
        assert ad.obsm["X_scVI"].shape[1] == 2, f"[{tag}] X_scVI is not 2D"

        for g in GENES:
            out = os.path.join(OUTPUT_DIR, f"scvi_embedding_{tag}_{g}.png")
            plot_one(ad, g, out)

    print("\nDone.")


if __name__ == "__main__":
    main()
