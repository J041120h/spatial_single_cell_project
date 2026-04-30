"""
============================================================================
SCATTER: GENE EXPRESSION vs scVI-2 COORDINATE
============================================================================
For each gene in GENES, plot per-cell (scVI-2, expression) scatter with an
OLS fit line. Annotates Pearson r (what the line captures) and Spearman r
(matches the driver-ranking in scvi2_gene_drivers.py).
============================================================================
"""

# --- INPUTS ---
ADATA_PATH = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/scvi_output/adata_processed.h5ad"

GENES = ["LY6E"]

# --- OUTPUT ---
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/plots/scvi2_drivers"

SCVI_KEY  = "X_scVI"
SCVI_AXIS = 1   # scVI-2 coordinate (0-based)

PANEL_SIZE = 5
DPI        = 150

# ============================================================================

import os
import warnings
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import scipy.stats as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


def dense(m):
    return m.toarray() if sp.issparse(m) else np.asarray(m)


def resolve_gene(ad, symbol):
    if symbol in ad.var_names:
        return ad.var_names.get_loc(symbol)
    if "feature_name" in ad.var.columns:
        mask = ad.var["feature_name"].astype(str).values == symbol
        if mask.any():
            return int(np.where(mask)[0][0])
    return None


def plot_one(ad, symbol, out_path):
    j = resolve_gene(ad, symbol)
    if j is None:
        print(f"  SKIP {symbol}: not in var_names or feature_name", flush=True)
        return

    y_coord = ad.obsm[SCVI_KEY][:, SCVI_AXIS]
    expr    = dense(ad.X[:, j]).ravel().astype(np.float32)

    pear_r, pear_p = st.pearsonr(y_coord, expr)
    spear_r, spear_p = st.spearmanr(y_coord, expr)

    slope, intercept = np.polyfit(y_coord, expr, 1)
    x_line = np.linspace(y_coord.min(), y_coord.max(), 100)
    y_line = slope * x_line + intercept

    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 1, PANEL_SIZE))
    ax.scatter(y_coord, expr, s=3, alpha=0.3, color="#444", rasterized=True,
               linewidths=0)
    ax.plot(x_line, y_line, color="#e31a1c", linewidth=2,
            label=f"OLS fit  (slope={slope:.3f})")
    ax.set_xlabel("scVI-2 coordinate", fontsize=10)
    ax.set_ylabel(f"{symbol} log-norm expression (ad.X)", fontsize=10)
    ax.set_title(
        f"{symbol} expression vs scVI-2\n"
        f"Pearson r = {pear_r:+.3f}  (p={pear_p:.2e})   "
        f"Spearman r = {spear_r:+.3f}  (p={spear_p:.2e})   "
        f"n = {len(expr):,} cells",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}", flush=True)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Loading {ADATA_PATH}", flush=True)
    ad = sc.read_h5ad(ADATA_PATH)
    assert SCVI_KEY in ad.obsm and ad.obsm[SCVI_KEY].shape[1] >= SCVI_AXIS + 1

    for g in GENES:
        out = os.path.join(OUTPUT_DIR, f"scatter_{g}_vs_scVI2.png")
        plot_one(ad, g, out)

    print("Done.")


if __name__ == "__main__":
    main()
