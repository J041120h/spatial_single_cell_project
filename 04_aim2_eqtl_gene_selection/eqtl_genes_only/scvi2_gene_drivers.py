"""
============================================================================
scVI-2 GENE DRIVER ANALYSIS
============================================================================
For the NK eQTL model (adata trained on the eQTL gene panel), identify which
genes drive the scVI-2 axis that separates the two visible clusters.

Per gene:
  - Spearman correlation between ad.X (log-normalized expression) and
    ad.obsm["X_scVI"][:, 1] (the scVI-2 coordinate), across all cells.
  - Wilcoxon DE between the two k-means-2 clusters (computed on X_scVI),
    giving a log-fold-change and BH-adjusted p-value.

Outputs (OUTPUT_DIR):
  - scvi2_gene_drivers.csv          per-gene ranking table
  - top20_drivers_bar.png           |r| bars, signed by direction
  - top6_drivers_violin.png         top 6 genes' expression by cluster
  - driver_coexpression_heatmap.png top 30 driver gene-gene correlations
============================================================================
"""

# --- INPUTS ---
ADATA_PATH = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/scvi_output/adata_processed.h5ad"

# --- OUTPUT ---
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/plots/scvi2_drivers"

# --- SETTINGS ---
KMEANS_KEY   = "kmeans2"
SCVI_KEY     = "X_scVI"
SCVI_AXIS    = 1                      # the scVI-2 coordinate (0-based)
TOP_BAR_N    = 20                     # top |r| genes for bar plot
TOP_VIOLIN_N = 6                      # top |r| genes for violin
TOP_HEATMAP_N = 30                    # top |r| genes for coexpression heatmap

# --- PLOT ---
DPI = 150

# ============================================================================
# CODE
# ============================================================================

import os
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import scipy.stats as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


def dense(mat):
    return mat.toarray() if sp.issparse(mat) else np.asarray(mat)


def bh_adjust(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order] * n / (np.arange(1, n + 1))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out


def gene_symbols(ad):
    if "feature_name" in ad.var.columns:
        syms = ad.var["feature_name"].astype(str).values
        return np.where((syms == "") | (syms == "nan"), ad.var_names.values, syms)
    return ad.var_names.values


def ensure_kmeans2(ad, key, rep, random_state=0):
    if key in ad.obs.columns:
        print(f"  k-means-2 already present: {ad.obs[key].value_counts().to_dict()}",
              flush=True)
        return
    from sklearn.cluster import KMeans
    print(f"  running k-means (k=2) on {rep} ...", flush=True)
    km = KMeans(n_clusters=2, random_state=random_state, n_init=20)
    labels = km.fit_predict(ad.obsm[rep])
    ad.obs[key] = pd.Categorical([str(l) for l in labels])
    print(f"  cluster sizes: {ad.obs[key].value_counts().to_dict()}", flush=True)


def spearman_per_gene(expr, y):
    """expr: (n_cells, n_genes) dense. y: (n_cells,) scVI-2 coord.
    Returns r, pval arrays of length n_genes."""
    n_genes = expr.shape[1]
    rs = np.empty(n_genes, dtype=np.float64)
    ps = np.empty(n_genes, dtype=np.float64)
    for j in range(n_genes):
        r, p = st.spearmanr(expr[:, j], y)
        rs[j] = r if not np.isnan(r) else 0.0
        ps[j] = p if not np.isnan(p) else 1.0
    return rs, ps


def wilcoxon_de(ad, key):
    """Run Wilcoxon DE of cluster '1' vs '0' on ad.X. Returns dict keyed by gene id."""
    sc.tl.rank_genes_groups(
        ad, groupby=key, groups=["1"], reference="0",
        method="wilcoxon", use_raw=False,
    )
    res = ad.uns["rank_genes_groups"]
    genes   = np.asarray([x for x in res["names"]["1"]])
    logfc   = np.asarray([x for x in res["logfoldchanges"]["1"]], dtype=float)
    pvals   = np.asarray([x for x in res["pvals"]["1"]], dtype=float)
    pvalsadj= np.asarray([x for x in res["pvals_adj"]["1"]], dtype=float)
    return pd.DataFrame({
        "gene_id":          genes,
        "wilcoxon_logfc":   logfc,
        "wilcoxon_pval":    pvals,
        "wilcoxon_padj":    pvalsadj,
    })


def plot_top_bar(df, out_path, top_n=TOP_BAR_N):
    top = df.reindex(df["spearman_r"].abs().sort_values(ascending=False).index).head(top_n)
    fig, ax = plt.subplots(figsize=(7, max(4, 0.3 * top_n + 1.5)))
    colors = ["#e31a1c" if v >= 0 else "#1f78b4" for v in top["spearman_r"].values]
    ax.barh(range(len(top)), top["spearman_r"].abs().values, color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["symbol"].values, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("|Spearman r|  (expression vs scVI-2)")
    ax.set_title(f"Top {top_n} genes driving scVI-2\n"
                 "red = higher in cluster 1 (positive r), blue = higher in cluster 0")
    for i, (r, adj) in enumerate(zip(top["spearman_r"].values, top["spearman_padj"].values)):
        ax.text(abs(r) + 0.005, i, f"r={r:+.2f}  adj_p={adj:.1e}",
                va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out_path}", flush=True)


def plot_top_violin(ad, df, key, out_path, top_n=TOP_VIOLIN_N):
    top = df.reindex(df["spearman_r"].abs().sort_values(ascending=False).index).head(top_n)
    n_rows = 2
    n_cols = int(np.ceil(top_n / n_rows))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3 * n_rows),
                             squeeze=False)
    clusters = sorted(ad.obs[key].astype(str).unique())
    cluster_mask = {c: (ad.obs[key].astype(str).values == c) for c in clusters}

    for i, (_, row) in enumerate(top.iterrows()):
        ax = axes[i // n_cols, i % n_cols]
        j = ad.var_names.get_loc(row["gene_id"])
        vec = dense(ad.X[:, j]).ravel()
        data = [vec[cluster_mask[c]] for c in clusters]
        parts = ax.violinplot(data, showmedians=True, widths=0.8)
        for pc, col in zip(parts["bodies"], ["#fdbf6f", "#6a3d9a"]):
            pc.set_facecolor(col); pc.set_alpha(0.7)
        ax.set_xticks(range(1, len(clusters) + 1))
        ax.set_xticklabels([f"cluster {c}\nn={int(cluster_mask[c].sum())}"
                            for c in clusters], fontsize=7)
        ax.set_ylabel("log-norm expression", fontsize=7)
        ax.set_title(f"{row['symbol']}\nr={row['spearman_r']:+.2f}  "
                     f"logFC={row['wilcoxon_logfc']:+.2f}",
                     fontsize=8)

    # hide unused axes
    for k in range(top_n, n_rows * n_cols):
        axes[k // n_cols, k % n_cols].axis("off")

    fig.suptitle(f"Top {top_n} scVI-2 driver genes — raw log-norm expression by cluster",
                 fontsize=10, y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out_path}", flush=True)


def plot_coexpression(ad, df, out_path, top_n=TOP_HEATMAP_N):
    top = df.reindex(df["spearman_r"].abs().sort_values(ascending=False).index).head(top_n)
    gene_ids = top["gene_id"].values
    idx = [ad.var_names.get_loc(g) for g in gene_ids]
    M = dense(ad.X[:, idx])
    # Pearson correlation between gene expression vectors
    corr = np.corrcoef(M.T)

    # Order by sign of r (positive drivers together, negative together)
    order = np.argsort(top["spearman_r"].values)[::-1]
    corr = corr[np.ix_(order, order)]
    syms = top["symbol"].values[order]
    signs = top["spearman_r"].values[order]

    fig, ax = plt.subplots(figsize=(0.35 * top_n + 2, 0.35 * top_n + 2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    ax.set_xticks(range(top_n)); ax.set_yticks(range(top_n))
    ax.set_xticklabels(syms, rotation=90, fontsize=6)
    ax.set_yticklabels(
        [f"{s} ({'+' if r >= 0 else '−'})" for s, r in zip(syms, signs)],
        fontsize=6,
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("Pearson r (expression)", fontsize=8)
    ax.set_title(f"Top {top_n} scVI-2 driver gene-gene coexpression\n"
                 "labels: + = higher in cluster 1, − = higher in cluster 0",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out_path}", flush=True)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading {ADATA_PATH}", flush=True)
    ad = sc.read_h5ad(ADATA_PATH)
    print(f"  {ad.shape[0]:,} cells x {ad.shape[1]:,} genes", flush=True)
    assert SCVI_KEY in ad.obsm, f"missing obsm['{SCVI_KEY}']"
    assert ad.obsm[SCVI_KEY].shape[1] >= SCVI_AXIS + 1, \
        f"{SCVI_KEY} has fewer than {SCVI_AXIS + 1} dims"

    # k-means-2 clusters on scVI (same definition as plot_nk_genotype_umap)
    ensure_kmeans2(ad, key=KMEANS_KEY, rep=SCVI_KEY)

    # --- Per-gene Spearman vs scVI-2 ---
    y = ad.obsm[SCVI_KEY][:, SCVI_AXIS]
    X = dense(ad.X)
    print(f"Spearman per gene (n_genes={X.shape[1]}) ...", flush=True)
    rs, ps = spearman_per_gene(X, y)
    padj = bh_adjust(ps)

    symbols = gene_symbols(ad)
    cluster_labels = ad.obs[KMEANS_KEY].astype(str).values
    mean_c0 = X[cluster_labels == "0"].mean(axis=0)
    mean_c1 = X[cluster_labels == "1"].mean(axis=0)
    mean_all = X.mean(axis=0)

    spearman_df = pd.DataFrame({
        "gene_id":        ad.var_names.values,
        "symbol":         symbols,
        "spearman_r":     rs,
        "spearman_pval":  ps,
        "spearman_padj":  padj,
        "mean_cluster0":  mean_c0,
        "mean_cluster1":  mean_c1,
        "mean_overall":   mean_all,
    })

    # --- Wilcoxon DE between clusters ---
    print("Wilcoxon DE (cluster 1 vs 0) ...", flush=True)
    de_df = wilcoxon_de(ad, KMEANS_KEY)

    df = spearman_df.merge(de_df, on="gene_id", how="left")
    df = df.reindex(df["spearman_r"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    csv_path = os.path.join(OUTPUT_DIR, "scvi2_gene_drivers.csv")
    df.to_csv(csv_path, index=False)
    print(f"  {csv_path}  ({len(df)} genes)", flush=True)

    # --- Plots ---
    print("Plotting ...", flush=True)
    plot_top_bar(df,      os.path.join(OUTPUT_DIR, "top20_drivers_bar.png"))
    plot_top_violin(ad, df, KMEANS_KEY,
                    os.path.join(OUTPUT_DIR, "top6_drivers_violin.png"))
    plot_coexpression(ad, df,
                      os.path.join(OUTPUT_DIR, "driver_coexpression_heatmap.png"))

    # Console summary of top 10
    print("\nTop 10 driver genes:", flush=True)
    for _, r in df.head(10).iterrows():
        direction = "cluster 1" if r["spearman_r"] >= 0 else "cluster 0"
        print(f"  {r['symbol']:<14s}  r={r['spearman_r']:+.3f}  "
              f"adj_p={r['spearman_padj']:.2e}  "
              f"logFC={r['wilcoxon_logfc']:+.2f}  "
              f"higher in {direction}", flush=True)

    print("\nDone.")


if __name__ == "__main__":
    main()
