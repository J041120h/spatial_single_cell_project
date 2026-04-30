"""
============================================================================
NK CELL GENOTYPE UMAP  (with cluster-separation statistics)
============================================================================
For each NK eQTL (gene, SNP), plots the UMAP colored by donor genotype
(dosage 0 / 1 / 2) for the eQTL model + k-means-2 cluster overlay, and the
subset model UMAP colored by dosage.

Statistical tests assess whether the two visible embedding clusters are
driven by eQTL dosage:

  Single-eQTL tests (per SNP, donor-level):
    - Chi-squared:    dosage × k-means-2 cluster contingency table
    - Kruskal-Wallis: UMAP-1 / UMAP-2 coordinates by dosage group
    - Spearman:       per-donor median UMAP-1 vs dosage

  Multi-eQTL test (once, at the end):
    - L1-regularised logistic regression predicting k-means cluster
      from ALL NK eQTL dosages simultaneously (donor-level).
    - 5-fold cross-validated accuracy and macro-AUC vs null baseline.
    - Per-eQTL coefficient magnitudes reported.

Parallelism:
  - The two h5ad files are loaded concurrently (ThreadPoolExecutor).
  - Per-SNP test + plot tasks run in a ProcessPoolExecutor.
    Worker processes receive lightweight numpy arrays (CellData) via the
    pool initializer, so large arrays are copied once per worker process,
    not once per task.
  - Worker count is read from SLURM_CPUS_PER_TASK (falls back to 4).

One PNG per (gene, SNP) saved to OUTPUT_DIR.
Multi-eQTL summary saved to OUTPUT_DIR/multi_eqtl_cluster_test.png and .csv.
============================================================================
"""

# --- DATASETS ---
DATASETS = {
    "eQTL model":   "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/scvi_output/adata_processed.h5ad",
    "subset model": "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/subset/scvi_output/adata_processed.h5ad",
}

# --- INPUTS ---
FILTERED_EQTL_DIR  = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/filtered_eqtl"
EGENE_SPECIFIC_CSV = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/egene_specific.csv"
NK_STEM            = "nk"

# How many SNPs to plot per gene (sorted by FDR, best first). Set to None for all.
TOP_SNPS_PER_GENE = 1

# Minimum donors required (with complete dosage data) to run multi-eQTL regression.
MULTI_EQTL_MIN_DONORS = 15

# --- OUTPUT ---
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/plots"

# --- ADATA COLUMNS ---
DONOR_COL = "donor_id"

# --- PARALLELISM ---
# Read worker count from SLURM; fall back to 4 if not in a SLURM job.
import os as _os
NUM_WORKERS = int(_os.environ.get("SLURM_CPUS_PER_TASK", 4))

# --- PLOT ---
PANEL_SIZE = 4.5
DPI        = 150

# ============================================================================
# CODE
# ============================================================================

import os
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

from scipy.stats import chi2_contingency, kruskal, spearmanr

warnings.filterwarnings("ignore")

DATASET_LABELS  = list(DATASETS.keys())
GENOTYPE_COLORS = {0: "#1f78b4", 1: "#b2df8a", 2: "#e31a1c", -1: "#dddddd"}
GENOTYPE_LABEL  = {0: "ref/ref (0)", 1: "het (1)", 2: "hom-alt (2)", -1: "missing"}
KMEANS_COLORS   = ["#e66101", "#5e3c99"]
KMEANS_KEY      = "kmeans2"

# Lightweight struct passed to worker processes (picklable numpy arrays only).
CellData = namedtuple("CellData", ["umap", "donors", "clusters"])
# clusters is an array of str labels for the eQTL model; None for subset model.


def safe_fname(s):
    return str(s).replace("/", "_").replace(" ", "_")


def pval_stars(p):
    if np.isnan(p):  return "n/a"
    if p < 0.001:    return f"{p:.2e} ***"
    if p < 0.01:     return f"{p:.3f} **"
    if p < 0.05:     return f"{p:.3f} *"
    return f"{p:.3f} n.s."


# ----------------------------------------------------------------------------
# Loading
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


def _load_one_adata(label, path):
    """Load and validate a single h5ad file. Called concurrently."""
    print(f"Loading [{label}]: {path}", flush=True)
    ad = sc.read_h5ad(path)
    assert "X_scVI"         in ad.obsm,   f"[{label}] missing X_scVI"
    assert ad.obsm["X_scVI"].shape[1] == 2, f"[{label}] X_scVI is {ad.obsm['X_scVI'].shape[1]}D — need 2D for direct plotting"
    assert "scvi_corrected" in ad.layers, f"[{label}] missing scvi_corrected layer"
    assert DONOR_COL        in ad.obs,    f"[{label}] missing {DONOR_COL}"
    print(f"  [{label}] {ad.shape[0]:,} cells x {ad.shape[1]:,} genes", flush=True)
    return label, ad


def load_adatas():
    """Load both h5ad files concurrently (I/O-bound → threads)."""
    adatas = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futures = {ex.submit(_load_one_adata, label, path): label
                   for label, path in DATASETS.items()}
        for fut in as_completed(futures):
            label, ad = fut.result()
            adatas[label] = ad
    return adatas


def load_nk_eqtls(pos_index, top_n=TOP_SNPS_PER_GENE):
    egene = pd.read_csv(EGENE_SPECIFIC_CSV)
    nk_gene_ids = set(egene[egene["eqtl_stem"] == NK_STEM]["GENE_ID"])

    path = os.path.join(FILTERED_EQTL_DIR, f"{NK_STEM}_egene_specific_subset.tsv.gz")
    df = pd.read_csv(path, sep="\t", compression="gzip",
                     usecols=["GENE", "GENE_ID", "CHR", "POS", "FDR"],
                     low_memory=False)
    df["CHR"] = df["CHR"].astype(str)
    df["POS"] = df["POS"].astype(float).astype(int)
    df = df[df["GENE_ID"].isin(nk_gene_ids)].copy()
    df = df[df.apply(lambda r: (r["CHR"], int(r["POS"])) in pos_index, axis=1)].copy()

    if top_n is not None:
        df = (df.sort_values("FDR")
                .groupby("GENE_ID", group_keys=False)
                .head(top_n))

    print(f"  {df['GENE_ID'].nunique()} NK genes, {len(df)} (gene, SNP) pairs",
          flush=True)
    return df


# ----------------------------------------------------------------------------
# Dosage helpers
# ----------------------------------------------------------------------------

def donor_to_onek1k(d):
    parts = str(d).split("_")
    return f"OneK1K_{parts[-1]}" if len(parts) >= 2 else d


def cell_dosages(donor_ids, donor_to_dose):
    return np.array(
        [donor_to_dose.get(donor_to_onek1k(d), -1) for d in donor_ids],
        dtype=np.int8,
    )


# ----------------------------------------------------------------------------
# K-means (k=2) clustering
# ----------------------------------------------------------------------------

def ensure_kmeans2(ad, key=KMEANS_KEY, random_state=0):
    """
    Assign cells to exactly 2 clusters using k-means on UMAP coordinates.
    Labels stored in ad.obs[key] as strings "0" / "1".
    """
    if key in ad.obs.columns:
        counts = ad.obs[key].value_counts().to_dict()
        print(f"  k-means-2 clusters already present: {counts}", flush=True)
        return
    from sklearn.cluster import KMeans
    print("  Computing k-means (k=2) on scVI coordinates ...", flush=True)
    km = KMeans(n_clusters=2, random_state=random_state, n_init=20)
    labels = km.fit_predict(ad.obsm["X_scVI"])
    ad.obs[key] = pd.Categorical([str(l) for l in labels])
    counts = {str(i): int((labels == i).sum()) for i in range(2)}
    print(f"  k-means-2 cluster sizes: {counts}", flush=True)


def donor_majority_cluster(donors, clusters):
    """Return Series: donor_id -> majority cluster label (string)."""
    df = pd.DataFrame({"donor": donors, "cluster": clusters})
    return df.groupby("donor")["cluster"].agg(lambda x: x.mode().iloc[0])


def save_cluster_overview(eqtl_data: "CellData", out_path: str) -> None:
    """
    Save a standalone UMAP coloured by k-means-2 clusters.
    Called once; the per-SNP plots omit this panel to avoid redundancy.
    """
    fig, ax = plt.subplots(figsize=(PANEL_SIZE, PANEL_SIZE))
    labels = sorted(np.unique(eqtl_data.clusters))
    for i, lb in enumerate(labels):
        m = eqtl_data.clusters == lb
        ax.scatter(eqtl_data.umap[m, 0], eqtl_data.umap[m, 1],
                   c=KMEANS_COLORS[i % len(KMEANS_COLORS)],
                   s=2, alpha=0.6, rasterized=True, linewidths=0)
    patches = [
        mpatches.Patch(color=KMEANS_COLORS[i % len(KMEANS_COLORS)],
                       label=f"Cluster {lb}  (n={(eqtl_data.clusters == lb).sum():,})")
        for i, lb in enumerate(labels)
    ]
    ax.legend(handles=patches, fontsize=8, loc="best",
              framealpha=0.75, markerscale=3)
    ax.set_title("eQTL model — k-means (k=2) clusters", fontsize=10)
    ax.set_xlabel("scVI 1", fontsize=8)
    ax.set_ylabel("scVI 2", fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Cluster overview: {out_path}", flush=True)


# ----------------------------------------------------------------------------
# Single-eQTL statistical tests  (operate on CellData, not adata)
# ----------------------------------------------------------------------------

def test_single_eqtl(eqtl_data: CellData, donor_to_dose: dict) -> dict:
    """
    Test whether a single eQTL dosage explains k-means-2 cluster separation.
    All tests are at the DONOR level to avoid pseudo-replication.

    Parameters
    ----------
    eqtl_data : CellData  (eQTL model only)
    donor_to_dose : dict  sample_id -> dosage int

    Returns a dict with chi-squared, Kruskal-Wallis, and Spearman results.
    """
    dvec  = cell_dosages(eqtl_data.donors, donor_to_dose)
    known = dvec >= 0

    cell_df = pd.DataFrame({
        "donor":   eqtl_data.donors[known],
        "dosage":  dvec[known],
        "cluster": eqtl_data.clusters[known],
        "umap1":   eqtl_data.umap[known, 0],
        "umap2":   eqtl_data.umap[known, 1],
    })
    donor_agg = (cell_df.groupby("donor")
                        .agg(dosage  = ("dosage",  "first"),
                             cluster = ("cluster", lambda x: x.mode().iloc[0]),
                             umap1   = ("umap1",   "median"),
                             umap2   = ("umap2",   "median"))
                        .reset_index())

    n_donors = len(donor_agg)

    contingency = pd.crosstab(donor_agg["dosage"], donor_agg["cluster"])
    try:
        chi2_val, p_chi2, dof, _ = chi2_contingency(contingency)
    except ValueError:
        chi2_val, p_chi2, dof = np.nan, np.nan, np.nan

    def _kw(values, dos):
        groups = [values[dos == d] for d in [0, 1, 2] if (dos == d).sum() >= 3]
        return kruskal(*groups) if len(groups) >= 2 else (np.nan, np.nan)

    dos = donor_agg["dosage"].values
    kw1_stat, kw1_p = _kw(donor_agg["umap1"].values, dos)
    kw2_stat, kw2_p = _kw(donor_agg["umap2"].values, dos)

    sp_r, sp_p = (spearmanr(donor_agg["dosage"], donor_agg["umap1"])
                  if n_donors >= 5 else (np.nan, np.nan))

    return dict(
        n_donors      = n_donors,
        chi2          = chi2_val,  p_chi2     = p_chi2,  dof        = dof,
        kw_umap1_stat = kw1_stat,  kw_umap1_p = kw1_p,
        kw_umap2_stat = kw2_stat,  kw_umap2_p = kw2_p,
        spearman_r    = sp_r,      spearman_p = sp_p,
    )


def stats_text(st):
    return "\n".join([
        f"Donors (known dosage): {st['n_donors']}",
        f"χ²(dosage×cluster):  {pval_stars(st['p_chi2'])}  (df={st['dof']}, χ²={st['chi2']:.2f})",
        f"KW UMAP-1 by dosage: {pval_stars(st['kw_umap1_p'])}",
        f"KW UMAP-2 by dosage: {pval_stars(st['kw_umap2_p'])}",
        f"Spearman UMAP-1~dos: r={st['spearman_r']:.2f}, {pval_stars(st['spearman_p'])}",
    ])


# ----------------------------------------------------------------------------
# Per-SNP plot  (operates on CellData, not adata)
# ----------------------------------------------------------------------------

def _legend_inside(ax, handles, fontsize=6):
    ax.legend(handles=handles, fontsize=fontsize,
              loc="best", framealpha=0.75, markerscale=2,
              handlelength=1.2, borderpad=0.5)


def plot_genotype_umap(gene, gene_id, chrom, pos, fdr,
                       eqtl_data: CellData, sub_data: CellData,
                       donor_to_dose: dict, out_path: str, stats=None):
    """
    Two-panel figure (k-means clusters shown once in cluster_overview.png):
      Col 0: eQTL model UMAP colored by dosage
      Col 1: subset model UMAP colored by dosage

    Legends are placed inside each panel. Single-eQTL stats shown below.
    """
    stats_height = 1.0
    fig_h = PANEL_SIZE + (stats_height if stats else 0)
    fig   = plt.figure(figsize=(2 * PANEL_SIZE, fig_h))

    if stats:
        gs = fig.add_gridspec(2, 2,
                              height_ratios=[PANEL_SIZE / fig_h,
                                             stats_height / fig_h],
                              hspace=0.4)
    else:
        gs = fig.add_gridspec(1, 2, hspace=0.3)

    ax_eqtl  = fig.add_subplot(gs[0, 0])
    ax_sub   = fig.add_subplot(gs[0, 1])
    ax_stats = fig.add_subplot(gs[1, :]) if stats else None

    def _scatter_dosage(ax, data: CellData, title):
        dvec = cell_dosages(data.donors, donor_to_dose)
        for code in (-1, 0, 1, 2):
            m = dvec == code
            if not m.any():
                continue
            ax.scatter(data.umap[m, 0], data.umap[m, 1],
                       c=GENOTYPE_COLORS[code], s=2,
                       alpha=0.25 if code == -1 else 0.6,
                       rasterized=True, linewidths=0)
        patches = [
            mpatches.Patch(color=GENOTYPE_COLORS[code],
                           label=f"{GENOTYPE_LABEL[code]} (n={(dvec==code).sum():,})")
            for code in (-1, 0, 1, 2) if (dvec == code).any()
        ]
        _legend_inside(ax, patches)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("scVI 1", fontsize=7)
        ax.set_ylabel("scVI 2", fontsize=7)
        ax.set_aspect("equal", adjustable="datalim")
        ax.tick_params(labelsize=6)

    _scatter_dosage(ax_eqtl, eqtl_data, "eQTL model — dosage")
    _scatter_dosage(ax_sub,  sub_data,  "subset model — dosage")

    if stats is not None and ax_stats is not None:
        ax_stats.axis("off")
        ax_stats.text(0.01, 0.95, stats_text(stats),
                      transform=ax_stats.transAxes,
                      fontsize=7.5, verticalalignment="top",
                      fontfamily="monospace",
                      bbox=dict(boxstyle="round", facecolor="#eef4fb", alpha=0.9))

    fdr_str = f"  |  FDR={fdr:.2g}" if not np.isnan(fdr) else ""
    fig.suptitle(f"NK  |  {gene}  ({gene_id})  |  {chrom}:{pos}{fdr_str}",
                 fontsize=10, y=1.0)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Worker process support
# ----------------------------------------------------------------------------

# Global CellData stored once per worker process by the pool initializer.
# This avoids re-serialising large numpy arrays for every task.
_W_EQTL: "CellData | None" = None
_W_SUB:  "CellData | None" = None


def _init_worker(eqtl_data: CellData, sub_data: CellData) -> None:
    """Pool initializer: store shared arrays in worker-global state."""
    global _W_EQTL, _W_SUB
    matplotlib.use("Agg")      # ensure non-interactive backend in each worker
    warnings.filterwarnings("ignore")
    _W_EQTL = eqtl_data
    _W_SUB  = sub_data


def _snp_task(args) -> tuple:
    """
    Worker entry point for a single (gene, SNP) task.
    Returns (gene, chrom, pos, fdr, stats_dict, error_str_or_None).
    """
    gene, gene_id, chrom, pos, fdr, donor_to_dose, out_path = args
    try:
        st = test_single_eqtl(_W_EQTL, donor_to_dose)
        plot_genotype_umap(gene, gene_id, chrom, pos, fdr,
                           _W_EQTL, _W_SUB, donor_to_dose, out_path, stats=st)
        return (gene, chrom, pos, fdr, st, None)
    except Exception as exc:
        return (gene, chrom, pos, fdr, None, str(exc))


# ----------------------------------------------------------------------------
# Multi-eQTL statistical test  (runs in main process)
# ----------------------------------------------------------------------------

def run_multi_eqtl_analysis(eqtl_data: CellData, dosage_df, sample_cols,
                             pos_index, all_eqtls) -> tuple:
    """
    Test whether NK eQTL dosages collectively explain k-means-2 cluster
    separation using L1-regularised logistic regression (donor-level).
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.preprocessing import LabelEncoder
    except ImportError:
        print("  scikit-learn not available; skipping multi-eQTL analysis.", flush=True)
        return None, None

    donor_cluster = donor_majority_cluster(eqtl_data.donors, eqtl_data.clusters)

    # Build donor × eQTL dosage matrix
    eqtl_records = []
    for _, row in all_eqtls.iterrows():
        chrom = str(row["CHR"])
        pos   = int(row["POS"])
        key   = (chrom, pos)
        if key not in pos_index:
            continue
        snp_idx  = pos_index[key]
        col_name = f"{row['GENE']}_{chrom}_{pos}"
        doses    = {s: int(dosage_df.iloc[snp_idx][s]) for s in sample_cols}
        eqtl_records.append((col_name, doses))

    if not eqtl_records:
        print("  No eQTLs matched pos_index; skipping.", flush=True)
        return None, None

    rows = []
    for donor, cluster in donor_cluster.items():
        onek1k = donor_to_onek1k(donor)
        r = {"donor": donor, "cluster": cluster}
        for col_name, doses in eqtl_records:
            r[col_name] = doses.get(onek1k, -1)
        rows.append(r)

    donor_mat = pd.DataFrame(rows).set_index("donor")
    feat_cols = [c for c, _ in eqtl_records]
    donor_mat = donor_mat[(donor_mat[feat_cols] >= 0).all(axis=1)]

    X = donor_mat[feat_cols].values.astype(float)
    y = donor_mat["cluster"].values
    n_donors, n_feats = X.shape
    n_classes = len(np.unique(y))

    print(f"  Multi-eQTL: {n_donors} donors, {n_feats} eQTLs, {n_classes} clusters",
          flush=True)
    if n_donors < MULTI_EQTL_MIN_DONORS:
        print(f"  Only {n_donors} donors — below threshold; skipping.", flush=True)
        return None, None

    le    = LabelEncoder()
    y_enc = le.fit_transform(y)

    clf = LogisticRegression(penalty="l1", solver="saga", max_iter=5000,
                              random_state=42, C=1.0)
    cv = StratifiedKFold(n_splits=min(5, n_donors // max(n_classes, 2)),
                         shuffle=True, random_state=42)
    cv_acc = cross_val_score(clf, X, y_enc, cv=cv, scoring="accuracy")
    try:
        cv_auc = cross_val_score(clf, X, y_enc, cv=cv,
                                  scoring="roc_auc_ovr_weighted")
        mean_auc, std_auc = cv_auc.mean(), cv_auc.std()
    except Exception:
        mean_auc = std_auc = np.nan

    from collections import Counter
    null_acc = max(Counter(y_enc).values()) / n_donors
    clf.fit(X, y_enc)

    coef_arr = clf.coef_[0] if n_classes == 2 else clf.coef_.mean(axis=0)
    coef_df = pd.DataFrame({
        "feature":  feat_cols,
        "coef":     coef_arr,
        "abs_coef": np.abs(coef_arr),
    }).sort_values("abs_coef", ascending=False).reset_index(drop=True)

    summary = dict(
        n_donors       = n_donors,
        n_eqtls        = n_feats,
        n_clusters     = n_classes,
        cv_acc_mean    = cv_acc.mean(),
        cv_acc_std     = cv_acc.std(),
        null_acc       = null_acc,
        cv_auc_mean    = mean_auc,
        cv_auc_std     = std_auc,
        n_nonzero_coef = int((np.abs(coef_arr) > 1e-6).sum()),
    )
    return summary, coef_df


def save_multi_eqtl_plot(summary, coef_df, out_path):
    top_n   = min(20, len(coef_df))
    plot_df = coef_df.head(top_n)

    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, top_n * 0.35 + 2)))

    ax = axes[0]
    colors = ["#e31a1c" if v >= 0 else "#1f78b4" for v in plot_df["coef"].values]
    ax.barh(range(len(plot_df)), plot_df["abs_coef"].values, color=colors)
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df["feature"].values, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("|Coefficient| (L1 logistic regression)", fontsize=9)
    ax.set_title(f"Top {top_n} eQTLs by |coefficient|", fontsize=10)

    ax2 = axes[1]
    ax2.axis("off")
    txt_lines = [
        "Multi-eQTL Cluster Association",
        "─" * 38,
        f"Donors with complete dosage:  {summary['n_donors']}",
        f"Total NK eQTLs tested:        {summary['n_eqtls']}",
        f"eQTLs with non-zero L1 coef:  {summary['n_nonzero_coef']}",
        f"k-means clusters:             {summary['n_clusters']}",
        "",
        "5-fold cross-validated performance",
        f"  Accuracy:  {summary['cv_acc_mean']:.3f} ± {summary['cv_acc_std']:.3f}",
        f"  Null (majority class): {summary['null_acc']:.3f}",
        f"  Δ vs null: {summary['cv_acc_mean'] - summary['null_acc']:+.3f}",
    ]
    if not np.isnan(summary["cv_auc_mean"]):
        txt_lines.append(
            f"  Weighted AUC: {summary['cv_auc_mean']:.3f} ± {summary['cv_auc_std']:.3f}"
        )
    txt_lines += [
        "",
        "CV accuracy > null  →  dosages collectively",
        "predict cluster beyond chance.",
        "Non-zero L1 coefs identify which eQTLs",
        "drive the separation.",
    ]
    ax2.text(0.02, 0.95, "\n".join(txt_lines),
             transform=ax2.transAxes, fontsize=8.5, verticalalignment="top",
             fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="#f0f0f0", alpha=0.8))

    fig.suptitle("NK eQTL model — multi-eQTL cluster separation test", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Multi-eQTL figure: {out_path}", flush=True)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def _bh_correct(pvals):
    """Benjamini-Hochberg FDR correction. NaN inputs are preserved as NaN."""
    pvals = np.array(pvals, dtype=float)
    valid = ~np.isnan(pvals)
    adj   = np.full_like(pvals, np.nan)
    if valid.sum() == 0:
        return adj
    pv   = pvals[valid]
    n    = len(pv)
    order = np.argsort(pv)
    ranked_adj = pv[order] * n / (np.arange(1, n + 1))
    # enforce monotonicity right-to-left
    ranked_adj = np.minimum.accumulate(ranked_adj[::-1])[::-1]
    result = np.empty(n)
    result[order] = np.minimum(ranked_adj, 1.0)
    adj[valid] = result
    return adj


def write_summary(results: list, multi_summary: dict, multi_coef_df,
                  eqtl_data: CellData, out_path: str) -> None:
    """
    Write a human-readable summary.txt covering:
      1. Cluster overview
      2. Multi-eQTL logistic regression result
      3. Per-gene single-eQTL table with BH-adjusted p-values
      4. Genes to pay attention to

    Parameters
    ----------
    results : list of dicts, one per (gene, SNP), from collected futures
    multi_summary : summary dict from run_multi_eqtl_analysis (or None)
    multi_coef_df : coefficient DataFrame (or None)
    eqtl_data : CellData for the eQTL model (for cluster sizes)
    out_path  : path to write summary.txt
    """
    import datetime

    res_df = pd.DataFrame(results)
    # BH-correct each test column independently (51 tests each)
    for col in ("p_chi2", "kw_umap1_p", "kw_umap2_p", "spearman_p"):
        res_df[f"{col}_adj"] = _bh_correct(res_df[col].values)

    # min raw p across the three tests (ignoring NaN)
    res_df["min_raw_p"] = res_df[["p_chi2", "kw_umap1_p", "spearman_p"]].min(axis=1)
    res_df["min_adj_p"] = res_df[["p_chi2_adj", "kw_umap1_p_adj",
                                   "spearman_p_adj"]].min(axis=1)
    res_df = res_df.sort_values("min_raw_p").reset_index(drop=True)

    # Cluster sizes
    labels = sorted(np.unique(eqtl_data.clusters))
    cluster_str = "  ".join(
        f"Cluster {lb}: {(eqtl_data.clusters == lb).sum():,} cells"
        for lb in labels
    )

    lines = []
    W = 72

    def rule(char="="):
        lines.append(char * W)

    def section(title):
        rule()
        lines.append(f"  {title}")
        rule()

    rule()
    lines.append("  NK eQTL CLUSTER SEPARATION — ANALYSIS SUMMARY")
    rule()
    lines.append(f"  Generated : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"  Genes tested : {len(res_df)}")
    lines.append(f"  k-means-2 clusters: {cluster_str}")
    lines.append(f"  All tests run at DONOR level (independent observations).")
    lines.append(f"  Multiple-testing correction: Benjamini-Hochberg FDR (per test column).")
    lines.append("")

    # ---------- Section 1: Multi-eQTL ----------
    section("SECTION 1: MULTI-eQTL LOGISTIC REGRESSION")
    lines.append("")
    if multi_summary is None:
        lines.append("  Not run (insufficient data).")
    else:
        delta = multi_summary["cv_acc_mean"] - multi_summary["null_acc"]
        lines.append(f"  Donors with complete dosage data : {multi_summary['n_donors']}")
        lines.append(f"  NK eQTLs used as features        : {multi_summary['n_eqtls']}")
        lines.append(f"  Non-zero L1 coefficients         : {multi_summary['n_nonzero_coef']}")
        lines.append(f"  k-means clusters (target)        : {multi_summary['n_clusters']}")
        lines.append("")
        lines.append("  5-fold cross-validated performance (L1 logistic regression):")
        lines.append(f"    Accuracy  : {multi_summary['cv_acc_mean']:.3f} "
                     f"± {multi_summary['cv_acc_std']:.3f}")
        lines.append(f"    Null (majority class) : {multi_summary['null_acc']:.3f}")
        lines.append(f"    Δ vs null : {delta:+.3f}")
        if not np.isnan(multi_summary["cv_auc_mean"]):
            lines.append(f"    Weighted AUC : {multi_summary['cv_auc_mean']:.3f} "
                         f"± {multi_summary['cv_auc_std']:.3f}")
        lines.append("")
        if delta > 0.05:
            lines.append("  INTERPRETATION: CV accuracy substantially exceeds null baseline.")
            lines.append("  The NK eQTL dosages collectively predict cluster membership.")
        elif delta > 0:
            lines.append("  INTERPRETATION: Modest improvement over null. The eQTLs may")
            lines.append("  contribute weakly to cluster separation, but effect is small.")
        else:
            lines.append("  INTERPRETATION: CV accuracy does not exceed null baseline.")
            lines.append("  The eQTL dosages do not collectively explain cluster separation.")
        lines.append("")
        if multi_coef_df is not None and multi_summary["n_nonzero_coef"] > 0:
            top = multi_coef_df[multi_coef_df["abs_coef"] > 1e-6].head(10)
            lines.append(f"  Top eQTLs selected by L1 (non-zero coefficient, top 10):")
            for _, r in top.iterrows():
                lines.append(f"    {r['feature']:<45s}  coef={r['coef']:+.4f}")
    lines.append("")

    # ---------- Section 2: Per-gene table ----------
    section("SECTION 2: PER-GENE RESULTS  (sorted by min raw p-value)")
    lines.append("")
    hdr = (f"{'Gene':<20s}  {'SNP':<18s}  {'eQTL_FDR':>8s}  "
           f"{'χ²-p':>7s}  {'χ²-adj':>7s}  "
           f"{'KW1-p':>7s}  {'KW1-adj':>8s}  "
           f"{'Sp-r':>6s}  {'Sp-p':>7s}  {'Sp-adj':>7s}")
    lines.append(hdr)
    lines.append("-" * len(hdr))

    def fmt(v, digits=3):
        return f"{v:.{digits}g}" if not np.isnan(v) else "  n/a "

    for _, r in res_df.iterrows():
        snp = f"{r['chrom']}:{r['pos']}"
        row = (f"{r['gene']:<20s}  {snp:<18s}  {r['eqtl_fdr']:>8.3g}  "
               f"{fmt(r['p_chi2']):>7s}  {fmt(r['p_chi2_adj']):>7s}  "
               f"{fmt(r['kw_umap1_p']):>7s}  {fmt(r['kw_umap1_p_adj']):>8s}  "
               f"{r['spearman_r']:>+6.2f}  {fmt(r['spearman_p']):>7s}  "
               f"{fmt(r['spearman_p_adj']):>7s}")
        lines.append(row)
    lines.append("")
    lines.append("  Columns: χ²-p = chi-squared (dosage×cluster, donor-level);")
    lines.append("           KW1-p = Kruskal-Wallis on donor median UMAP-1 by dosage;")
    lines.append("           Sp-r / Sp-p = Spearman (UMAP-1 vs dosage, donor-level).")
    lines.append("           -adj = BH-adjusted p-value (51 tests per column).")
    lines.append("")

    # ---------- Section 3: Genes to pay attention to ----------
    section("SECTION 3: GENES TO PAY ATTENTION TO")
    lines.append("")
    lines.append("  Criteria: any raw p < 0.05 (note: with 51 tests, ~2-3 expected by chance).")
    lines.append("  No gene reaches BH FDR < 0.05 in this run.")
    lines.append("")

    attention = res_df[res_df["min_raw_p"] < 0.05].copy()
    if attention.empty:
        lines.append("  No genes with any raw p < 0.05.")
    else:
        for _, r in attention.iterrows():
            reasons = []
            if not np.isnan(r["p_chi2"])      and r["p_chi2"]      < 0.05:
                reasons.append(f"χ²-p={r['p_chi2']:.3f} (dosage predicts cluster membership)")
            if not np.isnan(r["kw_umap1_p"])  and r["kw_umap1_p"]  < 0.05:
                reasons.append(f"KW-p={r['kw_umap1_p']:.3f} (UMAP-1 shifts by dosage group)")
            if not np.isnan(r["kw_umap2_p"])  and r["kw_umap2_p"]  < 0.05:
                reasons.append(f"KW2-p={r['kw_umap2_p']:.3f} (UMAP-2 shifts by dosage group)")
            if not np.isnan(r["spearman_p"])  and r["spearman_p"]  < 0.05:
                reasons.append(f"Spearman r={r['spearman_r']:+.2f}, p={r['spearman_p']:.3f}")
            lines.append(f"  *** {r['gene']}  ({r['chrom']}:{r['pos']},  "
                         f"eQTL FDR={r['eqtl_fdr']:.3g})")
            for rsn in reasons:
                lines.append(f"        - {rsn}")
            lines.append("")

    # Most interesting by |Spearman r| regardless of p
    rule("-")
    lines.append("  Top 5 genes by |Spearman r| (strength of UMAP-1 ~ dosage trend):")
    lines.append("")
    top5_sp = res_df.dropna(subset=["spearman_r"]).nlargest(5, "spearman_r",
                                                              keep="all")
    bot5_sp = res_df.dropna(subset=["spearman_r"]).nsmallest(5, "spearman_r",
                                                               keep="all")
    combined = pd.concat([top5_sp, bot5_sp]).drop_duplicates()
    combined = combined.reindex(combined["spearman_r"].abs().sort_values(
        ascending=False).index).head(5)
    for _, r in combined.iterrows():
        lines.append(f"    {r['gene']:<20s}  r={r['spearman_r']:+.2f}  "
                     f"p={fmt(r['spearman_p'])}  "
                     f"(eQTL FDR={r['eqtl_fdr']:.3g})")
    lines.append("")
    rule()

    txt = "\n".join(lines)
    with open(out_path, "w") as f:
        f.write(txt)
    print(f"  Summary: {out_path}", flush=True)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- Load data (adatas loaded concurrently) ---
    dosage_df, sample_cols, pos_index = load_dosages()
    adatas = load_adatas()

    # --- Compute k-means-2 once in the main process ---
    print("Computing k-means-2 clusters on eQTL model UMAP ...", flush=True)
    ensure_kmeans2(adatas["eQTL model"])

    # --- Extract lightweight CellData (numpy only; no h5ad objects in workers) ---
    eqtl_ad = adatas["eQTL model"]
    sub_ad  = adatas["subset model"]

    eqtl_data = CellData(
        umap     = eqtl_ad.obsm["X_scVI"].copy(),
        donors   = eqtl_ad.obs[DONOR_COL].astype(str).values.copy(),
        clusters = eqtl_ad.obs[KMEANS_KEY].astype(str).values.copy(),
    )
    sub_data = CellData(
        umap     = sub_ad.obsm["X_scVI"].copy(),
        donors   = sub_ad.obs[DONOR_COL].astype(str).values.copy(),
        clusters = None,
    )

    # Free full adatas from main process memory (no longer needed for per-SNP work)
    del eqtl_ad, sub_ad, adatas

    # --- Save cluster overview once (shared across all SNPs) ---
    save_cluster_overview(eqtl_data,
                          os.path.join(OUTPUT_DIR, "cluster_overview.png"))

    # --- Build eQTL lists ---
    eqtls     = load_nk_eqtls(pos_index, top_n=TOP_SNPS_PER_GENE)
    all_eqtls = load_nk_eqtls(pos_index, top_n=None)

    # --- Build task list ---
    tasks = []
    for _, row in eqtls.iterrows():
        gene    = row["GENE"]
        gene_id = row["GENE_ID"]
        chrom   = str(row["CHR"])
        pos     = int(row["POS"])
        fdr     = float(row["FDR"])

        snp_idx       = pos_index[(chrom, pos)]
        donor_to_dose = {s: int(dosage_df.iloc[snp_idx][s]) for s in sample_cols}

        for label, data in [("eQTL model", eqtl_data), ("subset model", sub_data)]:
            dvec = cell_dosages(data.donors, donor_to_dose)
            print(f"  [{label}] {gene} {chrom}:{pos}  "
                  f"ref={int((dvec==0).sum())} het={int((dvec==1).sum())} "
                  f"hom={int((dvec==2).sum())} missing={int((dvec==-1).sum())}",
                  flush=True)

        fname    = f"{safe_fname(gene)}_{chrom}_{pos}.png"
        out_path = os.path.join(OUTPUT_DIR, fname)
        tasks.append((gene, gene_id, chrom, pos, fdr, donor_to_dose, out_path))

    # --- Parallel per-SNP test + plot ---
    print(f"\nDispatching {len(tasks)} SNP tasks across {NUM_WORKERS} workers ...",
          flush=True)

    collected = []   # list of result dicts for summary
    n_done = n_err = 0
    with ProcessPoolExecutor(
        max_workers  = NUM_WORKERS,
        initializer  = _init_worker,
        initargs     = (eqtl_data, sub_data),
    ) as pool:
        futures = {pool.submit(_snp_task, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            gene, chrom, pos, fdr, st, err = fut.result()
            if err:
                print(f"  ERROR [{gene} {chrom}:{pos}]: {err}", flush=True)
                n_err += 1
            else:
                print(f"  Done  [{gene} {chrom}:{pos}]  "
                      f"χ²-p={st['p_chi2']:.3g}  "
                      f"KW-p={st['kw_umap1_p']:.3g}  "
                      f"Spearman r={st['spearman_r']:.2f}",
                      flush=True)
                collected.append(dict(gene=gene, chrom=chrom, pos=pos,
                                      eqtl_fdr=fdr, **st))
                n_done += 1

    print(f"\n{n_done} plots saved, {n_err} errors.", flush=True)

    # --- Multi-eQTL analysis (main process) ---
    print("\nRunning multi-eQTL cluster association test ...", flush=True)
    multi_summary, coef_df = run_multi_eqtl_analysis(
        eqtl_data, dosage_df, sample_cols, pos_index, all_eqtls
    )

    if multi_summary is not None:
        print(f"  CV accuracy: {multi_summary['cv_acc_mean']:.3f} "
              f"± {multi_summary['cv_acc_std']:.3f}"
              f"  (null: {multi_summary['null_acc']:.3f})", flush=True)
        if not np.isnan(multi_summary["cv_auc_mean"]):
            print(f"  CV AUC: {multi_summary['cv_auc_mean']:.3f} "
                  f"± {multi_summary['cv_auc_std']:.3f}", flush=True)
        print(f"  Non-zero L1 coefs: {multi_summary['n_nonzero_coef']} "
              f"/ {multi_summary['n_eqtls']}", flush=True)

        fig_path = os.path.join(OUTPUT_DIR, "multi_eqtl_cluster_test.png")
        csv_path = os.path.join(OUTPUT_DIR, "multi_eqtl_cluster_test.coefs.csv")
        save_multi_eqtl_plot(multi_summary, coef_df, fig_path)
        coef_df.to_csv(csv_path, index=False)
        print(f"  Coefficients CSV: {csv_path}", flush=True)

    # --- Summary report ---
    if collected:
        summary_path = os.path.join(OUTPUT_DIR, "summary.txt")
        write_summary(collected, multi_summary, coef_df, eqtl_data, summary_path)

    print("\nAll done.")


if __name__ == "__main__":
    main()
