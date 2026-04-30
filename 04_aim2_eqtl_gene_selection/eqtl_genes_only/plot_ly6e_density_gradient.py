"""
============================================================================
LY6E GENOTYPE DENSITY ON scVI EMBEDDING — 1 PANEL PER DOSAGE
============================================================================
Uses LY6E's top-FDR NK eQTL SNP. For each model (eQTL, subset) and each
dosage (0, 1, 2), plots the scVI embedding highlighting cells of that
dosage colored by local 2D KDE density; other cells are shown in gray.
============================================================================
"""

# --- INPUTS ---
DATASETS = {
    "eQTL model":   "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/scvi_output/adata_processed.h5ad",
    "subset model": "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/subset/scvi_output/adata_processed.h5ad",
}

DOSAGE_PARQUET = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/filtered_eqtl/eqtl_dosages.egene_specific.parquet"
NK_EQTL_TSV    = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/filtered_eqtl/nk_egene_specific_subset.tsv.gz"

GENE_SYMBOL = "LY6E"

# --- OUTPUT ---
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/plots/scvi2_drivers"

# --- ADATA COLUMNS ---
DONOR_COL = "donor_id"

# --- PLOT ---
PANEL_SIZE  = 4
DPI         = 150
KDE_MAX_PTS = 5000

# ============================================================================

import os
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

DOSAGE_CODES   = (0, 1, 2)
GENOTYPE_LABEL = {0: "ref/ref", 1: "het", 2: "hom-alt"}
DOSAGE_CMAP    = {0: "Blues", 1: "Greens", 2: "Reds"}
DOSAGE_BASE    = {0: "#1f78b4", 1: "#33a02c", 2: "#e31a1c"}


def donor_to_onek1k(d):
    parts = str(d).split("_")
    return f"OneK1K_{parts[-1]}" if len(parts) >= 2 else d


def cell_dosages(donor_ids, donor_to_dose):
    return np.array(
        [donor_to_dose.get(donor_to_onek1k(d), -1) for d in donor_ids],
        dtype=np.int8,
    )


def kde_density(xy):
    n = xy.shape[0]
    if n < 3:
        return np.ones(n, dtype=np.float32)
    pts = xy.T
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


def find_lead_snp(gene_symbol, pos_set):
    """Lead SNP by FDR among those present in the dosage parquet."""
    df = pd.read_csv(NK_EQTL_TSV, sep="\t", compression="gzip",
                     usecols=["GENE", "GENE_ID", "CHR", "POS", "FDR"])
    df = df[df["GENE"] == gene_symbol].copy()
    if df.empty:
        raise SystemExit(f"{gene_symbol} not found in {NK_EQTL_TSV}")
    df["CHR"] = df["CHR"].astype(str)
    df["POS"] = df["POS"].astype(float).astype(int)
    df = df[df.apply(lambda r: (r["CHR"], int(r["POS"])) in pos_set, axis=1)]
    if df.empty:
        raise SystemExit(f"No {gene_symbol} SNPs present in dosage parquet")
    lead = df.sort_values("FDR").iloc[0]
    return dict(gene=lead["GENE"], gene_id=lead["GENE_ID"],
                chrom=str(lead["CHR"]), pos=int(lead["POS"]),
                fdr=float(lead["FDR"]))


def load_dosage_table():
    df = pq.read_table(DOSAGE_PARQUET).to_pandas()
    df["CHR"] = df["CHR"].astype(str)
    df["POS"] = df["POS"].astype(int)
    sample_cols = [c for c in df.columns if c not in ("CHR", "POS", "REF", "ALT")]
    pos_set = set(zip(df["CHR"], df["POS"]))
    return df, sample_cols, pos_set


def donor_to_dose_for_snp(df, sample_cols, chrom, pos):
    mask = (df["CHR"] == chrom) & (df["POS"] == pos)
    row = df[mask].iloc[0]
    return {s: int(row[s]) for s in sample_cols}


def plot_density_per_dosage(umaps, doses, gene, chrom, pos, fdr, out_path):
    """umaps / doses: dict[label] -> 2D coord / 1D dosage vector."""
    labels = list(umaps.keys())
    n_rows = len(labels)
    n_cols = len(DOSAGE_CODES)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * PANEL_SIZE, n_rows * PANEL_SIZE),
        squeeze=False,
    )

    for i, label in enumerate(labels):
        xy = umaps[label]
        dv = doses[label]
        for j, code in enumerate(DOSAGE_CODES):
            ax = axes[i, j]
            m = (dv == code)
            other = ~m

            if other.any():
                ax.scatter(xy[other, 0], xy[other, 1],
                           c="#dddddd", s=2, alpha=0.3, rasterized=True)

            n_hi = int(m.sum())
            if n_hi >= 3:
                pts = xy[m]
                dens = kde_density(pts)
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
                ax.scatter(xy[m, 0], xy[m, 1],
                           c=DOSAGE_BASE[code], s=4, alpha=0.9, rasterized=True)

            title = f"{label} | {GENOTYPE_LABEL[code]} (n={n_hi})"
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("scVI 1", fontsize=8)
            ax.set_ylabel("scVI 2", fontsize=8)
            ax.set_aspect("equal", adjustable="datalim")

    fig.suptitle(
        f"{gene}  |  lead SNP {chrom}:{pos}  |  eQTL FDR={fdr:.2g}",
        fontsize=10, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}", flush=True)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    dosage_df, sample_cols, pos_set = load_dosage_table()
    info = find_lead_snp(GENE_SYMBOL, pos_set)
    print(f"{info['gene']} lead SNP (in parquet): chr{info['chrom']}:{info['pos']}  "
          f"FDR={info['fdr']:.2g}", flush=True)

    donor_to_dose = donor_to_dose_for_snp(dosage_df, sample_cols,
                                          info["chrom"], info["pos"])

    umaps, doses = {}, {}
    for label, path in DATASETS.items():
        print(f"Loading [{label}]", flush=True)
        ad = sc.read_h5ad(path)
        assert "X_scVI" in ad.obsm and ad.obsm["X_scVI"].shape[1] == 2, \
            f"[{label}] needs 2D X_scVI"
        assert DONOR_COL in ad.obs
        umaps[label] = np.asarray(ad.obsm["X_scVI"])
        doses[label] = cell_dosages(ad.obs[DONOR_COL].astype(str).values,
                                     donor_to_dose)
        dvec = doses[label]
        print(f"  cells by dosage: ref={(dvec==0).sum()}  het={(dvec==1).sum()}  "
              f"hom={(dvec==2).sum()}  missing={(dvec==-1).sum()}", flush=True)

    out = os.path.join(OUTPUT_DIR,
                       f"{info['gene']}_density_per_dosage_"
                       f"{info['chrom']}_{info['pos']}.png")
    plot_density_per_dosage(umaps, doses, info["gene"],
                            info["chrom"], info["pos"], info["fdr"], out)
    print("Done.")


if __name__ == "__main__":
    main()
