"""
============================================================================
EQTL GENE VISUALIZATION
============================================================================
For a chosen (cell type, gene, SNP) eQTL, build a side-by-side comparison
of how the two scVI runs ("No donor batch" vs "Donor as batch") represent it.

For each model we make a 3-panel row on the cell-type sub-UMAP:
  [1] colored by log1p(scvi_corrected[gene])     -- shared vmax across models
  [2] colored by donor genotype (0 / 1 / 2)      -- shared color scheme
  [3] violin of expression split by genotype

So each eQTL produces a single PNG with 2 rows (one per model) x 3 cols.

If donor-batching has flushed the eQTL signal, the row for "Donor as batch"
will look more uniform in panels 1 and 3 than the row for "No donor batch".

Works either by listing specific eQTLs in EQTLS_TO_PLOT, or by leaving that
empty and letting the script auto-pick the top FDR eQTL per cell type.
============================================================================
"""

# --- DATASETS (same as visualize_celltypes.py) ---
DATASETS = {
    "No donor batch":  "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/adata_processed.h5ad",
    "Donor as batch":  "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output_dornor_as_batch/adata_processed.h5ad",
}

# --- INPUTS ---
# Gene-subset dosage parquet (built by build_dosages_for_genes.py)
DOSAGE_PARQUET = "/home/hjiang55/data_hji7/hjiang/oneK1K/eqtl_dosages.gene_subset.parquet"

# Optional marker-gene whitelist. When set, the script auto-populates
# CELL_TYPE_MAP and EQTLS_TO_PLOT from per-cell-type gene subset TSVs in
# GENE_SUBSET_DIR (built by extract_eqtls_for_genes.py). Set to None to
# fall back to manual CELL_TYPE_MAP / EQTLS_TO_PLOT below.
MARKER_GENE_CSV  = "/home/hjiang55/data_hji7/hjiang/oneK1K/marker_gene.csv"
GENE_SUBSET_DIR  = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/subset"

# --- OUTPUT ---
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/eqtl_visualization"

# --- ADATA COLUMNS ---
CELL_TYPE_COL = "cell_type"
DONOR_COL     = "donor_id"
LATENT_KEY    = "X_scVI"

# --- CELL TYPE NAME MAP ---
# {eqtl_file_stem: adata cell type label}.  Same convention as
# eqtl_displacement.py.  Set a value to None to skip that cell type.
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

# --- WHICH eQTLs TO PLOT ---
# Option A: explicit list of (eqtl_file_stem, GENE_SYMBOL, CHR, POS).
#   POS as int.  CHR as string ("1".."22","X","Y","MT").
#   Leave the list empty to auto-pick the top FDR eQTL per cell type
#   (only cell types with a non-None mapping above will be used).
EQTLS_TO_PLOT = [
    # ("bin", "MS4A1", "11", 60223225),
    # ("nk",  "GNLY",  "2",  85925699),
]

# How many top eQTLs per cell type to auto-pick when EQTLS_TO_PLOT is empty.
TOP_N_AUTO_PER_CELLTYPE = 3

# --- SUB-UMAP SETTINGS (match visualize_celltypes.py) ---
SUB_N_NEIGHBORS    = 15
SUB_UMAP_MIN_DIST  = 0.3

# --- PLOT ---
PANEL_SIZE = 4
DPI = 150

# ============================================================================
# CODE
# ============================================================================

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scanpy as sc
import scipy.sparse as sp

warnings.filterwarnings("ignore")

DATASET_LABELS = list(DATASETS.keys())


def safe(s):
    return str(s).replace("/", "_").replace(" ", "_").replace("\\", "_")


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def load_dosages():
    print(f"Loading dosage parquet: {DOSAGE_PARQUET}", flush=True)
    df = pq.read_table(DOSAGE_PARQUET).to_pandas()
    sample_cols = [c for c in df.columns if c not in ("CHR", "POS", "REF", "ALT")]
    df["CHR"] = df["CHR"].astype(str)
    df["POS"] = df["POS"].astype(int)
    pos_index = {(c, p): i for i, (c, p) in enumerate(zip(df["CHR"], df["POS"]))}
    print(f"  {df.shape[0]:,} SNPs x {len(sample_cols)} donors")
    return df, sample_cols, pos_index


def load_adatas():
    out = {}
    for label, path in DATASETS.items():
        print(f"Loading [{label}]: {path}", flush=True)
        ad = sc.read_h5ad(path)
        for obsm in ("X_umap", LATENT_KEY):
            assert obsm in ad.obsm, f"[{label}] missing obsm['{obsm}']"
        for col in (CELL_TYPE_COL, DONOR_COL):
            assert col in ad.obs.columns, f"[{label}] missing obs['{col}']"
        assert "scvi_corrected" in ad.layers, f"[{label}] missing layer scvi_corrected"
        out[label] = ad
        print(f"  {ad.shape[0]:,} cells")
    return out


def load_eqtl_table(stem, with_celltype=False):
    fpath = os.path.join(EQTL_DIR, f"{stem}_eqtl_table.tsv.gz")
    cols = ["GENE", "GENE_ID", "CHR", "POS", "FDR"]
    if with_celltype:
        cols = ["CELL_TYPE"] + cols
    df = pd.read_csv(fpath, sep="\t", usecols=cols, compression="gzip")
    df["CHR"] = df["CHR"].astype(str)
    df["POS"] = df["POS"].astype(float).astype(int)
    return df


def load_eqtl_subset(stem):
    """Read the per-cell-type subset built by extract_eqtls_for_genes.py."""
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


def load_marker_genes(path):
    """marker_gene.csv has columns: cell_type, gene.
    Return dict: cell_type_label -> set of gene symbols."""
    df = pd.read_csv(path)
    if "gene" not in df.columns:
        raise SystemExit(f"{path} must have a 'gene' column")
    ct_to_genes = {}
    for _, row in df.iterrows():
        ct = str(row["cell_type"]).strip()
        g  = str(row["gene"]).strip()
        ct_to_genes.setdefault(ct, set()).add(g)
    total = sum(len(v) for v in ct_to_genes.values())
    print(f"  marker gene whitelist: {total} symbols across {len(ct_to_genes)} cell types", flush=True)
    return ct_to_genes


def autopopulate_from_marker_mode(pos_index):
    """
    Marker-gene mode. For every eqtl_stem with a subset TSV in GENE_SUBSET_DIR:
      - set CELL_TYPE_MAP[stem] from the eQTL table's own CELL_TYPE column
      - emit one (stem, gene, chr, pos) per gene (top FDR row), restricted to
        genes that are markers for THAT cell type AND SNPs present in the dosage parquet.
    Returns a list of eQTL dicts ready for plotting.
    """
    ct_to_genes = load_marker_genes(MARKER_GENE_CSV)

    eqtls = []
    for stem in CELL_TYPE_MAP:
        sub = load_eqtl_subset(stem)
        if sub is None or sub.empty:
            print(f"  [{stem}] no subset file or empty — skipping")
            continue

        # Auto-derive adata cell-type label from the eQTL table's CELL_TYPE col.
        if CELL_TYPE_MAP[stem] is None:
            ct_vals = sub["CELL_TYPE"].dropna().unique()
            if len(ct_vals) == 0:
                print(f"  [{stem}] no CELL_TYPE values — skipping")
                continue
            CELL_TYPE_MAP[stem] = str(ct_vals[0])
        print(f"  [{stem}] -> '{CELL_TYPE_MAP[stem]}'")

        # Only keep genes that are markers for THIS cell type
        ct_label = CELL_TYPE_MAP[stem]
        marker_genes = ct_to_genes.get(ct_label, set())
        sub = sub[sub["GENE"].isin(marker_genes)]
        if sub.empty:
            continue
        # Keep SNPs that are actually in the (small) dosage parquet
        sub = sub[sub.apply(lambda r: (r["CHR"], int(r["POS"])) in pos_index, axis=1)]
        if sub.empty:
            continue
        # One row per gene (best FDR)
        sub = sub.sort_values("FDR").drop_duplicates("GENE", keep="first")
        for _, r in sub.iterrows():
            eqtls.append({
                "stem": stem, "gene": r["GENE"],
                "chr": r["CHR"], "pos": int(r["POS"]),
                "fdr": float(r["FDR"]),
            })
        print(f"    +{len(sub)} (gene, SNP) pairs")
    return eqtls


# ----------------------------------------------------------------------------
# Sub-UMAP (match visualize_celltypes.build_sub_adata)
# ----------------------------------------------------------------------------

def build_sub(adata, cell_type_label):
    sub = adata[adata.obs[CELL_TYPE_COL].astype(str) == cell_type_label].copy()
    if sub.shape[0] == 0:
        return None
    n_neighbors = min(SUB_N_NEIGHBORS, sub.shape[0] - 1)
    sc.pp.neighbors(sub, use_rep=LATENT_KEY, n_neighbors=n_neighbors)
    sc.tl.umap(sub, min_dist=SUB_UMAP_MIN_DIST)
    return sub


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def get_expr(sub, gene):
    # var_names are Ensembl IDs; try direct lookup first, then via feature_name
    if gene in sub.var_names:
        j = sub.var_names.get_loc(gene)
    elif "feature_name" in sub.var.columns:
        mask = sub.var["feature_name"] == gene
        if not mask.any():
            return None
        j = int(np.where(mask.values)[0][0])
    else:
        return None
    raw = sub.layers["scvi_corrected"][:, j]
    arr = np.asarray(raw.toarray()).ravel() if sp.issparse(raw) else np.asarray(raw).ravel()
    return np.log1p(arr.astype(np.float32))


def cell_dosages(sub, donor_to_dose):
    def to_onek1k(d):
        parts = str(d).split("_")
        return f"OneK1K_{parts[-1]}" if len(parts) >= 2 else d
    mapped = pd.Series(sub.obs[DONOR_COL].astype(str).values).map(
        lambda d: donor_to_dose.get(to_onek1k(d), np.nan)
    )
    return mapped.fillna(-1).astype(np.int8).values


# ----------------------------------------------------------------------------
# Plotting one eQTL: 2 rows (models) x 3 cols (expr, geno, violin)
# ----------------------------------------------------------------------------

GENOTYPE_COLORS = {0: "#1f78b4", 1: "#b2df8a", 2: "#e31a1c", -1: "#dddddd"}
GENOTYPE_LABEL  = {0: "ref/ref", 1: "het", 2: "hom-alt", -1: "missing"}


def plot_eqtl(stem, ct_label, gene, chrom, pos, fdr,
              subs, exprs, doses, out_path):
    """
    subs[label] : sub adata for that model
    exprs[label]: 1D log1p expression vector or None
    doses[label]: 1D int8 dosages
    """
    # Shared vmax across models so the colorscale is comparable
    pooled = []
    for label in DATASET_LABELS:
        if exprs[label] is not None:
            pooled.append(exprs[label])
    if pooled:
        all_e = np.concatenate(pooled)
        vmax = float(np.percentile(all_e, 99)) if all_e.max() > 0 else 1.0
    else:
        vmax = 1.0

    fig, axes = plt.subplots(
        len(DATASET_LABELS), 3,
        figsize=(3 * PANEL_SIZE, len(DATASET_LABELS) * PANEL_SIZE),
        squeeze=False,
    )

    for i, label in enumerate(DATASET_LABELS):
        sub = subs[label]
        umap = sub.obsm["X_umap"]
        expr = exprs[label]
        dvec = doses[label]

        # ----- Panel 1: expression -----
        ax = axes[i, 0]
        if expr is None:
            ax.text(0.5, 0.5, f"{gene} not in var_names",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        else:
            sc_plot = ax.scatter(
                umap[:, 0], umap[:, 1], c=expr, cmap="Reds",
                s=2, alpha=0.8, rasterized=True, vmin=0.0, vmax=vmax,
            )
            cbar = fig.colorbar(sc_plot, ax=ax, shrink=0.7, pad=0.02)
            cbar.set_label("log1p(scvi_corrected)", fontsize=7)
        ax.set_title(f"{gene} expression\n[{label}]", fontsize=9)
        ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
        ax.set_aspect("equal", adjustable="datalim")

        # ----- Panel 2: genotype -----
        ax = axes[i, 1]
        # Draw missing first (background), then ref, het, hom on top
        for code in (-1, 0, 1, 2):
            m = (dvec == code)
            if not m.any():
                continue
            ax.scatter(
                umap[m, 0], umap[m, 1],
                c=GENOTYPE_COLORS[code], s=2,
                alpha=0.4 if code == -1 else 0.85,
                rasterized=True,
                label=f"{GENOTYPE_LABEL[code]} (n={int(m.sum())})",
            )
        ax.set_title(f"Genotype @ {chrom}:{pos}\n[{label}]", fontsize=9)
        ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(markerscale=4, fontsize=6,
                  bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)

        # ----- Panel 3: expression by genotype -----
        ax = axes[i, 2]
        if expr is None:
            ax.text(0.5, 0.5, "no expression", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_axis_off()
        else:
            data, labels, colors = [], [], []
            for code in (0, 1, 2):
                m = (dvec == code)
                if m.sum() < 5:
                    continue
                data.append(expr[m])
                labels.append(f"{GENOTYPE_LABEL[code]}\nn={int(m.sum())}")
                colors.append(GENOTYPE_COLORS[code])
            if data:
                parts = ax.violinplot(data, showmedians=True, widths=0.85)
                for pc, col in zip(parts["bodies"], colors):
                    pc.set_facecolor(col); pc.set_alpha(0.7)
                ax.set_xticks(range(1, len(labels) + 1))
                ax.set_xticklabels(labels, fontsize=7)
            ax.set_ylabel("log1p(scvi_corrected)", fontsize=7)
            ax.set_ylim(0, vmax * 1.1 if vmax > 0 else 1)
        ax.set_title(f"{gene} by genotype\n[{label}]", fontsize=9)

    title = f"{ct_label}  |  {gene}  |  {chrom}:{pos}"
    if not np.isnan(fdr):
        title += f"  |  FDR={fdr:.2g}"
    fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}", flush=True)


# ----------------------------------------------------------------------------
# Selection of eQTLs to plot
# ----------------------------------------------------------------------------

def resolve_eqtls(pos_index):
    """Return a list of dicts: stem, gene, chr, pos, fdr."""
    if MARKER_GENE_CSV and os.path.exists(MARKER_GENE_CSV):
        print(f"\nMarker-gene mode: {MARKER_GENE_CSV}")
        return autopopulate_from_marker_mode(pos_index)

    if EQTLS_TO_PLOT:
        out = []
        for stem, gene, chrom, pos in EQTLS_TO_PLOT:
            chrom = str(chrom); pos = int(pos)
            if (chrom, pos) not in pos_index:
                print(f"  WARN: {stem} {gene} {chrom}:{pos} not in dosage parquet — skipping")
                continue
            out.append({"stem": stem, "gene": gene, "chr": chrom,
                        "pos": pos, "fdr": float("nan")})
        return out

    out = []
    for stem in CELL_TYPE_MAP:
        if CELL_TYPE_MAP[stem] is None:
            continue
        df = load_eqtl_table(stem)
        df = df.sort_values("FDR")
        df = df[df.apply(lambda r: (r["CHR"], int(r["POS"])) in pos_index, axis=1)]
        df = df.head(TOP_N_AUTO_PER_CELLTYPE)
        for _, r in df.iterrows():
            out.append({
                "stem": stem, "gene": r["GENE"],
                "chr": r["CHR"], "pos": int(r["POS"]),
                "fdr": float(r["FDR"]),
            })
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sc.set_figure_params(frameon=False)

    dosage_df, sample_cols, pos_index = load_dosages()
    adatas = load_adatas()

    eqtls = resolve_eqtls(pos_index)
    if not eqtls:
        print("No eQTLs to plot. Either fill EQTLS_TO_PLOT or set entries in CELL_TYPE_MAP.")
        return
    print(f"\nPlotting {len(eqtls)} eQTL(s)")

    # Cache sub-adatas per (cell type label, model) so we only build each
    # sub-UMAP once even if multiple eQTLs target the same cell type.
    sub_cache = {}  # (ct_label, model) -> sub adata

    for e in eqtls:
        stem = e["stem"]
        ct_label = CELL_TYPE_MAP.get(stem)
        if ct_label is None:
            print(f"  [skip] {stem}: not in CELL_TYPE_MAP")
            continue

        print(f"\n[{stem} -> {ct_label}]  {e['gene']}  {e['chr']}:{e['pos']}", flush=True)

        subs = {}
        for label in DATASET_LABELS:
            key = (ct_label, label)
            if key not in sub_cache:
                print(f"  building sub-UMAP [{label}]...", flush=True)
                sub_cache[key] = build_sub(adatas[label], ct_label)
            sub = sub_cache[key]
            if sub is None:
                print(f"  WARN: 0 cells in [{label}] for {ct_label}")
                break
            subs[label] = sub
        if len(subs) != len(DATASET_LABELS):
            continue

        # Genotype lookup for this SNP
        snp_idx = pos_index[(e["chr"], e["pos"])]
        row = dosage_df.iloc[snp_idx]
        donor_to_dose = {s: int(row[s]) for s in sample_cols}

        exprs = {label: get_expr(subs[label], e["gene"]) for label in DATASET_LABELS}
        doses = {label: cell_dosages(subs[label], donor_to_dose) for label in DATASET_LABELS}

        # Quick diagnostic
        for label in DATASET_LABELS:
            d = doses[label]
            n0 = int((d == 0).sum()); n1 = int((d == 1).sum())
            n2 = int((d == 2).sum()); nm = int((d == -1).sum())
            print(f"    [{label}] cells by dosage: ref={n0} het={n1} hom={n2} missing={nm}")

        out_dir = os.path.join(OUTPUT_DIR, safe(stem))
        os.makedirs(out_dir, exist_ok=True)
        fname = f"eqtl_{safe(e['gene'])}_{e['chr']}_{e['pos']}.png"
        plot_eqtl(stem, ct_label, e["gene"], e["chr"], e["pos"], e["fdr"],
                  subs, exprs, doses, os.path.join(out_dir, fname))

    print("\nDone.")


if __name__ == "__main__":
    main()
