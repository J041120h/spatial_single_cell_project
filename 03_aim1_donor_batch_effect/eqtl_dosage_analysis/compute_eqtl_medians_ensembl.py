"""
============================================================================
EQTL MEDIAN COMPUTATION — ENSEMBL ID LOOKUP
============================================================================
Same logic as compute_eqtl_medians.py, but matches genes against adata
using GENE_ID (Ensembl, e.g. ENSG00000...) instead of gene symbol.
This gives far better coverage since adata var_names are Ensembl IDs.

Output: one CSV per cell type + one combined CSV -> OUTPUT_DIR.
============================================================================
"""

# --- DATASETS ---
DATASETS = {
    "no_batch":   "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/adata_processed.h5ad",
    "with_batch": "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output_dornor_as_batch/adata_processed.h5ad",
}

# --- INPUTS ---
FILTERED_EQTL_DIR  = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/filtered_eqtl"
EGENE_SPECIFIC_CSV = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/egene_specific.csv"

# --- OUTPUT ---
OUTPUT_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/eqtl_filtered_ensembl"
OUTPUT_CSV = f"{OUTPUT_DIR}/eqtl_medians_significance.csv"

# --- ADATA COLUMNS ---
CELL_TYPE_COL = "cell_type"
DONOR_COL     = "donor_id"

# --- CELL TYPE MAP: eqtl_stem -> adata cell_type label ---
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
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
import scanpy as sc
from scipy.stats import spearmanr, kruskal, mannwhitneyu, wilcoxon
from scipy.special import ndtr

warnings.filterwarnings("ignore")

DATASET_LABELS = list(DATASETS.keys())
MIN_CELLS = 5


# ----------------------------------------------------------------------------
# Helpers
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


def load_adatas():
    out = {}
    for label, path in DATASETS.items():
        print(f"Loading [{label}]: {path}", flush=True)
        ad = sc.read_h5ad(path)
        assert "scvi_corrected" in ad.layers, f"[{label}] missing layer scvi_corrected"
        out[label] = ad
        print(f"  {ad.shape[0]:,} cells  |  var_names sample: {list(ad.var_names[:3])}",
              flush=True)
    return out


def load_subset(stem):
    path = os.path.join(FILTERED_EQTL_DIR, f"{stem}_egene_specific_subset.tsv.gz")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(
        path, sep="\t", compression="gzip",
        usecols=["GENE", "GENE_ID", "CHR", "POS", "FDR"],
        low_memory=False,
    )
    df["CHR"] = df["CHR"].astype(str)
    df["POS"] = df["POS"].astype(float).astype(int)
    return df


def build_expr_cache(adata, cell_mask, gene_id_to_symbol):
    """
    Extract log1p(scvi_corrected) for all requested genes in one batch slice,
    matched by Ensembl GENE_ID (adata var_names are Ensembl IDs).

    gene_id_to_symbol: dict {ensembl_id -> gene_symbol}

    Returns dict: ensembl_id -> 1D float32 array (n cells in mask).
    IDs not found in adata var_names are omitted.
    """
    found = {gid: adata.var_names.get_loc(gid)
             for gid in gene_id_to_symbol if gid in adata.var_names}

    if not found:
        print(f"    WARNING: none of {len(gene_id_to_symbol)} Ensembl IDs found in var_names",
              flush=True)
        return {}

    col_indices = list(found.values())
    sub = adata.layers["scvi_corrected"][cell_mask, :][:, col_indices]
    if sp.issparse(sub):
        sub = sub.toarray()
    sub = np.log1p(sub.astype(np.float32))  # (n_cells, n_genes)

    return {gid: sub[:, i] for i, gid in enumerate(found)}


def donor_to_onek1k(donor_str):
    parts = str(donor_str).split("_")
    return f"OneK1K_{parts[-1]}" if len(parts) >= 2 else donor_str


def cell_dosages(donor_ids, donor_to_dose):
    return np.array(
        [donor_to_dose.get(donor_to_onek1k(d), -1) for d in donor_ids],
        dtype=np.int8,
    )


def fisher_z_test(rho1, rho2, n1, n2):
    clip = 0.9999
    z1 = np.arctanh(np.clip(rho1, -clip, clip))
    z2 = np.arctanh(np.clip(rho2, -clip, clip))
    se = np.sqrt(1.0 / max(n1 - 3, 1) + 1.0 / max(n2 - 3, 1))
    z  = (z1 - z2) / se
    p  = 2.0 * (1.0 - ndtr(abs(z)))
    return float(z), float(p)


def safe_mwu(a, b):
    if len(a) < MIN_CELLS or len(b) < MIN_CELLS:
        return np.nan, np.nan
    stat, pval = mannwhitneyu(a, b, alternative="two-sided")
    return float(stat), float(pval)


def safe_wilcoxon(a, b):
    if len(a) < MIN_CELLS or len(a) != len(b):
        return np.nan, np.nan
    diff = a - b
    if (diff == 0).all():
        return np.nan, np.nan
    try:
        stat, pval = wilcoxon(a, b, alternative="two-sided")
        return float(stat), float(pval)
    except Exception:
        return np.nan, np.nan


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    dosage_df, sample_cols, pos_index = load_dosages()
    adatas = load_adatas()

    egene = pd.read_csv(EGENE_SPECIFIC_CSV)
    # Build stem -> {gene_id -> gene_symbol} mapping
    stem_to_gene_map = (
        egene.groupby("eqtl_stem")
             .apply(lambda g: dict(zip(g["GENE_ID"], g["GENE"])))
             .to_dict()
    )

    all_results = []

    for stem, ct_label in CELL_TYPE_MAP.items():
        if ct_label is None:
            print(f"[{stem}] skipped (no cell type mapping)", flush=True)
            continue

        gene_id_to_symbol = stem_to_gene_map.get(stem, {})
        if not gene_id_to_symbol:
            print(f"[{stem}] no genes in egene_specific — skipping", flush=True)
            continue

        subset = load_subset(stem)
        if subset is None or subset.empty:
            print(f"[{stem}] no subset file — skipping", flush=True)
            continue

        # Filter to genes in egene_specific and SNPs in parquet
        subset = subset[subset["GENE_ID"].isin(gene_id_to_symbol)].copy()
        subset = subset[subset.apply(
            lambda r: (r["CHR"], int(r["POS"])) in pos_index, axis=1
        )].copy()

        if subset.empty:
            print(f"[{stem}] no overlapping SNPs — skipping", flush=True)
            continue

        unique_gene_ids = subset["GENE_ID"].unique().tolist()
        print(f"\n[{stem} -> {ct_label}]  {len(unique_gene_ids)} genes, "
              f"{len(subset)} (gene, SNP) pairs", flush=True)

        # Build caches once per stem
        cell_masks   = {}
        donor_arrays = {}
        expr_caches  = {}

        for label, ad in adatas.items():
            mask = (ad.obs[CELL_TYPE_COL].astype(str) == ct_label).values
            cell_masks[label]   = mask
            donor_arrays[label] = ad.obs[DONOR_COL].astype(str).values[mask]
            print(f"  [{label}] {int(mask.sum())} cells — building expression cache...",
                  flush=True)
            expr_caches[label] = build_expr_cache(ad, mask, gene_id_to_symbol)
            print(f"    cached {len(expr_caches[label])}/{len(unique_gene_ids)} genes",
                  flush=True)

        stem_results = []

        for _, row in subset.iterrows():
            gene    = row["GENE"]
            gene_id = row["GENE_ID"]
            chrom   = row["CHR"]
            pos     = int(row["POS"])
            fdr     = float(row["FDR"])

            snp_idx       = pos_index[(chrom, pos)]
            donor_to_dose = {s: int(dosage_df.iloc[snp_idx][s]) for s in sample_cols}

            record = {
                "gene": gene, "gene_id": gene_id,
                "stem": stem, "cell_type": ct_label,
                "chr": chrom, "pos": pos, "fdr": fdr,
            }

            expr_by_dose  = {}
            spearman_rhos = {}
            n_cells       = {}

            for label in DATASET_LABELS:
                donors = donor_arrays[label]
                doses  = cell_dosages(donors, donor_to_dose)
                expr   = expr_caches[label].get(gene_id)  # lookup by Ensembl ID

                n_cells[label] = int(cell_masks[label].sum())

                if expr is None:
                    for d in (0, 1, 2):
                        record[f"median_dose{d}_{label}"] = np.nan
                        record[f"n_dose{d}_{label}"]      = 0
                    record[f"spearman_rho_{label}"]  = np.nan
                    record[f"spearman_pval_{label}"] = np.nan
                    record[f"kruskal_stat_{label}"]  = np.nan
                    record[f"kruskal_pval_{label}"]  = np.nan
                    for pair in ("0v1", "0v2", "1v2"):
                        record[f"mwu_stat_{pair}_{label}"] = np.nan
                        record[f"mwu_pval_{pair}_{label}"] = np.nan
                    spearman_rhos[label] = np.nan
                    expr_by_dose[label]  = {}
                    continue

                groups = {}
                for d in (0, 1, 2):
                    m    = doses == d
                    vals = expr[m]
                    record[f"median_dose{d}_{label}"] = float(np.median(vals)) if len(vals) > 0 else np.nan
                    record[f"n_dose{d}_{label}"]      = int(m.sum())
                    if len(vals) >= MIN_CELLS:
                        groups[d] = vals
                expr_by_dose[label] = groups

                valid = doses >= 0
                if valid.sum() >= MIN_CELLS:
                    rho, pval = spearmanr(doses[valid], expr[valid])
                    record[f"spearman_rho_{label}"]  = float(rho)
                    record[f"spearman_pval_{label}"] = float(pval)
                    spearman_rhos[label] = float(rho)
                else:
                    record[f"spearman_rho_{label}"]  = np.nan
                    record[f"spearman_pval_{label}"] = np.nan
                    spearman_rhos[label] = np.nan

                if len(groups) >= 2:
                    stat, kp = kruskal(*groups.values())
                    record[f"kruskal_stat_{label}"] = float(stat)
                    record[f"kruskal_pval_{label}"] = float(kp)
                else:
                    record[f"kruskal_stat_{label}"] = np.nan
                    record[f"kruskal_pval_{label}"] = np.nan

                for d_a, d_b, pair in ((0, 1, "0v1"), (0, 2, "0v2"), (1, 2, "1v2")):
                    st, pv = safe_mwu(groups.get(d_a, np.array([])),
                                      groups.get(d_b, np.array([])))
                    record[f"mwu_stat_{pair}_{label}"] = st
                    record[f"mwu_pval_{pair}_{label}"] = pv

            # Fisher's z (cross-model Spearman comparison)
            rho_no  = spearman_rhos.get("no_batch",   np.nan)
            rho_yes = spearman_rhos.get("with_batch", np.nan)
            if not (np.isnan(rho_no) or np.isnan(rho_yes)):
                fz, fp = fisher_z_test(rho_no, rho_yes,
                                       n_cells["no_batch"], n_cells["with_batch"])
                record["fisher_z"]      = fz
                record["fisher_z_pval"] = fp
            else:
                record["fisher_z"]      = np.nan
                record["fisher_z_pval"] = np.nan

            # Wilcoxon signed-rank per dosage group (paired: same cells, two models)
            for d in (0, 1, 2):
                a = expr_by_dose.get("no_batch",   {}).get(d, np.array([]))
                b = expr_by_dose.get("with_batch", {}).get(d, np.array([]))
                st, pv = safe_wilcoxon(a, b)
                record[f"wilcoxon_stat_dose{d}_novsbatch"] = st
                record[f"wilcoxon_pval_dose{d}_novsbatch"] = pv

            stem_results.append(record)

        stem_df  = pd.DataFrame(stem_results)
        stem_csv = os.path.join(OUTPUT_DIR, f"{stem}_eqtl_medians.csv")
        stem_df.to_csv(stem_csv, index=False)
        print(f"  Saved {len(stem_df)} rows -> {stem_csv}", flush=True)

        all_results.extend(stem_results)

    combined_df = pd.DataFrame(all_results)
    combined_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(combined_df)} total rows -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
