# --- Data Settings ---
DATA_PATH = '/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/oneK1K_pool41_60_female_61_80.h5ad'
SAVE_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/merged_gene_set"
PREPROCESSED_PATH = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/merged_gene_set/adata_preprocessed_merged_gene_set.h5ad"

# --- Cell Subset Settings ---
SUBSET_CELL_TYPE = "natural killer cell"
CELL_TYPE_COLUMN = "cell_type"

# --- Gene List Settings ---
# eQTL gene list that must be retained
EQTL_GENE_LIST_PATH = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eqtl_genes_only.txt"

# --- Preprocessing Settings ---
MIN_GENE_COUNTS = 3
TOTAL_N_GENES = 1000      # Final union (eQTL genes + HVG) should equal this number
HVG_FLAVOR = "seurat"
BATCH_KEY = "donor_id"
MIN_CELLS = 10

# ==============================================================================
# DO NOT MODIFY BELOW THIS LINE
# ==============================================================================

import os
import warnings
import time
import csv

import scanpy as sc
import pandas as pd

warnings.filterwarnings("ignore")

COUNTS_LAYER = "counts"


def print_separator(title=None, char="-", length=60):
    if title:
        print(f"\n{char * 10} {title} {char * (length - 12 - len(title))}")
    else:
        print(char * length)


def print_time_elapsed(start_time, task_name):
    elapsed = time.time() - start_time
    print(f"  [TIME] {task_name}: {elapsed:.2f} seconds")


def load_data():
    print(f"Loading data from: {DATA_PATH}")
    adata = sc.read_h5ad(DATA_PATH)
    print(f"  Shape: {adata.shape[0]} cells x {adata.shape[1]} genes")
    print(f"  Layers: {list(adata.layers.keys())}")
    print(f"  obs columns: {list(adata.obs.columns)}")

    if SUBSET_CELL_TYPE is not None:
        n_before = adata.shape[0]
        adata = adata[adata.obs[CELL_TYPE_COLUMN] == SUBSET_CELL_TYPE].copy()
        print(f"  Subset to '{SUBSET_CELL_TYPE}': {n_before} -> {adata.shape[0]} cells")
        if adata.shape[0] == 0:
            raise ValueError(
                f"No cells for '{SUBSET_CELL_TYPE}' in '{CELL_TYPE_COLUMN}'."
            )
    return adata


def load_gene_list(path):
    """Parse a two-column TSV (GENE, GENE_ID) with header, or single-column list."""
    gene_symbols, ensembl_ids = set(), set()
    with open(path, newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        rows = [r for r in reader if any(c.strip() for c in r)]

    if len(rows) > 1 and len(rows[0]) >= 2 and rows[0][1].strip().startswith("ENSG"):
        data_rows = rows
    elif len(rows) > 1 and len(rows[1]) >= 2 and rows[1][1].strip().startswith("ENSG"):
        data_rows = rows[1:]
    else:
        data_rows = None

    if data_rows is not None:
        for row in data_rows:
            if row[0].strip():
                gene_symbols.add(row[0].strip())
            if len(row) >= 2 and row[1].strip():
                ensembl_ids.add(row[1].strip())
    else:
        for row in rows:
            gene_symbols.add(row[0].strip())

    print(f"  Loaded {len(gene_symbols)} gene symbols and {len(ensembl_ids)} Ensembl IDs from: {path}")
    return gene_symbols, ensembl_ids


def match_gene_list_to_adata(adata, gene_symbols, ensembl_ids):
    """Return a boolean mask of genes in adata that match the given identifiers."""
    candidates = [
        ("var_names",    adata.var_names,                     gene_symbols, "gene symbols"),
        ("var_names",    adata.var_names,                     ensembl_ids,  "Ensembl IDs"),
        ("feature_name", adata.var.get("feature_name", []),   gene_symbols, "gene symbols"),
        ("feature_name", adata.var.get("feature_name", []),   ensembl_ids,  "Ensembl IDs"),
    ]
    for col_label, values, id_set, id_type in candidates:
        if not id_set:
            continue
        mask = pd.Index(values).isin(id_set)
        n = int(mask.sum())
        print(f"  [DEBUG] Trying {col_label} vs {id_type}: {n} matches")
        if n > 0:
            return mask, f"'{col_label}' matched against {id_type}"
    return None, None


def preprocess_data(adata):
    """
    Pipeline:
    1. Gene-level filters (min_counts, min_cells).
    2. Store raw counts in layer 'counts'.
    3. Normalize (1e4) + log1p, stash in adata.raw.
    4. Select eQTL genes present in adata (forced retention).
    5. Run HVG selection across the remaining genes, take top (TOTAL_N_GENES - n_eqtl)
       ranked by the HVG score; union = TOTAL_N_GENES genes.
    """
    print("Preprocessing data...")

    sc.pp.filter_genes(adata, min_counts=MIN_GENE_COUNTS)
    print(f"  After min_counts={MIN_GENE_COUNTS} filter: {adata.shape[1]} genes")
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS)
    print(f"  After min_cells={MIN_CELLS} filter: {adata.shape[1]} genes")

    adata.layers[COUNTS_LAYER] = adata.X.copy()
    print(f"  Stored raw counts in layer '{COUNTS_LAYER}'")

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata
    print("  Normalized (1e4) + log1p; stored in adata.raw")

    # ------------------------------------------------------------------
    # Match eQTL gene list against adata
    # ------------------------------------------------------------------
    print_separator("Matching eQTL gene list")
    gene_symbols, ensembl_ids = load_gene_list(EQTL_GENE_LIST_PATH)
    print(f"  [DEBUG] adata.var_names sample: {list(adata.var_names[:5])}")
    print(f"  [DEBUG] adata.var columns: {list(adata.var.columns)}")
    if "feature_name" in adata.var.columns:
        print(f"  [DEBUG] feature_name sample: {list(adata.var['feature_name'][:5])}")

    eqtl_mask, matched_desc = match_gene_list_to_adata(adata, gene_symbols, ensembl_ids)
    if eqtl_mask is None or eqtl_mask.sum() == 0:
        raise ValueError("No eQTL genes matched adata — check identifier format.")
    print(f"  Matched via {matched_desc}")
    n_eqtl = int(eqtl_mask.sum())
    total_in_list = max(len(gene_symbols), len(ensembl_ids))
    print(f"  eQTL genes present in adata: {n_eqtl} / {total_in_list}")

    # ------------------------------------------------------------------
    # Run HVG selection on the FULL (post-filter) adata without subsetting
    # so the ranking is computed over all genes.  Then take the top
    # (TOTAL_N_GENES - n_eqtl) genes that are NOT already in the eQTL set.
    # ------------------------------------------------------------------
    print_separator("Computing HVGs on full post-filter gene set")
    # Request all available genes so we get a full ranking (we filter afterwards).
    n_request = min(adata.shape[1], max(TOTAL_N_GENES * 5, TOTAL_N_GENES))
    print(f"  Requesting top {n_request} HVGs (flavor={HVG_FLAVOR}, batch_key={BATCH_KEY})")
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_request,
        subset=False,
        flavor=HVG_FLAVOR,
        batch_key=BATCH_KEY,
    )

    # Pick the scoring column; seurat flavor populates 'dispersions_norm'
    score_col = None
    for candidate in ("highly_variable_rank", "dispersions_norm", "variances_norm"):
        if candidate in adata.var.columns:
            score_col = candidate
            break
    if score_col is None:
        raise RuntimeError(f"No HVG score column found in adata.var; columns: {list(adata.var.columns)}")
    print(f"  [DEBUG] Ranking HVGs by: {score_col}")

    # Ascending for rank (smaller = more variable), descending for dispersions/variances
    ascending = (score_col == "highly_variable_rank")

    var_df = adata.var.copy()
    var_df["_is_eqtl"] = eqtl_mask
    # Sort all non-eQTL genes by score
    non_eqtl = var_df[~var_df["_is_eqtl"]].copy()
    non_eqtl = non_eqtl.sort_values(score_col, ascending=ascending, na_position="last")

    n_hvg_needed = TOTAL_N_GENES - n_eqtl
    if n_hvg_needed <= 0:
        print(f"  [WARN] eQTL gene count ({n_eqtl}) >= TOTAL_N_GENES ({TOTAL_N_GENES}); using eQTL genes only.")
        top_hvg_names = pd.Index([])
    else:
        top_hvg_names = non_eqtl.head(n_hvg_needed).index
        print(f"  Selected top {len(top_hvg_names)} HVGs from non-eQTL pool")

    eqtl_gene_names = var_df.index[eqtl_mask]
    keep_names = eqtl_gene_names.union(top_hvg_names)
    print(f"  eQTL genes: {len(eqtl_gene_names)}, extra HVGs: {len(top_hvg_names)}, "
          f"union: {len(keep_names)}")

    # Preserve adata.var order
    keep_mask = adata.var_names.isin(keep_names)
    adata = adata[:, keep_mask].copy()

    # Tag source for downstream inspection
    adata.var["eqtl_gene"] = adata.var_names.isin(eqtl_gene_names)
    adata.var["hvg_selected"] = adata.var_names.isin(top_hvg_names)
    print(f"  Final adata shape: {adata.shape}")
    print(f"  [DEBUG] eqtl-only: {int((adata.var['eqtl_gene'] & ~adata.var['hvg_selected']).sum())}")
    print(f"  [DEBUG] hvg-only : {int((~adata.var['eqtl_gene'] & adata.var['hvg_selected']).sum())}")
    print(f"  [DEBUG] both     : {int((adata.var['eqtl_gene'] & adata.var['hvg_selected']).sum())}")

    return adata


def main():
    total_start = time.time()

    print("=" * 60)
    print("Preprocessing Pipeline — oneK1K merged gene set (eQTL + HVG = 1000)")
    print("=" * 60)

    os.makedirs(SAVE_DIR, exist_ok=True)

    print_separator("LOADING DATA")
    t = time.time()
    adata = load_data()
    print_time_elapsed(t, "Data loading")

    print_separator("PREPROCESSING")
    t = time.time()
    adata = preprocess_data(adata)
    print_time_elapsed(t, "Preprocessing")

    print_separator("SAVING PREPROCESSED DATA")
    t = time.time()
    print(f"  Saving to: {PREPROCESSED_PATH}")
    print(f"  Shape: {adata.shape}")
    print(f"  Layers: {list(adata.layers.keys())}")
    adata.write_h5ad(PREPROCESSED_PATH)
    size_mb = os.path.getsize(PREPROCESSED_PATH) / (1024 * 1024)
    print(f"  File size: {size_mb:.2f} MB")
    print_time_elapsed(t, "Save")

    print_time_elapsed(total_start, "Total preprocessing")
    print("=" * 60)
    print(f"Preprocessed data saved to: {PREPROCESSED_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
