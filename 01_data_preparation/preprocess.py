# --- Data Settings ---
DATA_PATH = '/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/oneK1K_pool41_60_female_61_80.h5ad'
SAVE_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/scvi_output"
PREPROCESSED_PATH = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/scvi_output/adata_preprocessed.h5ad"

# --- Cell Subset Settings ---
# Set to a cell type string to subset before preprocessing, or None to use all cells.
# The cell type must match values in adata.obs['cell_type'].
# Example: SUBSET_CELL_TYPE = "natural killer cell"
SUBSET_CELL_TYPE = "natural killer cell"
CELL_TYPE_COLUMN = "cell_type"  # obs column used for subsetting

# --- Gene List Settings ---
# Path to a plain-text file with one gene name per line (matching adata.var_names / feature_name).
# When set, HVG selection is skipped and only these genes are retained.
# Set to None to use normal HVG selection instead.
GENE_LIST_PATH = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/nk_eqtl_genes.txt"

# --- Preprocessing Settings ---
# oneK1K: 1,248,980 cells × 35,528 genes, raw integer counts stored in .X (no layers)
# Batch: donor_id (981 unique donors), sex (2 categories)
# Cell types available: cell_type (29 types), predicted.celltype.l2 (31 types)
MIN_GENE_COUNTS = 3
N_TOP_GENES = 1000       # Increased from 1200 given larger, more diverse dataset
HVG_FLAVOR = "seurat"    # seurat_v3 uses LOESS which fails with 981 batches (numerical instability)
BATCH_KEY = "donor_id"   # 981 unique donors — primary batch variable

# --- Preprocessing Filter Settings ---
# percent.mt is already precomputed in adata.obs; max observed is ~7.8% (data is pre-filtered)
# nCount_RNA: min=660, max=78474 (already filtered upstream)
MIN_CELLS = 10           # Filter genes expressed in fewer than this many cells

# ==============================================================================
# DO NOT MODIFY BELOW THIS LINE (unless you know what you're doing)
# ==============================================================================

import os
import warnings
import time

import scanpy as sc

warnings.filterwarnings("ignore")

COUNTS_LAYER = "counts"  # Layer name where raw counts will be stored


def print_separator(title=None, char="-", length=60):
    if title:
        print(f"\n{char * 10} {title} {char * (length - 12 - len(title))}")
    else:
        print(char * length)


def print_time_elapsed(start_time, task_name):
    elapsed = time.time() - start_time
    print(f"  [TIME] {task_name}: {elapsed:.2f} seconds")


def load_data():
    """Load the oneK1K AnnData object and optionally subset to a specific cell type."""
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
                f"No cells found for cell type '{SUBSET_CELL_TYPE}' in column '{CELL_TYPE_COLUMN}'. "
                f"Available values: {list(adata.obs[CELL_TYPE_COLUMN].unique())}"
            )

    return adata


def load_gene_list(path):
    """
    Read a gene list file and return (gene_symbols, ensembl_ids) as two sets.
    Supports:
      - Two-column TSV with header (GENE  GENE_ID): parses both columns.
      - Single-column (no header): treats all values as gene symbols.
    """
    import csv
    gene_symbols, ensembl_ids = set(), set()
    with open(path, newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        rows = [r for r in reader if any(c.strip() for c in r)]

    # Detect two-column format by checking if second column looks like Ensembl IDs
    if len(rows) > 1 and len(rows[0]) >= 2 and rows[0][1].strip().startswith("ENSG"):
        # No header — first row is data
        data_rows = rows
    elif len(rows) > 1 and len(rows[1]) >= 2 and rows[1][1].strip().startswith("ENSG"):
        # First row is header — skip it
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
        # Single-column: all values are gene symbols
        for row in rows:
            gene_symbols.add(row[0].strip())

    print(f"  Loaded {len(gene_symbols)} gene symbols and {len(ensembl_ids)} Ensembl IDs from: {path}")
    return gene_symbols, ensembl_ids


def preprocess_data(adata):
    """
    Preprocess the oneK1K AnnData object.

    Pipeline:
    1. Filter genes by minimum total counts across all cells.
    2. Optionally filter genes by minimum number of cells (MIN_CELLS).
    3. Store raw integer counts in adata.layers['counts'] (.X contains raw counts).
    4. Normalize per cell to 10,000 counts (CPM-like) then log1p-transform.
    5. Store normalized+log expression in adata.raw for downstream use.
    6a. If GENE_LIST_PATH is set: retain only genes in the list (skip HVG selection).
    6b. Otherwise: select highly variable genes using seurat with donor_id as batch key.

    Notes:
    - .X contains raw integer-like float counts (no prior normalization).
    - percent.mt is precomputed; data is already QC-filtered upstream.
    - donor_id (981 donors) is used as batch key for HVG selection.
    """
    print("Preprocessing data...")

    # Filter by minimum total counts across cells
    sc.pp.filter_genes(adata, min_counts=MIN_GENE_COUNTS)
    print(f"  After min_counts={MIN_GENE_COUNTS} gene filter: {adata.shape[1]} genes")

    # Filter by minimum number of cells expressing the gene
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS)
    print(f"  After min_cells={MIN_CELLS} gene filter: {adata.shape[1]} genes")

    # Store raw counts (X contains integer-like raw counts; no layers existed in original file)
    adata.layers[COUNTS_LAYER] = adata.X.copy()
    print(f"  Stored raw counts in layer '{COUNTS_LAYER}'")

    # Normalize and log-transform
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata  # store normalized+log expression before gene subsetting
    print("  Normalized (CPM 1e4) and log1p-transformed; stored in adata.raw")

    if GENE_LIST_PATH is not None:
        # Subset to genes in the provided list (skip HVG selection)
        gene_symbols, ensembl_ids = load_gene_list(GENE_LIST_PATH)

        # --- DEBUG: show var identifier format ---
        print(f"  [DEBUG] adata.var_names sample (first 5): {list(adata.var_names[:5])}")
        print(f"  [DEBUG] adata.var columns: {list(adata.var.columns)}")
        if "feature_name" in adata.var.columns:
            print(f"  [DEBUG] feature_name sample (first 5): {list(adata.var['feature_name'][:5])}")

        # Try each candidate (column, identifier_set) in order; use first that yields matches
        candidates = [
            ("var_names",    None,            adata.var_names,                          gene_symbols),
            ("var_names",    None,            adata.var_names,                          ensembl_ids),
            ("feature_name", "feature_name",  adata.var.get("feature_name", []),        gene_symbols),
            ("feature_name", "feature_name",  adata.var.get("feature_name", []),        ensembl_ids),
        ]

        keep_mask = None
        matched_desc = None
        for col_label, col_key, values, id_set in candidates:
            if not id_set:
                continue
            import pandas as pd
            mask = pd.Index(values).isin(id_set)
            n = mask.sum()
            print(f"  [DEBUG] Trying {col_label} vs {'symbols' if id_set is gene_symbols else 'Ensembl IDs'}: {n} matches")
            if n > 0:
                keep_mask = mask
                matched_desc = f"'{col_label}' matched against {'gene symbols' if id_set is gene_symbols else 'Ensembl IDs'}"
                matched_ids = id_set
                break

        if keep_mask is None or keep_mask.sum() == 0:
            raise ValueError(
                "No genes from the gene list matched adata. "
                "Check that gene symbols or Ensembl IDs in the file match those in adata.var."
            )

        print(f"  Matched via {matched_desc}")
        missing = matched_ids - set(adata.var_names[keep_mask] if col_key is None else adata.var[col_key][keep_mask])
        if missing:
            print(f"  Warning: {len(missing)} genes in list not found in adata: "
                  f"{sorted(missing)[:10]}{'...' if len(missing) > 10 else ''}")

        adata = adata[:, keep_mask].copy()
        print(f"  Retained {adata.shape[1]} genes from gene list (out of {len(matched_ids)} requested)")
    else:
        # Select highly variable genes using donor_id as batch key
        print(f"  Selecting top {N_TOP_GENES} HVGs (flavor={HVG_FLAVOR}, batch_key={BATCH_KEY})...")
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=N_TOP_GENES,
            subset=True,
            flavor=HVG_FLAVOR,
            batch_key=BATCH_KEY,
        )
        print(f"  After HVG selection: {adata.shape[1]} genes")

    return adata


def main():
    total_start = time.time()

    print("=" * 60)
    print("Preprocessing Pipeline — oneK1K")
    print("=" * 60)

    os.makedirs(SAVE_DIR, exist_ok=True)

    # Determine output path: append cell type and/or gene list tags
    base, ext = os.path.splitext(PREPROCESSED_PATH)
    if SUBSET_CELL_TYPE is not None:
        base = f"{base}_{SUBSET_CELL_TYPE.replace(' ', '_')}"
    if GENE_LIST_PATH is not None:
        gene_list_tag = os.path.splitext(os.path.basename(GENE_LIST_PATH))[0]
        base = f"{base}_{gene_list_tag}"
    save_path = f"{base}{ext}"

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
    print(f"  Saving to: {save_path}")
    print(f"  Shape: {adata.shape}")
    print(f"  Layers: {list(adata.layers.keys())}")
    adata.write_h5ad(save_path)
    size_mb = os.path.getsize(save_path) / (1024 * 1024)
    print(f"  File size: {size_mb:.2f} MB")
    print_time_elapsed(t, "Save")

    print_time_elapsed(total_start, "Total preprocessing")
    print("=" * 60)
    print(f"Preprocessed data saved to: {save_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
