#!/usr/bin/env python3
"""Print all genes in oneK1K.h5ad (Ensembl ID and gene name)."""

import anndata as ad

adata = ad.read_h5ad("/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/adata_preprocessed.h5ad", backed="r")

for ensembl_id, row in adata.var.iterrows():
    print(f"{ensembl_id}\t{row['feature_name']}")
