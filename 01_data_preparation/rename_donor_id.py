import anndata as ad

h5ad_path = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/scvi_output/adata_processed.h5ad"

print(f"Loading: {h5ad_path}")
adata = ad.read_h5ad(h5ad_path)

print("Before transformation (unique donor_id values):")
print(sorted(adata.obs["donor_id"].unique()))

# Transform XXX_YYY -> OneK1K_YYY (use the second number after '_')
adata.obs["donor_id"] = adata.obs["donor_id"].apply(
    lambda x: f"OneK1K_{x.split('_')[1]}"
)

print("\nAfter transformation (unique donor_id values):")
print(sorted(adata.obs["donor_id"].unique()))

print(f"\nOverwriting: {h5ad_path}")
adata.write_h5ad(h5ad_path)
print("Done.")
