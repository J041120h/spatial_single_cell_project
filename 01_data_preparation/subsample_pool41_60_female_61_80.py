import scanpy as sc
import pandas as pd

INPUT_PATH = "/home/hjiang55/data_hji7/hjiang/oneK1K/oneK1K.h5ad"
OUTPUT_PATH = "/home/hjiang55/data_hji7/hjiang/oneK1K/oneK1K_pool41_60_female_61_80.h5ad"

print(f"Loading: {INPUT_PATH}")
adata = sc.read_h5ad(INPUT_PATH)
print(f"Loaded: {adata.n_obs} cells x {adata.n_vars} genes")

# Build sample-level mask: pool 41-60, female, age 61-80
obs = adata.obs.copy()
obs["pool_number"] = obs["pool_number"].astype(int)
obs["age"] = obs["age"].astype(float)

cell_mask = (
    obs["pool_number"].between(41, 60) &
    (obs["sex"] == "female") &
    obs["age"].between(61, 80, inclusive="both")
)

adata_sub = adata[cell_mask].copy()

# Report donor-level summary
sample_meta = (
    obs[cell_mask][["donor_id", "pool_number", "sex", "age", "development_stage"]]
    .drop_duplicates(subset="donor_id")
    .sort_values(["pool_number", "donor_id"])
    .reset_index(drop=True)
)

print(f"\nSubset: {adata_sub.n_obs} cells, {sample_meta['donor_id'].nunique()} donors")
print(f"Pool range: {sample_meta['pool_number'].min()} – {sample_meta['pool_number'].max()}")
print(f"Age range:  {sample_meta['age'].min():.0f} – {sample_meta['age'].max():.0f}")
print(f"Sex: {sample_meta['sex'].unique().tolist()}")
print(f"\nDonors per pool:")
print(sample_meta.groupby("pool_number")["donor_id"].count().to_string())

print(f"\nSaving to: {OUTPUT_PATH}")
adata_sub.write_h5ad(OUTPUT_PATH)
print("Done.")
