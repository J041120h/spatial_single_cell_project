# Assessing scVI Sensitivity to eQTLs — oneK1K Code

This folder is a curated copy (not move) of every script used in the project
"Assessing and Evaluating scVI Sensitivity to eQTLs" on the oneK1K dataset
(981 donors with matched single-cell expression and genotypes).

The project asks two questions:

- **Aim 1** — Does scVI preserve or remove eQTL-driven expression variation
  under different batch-correction strategies? Specifically: what changes
  when `donor_id` is passed in as a batch key vs. left out?
- **Aim 2** — Does the gene-selection strategy (standard HVGs vs. an eQTL-gene
  panel) change the latent-space structure and cell-type clustering?

A separate `sanity_check/` block (added after the presentation) probes the
batch-design choices that motivate Aim 1.

The folders are numbered in the order the pipeline runs.

---

## 01_data_preparation

Builds the AnnData inputs that every downstream script consumes.

The original project used a single `preprocess.py` that was edited in place
between runs, so only the last config survived. The four `preprocess_*.py`
files here are reconstructions — one per scVI run that exists on disk —
recovered from the saved `scvi_model/model.pt` checkpoints
(`registry_["setup_args"]` and `field_registries["X"]["state_registry"]`).
The script bodies (load → filter → normalize → log1p → HVG/gene-list select →
write) are byte-identical across variants; only the config block at the top
differs.

| File | Function |
| --- | --- |
| `subsample_pool41_60_female_61_80.py` | Carves the Aim-2 cohort out of the full oneK1K: pool 41–60, female, age 61–80. Writes `oneK1K_pool41_60_female_61_80.h5ad`. Locking sex/age/pool keeps batch effects out of the Aim-2 analysis. |
| `rename_donor_id.py` | Normalizes `donor_id` strings (`XXX_YYY` → `OneK1K_YYY`) so they match the genotype dosage table. Run once on the Aim-2 subset's processed AnnData. |
| `print_genes.py` | Dumps every (Ensembl ID, gene symbol) pair from the preprocessed AnnData — used to assemble the eQTL gene lists. |
| `preprocess_aim1_full_hvg.py` | Aim 1: full oneK1K (1,248,980 cells), all cell types, **3000 HVGs** (Seurat, batch-aware on `donor_id`). Output → `scvi_output/adata_preprocessed.h5ad`. Same recipe was rerun targeting `scvi_output_dornor_as_batch/` for the donor-as-batch scVI run. |
| `preprocess_aim2_subsample_hvg.py` | Aim 2 exploratory: 79,095-cell subsample, no NK filter, **3000 HVGs**. Output → `subsample_aim_2/scvi_output/adata_preprocessed.h5ad`. The bridge run between Aim 1 and the final NK-only Aim-2 runs. |
| `preprocess_aim2_nk_hvg.py` | Aim 2 NK "subset" model: NK cells only (9,953), **1000 HVGs**, standard selection. Output → `subsample_aim_2/subset/adata_preprocessed_natural_killer_cell.h5ad`. |
| `preprocess_aim2_nk_eqtl.py` | Aim 2 NK eQTL model: NK cells only, restricted to the **116-gene NK eQTL panel** from `nk_eqtl_genes.txt`. Output → `subsample_aim_2/eQTL/adata_preprocessed_natural_killer_cell_nk_eqtl_genes.h5ad`. This block is the verbatim final state of the in-place `preprocess.py`. |

A fifth NK preprocessing variant — the **HVG ∪ eQTL union** — has its own
preserved file at [04_aim2_eqtl_gene_selection/merged_hvg_eqtl/preprocess_merged.py](04_aim2_eqtl_gene_selection/merged_hvg_eqtl/preprocess_merged.py).

---

## 02_scvi_training

The scVI VAE training and post-training UMAP/Leiden plots. Same in-place-edit
problem as `preprocess.py`: a single `scvi_analysis.py` was reconfigured per
run. The five `scvi_analysis_*.py` files are reconstructions — bodies
byte-identical to the surviving template, config blocks recovered from the
scVI checkpoints (scvi-tools 1.4.2 stored `setup_args` + `init_params_` in
each `model.pt`, so the categorical covariates and architecture are exact).

| File | Function |
| --- | --- |
| `plot_umap_covariates.py` | Reusable UMAP plotter — colors any covariate from `adata.obs` (cell type, donor, pool, sex, dev stage, Leiden, etc.) with legends rendered in a separate axes panel. |
| `scvi_analysis_aim1_no_donor_batch.py` | Aim 1, no donor batch. `cat_covs=[pool_number, sex, development_stage]`, `n_hidden=128 / n_latent=30 / n_layers=2`, 50 epochs. Reads `scvi_output/adata_preprocessed.h5ad` (3000-HVG). |
| `scvi_analysis_aim1_donor_as_batch.py` | Aim 1, donor as batch. Adds `donor_id` to the categorical covariates: `cat_covs=[donor_id, pool_number, sex, development_stage]`. Same architecture (128/30/2). Reads `scvi_output_dornor_as_batch/adata_preprocessed.h5ad`. The pair-comparison driving every Aim-1 figure in the talk. |
| `scvi_analysis_aim2_subsample.py` | Aim 2 exploratory. 79k-cell subsample, no covariates, larger 128/30/2 architecture (carryover from Aim 1). Output → `subsample_aim_2/scvi_output/`. |
| `scvi_analysis_aim2_nk_hvg.py` | Aim 2 NK "subset" model. No covariates, smaller 64/2/1 architecture (chosen for the smaller cohort). Reads the 1000-HVG preprocessed AnnData. Output → `subsample_aim_2/subset/scvi_output/`. The HVG arm of Aim-2's headline comparison. |
| `scvi_analysis_aim2_nk_eqtl.py` | Aim 2 NK "eQTL" model. Same 64/2/1 architecture as the HVG arm; reads the 116-gene preprocessed AnnData. Output → `subsample_aim_2/eQTL/scvi_output/`. The eQTL-panel arm — produces the two-cluster scVI-2 split that LY6E drives. |

A sixth NK scVI run — the **merged-set** ablation — has its own preserved
file at [04_aim2_eqtl_gene_selection/merged_hvg_eqtl/scvi_analysis_merged.py](04_aim2_eqtl_gene_selection/merged_hvg_eqtl/scvi_analysis_merged.py).

### Run-config summary

| variant | input cells | input genes | cat_covs | n_hidden / n_latent / n_layers | output dir |
| --- | ---: | ---: | --- | --- | --- |
| `aim1_no_donor_batch`   | 1,248,980 | 3000 HVG  | `[pool, sex, dev_stage]`            | 128 / 30 / 2 | `scvi_output/` |
| `aim1_donor_as_batch`   | 1,248,980 | 3000 HVG  | `[donor_id, pool, sex, dev_stage]`  | 128 / 30 / 2 | `scvi_output_dornor_as_batch/` |
| `aim2_subsample`        |    79,095 | 3000 HVG  | `None`                              | 128 / 30 / 2 | `subsample_aim_2/scvi_output/` |
| `aim2_nk_hvg`           |     9,953 | 1000 HVG  | `None`                              |  64 / 2 / 1  | `subsample_aim_2/subset/scvi_output/` |
| `aim2_nk_eqtl`          |     9,953 |  116 list | `None`                              |  64 / 2 / 1  | `subsample_aim_2/eQTL/scvi_output/` |
| `aim2_nk_merged` (under 04/) |  9,953 | 1000 union | `None`                          |  64 / 2 / 1  | `subsample_aim_2/merged_gene_set/scvi_output/` |

All runs: `scvi-tools 1.4.2`, `layer="counts"`, `batch_key=None`, 50 epochs,
`dropout=0.1`. The "donor as batch" treatment is implemented as adding
`donor_id` to `categorical_covariate_keys`, not via `batch_key=`. Filters
inherited from the `preprocess` body: `min_counts=3`, `min_cells=10`, library
normalized to 1e4 then `log1p`, raw counts kept in the `counts` layer.

---

## 03_aim1_donor_batch_effect

Aim 1 — full dataset (all cell types, 2000 HVGs), with two scVI runs:
"No donor batch" vs. "Donor as batch". Every script in this folder consumes
**both** trained models and produces side-by-side comparisons.

| File | Function |
| --- | --- |
| `visualize_celltypes.py` | Per-cell-type sub-UMAPs comparing the two runs — global highlight, Leiden clusters, covariate panels, and per-gene scVI-corrected expression. The figure underlying the "cell types are still well-clustered with or without donor batch" claim. |

### `eqtl_dosage_analysis/` — the dosage-vs-expression evidence

Quantifies whether the eQTL signal survives donor batching, both in the
embedding (where dosage cells sit) and in the corrected expression
(distribution shape per dosage group).

| File | Function |
| --- | --- |
| `compute_eqtl_medians.py` | For each (gene, SNP) eQTL within its specific cell type, computes per-dosage medians of `log1p(scvi_corrected)` for both models, plus Kruskal–Wallis, Spearman, Mann–Whitney pairwise, Wilcoxon paired (no-batch vs. with-batch on the same cells), and Fisher's z on Spearman ρ. Gene matched by symbol. |
| `compute_eqtl_medians_ensembl.py` | Same logic, but matches by Ensembl ID — much higher coverage since `var_names` are Ensembl IDs. This is the file the downstream plots actually consume. |
| `compute_distribution_stats.py` | Richer per-dosage distribution summary (mean, std, IQR, %zero, n) plus cross-model Cohen's d and within-model dosage separation. Feeds the "SCVI subtly redistributes the heterozygous mode" observations in the talk. |
| `pseudobulk_eqtl_correlation.py` | Donor-level pseudobulk regression of expression on dosage for each eQTL, comparing β and R² between the two models — direct test of "does donor batching shrink the bulk eQTL effect?" |
| `plot_significant_eqtls.py` | Side-by-side violin (no-batch vs. donor-as-batch) of `log1p(scvi_corrected)` by dosage for every significant eQTL (Kruskal–Wallis filtered, best SNP per gene). |
| `plot_significant_eqtls_umap.py` | Sub-UMAP per cell type for each significant eQTL, colored by dosage 0/1/2 — the "where do dosage cells sit in the embedding" plots. |
| `plot_significant_eqtls_umap_gradient.py` | Same selection, but each dosage panel is colored by 2D KDE density so you can see whether the dosage cloud has actually shifted (this is the "SNX25 dosage-2 shift" panel-style figure in the talk). |
| `visualze_eqtl_genes.py` | Composite per-eQTL figure: 2 rows × 3 cols (model × {expression, genotype, violin}). One PNG per chosen eQTL. |
| `run_*.sh` | Sbatch / shell drivers for the long-running compute steps above. |

---

## 04_aim2_eqtl_gene_selection

Aim 2 — NK-cell subset only. Two scVI runs are compared:
the **subset model** (standard HVGs) and the **eQTL model** (the published
NK eQTL gene panel from `nk_eqtl_genes.txt`). The presentation's two-cluster
plot and the LY6E discovery come from this folder.

The actual scVI training reuses `02_scvi_training/scvi_analysis.py`; only
the gene list (and the merged-set preprocessing) is specific to Aim 2.

### `eqtl_genes_only/` — eQTL-panel scVI run on NK cells

| File | Function |
| --- | --- |
| `plot_nk_genotype_umap.py` | UMAP of the NK eQTL model colored by donor genotype per (gene, SNP), with per-eQTL stats (χ² of dosage × kmeans2-cluster, Kruskal–Wallis on UMAP coords, Spearman per-donor) plus a multi-eQTL L1 logistic regression predicting cluster from all NK eQTL dosages. The headline "two clusters are not just batch" plot. |
| `scvi2_gene_drivers.py` | Ranks every gene by Spearman correlation with the scVI-2 axis and Wilcoxon DE between the two k-means clusters; outputs the driver table, |r| bar chart, top-6 violins, and a driver-coexpression heatmap. This is what surfaces LY6E. |
| `plot_gene_scvi2_scatter.py` | Per-cell scatter of expression vs. scVI-2 with OLS fit, Pearson and Spearman annotations — the LY6E-specific scatter shown in the talk. |
| `plot_gene_on_scvi.py` | Color the scVI embedding by raw log-normalized expression of a gene. Used both for the eQTL-panel and HVG-panel models, side by side. Driving the "LY6E is segregated; HVG eQTL genes are not" comparison. |
| `plot_ly6e_density_gradient.py` | LY6E-specific KDE density panels (one per dosage 0/1/2) on both the eQTL-panel and the HVG-panel scVI embeddings. The high-resolution version of the LY6E figure. |
| `run_*.sh` | Shell drivers for the longer scripts above. |

### `merged_hvg_eqtl/` — merged-gene-set follow-up

| File | Function |
| --- | --- |
| `preprocess_merged.py` | NK subset preprocessing where the gene set is the **union** of the eQTL panel and HVGs, capped at 1000 genes total. Tests whether forcing eQTL genes into a normal HVG run reproduces the Aim-2 split. |
| `scvi_analysis_merged.py` | scVI training on that merged set (same recipe as `scvi_analysis.py`, separate output directory). |
| `run_merged_pipeline.sh` | One-shot driver for preprocess → train → plot. |

---

## 05_sanity_check

Added after the presentation. Checks that the batch design we feed scVI
actually has the structural property we assumed — namely that the batch
keys do **not** uniquely identify donors.

| File | Function |
| --- | --- |
| `donor_batch_distribution.py` | Loads only `.obs`, decides whether each donor maps to a single pool, then tabulates samples per (sex × dev_stage × pool) combination and saves the distribution plots/CSVs in `sanity_check/`. Quantifies how close (sex, dev_stage, pool) is to being a unique donor key. |
| `batch_resolution_sweep.py` | Sweeps `development_stage` binning (per-year, 5y, 10y, 15y, 20y, drop, no-batch), retrains scVI for each, and reports batch-mixing silhouettes (combo / pool / dev_bin), donor preservation (donor ASW), cell-type ARI/NMI, and eQTL-signal retention metrics — so we can pick the coarsest binning that still removes batch without regressing out donor biology. Directly addresses the "why not just use 20×20×… combinations instead of donor_id?" Q&A from the talk. |

---

## Pipeline at a glance

```
01_data_preparation  ──► 02_scvi_training  ──► 03_aim1_donor_batch_effect/
       │                                          (full data, donor-batch vs not)
       │
       └──► 02_scvi_training (NK subset, two gene panels)
                           ──► 04_aim2_eqtl_gene_selection/
                                          (HVG vs eQTL-panel; LY6E)

05_sanity_check         ──► batch-design diagnostics on the raw oneK1K
```

All scripts use absolute paths under `/home/hjiang55/data_hji7/hjiang/oneK1K/`
to reach the original `.h5ad` and CSV inputs — the originals are intentionally
left in place. This `code/` folder is documentation of *which scripts produced
what*, not a self-contained re-run target.
