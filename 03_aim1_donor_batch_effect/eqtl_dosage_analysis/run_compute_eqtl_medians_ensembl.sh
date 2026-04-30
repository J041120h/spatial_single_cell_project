#!/bin/bash
#SBATCH --partition=parallel
#SBATCH --account=hji7
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --job-name=eqtl_ensembl
#SBATCH --output=/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/eqtl_ensembl_%j.out
#SBATCH --error=/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/eqtl_ensembl_%j.err

echo "=== Step 1: Computing eQTL medians (Ensembl) ===" && \
/home/hjiang55/.conda/envs/scVI/bin/python \
    /home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/compute_eqtl_medians_ensembl.py && \
echo "=== Step 2: Plotting significant eQTLs ===" && \
/home/hjiang55/.conda/envs/scVI/bin/python \
    /home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/plot_significant_eqtls.py && \
echo "=== All done ==="
