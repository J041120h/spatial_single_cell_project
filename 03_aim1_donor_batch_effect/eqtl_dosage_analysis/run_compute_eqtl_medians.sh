#!/bin/bash
#SBATCH --partition=parallel
#SBATCH --account=hji7
#SBATCH --mem=100G
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --job-name=eqtl_medians
#SBATCH --output=/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/eqtl_umap_%j.out
#SBATCH --error=/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/eqtl_umap_%j.err

/home/hjiang55/.conda/envs/scVI/bin/python \
    /home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output/eqtl_data/plot_significant_eqtls_umap_gradient.py
