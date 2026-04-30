#!/bin/bash
#SBATCH --partition=parallel
#SBATCH --account=hji7
#SBATCH --mem=60G
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --job-name=nk_geno_umap
#SBATCH --output=/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/nk_geno_umap_%j.out
#SBATCH --error=/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/nk_geno_umap_%j.err

/home/hjiang55/.conda/envs/scVI/bin/python \
    /home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/plot_nk_genotype_umap.py
