#!/bin/bash
#SBATCH --partition=parallel
#SBATCH --account=hji7
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --job-name=scvi2_drivers
#SBATCH --output=/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/scvi2_drivers_%j.out
#SBATCH --error=/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/scvi2_drivers_%j.err

/home/hjiang55/.conda/envs/scVI/bin/python \
    /home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/scvi2_gene_drivers.py
