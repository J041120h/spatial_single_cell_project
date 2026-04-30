#!/bin/bash
#SBATCH --partition=a100
#SBATCH --account=hji7_gpu
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --job-name=merged_scvi
#SBATCH --output=/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/merged_gene_set/merged_scvi_%j.out
#SBATCH --error=/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/merged_gene_set/merged_scvi_%j.err

set -euo pipefail

PYTHON=/home/hjiang55/.conda/envs/scVI/bin/python
WORKDIR=/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/merged_gene_set

echo "============================================================"
echo "Job ID:       ${SLURM_JOB_ID:-n/a}"
echo "Node:         $(hostname)"
echo "Start time:   $(date)"
echo "============================================================"

echo ">>> Step 1/2: Preprocessing (eQTL + HVG merged gene set)"
"$PYTHON" "$WORKDIR/preprocess_merged.py"

echo ">>> Step 2/2: scVI analysis"
"$PYTHON" "$WORKDIR/scvi_analysis_merged.py"

echo "============================================================"
echo "End time:     $(date)"
echo "Done."
echo "============================================================"
