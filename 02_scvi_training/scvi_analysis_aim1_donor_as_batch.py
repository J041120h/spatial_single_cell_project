# ----------------------------------------------------------------------------
# RUN: Aim 1 — full oneK1K, donor_id ADDED as a categorical covariate.
# scVI registers (donor_id, pool_number, sex, development_stage).
# Reconstructed from the saved scVI checkpoint:
#     scvi 1.4.2  n_obs=1,248,980  n_vars=3000  layer='counts'
#     batch_key=None
#     cat_covs=['donor_id', 'pool_number', 'sex', 'development_stage']
#     n_hidden=128  n_latent=30  n_layers=2  dropout=0.1  epochs=50
# Input: scvi_output_dornor_as_batch/adata_preprocessed.h5ad
#        (same preprocessing recipe as the no-donor-batch run; produced by
#        preprocess_aim1_full_hvg.py with SAVE_DIR retargeted to this folder.)
# ----------------------------------------------------------------------------

# --- Input Data ---
PREPROCESSED_PATH      = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output_dornor_as_batch/adata_preprocessed.h5ad"
SAVE_DIR               = "/home/hjiang55/data_hji7/hjiang/oneK1K/scvi_output_dornor_as_batch"

COUNTS_LAYER           = "counts"
CATEGORICAL_COVARIATES = ["donor_id", "pool_number", "sex", "development_stage"]
CONTINUOUS_COVARIATES  = []

ACCELERATOR            = "gpu"
DEVICES                = "auto"
STRATEGY               = "auto"

N_HIDDEN               = 128
N_LATENT               = 30
N_LAYERS               = 2
DROPOUT_RATE           = 0.1

TRAIN_SIZE             = 0.8
CHECK_VAL_EVERY_N_EPOCH = 1
MAX_EPOCHS             = 50

N_NEIGHBORS            = 20
UMAP_MIN_DIST          = 0.3
LEIDEN_RESOLUTION      = 0.5

CELL_TYPE_COL          = "cell_type"
FIGURE_SIZE            = (6, 6)

RANDOM_SEED            = 0

import os
import warnings
import time
import argparse

import matplotlib.pyplot as plt
import scanpy as sc
import scvi
import seaborn as sns
import torch
import numpy as np

warnings.filterwarnings("ignore")


def print_separator(title=None, char="-", length=60):
    if title:
        print(f"\n{char * 10} {title} {char * (length - 12 - len(title))}")
    else:
        print(char * length)


def print_time_elapsed(start_time, task_name):
    elapsed = time.time() - start_time
    print(f"  [TIME] {task_name}: {elapsed:.2f} seconds")


def setup_environment():
    scvi.settings.seed = RANDOM_SEED
    print(f"scvi-tools version: {scvi.__version__}")

    if torch.cuda.is_available():
        print(f"GPU available: {torch.cuda.get_device_name(0)}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        print(f"Current GPU memory allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
        print(f"Current GPU memory cached: {torch.cuda.memory_reserved(0) / 1e9:.2f} GB")
    else:
        print("WARNING: No GPU detected. Running on CPU.")

    sc.set_figure_params(figsize=FIGURE_SIZE, frameon=False)
    sns.set_theme()
    torch.set_float32_matmul_precision("high")

    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"Output directory: {SAVE_DIR}")


def load_preprocessed_data():
    """Load the preprocessed AnnData produced by preprocess.py."""
    print(f"Loading preprocessed data from: {PREPROCESSED_PATH}")
    adata = sc.read_h5ad(PREPROCESSED_PATH)
    print(f"  Shape: {adata.shape[0]} cells x {adata.shape[1]} genes")
    print(f"  Layers: {list(adata.layers.keys())}")
    assert COUNTS_LAYER in adata.layers, (
        f"Layer '{COUNTS_LAYER}' not found. Run preprocess.py first."
    )
    return adata


def setup_and_train_model(adata):
    """Set up AnnData, create and train the scVI model."""
    print("Setting up AnnData for scVI...")
    scvi.model.SCVI.setup_anndata(
        adata,
        layer=COUNTS_LAYER,
        categorical_covariate_keys=CATEGORICAL_COVARIATES,
        continuous_covariate_keys=CONTINUOUS_COVARIATES,
    )

    print("Creating scVI model...")
    model = scvi.model.SCVI(
        adata,
        n_hidden=N_HIDDEN,
        n_latent=N_LATENT,
        n_layers=N_LAYERS,
        dropout_rate=DROPOUT_RATE,
    )
    print(model)

    print(f"Training model on {ACCELERATOR}...")
    train_start = time.time()

    train_kwargs = {
        "train_size": TRAIN_SIZE,
        "check_val_every_n_epoch": CHECK_VAL_EVERY_N_EPOCH,
        "accelerator": ACCELERATOR,
        "devices": DEVICES,
        "strategy": STRATEGY,
    }
    if MAX_EPOCHS is not None:
        train_kwargs["max_epochs"] = MAX_EPOCHS

    model.train(**train_kwargs)

    # Post-training diagnostics
    print_separator("POST-TRAINING DIAGNOSTICS", "=")
    print_time_elapsed(train_start, "Total training time")

    hist = model.history
    print_separator("Training History Summary")
    print(f"  [DEBUG] Available history keys: {list(hist.keys())}")
    print(f"  [DEBUG] Number of epochs trained: {len(hist.get('elbo_train', []))}")

    if 'elbo_train' in hist:
        elbo_train = np.array(hist['elbo_train'].values).flatten().astype(float)
        elbo_val = np.array(hist['elbo_validation'].values).flatten().astype(float)
        print(f"  [DEBUG] Initial ELBO (train): {elbo_train[0]:.4f}")
        print(f"  [DEBUG] Final ELBO (train): {elbo_train[-1]:.4f}")
        print(f"  [DEBUG] Initial ELBO (validation): {elbo_val[0]:.4f}")
        print(f"  [DEBUG] Final ELBO (validation): {elbo_val[-1]:.4f}")
        print(f"  [DEBUG] ELBO improvement (train): {elbo_train[-1] - elbo_train[0]:.4f}")
        print(f"  [DEBUG] ELBO improvement (validation): {elbo_val[-1] - elbo_val[0]:.4f}")

    if 'reconstruction_loss_train' in hist:
        recon_train = np.array(hist['reconstruction_loss_train'].values).flatten().astype(float)
        recon_val = np.array(hist['reconstruction_loss_validation'].values).flatten().astype(float)
        print(f"  [DEBUG] Final reconstruction loss (train): {recon_train[-1]:.4f}")
        print(f"  [DEBUG] Final reconstruction loss (validation): {recon_val[-1]:.4f}")

    if 'kl_local_train' in hist:
        kl_train = np.array(hist['kl_local_train'].values).flatten().astype(float)
        kl_val = np.array(hist['kl_local_validation'].values).flatten().astype(float)
        print(f"  [DEBUG] Final KL divergence (train): {kl_train[-1]:.4f}")
        print(f"  [DEBUG] Final KL divergence (validation): {kl_val[-1]:.4f}")

    print_separator("Model State Check")
    print(f"  [DEBUG] Model is trained: {model.is_trained}")
    print(f"  [DEBUG] Model device: {next(model.module.parameters()).device}")

    if torch.cuda.is_available():
        print_separator("GPU Memory After Training")
        print(f"  [DEBUG] GPU memory allocated: {torch.cuda.memory_allocated(0) / 1e9:.3f} GB")
        print(f"  [DEBUG] GPU memory cached: {torch.cuda.memory_reserved(0) / 1e9:.3f} GB")
        print(f"  [DEBUG] Max GPU memory allocated: {torch.cuda.max_memory_allocated(0) / 1e9:.3f} GB")

    print_separator("Convergence Check")
    if 'elbo_train' in hist:
        elbo_train = np.array(hist['elbo_train'].values).flatten().astype(float)
        elbo_val = np.array(hist['elbo_validation'].values).flatten().astype(float)

        if elbo_train[-1] > elbo_train[0]:
            print(f"  [DEBUG] ✓ Training ELBO improved")
        else:
            print(f"  [DEBUG] ⚠ WARNING: Training ELBO did not improve!")

        gap = abs(elbo_train[-1] - elbo_val[-1])
        print(f"  [DEBUG] Train-validation gap: {gap:.4f}")
        if gap > abs(elbo_train[-1]) * 0.1:
            print(f"  [DEBUG] ⚠ WARNING: Large train-val gap, possible overfitting")
        else:
            print(f"  [DEBUG] ✓ Train-validation gap is reasonable")

        if np.any(np.isnan(elbo_train)) or np.any(np.isnan(elbo_val)):
            print(f"  [DEBUG] ✗ ERROR: NaN values detected in loss history!")
        else:
            print(f"  [DEBUG] ✓ No NaN values in loss history")

        last_5_train = elbo_train[-5:] if len(elbo_train) >= 5 else elbo_train
        if len(last_5_train) >= 5:
            improvement = last_5_train[-1] - last_5_train[0]
            print(f"  [DEBUG] ELBO change in last 5 epochs: {improvement:.4f}")
            if abs(improvement) < 0.001 * abs(last_5_train[-1]):
                print(f"  [DEBUG] ℹ Training may have plateaued")

    print_separator("", "=")

    model_dir = os.path.join(SAVE_DIR, "scvi_model")
    print(f"Saving model to: {model_dir}")
    t = time.time()
    model.save(model_dir, overwrite=True)
    print_time_elapsed(t, "Model save")

    return model


def plot_loss_curves(model):
    print_separator("Plotting Loss Curves")
    t = time.time()
    hist = model.history

    def plot_metric(train_key, val_key, title, ylabel, filename):
        if train_key in hist:
            plt.figure(figsize=(6, 4))
            plt.plot(hist[train_key], label="train")
            plt.plot(hist[val_key], label="validation")
            plt.xlabel("Epoch")
            plt.ylabel(ylabel)
            plt.title(title)
            plt.legend()
            plt.tight_layout()
            save_path = os.path.join(SAVE_DIR, filename)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"  [DEBUG] Saved: {filename}")

    plot_metric("elbo_train", "elbo_validation", "ELBO", "ELBO", "loss_elbo.png")
    plot_metric(
        "reconstruction_loss_train",
        "reconstruction_loss_validation",
        "Reconstruction Loss",
        "Negative log likelihood",
        "loss_reconstruction.png",
    )
    plot_metric(
        "kl_local_train",
        "kl_local_validation",
        "KL Divergence",
        "KL(q(z|x)||p(z))",
        "loss_kl.png",
    )
    print_time_elapsed(t, "Loss curve plotting")


def get_latent_representation(model, adata):
    print_separator("Extracting Latent Representation")
    t = time.time()

    SCVI_LATENT_KEY = "X_scVI"
    adata.obsm[SCVI_LATENT_KEY] = model.get_latent_representation()

    latent = adata.obsm[SCVI_LATENT_KEY]
    print(f"  [DEBUG] Latent shape: {latent.shape}")
    print(f"  [DEBUG] Latent dtype: {latent.dtype}")
    print(f"  [DEBUG] Latent min: {latent.min():.4f}")
    print(f"  [DEBUG] Latent max: {latent.max():.4f}")
    print(f"  [DEBUG] Latent mean: {latent.mean():.4f}")
    print(f"  [DEBUG] Latent std: {latent.std():.4f}")

    if np.any(np.isnan(latent)):
        print(f"  [DEBUG] ✗ ERROR: NaN values in latent representation!")
    else:
        print(f"  [DEBUG] ✓ No NaN values in latent representation")

    if np.any(np.isinf(latent)):
        print(f"  [DEBUG] ✗ ERROR: Inf values in latent representation!")
    else:
        print(f"  [DEBUG] ✓ No Inf values in latent representation")

    print_time_elapsed(t, "Latent extraction")
    return SCVI_LATENT_KEY


def store_batch_corrected_expression(model, adata):
    """
    Compute and store scVI batch-corrected (denoised) expression.
    Stored in adata.layers['scvi_corrected'] at normalized scale (library_size=1e4).
    """
    print_separator("Storing Batch-Corrected Expression (scVI)")
    t = time.time()

    LAYER_KEY = "scvi_corrected"
    corrected = model.get_normalized_expression(
        adata=adata,
        transform_batch=None,
        library_size=1e4,
        return_numpy=True,
    )
    corrected = np.asarray(corrected, dtype=np.float32)
    adata.layers[LAYER_KEY] = corrected

    print(f"  [DEBUG] Stored layer: {LAYER_KEY}")
    print(f"  [DEBUG] Corrected shape: {corrected.shape}")
    print(f"  [DEBUG] Corrected dtype: {corrected.dtype}")
    print(f"  [DEBUG] Corrected min/max: {corrected.min():.6f} / {corrected.max():.6f}")
    print(f"  [DEBUG] Corrected mean/std: {corrected.mean():.6f} / {corrected.std():.6f}")

    if np.any(np.isnan(corrected)):
        print("  [DEBUG] ✗ ERROR: NaN values detected in corrected expression!")
    else:
        print("  [DEBUG] ✓ No NaNs in corrected expression")

    if np.any(np.isinf(corrected)):
        print("  [DEBUG] ✗ ERROR: Inf values detected in corrected expression!")
    else:
        print("  [DEBUG] ✓ No Infs in corrected expression")

    print_time_elapsed(t, "Corrected expression computation + store")
    return LAYER_KEY


def run_umap_and_clustering(adata, scvi_latent_key):
    print_separator("Running UMAP and Leiden Clustering")

    print(f"  [DEBUG] Computing neighbors using {scvi_latent_key}...")
    t = time.time()
    sc.pp.neighbors(adata, use_rep=scvi_latent_key, n_neighbors=N_NEIGHBORS)
    print_time_elapsed(t, "Neighbors computation")
    print(f"  [DEBUG] Neighbors computed with n_neighbors={adata.uns['neighbors']['params']['n_neighbors']}")

    print(f"  [DEBUG] Running UMAP with min_dist={UMAP_MIN_DIST}...")
    t = time.time()
    sc.tl.umap(adata, min_dist=UMAP_MIN_DIST)
    print_time_elapsed(t, "UMAP computation")
    print(f"  [DEBUG] UMAP embedding shape: {adata.obsm['X_umap'].shape}")

    print(f"  [DEBUG] Running Leiden clustering with resolution={LEIDEN_RESOLUTION}...")
    t = time.time()
    SCVI_CLUSTERS_KEY = "leiden_scVI"
    sc.tl.leiden(adata, key_added=SCVI_CLUSTERS_KEY, resolution=LEIDEN_RESOLUTION)
    print_time_elapsed(t, "Leiden clustering")

    n_clusters = adata.obs[SCVI_CLUSTERS_KEY].nunique()
    print(f"  [DEBUG] Found {n_clusters} clusters")
    cluster_counts = adata.obs[SCVI_CLUSTERS_KEY].value_counts().sort_index()
    for cluster_id, count in cluster_counts.items():
        pct = 100 * count / len(adata)
        print(f"         Cluster {cluster_id}: {count} cells ({pct:.1f}%)")

    return SCVI_CLUSTERS_KEY


def plot_umap_results(adata, clusters_key):
    print_separator("Generating UMAP Plots")
    t = time.time()

    sc.pl.umap(adata, color=[clusters_key], frameon=False, show=False)
    plt.savefig(os.path.join(SAVE_DIR, "umap_leiden_clusters.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [DEBUG] Saved: umap_leiden_clusters.png")

    if CELL_TYPE_COL is not None and CELL_TYPE_COL in adata.obs.columns:
        n_cell_types = adata.obs[CELL_TYPE_COL].nunique()
        print(f"  [DEBUG] Plotting cell types ({CELL_TYPE_COL}): {n_cell_types} types")
        sc.pl.umap(adata, color=[CELL_TYPE_COL], frameon=False, show=False)
        plt.savefig(os.path.join(SAVE_DIR, "umap_cell_type.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [DEBUG] Saved: umap_cell_type.png")
    else:
        print(f"  [DEBUG] Cell type column '{CELL_TYPE_COL}' not found, skipping")

    plot_covariates = [c for c in (CATEGORICAL_COVARIATES or []) if c in adata.obs.columns]
    if plot_covariates:
        print(f"  [DEBUG] Plotting covariates: {plot_covariates}")
        for covariate in plot_covariates:
            sc.pl.umap(adata, color=[covariate], frameon=False, show=False)
            filename = f"umap_{covariate}.png"
            plt.savefig(os.path.join(SAVE_DIR, filename), dpi=150, bbox_inches="tight")
            plt.close()
            print(f"  [DEBUG] Saved: {filename}")

    print_time_elapsed(t, "UMAP plotting")


def save_results(adata):
    print_separator("Saving Results")
    t = time.time()
    output_path = os.path.join(SAVE_DIR, "adata_processed.h5ad")
    print(f"  [DEBUG] Saving to: {output_path}")
    print(f"  [DEBUG] Shape: {adata.shape}")
    print(f"  [DEBUG] Layers: {list(adata.layers.keys())}")
    print(f"  [DEBUG] obsm keys: {list(adata.obsm.keys())}")
    adata.write_h5ad(output_path)
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  [DEBUG] File size: {size_mb:.2f} MB")
    print_time_elapsed(t, "AnnData save")


def print_final_summary(adata, clusters_key, total_time):
    print_separator("FINAL SUMMARY", "=")
    print(f"  Total cells: {adata.shape[0]}")
    print(f"  Total genes (HVG): {adata.shape[1]}")
    print(f"  Number of clusters: {adata.obs[clusters_key].nunique()}")
    print(f"  Latent dimensions: {adata.obsm['X_scVI'].shape[1]}")
    print(f"  Total runtime: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"  Output directory: {SAVE_DIR}")
    print_separator("", "=")


def parse_args():
    parser = argparse.ArgumentParser(description="scVI Analysis Pipeline")
    parser.add_argument(
        "--cell-type-col",
        type=str,
        default="cell_type",
        help="Column name in adata.obs for the cell-type UMAP plot (default: cell_type). "
             "Set to 'None' to disable.",
    )
    return parser.parse_args()


def main():
    global CELL_TYPE_COL

    args = parse_args()
    CELL_TYPE_COL = None if args.cell_type_col == "None" else args.cell_type_col

    total_start = time.time()

    print("=" * 60)
    print("scVI Analysis Pipeline")
    print("=" * 60)
    print(f"[CONFIG] CELL_TYPE_COL = {CELL_TYPE_COL}")

    setup_environment()

    print_separator("LOADING PREPROCESSED DATA")
    t = time.time()
    adata = load_preprocessed_data()
    print_time_elapsed(t, "Data loading")

    print_separator("MODEL TRAINING")
    model = setup_and_train_model(adata)

    plot_loss_curves(model)

    scvi_latent_key = get_latent_representation(model, adata)
    store_batch_corrected_expression(model, adata)

    clusters_key = run_umap_and_clustering(adata, scvi_latent_key)
    plot_umap_results(adata, clusters_key)

    save_results(adata)

    total_time = time.time() - total_start
    print_final_summary(adata, clusters_key, total_time)

    print("Analysis complete!")
    print(f"Outputs saved to: {SAVE_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
