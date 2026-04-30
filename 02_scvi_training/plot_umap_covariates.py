"""
UMAP plotting script for single-cell data.
Easily configurable to plot any covariates from adata.obs or adata.var.

Legends are rendered in a separate panel (axes) next to the main UMAP,
within the same figure, instead of being placed on/adjacent to the plot.
"""
import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize, to_hex
from matplotlib.cm import ScalarMappable
import scanpy as sc
from pandas.api.types import is_numeric_dtype, is_categorical_dtype

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================
ADATA_PATH = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL/scvi_output/adata_processed.h5ad"
SAVE_DIR = "/home/hjiang55/data_hji7/hjiang/oneK1K/subsample_aim_2/eQTL"

# Add ANY covariates you want to plot here.
# Can be columns in adata.obs (categorical or continuous) OR gene names in adata.var.
# Each entry can be either:
#   - a string: "column_name"  (uses default plot settings)
#   - a dict:   {"name": "column_name", "cmap": "viridis", "legend_fontsize": 6, ...}
#               (any kwargs accepted by sc.pl.umap EXCEPT legend_loc — legend
#                placement is handled by this script in a separate panel.)
COVARIATES_TO_PLOT = [
    "leiden_scVI",
    {"name": "cell_type", "legend_fontsize": 6},
    "donor_id",
    "pool_number",
    "sex",
    "development_stage",
    # {"name": "n_genes_by_counts", "cmap": "viridis"},
    # {"name": "pct_counts_mt", "cmap": "Reds"},
    # "CD3D",
    # {"name": "total_counts", "vmax": "p99"},
]

FIGURE_SIZE = (6, 6)          # size of the UMAP panel (inches)
LEGEND_PANEL_WIDTH = 3.0      # width of the legend panel (inches)
DPI = 150
FILENAME_PREFIX = "umap_"

# Max categories to list explicitly in a categorical legend before switching
# to a compact multi-column layout. Useful for high-cardinality covariates
# like donor_id.
CATEGORICAL_MAX_SINGLE_COL = 30
LEGEND_FONTSIZE_DEFAULT = 8

# ============================================================


def resolve_covariate(cov):
    """Normalize a covariate entry into (name, kwargs) tuple."""
    if isinstance(cov, str):
        return cov, {}
    if isinstance(cov, dict):
        cov = dict(cov)  # don't mutate caller
        name = cov.pop("name", None)
        if name is None:
            raise ValueError(f"Dict covariate entry missing 'name' key: {cov}")
        # legend_loc is handled externally; drop it if the user set it
        cov.pop("legend_loc", None)
        return name, cov
    raise TypeError(
        f"Covariate entries must be str or dict, got {type(cov).__name__}: {cov}"
    )


def is_plottable(adata, name):
    """Check if `name` can be plotted (exists in obs or var_names)."""
    return name in adata.obs.columns or name in adata.var_names


def _get_values(adata, name):
    """Return the values array used for coloring."""
    if name in adata.obs.columns:
        return adata.obs[name]
    # gene
    idx = adata.var_names.get_loc(name)
    X = adata.X
    col = X[:, idx]
    # densify if sparse
    if hasattr(col, "toarray"):
        col = col.toarray().ravel()
    else:
        col = np.asarray(col).ravel()
    return col


def _is_categorical(values):
    """Decide whether values should be treated as categorical."""
    if is_categorical_dtype(values):
        return True
    if hasattr(values, "dtype") and values.dtype == object:
        return True
    if is_numeric_dtype(values):
        return False
    return True


def _build_categorical_legend(ax_legend, adata, name, kwargs):
    """Draw a categorical legend in the given axes."""
    ax_legend.axis("off")

    # Ensure categorical so scanpy assigns a palette consistently
    if name in adata.obs.columns and not is_categorical_dtype(adata.obs[name]):
        adata.obs[name] = adata.obs[name].astype("category")

    categories = list(adata.obs[name].cat.categories) \
        if name in adata.obs.columns else []

    # scanpy stores the palette under f"{name}_colors" after plotting
    colors_key = f"{name}_colors"
    colors = adata.uns.get(colors_key, None)
    if colors is None or len(colors) != len(categories):
        # Fallback palette
        cmap = plt.get_cmap("tab20")
        colors = [to_hex(cmap(i % cmap.N)) for i in range(len(categories))]

    handles = [
        Line2D(
            [0], [0],
            marker="o", linestyle="",
            markerfacecolor=c, markeredgecolor="none",
            markersize=8, label=str(cat),
        )
        for cat, c in zip(categories, colors)
    ]

    fontsize = kwargs.get("legend_fontsize", LEGEND_FONTSIZE_DEFAULT)
    ncol = 1 if len(categories) <= CATEGORICAL_MAX_SINGLE_COL else 2
    if len(categories) > 60:
        ncol = 3

    ax_legend.legend(
        handles=handles,
        title=name,
        loc="center left",
        frameon=False,
        fontsize=fontsize,
        title_fontsize=fontsize + 1,
        ncol=ncol,
        borderaxespad=0.0,
        handletextpad=0.5,
        labelspacing=0.4,
        columnspacing=1.0,
    )


def _build_continuous_legend(ax_legend, adata, name, kwargs):
    """Draw a continuous colorbar in the given axes."""
    ax_legend.axis("off")

    values = _get_values(adata, name)
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return

    # Respect vmin/vmax if provided (support "pNN" percentile strings)
    def _resolve_lim(v, default):
        if v is None:
            return default
        if isinstance(v, str) and v.startswith("p"):
            return float(np.percentile(finite, float(v[1:])))
        return float(v)

    vmin = _resolve_lim(kwargs.get("vmin"), float(finite.min()))
    vmax = _resolve_lim(kwargs.get("vmax"), float(finite.max()))
    cmap_name = kwargs.get("cmap", "viridis")

    norm = Normalize(vmin=vmin, vmax=vmax)
    sm = ScalarMappable(norm=norm, cmap=cmap_name)
    sm.set_array([])

    # Inset a slim vertical colorbar inside the legend panel
    # [left, bottom, width, height] in axes fraction
    cax = ax_legend.inset_axes([0.15, 0.15, 0.12, 0.7])
    cbar = plt.colorbar(sm, cax=cax)
    fontsize = kwargs.get("legend_fontsize", LEGEND_FONTSIZE_DEFAULT)
    cbar.ax.tick_params(labelsize=fontsize)
    cbar.outline.set_visible(False)
    cax.set_title(name, fontsize=fontsize + 1, loc="left", pad=8)


def plot_umap_with_side_legend(adata, name, kwargs, save_dir, dpi):
    """
    Plot UMAP in left panel and legend in right panel of the same figure.
    Saves to disk and returns the output path.
    """
    total_width = FIGURE_SIZE[0] + LEGEND_PANEL_WIDTH
    fig = plt.figure(figsize=(total_width, FIGURE_SIZE[1]))

    width_ratios = [FIGURE_SIZE[0], LEGEND_PANEL_WIDTH]
    gs = fig.add_gridspec(
        nrows=1, ncols=2,
        width_ratios=width_ratios,
        wspace=0.02,
    )
    ax_plot = fig.add_subplot(gs[0, 0])
    ax_legend = fig.add_subplot(gs[0, 1])

    # Tell scanpy to draw into ax_plot and suppress its own legend/colorbar.
    # Critical kwargs:
    #   ax=ax_plot           -> render into our axes
    #   show=False           -> don't display or autoclose
    #   colorbar_loc=None    -> suppress scanpy's colorbar (for continuous)
    #   legend_loc="none"    -> suppress scanpy's categorical legend
    plot_kwargs = dict(kwargs)
    plot_kwargs.setdefault("frameon", False)

    sc.pl.umap(
        adata,
        color=[name],
        ax=ax_plot,
        show=False,
        legend_loc="none",
        colorbar_loc=None,
        **plot_kwargs,
    )

    # Keep the UMAP square and clean
    ax_plot.set_title(name, fontsize=11)

    # Build our custom legend in the side panel
    values = _get_values(adata, name)
    if _is_categorical(values):
        _build_categorical_legend(ax_legend, adata, name, kwargs)
    else:
        _build_continuous_legend(ax_legend, adata, name, kwargs)

    out_path = os.path.join(save_dir, f"{FILENAME_PREFIX}{name}.png")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    sc.set_figure_params(figsize=FIGURE_SIZE, frameon=False)
    os.makedirs(SAVE_DIR, exist_ok=True)

    print(f"Loading: {ADATA_PATH}")
    adata = sc.read_h5ad(ADATA_PATH)
    print(f"  Shape: {adata.shape}")
    print(f"  obsm keys: {list(adata.obsm.keys())}")
    assert "X_umap" in adata.obsm, "X_umap not found in adata.obsm"

    resolved = [resolve_covariate(c) for c in COVARIATES_TO_PLOT]
    valid, missing = [], []
    for name, kwargs in resolved:
        (valid if is_plottable(adata, name) else missing).append((name, kwargs))

    if missing:
        print(f"\n[!] Skipping {len(missing)} covariate(s) not found in adata:")
        for name, _ in missing:
            print(f"      - {name}")

    print(f"\nPlotting {len(valid)} covariate(s):")
    for name, kwargs in valid:
        extra = f"  (kwargs: {kwargs})" if kwargs else ""
        print(f"  • {name}{extra}")
        try:
            path = plot_umap_with_side_legend(adata, name, kwargs, SAVE_DIR, DPI)
            print(f"      saved -> {path}")
        except Exception as e:
            print(f"      FAILED: {type(e).__name__}: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()