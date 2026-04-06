"""
Analysis and Conclusions for Inverse Design of Hole-Transport Materials.

Provides visualisation and summary functions for the final analysis stage,
reproducing key findings from:
    Wu et al., "Inverse design workflow discovers hole-transport materials
    tailored for perovskite solar cells", Science 386, 1256-1264 (2024).
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Descriptor-PCE correlation scatter grid
# ---------------------------------------------------------------------------

def plot_descriptor_correlation(
    df: pd.DataFrame,
    descriptors: list[str],
    target: str = "PCE",
) -> plt.Figure:
    """Grid of scatter plots showing key descriptors vs PCE.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain *descriptors* and *target* columns.
    descriptors : list[str]
        Column names to plot on the x-axis.
    target : str
        Name of the target column (default ``"PCE"``).

    Returns
    -------
    matplotlib.figure.Figure
    """
    # Try both uppercase and lowercase target names
    if target not in df.columns:
        lc = target.lower()
        if lc in df.columns:
            target = lc
        else:
            raise KeyError(f"Target column '{target}' not found in DataFrame")

    n = len(descriptors)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = np.atleast_2d(axes).flatten()

    for idx, desc in enumerate(descriptors):
        ax = axes[idx]
        if desc not in df.columns:
            ax.text(0.5, 0.5, f"'{desc}'\nnot found", ha="center", va="center",
                    transform=ax.transAxes, fontsize=11, color="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        x = df[desc].values
        y = df[target].values

        # Remove NaN pairs
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]

        ax.scatter(x, y, alpha=0.5, s=18, c="steelblue", edgecolors="none")

        # Add trend line
        if len(x) > 1:
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            x_sorted = np.sort(x)
            ax.plot(x_sorted, p(x_sorted), "r--", linewidth=1.2, alpha=0.8)

            # Correlation coefficient
            r = np.corrcoef(x, y)[0, 1]
            ax.text(
                0.05, 0.95, f"r = {r:.3f}",
                transform=ax.transAxes, fontsize=9,
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7),
            )

        ax.set_xlabel(desc, fontsize=10)
        ax.set_ylabel(target, fontsize=10)
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Descriptor vs PCE Correlations", fontsize=13, y=1.01)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Chemical space visualisation (UMAP / t-SNE)
# ---------------------------------------------------------------------------

def plot_chemical_space(
    df: pd.DataFrame,
    feature_cols: list[str],
    color_col: str = "predicted_PCE",
    method: str = "umap",
) -> plt.Figure:
    """2D projection of molecular feature space, coloured by PCE.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain *feature_cols* and *color_col*.
    feature_cols : list[str]
        Columns used as features for the dimensionality reduction.
    color_col : str
        Column whose values determine the colour (default ``"predicted_PCE"``).
    method : str
        ``"umap"`` (default) or ``"tsne"``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    X = df[feature_cols].values.astype(np.float64)
    # Replace NaN with 0
    X = np.nan_to_num(X, nan=0.0)

    if method.lower() == "umap":
        from umap import UMAP

        reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        embedding = reducer.fit_transform(X)
        title = "UMAP Projection of Molecular Feature Space"
    elif method.lower() == "tsne":
        from sklearn.manifold import TSNE

        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(df) - 1))
        embedding = reducer.fit_transform(X)
        title = "t-SNE Projection of Molecular Feature Space"
    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'umap' or 'tsne'.")

    fig, ax = plt.subplots(figsize=(9, 7))

    colors = df[color_col].values if color_col in df.columns else np.zeros(len(df))
    sc = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=colors,
        cmap="viridis",
        s=20,
        alpha=0.7,
        edgecolors="none",
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label(color_col, fontsize=11)

    # Highlight BO-selected molecules if available
    bo_col = "source"
    if bo_col in df.columns:
        bo_mask = df[bo_col] == "BO"
        if bo_mask.any():
            ax.scatter(
                embedding[bo_mask, 0],
                embedding[bo_mask, 1],
                facecolors="none",
                edgecolors="red",
                s=60,
                linewidths=1.5,
                label="BO-selected",
                zorder=5,
            )
            ax.legend(fontsize=10)

    ax.set_xlabel(f"{method.upper()} 1", fontsize=11)
    ax.set_ylabel(f"{method.upper()} 2", fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Feature importance bar chart
# ---------------------------------------------------------------------------

def plot_feature_importance(
    importance: np.ndarray,
    feature_names: list[str],
    top_n: int = 15,
) -> plt.Figure:
    """Horizontal bar chart of permutation feature importance.

    Parameters
    ----------
    importance : np.ndarray
        Importance scores of shape ``(n_features,)``.
    feature_names : list[str]
        Names of the features (same order as *importance*).
    top_n : int
        Number of top features to display (default 15).

    Returns
    -------
    matplotlib.figure.Figure
    """
    imp = np.asarray(importance)
    names = np.array(feature_names)

    # Sort by importance (ascending for horizontal bar)
    order = np.argsort(imp)
    # Take top_n
    if len(order) > top_n:
        order = order[-top_n:]

    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(order))))
    bars = ax.barh(
        range(len(order)),
        imp[order],
        color="steelblue",
        edgecolor="white",
    )

    # Colour the top-3 bars differently
    if len(order) >= 3:
        bars[-1].set_facecolor("crimson")
        bars[-2].set_facecolor("tomato")
        bars[-3].set_facecolor("salmon")

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(names[order], fontsize=10)
    ax.set_xlabel("Permutation Importance (MSE increase)", fontsize=11)
    ax.set_title("Feature Importance for PCE Prediction", fontsize=13)
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. BO convergence plot
# ---------------------------------------------------------------------------

def plot_bo_convergence(
    bo_history: pd.DataFrame,
    random_history: pd.DataFrame | None = None,
) -> plt.Figure:
    """Line plot of best PCE found vs number of experiments.

    Parameters
    ----------
    bo_history : pd.DataFrame
        Must have columns ``iteration`` and ``best_pce_so_far`` (or be
        the full history CSV with ``method``, ``iteration``, ``pce`` columns).
        Accepts either the pre-aggregated form or the raw per-experiment form.
    random_history : pd.DataFrame or None
        Same format as *bo_history*.  If None, the function looks for rows
        where ``method == "Random"`` inside *bo_history*.

    Returns
    -------
    matplotlib.figure.Figure
    """
    # ---- Normalise input to (iteration, best_so_far) per method ----
    def _aggregate(history_df, label):
        """Return (iterations_list, best_so_far_list) from a history DataFrame."""
        if "best_pce_so_far" in history_df.columns:
            # Pre-aggregated: one row per iteration
            grouped = history_df.groupby("iteration")["best_pce_so_far"].first()
            return grouped.index.tolist(), grouped.values.tolist()
        else:
            # Raw per-experiment: need to compute cumulative best
            sorted_df = history_df.sort_values(["iteration"]).reset_index(drop=True)
            best = -np.inf
            iterations = []
            best_vals = []
            for it in sorted(sorted_df["iteration"].unique()):
                it_pce = sorted_df.loc[sorted_df["iteration"] == it, "pce"].max()
                best = max(best, it_pce)
                iterations.append(it)
                best_vals.append(best)
            return iterations, best_vals

    # Handle case where both BO and random are in the same DataFrame
    if "method" in bo_history.columns:
        bo_part = bo_history[bo_history["method"] == "BO"].copy()
        rand_part = (
            bo_history[bo_history["method"] == "Random"].copy()
            if random_history is None
            else random_history
        )
    else:
        bo_part = bo_history
        rand_part = random_history

    bo_iters, bo_best = _aggregate(bo_part, "BO")

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        bo_iters, bo_best,
        marker="o", linewidth=2, markersize=6,
        color="crimson", label="Bayesian Optimisation",
    )

    if rand_part is not None and len(rand_part) > 0:
        rand_iters, rand_best = _aggregate(rand_part, "Random")
        ax.plot(
            rand_iters, rand_best,
            marker="s", linewidth=2, markersize=6,
            color="steelblue", label="Random Search",
        )

    ax.set_xlabel("Iteration (batch of experiments)", fontsize=12)
    ax.set_ylabel("Best PCE Found (%)", fontsize=12)
    ax.set_title("BO Convergence: Best PCE vs Number of Experiments", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Summary statistics for top candidates
# ---------------------------------------------------------------------------

def summarize_findings(df: pd.DataFrame, top_n: int = 20) -> dict:
    """Extract key statistics about the top-N candidates.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``predicted_PCE`` or ``PCE`` column and descriptor columns.
    top_n : int
        Number of top candidates to analyse (default 20).

    Returns
    -------
    dict
        Keys:
        - ``n_candidates``: total number of candidates
        - ``top_n``: the *top_n* parameter used
        - ``best_pce``: highest predicted PCE
        - ``mean_top_pce``: mean PCE of top-N
        - ``std_top_pce``: std of PCE in top-N
        - ``mean_mw``: mean MW of top-N
        - ``mean_homo``: mean approx_HOMO of top-N
        - ``mean_aromatic_rings``: mean aromatic ring count of top-N
        - ``amine_fraction``: fraction of top-N containing amine (N) atoms
        - ``heterocycle_types``: dict of heterocycle element -> count
        - ``homo_range``: (min, max) HOMO of top-N
        - ``mw_range``: (min, max) MW of top-N
    """
    pce_col = "predicted_PCE" if "predicted_PCE" in df.columns else "PCE"
    if pce_col not in df.columns:
        # Try lowercase
        for c in df.columns:
            if c.lower() == "pce":
                pce_col = c
                break

    top = df.nlargest(top_n, pce_col)

    result: dict = {
        "n_candidates": len(df),
        "top_n": top_n,
        "best_pce": float(top[pce_col].max()),
        "mean_top_pce": float(top[pce_col].mean()),
        "std_top_pce": float(top[pce_col].std()),
    }

    # MW statistics
    mw_col = "MW" if "MW" in top.columns else "mw"
    if mw_col in top.columns:
        result["mean_mw"] = float(top[mw_col].mean())
        result["mw_range"] = (float(top[mw_col].min()), float(top[mw_col].max()))
    else:
        result["mean_mw"] = None
        result["mw_range"] = None

    # HOMO statistics
    homo_col = "approx_HOMO" if "approx_HOMO" in top.columns else None
    if homo_col:
        result["mean_homo"] = float(top[homo_col].mean())
        result["homo_range"] = (float(top[homo_col].min()), float(top[homo_col].max()))
    else:
        result["mean_homo"] = None
        result["homo_range"] = None

    # Aromatic rings
    ar_col = "num_aromatic_rings" if "num_aromatic_rings" in top.columns else None
    if ar_col:
        result["mean_aromatic_rings"] = float(top[ar_col].mean())
    else:
        result["mean_aromatic_rings"] = None

    # Amine / nitrogen analysis
    smiles_col = "smiles" if "smiles" in top.columns else None
    if smiles_col:
        n_with_amine = 0
        hetero_counts: dict[str, int] = {}
        for smi in top[smiles_col]:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            has_n = any(a.GetAtomicNum() == 7 for a in mol.GetAtoms())
            if has_n:
                n_with_amine += 1
            # Heteroatom types
            for a in mol.GetAtoms():
                z = a.GetAtomicNum()
                if z not in (1, 6):  # Not H or C
                    elem = {7: "N", 8: "O", 16: "S", 35: "Br", 17: "Cl", 9: "F"}.get(z, str(z))
                    hetero_counts[elem] = hetero_counts.get(elem, 0) + 1

        result["amine_fraction"] = n_with_amine / max(1, len(top))
        result["heterocycle_types"] = hetero_counts
    else:
        result["amine_fraction"] = None
        result["heterocycle_types"] = {}

    return result
