import logging
import pathlib
from collections.abc import Iterable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from anndata import AnnData
from anndata.acc import A
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, Normalize

from cellrank._utils import Lineage
from cellrank._utils._colors import _get_categorical_colors
from cellrank._utils._docs import d
from cellrank._utils._utils import _unique_order_preserving, save_fig
from cellrank.kernels._utils import _ensure_numeric_ordered
from cellrank.pl._utils import _position_legend

logger = logging.getLogger(__name__)
__all__ = ["log_odds"]


@d.dedent
def log_odds(
    adata: AnnData,
    lineage_1: str,
    lineage_2: str | None = None,
    time_key: str = "exp_time",
    backward: bool = False,
    keys: str | Sequence[str] | None = None,
    threshold: float | Sequence | None = None,
    threshold_color: str = "red",
    layer: str | None = None,
    use_raw: bool = False,
    size: float = 2.0,
    cmap: str = "viridis",
    alpha: float | None = 0.8,
    ncols: int | None = None,
    fontsize: float | str | None = None,
    xticks_step_size: int | None = 1,
    legend_loc: str | None = "best",
    jitter: bool | float = True,
    seed: int | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int | None = None,
    save: str | pathlib.Path | None = None,
    show: bool = True,
    **kwargs: Any,
) -> Axes | Sequence[Axes] | None:
    """Plot log-odds ratio between trajectories.

    This plotting function is geared towards time-series datasets that have been analyzed
    using the :class:`~cellrank.kernels.RealTimeKernel`. It visualizes log-odd ratios
    between different trajectories per cell, with the option to color in certain
    molecular features, like genes. This can be useful to detect and visualize fate-decisive genes.

    Parameters
    ----------
    %(adata)s
    lineage_1
        The first lineage for which to compute the log-odds.
    lineage_2
        The second lineage for which to compute the log-odds. If :obj:`None`, use the rest of the lineages.
    time_key
        Key in :attr:`~anndata.AnnData.obs` containing the experimental time.
    %(backward)s
    keys
        Key in :attr:`~anndata.AnnData.obs` or :attr:`~anndata.AnnData.var_names`.
    threshold
        Visualize whether total expression per cell is greater than ``threshold``.
        If a :class:`~typing.Sequence`, it should be the same length as ``keys``.
    threshold_color
        Color to use when plotting thresholded expression values.
    layer
        Which layer to use to get expression values. If :obj:`None` or ``'X'``, use :attr:`~anndata.AnnData.X`.
    use_raw
        Whether to access :attr:`~anndata.AnnData.raw`. If :obj:`True`, ``layer`` is ignored.
    size
        Size of the dots.
    cmap
        Colormap to use for continuous variables in ``keys``.
    alpha
        Alpha values for the dots.
    ncols
        Number of columns.
    fontsize
        Size of the font for the title, x- and y-label.
    xticks_step_size
        Show only every other *n-th* tick on the x-axis. If :obj:`None`, don't show any ticks.
    legend_loc
        Position of the legend. If :obj:`None`, do not show the legend.
    jitter
        Amount of jitter to apply along x-axis.
    seed
        Seed for ``jitter`` to ensure reproducibility.
    %(plotting)s
    show
        If `False`, return :class:`~matplotlib.axes.Axes` or a sequence of them.
    kwargs
        Keyword arguments for :func:`~seaborn.stripplot`.

    Returns
    -------
    %(just_plots)s
    If ``show = False``, returns the axes object.
    """

    def decorate(ax: Axes, *, title: str | None = None, show_ylabel: bool = True) -> None:
        ax.set_xlabel(time_key, fontsize=fontsize)
        ax.set_title(title, fontdict={"fontsize": fontsize})
        ax.set_ylabel(ylabel if show_ylabel else "", fontsize=fontsize)

        if xticks_step_size is None:
            ax.set_xticks([])
        else:
            step = max(1, xticks_step_size)
            ax.set_xticks(np.arange(0, n_cats, step))
            ax.set_xticklabels(df[time_key].cat.categories[::step])

    def set_values(values: np.ndarray) -> ScalarMappable:
        # own column: `key` can be `time_key`
        df[value_key] = values[mask].astype(float)
        norm = Normalize(vmin=df[value_key].min(), vmax=df[value_key].max())
        return ScalarMappable(cmap=plt.get_cmap(cmap), norm=norm)

    def get_data(
        key: str,
        thresh: float | None = None,
    ) -> tuple[str | None, dict | Colormap | None, np.ndarray | None, ScalarMappable | None]:
        try:
            _, palette = _get_categorical_colors(adata, key)
            df[key] = adata.obs[key].values[mask]
            df[key] = df[key].cat.remove_unused_categories()
            try:
                # seaborn doesn't like numeric categories
                df[key] = df[key].astype(float)
                palette = {float(k): v for k, v in palette.items()}
            except ValueError:
                pass
            # otherwise seaborn plots all
            palette = {k: palette[k] for k in df[key].unique()}
            hue, thresh_mask, sm = key, None, None
        except TypeError:
            # not a categorical
            sm = set_values(adata.obs[key].values)
            hue, palette, thresh_mask = value_key, sm.cmap, None
        except KeyError:
            # unable to find data in `adata.obs`, try res
            try:
                values = adata.raw[A.X[:, key]] if use_raw else adata[A.layers[layer][:, key]]
                if thresh is None:
                    sm = set_values(values)
                    hue, palette, thresh_mask = value_key, sm.cmap, None
                else:
                    thresh_mask = values[mask] > thresh
                    hue, palette, sm = None, None, None
            except KeyError as e:
                raise e from None

        return hue, palette, thresh_mask, sm

    np.random.seed(seed)  # noqa: NPY002
    _ = kwargs.pop("orient", None)
    if use_raw and adata.raw is None:
        logger.warning("No raw attribute set. Setting `use_raw=False`")
        use_raw = False
    if layer == "X":
        layer = None

    probs = Lineage.from_adata(adata, backward=backward)
    time = _ensure_numeric_ordered(adata, time_key)
    order = time.cat.categories[:: -1 if backward else 1]

    fate1 = probs[lineage_1].X.squeeze(-1)
    if lineage_2 is None:
        fate2 = 1 - fate1
        ylabel = rf"$\log{{\frac{{{lineage_1}}}{{rest}}}}$"
    else:
        fate2 = probs[lineage_2].X.squeeze(-1)
        ylabel = rf"$\log{{\frac{{{lineage_1}}}{{{lineage_2}}}}}$"

    # fmt: off
    df = pd.DataFrame(
        {
            "log_odds": np.log(np.divide(fate1, fate2, where=fate2 != 0, out=np.zeros_like(fate1)) + 1e-12),
            time_key: time,
        }
    )
    value_key = "_value"
    mask = (fate1 != 0) & (fate2 != 0)
    df = df[mask]
    n_cats = len(df[time_key].cat.categories)
    # fmt: on

    if keys is None:
        if figsize is None:
            figsize = np.array([n_cats, n_cats * 4 / 6]) / 2

        fig, ax = plt.subplots(figsize=figsize, dpi=dpi, tight_layout=True)
        ax = sns.stripplot(
            x=time_key,
            y="log_odds",
            data=df,
            order=order,
            jitter=jitter,
            color="k",
            size=size,
            ax=ax,
            **kwargs,
        )
        decorate(ax)
        if save is not None:
            save_fig(fig, save)
        return None if show else ax

    if isinstance(keys, str):
        keys = (keys,)
    if not len(keys):
        raise ValueError("No keys have been selected.")
    keys = _unique_order_preserving(keys)

    if not isinstance(threshold, Iterable):
        threshold = (threshold,) * len(keys)
    if len(threshold) != len(keys):
        raise ValueError(f"Expected `threshold` to be of length `{len(keys)}`, found `{len(threshold)}`.")

    ncols = max(len(keys) if ncols is None else ncols, 1)
    nrows = int(np.ceil(len(keys) / ncols))
    if figsize is None:
        figsize = np.array([n_cats * ncols, n_cats * nrows * 4 / 6]) / 2

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        dpi=dpi,
        constrained_layout=True,
        sharey="all",
    )
    axes = np.ravel([axes])

    i = 0
    for i, (key, ax, thresh) in enumerate(zip(keys, axes, threshold)):
        hue, palette, thresh_mask, sm = get_data(key, thresh)
        show_ylabel = i % ncols == 0

        legend = kwargs.get("legend", False if hue is None or sm is not None else "auto")
        if hue is None:
            hue = time_key

        if palette is None:
            palette = "dark:black"

        ax = sns.stripplot(
            x=time_key,
            y="log_odds",
            data=df if thresh_mask is None else df[~thresh_mask],
            hue=hue,
            hue_norm=None if sm is None else sm.norm,
            order=order,
            jitter=jitter,
            palette=palette,
            size=size,
            alpha=alpha if alpha is not None else None if thresh_mask is None else 0.8,
            ax=ax,
            legend=legend,
            **kwargs,
        )
        if sm is not None and df[hue].isna().any():
            # seaborn drops points without a hue
            sns.stripplot(
                x=time_key,
                y="log_odds",
                data=df[df[hue].isna()],
                order=order,
                jitter=jitter,
                color="grey",
                size=size,
                alpha=alpha,
                ax=ax,
                **kwargs,
            )
        if thresh_mask is not None:
            sns.stripplot(
                x=time_key,
                y="log_odds",
                data=df if thresh_mask is None else df[thresh_mask],
                hue=hue,
                order=order,
                jitter=jitter,
                palette=f"dark:{threshold_color}",
                size=size * 2,
                alpha=0.9,
                ax=ax,
                **kwargs,
            )
            key = rf"${key} > {thresh}$"
        if sm is not None:
            cax = ax.inset_axes([1.02, 0, 0.025, 1], transform=ax.transAxes)
            fig.colorbar(sm, ax=ax, cax=cax)
        else:
            if legend_loc in (None, "none"):
                legend = ax.get_legend()
                if legend is not None:
                    legend.remove()
            else:
                handles, labels = ax.get_legend_handles_labels()
                if len(handles):
                    _position_legend(ax, legend_loc=legend_loc, handles=handles, labels=labels)

        decorate(ax, title=key, show_ylabel=show_ylabel)

    for ax in axes[i + 1 :]:
        ax.remove()
    axes = axes[: i + 1]

    if save is not None:
        save_fig(fig, save)

    return None if show else axes[0] if len(axes) == 1 else axes
