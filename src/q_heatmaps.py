"""Heatmap plots of the Q-tables returned by ``q_learning_wille.train``."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy

from plotting_lukas import format_belief_state, format_measurement
from q_learning_wille import BalanceGame

UNAVAILABLE_COLOR = "#9e9e9e"  # used measurement / never stored


def q_matrix(
    game: BalanceGame,
    q_table: Mapping,
) -> tuple[np.ndarray, list[tuple]]:
    """Turn one player's Q-table into a dense (states x measurements) array.

    Rows are sorted by depth (number of used measurements), then by belief size
    (largest first). Cells with no entry (measurement already used) are NaN, so
    they stay distinguishable from a real Q-value of 0.
    """
    keys = list(q_table)
    states = sorted(
        {s for s, _ in keys},
        key=lambda s: (len(s[1]), -len(s[0]), str(s)),
    )
    row_of = {s: i for i, s in enumerate(states)}
    n = len(keys)
    rows = np.fromiter((row_of[s] for s, _ in keys), dtype=np.int64, count=n)
    cols = np.fromiter((a for _, a in keys), dtype=np.int64, count=n)
    vals = np.fromiter((q_table[k] for k in keys), dtype=np.float32, count=n)

    matrix = np.full((len(states), len(game.measurements)), np.nan, np.float32)
    matrix[rows, cols] = vals  # one vectorised scatter instead of a Python loop
    return matrix, states


def relative_to_best(matrix: np.ndarray) -> np.ndarray:
    """Subtract each row's maximum: 0 = greedy action, negative = worse."""
    return matrix - np.nanmax(matrix, axis=1, keepdims=True)


def measurement_number(action: int) -> int:
    """Return the number shown for a measurement: 1-based, as in ``plotting_lukas``."""
    return action + 1


def state_label(state: tuple) -> str:
    """Row label: depth | remaining belief | numbers of the used measurements."""
    belief, used = state
    measured = ", ".join(str(measurement_number(a)) for a in sorted(used)) or "-"
    return f"d{len(used)} | {format_belief_state(belief)} | used: {measured}"


def measurement_legend(game: BalanceGame, ax: Axes) -> Legend:
    """Legend below ``ax`` that maps measurement numbers to measurements.

    Same numbering and format as the measurement legend of
    ``plotting_lukas.plot_tree`` (e.g. "3: {A} vs {D}").
    """
    labels = [
        f"{measurement_number(a)}: {format_measurement(m)}"
        for a, m in enumerate(game.measurements)
    ]
    handles = [Line2D([], [], linestyle="none") for _ in labels]
    ncol = min(len(labels), max(3, -(-len(labels) // 12)))
    # Fixed offset in points, so the gap below the axis labels does not grow
    # with the figure height.
    fig = ax.get_figure(root=True)
    below = offset_copy(ax.transAxes, fig=fig, y=-40, units="points")
    return ax.legend(
        handles,
        labels,
        title="Measurements",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        bbox_transform=below,
        ncol=ncol,
        fontsize=8,
        title_fontsize=9,
        handlelength=0,
        handletextpad=0,
        columnspacing=1.5,
        frameon=False,
    )


def depth_ticks(
    depth: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    min_gap: float,
) -> tuple[list[float], list[str]]:
    """Y-tick positions and labels for the depth blocks, without overlap.

    Args:
        depth: Depth of every shown row (rows sorted by depth).
        starts: First row of each depth block.
        ends: One past the last row of each depth block.
        min_gap: Minimum distance between two labels, in rows.

    Blocks thinner than ``min_gap`` that follow each other share one label
    (e.g. "depths 7, 9"). Labels that are still too close are then pushed
    apart, and kept inside the plotted rows.

    """
    groups: list[tuple[bool, list[int]]] = []  # (thin, block indices)
    for b, (s, e) in enumerate(zip(starts, ends, strict=True)):
        thin = bool(e - s < min_gap)
        if thin and groups and groups[-1][0]:
            groups[-1][1].append(b)
        else:
            groups.append((thin, [b]))

    positions: list[float] = []
    labels: list[str] = []
    for _, blocks in groups:
        positions.append((starts[blocks[0]] + ends[blocks[-1]] - 1) / 2)
        ds = [int(depth[starts[b]]) for b in blocks]
        if len(ds) == 1:
            labels.append(f"depth {ds[0]}")
        elif len(ds) <= 3:
            labels.append("depths " + ", ".join(map(str, ds)))
        else:
            labels.append(f"depths {ds[0]}–{ds[-1]}")

    # Push apart: downwards from the top, then upwards from the bottom.
    top, bottom = -0.5 + min_gap / 2, len(depth) - 0.5 - min_gap / 2
    for i in range(len(positions)):
        floor = top if i == 0 else positions[i - 1] + min_gap
        positions[i] = max(positions[i], floor)
    for i in reversed(range(len(positions))):
        ceiling = bottom if i == len(positions) - 1 else positions[i + 1] - min_gap
        positions[i] = min(positions[i], ceiling)
    return positions, labels


def plot_q_heatmap(
    game: BalanceGame,
    q_tables: list[Mapping],
    player: int,
    *,
    relative: bool = False,
    hide_flat: bool = True,
    max_rows: int = 2000,
    label_rows: bool | None = None,
    legend: bool = True,
    ax: Axes | None = None,
) -> Axes:
    """Heatmap of one player's Q-table: rows = states, columns = measurements.

    Args:
        game: The game the tables were trained on.
        q_tables: ``Q`` as returned by ``train`` (one table per player).
        player: 0 for P1, 1 for P2.
        relative: Plot Q minus the row maximum, so every row is on the same
            scale and the greedy action is always the darkest cell.
        hide_flat: Drop states where every legal measurement has the same
            Q-value (typically states visited too rarely to have learned
            anything); they carry no information about the decision.
        max_rows: Show at most this many rows (every k-th state); a screen
            cannot show more rows than it has pixels anyway.
        label_rows: Label every row with depth, belief and used measurements
            (by number). Default (None): only when at most 80 rows are shown,
            otherwise the rows are labelled per depth block.
        legend: Add a legend below the plot that maps measurement numbers to
            measurements. Columns and row labels use these numbers.
        ax: Axes to draw on; a new figure is created if omitted.

    """
    matrix, states = q_matrix(game, q_tables[player])
    depth = np.fromiter((len(s[1]) for s in states), dtype=np.int64)
    row_state = np.arange(len(states))  # which state each row shows
    n_states = len(states)
    if hide_flat:
        keep = np.nanmax(matrix, axis=1) > np.nanmin(matrix, axis=1)
        matrix, depth, row_state = matrix[keep], depth[keep], row_state[keep]
    if relative:
        matrix = relative_to_best(matrix)

    step = max(1, -(-len(matrix) // max_rows))  # ceil division
    shown, depth, row_state = matrix[::step], depth[::step], row_state[::step]
    if label_rows is None:
        label_rows = len(shown) <= 80

    if ax is None:
        height = max(7.0, 0.2 * len(shown) + 2) if label_rows else 7.0
        _, ax = plt.subplots(figsize=(12, height))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(UNAVAILABLE_COLOR)
    vmin, vmax = (np.nanmin(shown), 0.0) if relative else (None, None)
    image = ax.imshow(
        np.ma.masked_invalid(shown),
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    # Separate the depth blocks; label each row, or each block if rows are many.
    starts = np.flatnonzero(np.r_[True, depth[1:] != depth[:-1]])
    ends = np.r_[starts[1:], len(depth)]
    for s in starts[1:]:
        ax.axhline(s - 0.5, color="white", linewidth=1.5)
    if label_rows:
        labels = [state_label(states[i]) for i in row_state]
        ax.set_yticks(range(len(labels)), labels, fontsize=7, family="monospace")
    else:
        fontsize = 9
        # Rows per point of axes height, to express the label height in rows.
        fig = ax.get_figure(root=True)
        axes_height_pt = ax.get_position().height * fig.get_figheight() * 72
        min_gap = 1.5 * fontsize * len(depth) / axes_height_pt
        ticks, tick_labels = depth_ticks(depth, starts, ends, min_gap)
        ax.set_yticks(ticks, tick_labels, fontsize=fontsize)
    ax.tick_params(axis="y", length=0)

    n_measurements = len(game.measurements)
    ax.set_xticks(
        range(n_measurements),
        [str(measurement_number(a)) for a in range(n_measurements)],
        rotation=90 if n_measurements > 30 else 0,
        fontsize=6 if n_measurements > 30 else 8,
    )
    ax.set_xlabel("measurement")
    if legend:
        measurement_legend(game, ax)

    label = "Q − max Q in state" if relative else "Q-value"
    ax.figure.colorbar(image, ax=ax, label=label, shrink=0.8)
    title = f"P{player + 1} Q-table: {len(matrix)} of {n_states} states"
    title += " (flat rows hidden)" if hide_flat else ""
    title += f", 1 in {step} shown" if step > 1 else ""
    ax.set_title(title + "\ngrey = measurement already used", loc="left")
    return ax


def plot_q_summary(
    game: BalanceGame,
    q_tables: list[Mapping],
    player: int,
    ax: Axes | None = None,
) -> Axes:
    """Compact view: mean (Q − best Q) per depth and pan size.

    Measurements of the same pan size (1 v 1, 2 v 2, ...) are grouped, so the
    plot stays small however many coins there are. 0 means "on average as good
    as the greedy choice"; more negative means worse.
    """
    matrix, states = q_matrix(game, q_tables[player])
    rel = relative_to_best(matrix)
    depth = np.fromiter((len(s[1]) for s in states), dtype=np.int64)
    size = np.array([len(left) for left, _ in game.measurements])

    n_depth, n_size = depth.max() + 1, size.max()
    rows = np.broadcast_to(depth[:, None], rel.shape)
    cols = np.broadcast_to(size[None, :] - 1, rel.shape)
    valid = ~np.isnan(rel)
    total = np.zeros((n_depth, n_size))
    count = np.zeros((n_depth, n_size))
    np.add.at(total, (rows[valid], cols[valid]), rel[valid])
    np.add.at(count, (rows[valid], cols[valid]), 1)
    with np.errstate(invalid="ignore"):
        mean = total / count  # NaN where no state of that depth/size exists

    if ax is None:
        _, ax = plt.subplots(figsize=(4 + n_size, 1 + 0.5 * n_depth))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(UNAVAILABLE_COLOR)
    image = ax.imshow(
        np.ma.masked_invalid(mean),
        aspect="auto",
        cmap=cmap,
        vmin=np.nanmin(mean),
        vmax=0.0,
    )
    for (d, k), value in np.ndenumerate(mean):
        if not np.isnan(value):
            dark = value > 0.5 * np.nanmin(mean)
            ax.text(
                k,
                d,
                f"{value:.2f}\n(n={int(count[d, k])})",
                ha="center",
                va="center",
                fontsize=7,
                color="black" if not dark else "white",
            )
    ax.set_xticks(range(n_size), [f"{k} v {k}" for k in range(1, n_size + 1)])
    ax.set_yticks(range(n_depth), [f"depth {d}" for d in range(n_depth)])
    ax.figure.colorbar(image, ax=ax, label="mean (Q − max Q in state)")
    ax.set_title(
        f"P{player + 1}: how far each pan size is from the best move", loc="left",
    )
    return ax
