"""Plotting for the type-specific balance-puzzle tree."""

from collections.abc import Mapping, Sequence
from io import BytesIO
from math import atan2, degrees, hypot, pi, sqrt
from typing import Any, cast

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from networkx.drawing.nx_agraph import to_agraph

from balance_puzzle import (
    BeliefState,
    Measurement,
    Type,
    possible_belief_states,
)
from game_theory import Core

type Color = tuple[float, float, float, float]

OUTCOME_COLORS: dict[int, str] = {-1: "#1f77b4", 0: "#7f7f7f", 1: "#d62728"}
_OUTCOME_NAMES: dict[int, str] = {-1: "left-heavy", 0: "balance", 1: "right-heavy"}


def format_measurement(measurement: Measurement) -> str:
    """Format a measurement as two braced pans."""
    left, right = measurement
    return f"{{{', '.join(left)}}} vs {{{', '.join(right)}}}"


def format_belief_state(belief_state: BeliefState) -> str:
    """Format a belief state as braced, concatenated counterfeit scenarios."""
    scenarios = ("".join(scenario) for scenario in belief_state)
    return "{" + ", ".join(scenarios) + "}"


def type_palette(belief_states: Sequence[BeliefState]) -> dict[Type, Color]:
    """Assign tab10 colors to the singleton belief states."""
    cmap = plt.get_cmap("tab10")
    singles = [state[0] for state in belief_states if len(state) == 1]
    return {scenario: cmap(index % cmap.N) for index, scenario in enumerate(singles)}


def palette_legend_handles(
    palette: Mapping[Type, Color],
) -> tuple[list[Patch], list[str]]:
    """Build solid legend handles and labels from a type palette."""
    handles = [Patch(facecolor=color, edgecolor="black") for color in palette.values()]
    labels = [format_belief_state((scenario,)) for scenario in palette]
    return handles, labels


def belief_state_legend_handles(
    coins: Sequence[str],
    counterfeit_count: int,
) -> tuple[list[Patch], list[str]]:
    """Build legend handles and labels for the singleton belief states."""
    palette = type_palette(possible_belief_states(coins, counterfeit_count))
    return palette_legend_handles(palette)


def legend_fontsize(ax: Axes) -> float:
    """Scale legend text with the height of the axes."""
    height_inches = ax.get_window_extent().height / ax.figure.dpi
    return 10.0 * height_inches / 7.4


def _shown_types(tree: nx.DiGraph) -> list[Type]:
    """Counterfeit types present in the plotted graph (singleton beliefs)."""
    types: set[Type] = set()
    for belief_state in nx.get_node_attributes(tree, "belief_state").values():
        if len(belief_state) == 1:
            types.add(belief_state[0])
    return sorted(types)


def _shown_measurements(
    tree: nx.DiGraph,
) -> list[tuple[int, Measurement]]:
    """Measurements present on plotted edges, as ``(1-based index, meas)``."""
    measurements = tree.graph["measurements"]
    measurement_index = {
        measurement: index for index, measurement in enumerate(measurements, start=1)
    }
    indices: set[int] = set()
    for _, _, data in tree.edges(data=True):
        raw = data.get("measurement_indices")
        if raw is not None:
            if isinstance(raw, int):
                indices.add(raw)
            else:
                indices.update(int(i) for i in raw)
        else:
            meas = data["measurement"]
            for measurement in meas if isinstance(meas, list) else [meas]:
                indices.add(measurement_index[measurement] - 1)
    return [(index + 1, measurements[index]) for index in sorted(indices)]


def _styled_copy(
    tree: nx.DiGraph,
    palette: Mapping[Type, Color],
    node_width: float,
) -> nx.DiGraph:
    """Copy a tree with wedged/filled node colours set for Graphviz."""
    graph = tree.copy()
    for node, belief_state in nx.get_node_attributes(graph, "belief_state").items():
        fillcolors = ":".join(to_hex(palette[scenario]) for scenario in belief_state)
        graph.nodes[node].update(
            {
                "label": "",
                "shape": "circle",
                "width": node_width,
                "height": node_width,
                "style": "wedged" if ":" in fillcolors else "filled",
                "fillcolor": fillcolors,
            },
        )
    return graph


def _add_legends(
    ax: Axes,
    palette: Mapping[Type, Color],
    measurements: Sequence[tuple[int, Measurement]],
    outcome_colors: Mapping[int, str] | None = None,
    shown_types: Sequence[Type] | None = None,
) -> None:
    """Add belief-state and measurement legends (and outcomes, if given).

    The belief-state legend is always added, restricted to ``shown_types``
    when given; the measurement legend only appears with annotations and
    lists only the ``(index, measurement)`` pairs shown on the plotted edges.
    """
    fontsize = legend_fontsize(ax)
    state_palette = (
        {t: palette[t] for t in shown_types if t in palette}
        if shown_types is not None
        else palette
    )
    handles, labels = palette_legend_handles(state_palette)
    state_legend = ax.legend(
        handles=handles,
        labels=labels,
        title="Belief states",
        fontsize=fontsize,
        title_fontsize=fontsize,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
    )
    ax.add_artist(state_legend)
    if not measurements:
        return
    measurement_legend = ax.legend(
        handles=[
            Line2D([0], [0], color="dimgray", linewidth=1.5) for _ in measurements
        ],
        labels=[
            f"{index}: {format_measurement(measurement)}"
            for index, measurement in measurements
        ],
        title="Measurements",
        fontsize=fontsize,
        title_fontsize=fontsize,
        loc="lower left",
        bbox_to_anchor=(1.0, 0.0),
    )
    if outcome_colors is not None:
        ax.add_artist(measurement_legend)
        ax.legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    marker="s",
                    linestyle="",
                    markerfacecolor=color,
                    markeredgecolor="black",
                )
                for color in outcome_colors.values()
            ],
            labels=[
                f"{outcome}: {_OUTCOME_NAMES.get(outcome, '')}".rstrip(": ")
                for outcome in outcome_colors
            ],
            title="Outcomes",
            fontsize=fontsize,
            title_fontsize=fontsize,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
        )


def plot_tree(
    tree: nx.DiGraph,
    coins: Sequence[str],
    axis: Axes | None = None,
    annotate_edges: bool = False,
    node_size: float = 200.0,
    dpi: int = 300,
    layout_engine: str = "twopi",
) -> None:
    """Plot a type-specific tree using twopi positioning.

    With ``annotate_edges`` edge labels and the measurement legend are shown;
    the belief-state legend is always shown.
    """
    if tree.number_of_nodes() == 0:
        msg = "cannot plot an empty tree"
        raise ValueError(msg)

    belief_states = possible_belief_states(
        coins,
        tree.graph["counterfeit_count"],
    )
    palette = type_palette(belief_states)
    node_width = 2 * sqrt(node_size / pi) / 72
    graph = _styled_copy(tree, palette, node_width)
    graph.graph["ranksep"] = "1.0"
    edge_fontsize = 7.0 * sqrt(node_size / 300.0)
    cellpadding = edge_fontsize / 7.0

    measurements = tree.graph["measurements"]
    measurement_index = {
        measurement: index for index, measurement in enumerate(measurements, start=1)
    }
    edge_labels = {}
    for source, target, data in graph.edges(data=True):
        data["label"] = ""
        if not annotate_edges:
            continue
        edge_measurements = data["measurement"]
        if not isinstance(edge_measurements, list):
            edge_measurements = [edge_measurements]
        indices = [
            f"{measurement_index[measurement]}" for measurement in edge_measurements
        ]
        edge_labels[str(source), str(target)] = "<BR/>".join(
            ", ".join(indices[offset : offset + 3])
            for offset in range(0, len(indices), 3)
        )

    agraph = to_agraph(graph)
    agraph.layout(prog=layout_engine)
    agraph.graph_attr["dpi"] = str(dpi)
    node_positions = {
        str(node): tuple(
            float(value) for value in cast(Any, node).attr["pos"].split(",")
        )
        for node in agraph.nodes()
    }
    if annotate_edges:
        for index, (source, target, _) in enumerate(graph.edges(data=True)):
            rows = edge_labels.get((str(source), str(target)))
            if rows is None:
                continue
            source_position = node_positions[str(source)]
            target_position = node_positions[str(target)]
            midpoint_x = (source_position[0] + target_position[0]) / 2
            midpoint_y = (source_position[1] + target_position[1]) / 2
            agraph.add_node(
                f"__edge_label_{index}",
                shape="plaintext",
                fontsize=f"{edge_fontsize}",
                pos=f"{midpoint_x},{midpoint_y}!",
                label=(
                    '<<TABLE BORDER="0" CELLBORDER="0" '
                    f'CELLPADDING="{cellpadding:.2f}" BGCOLOR="#ffffffcc">'
                    f"<TR><TD>{rows}</TD></TR></TABLE>>"
                ),
            )

    png = cast(bytes, agraph.draw(format="png", prog="nop"))
    image = mpimg.imread(BytesIO(png))
    if axis is None:
        fig, ax = plt.subplots(figsize=(10, 7))
        fig.subplots_adjust(right=0.7)
    else:
        fig = None
        ax = axis
    ax.imshow(image)
    ax.set_axis_off()

    _add_legends(
        ax,
        palette,
        _shown_measurements(tree) if annotate_edges else (),
        shown_types=_shown_types(tree),
    )

    if fig is not None:
        plt.show()
        plt.close(fig)


def plot_tree_dot(
    tree: nx.DiGraph,
    coins: Sequence[str],
    axis: Axes | None = None,
    annotate_edges: bool = False,
    node_size: float = 200.0,
    dpi: int = 300,
) -> None:
    """Plot a tree using Graphviz ``dot`` layout, optionally with edge labels.

    ``dot`` computes node positions and renders the nodes/edges. If
    ``annotate_edges`` (default ``False``), measurement indices are
    overlaid in matplotlib (Graphviz labels are always horizontal) centred
    on each edge, rotated along the edge direction, on a single line
    without breaks, each coloured by its outcome (-1 left-heavy,
    0 balance, 1 right-heavy; see ``OUTCOME_COLORS``); the measurement
    and outcomes legends are then included as well. The belief-state
    legend is always shown.
    """
    if tree.number_of_nodes() == 0:
        msg = "cannot plot an empty tree"
        raise ValueError(msg)

    belief_states = possible_belief_states(
        coins,
        tree.graph["counterfeit_count"],
    )
    palette = type_palette(belief_states)
    node_width = 2 * sqrt(node_size / pi) / 72
    graph = _styled_copy(tree, palette, node_width)
    graph.graph["ranksep"] = "1.0"
    for _, _, data in graph.edges(data=True):
        data["label"] = ""

    measurements = tree.graph["measurements"]
    measurement_index = {
        measurement: index for index, measurement in enumerate(measurements, start=1)
    }
    edge_fontsize = 7.0 * sqrt(node_size / 300.0)

    agraph = to_agraph(graph)
    agraph.layout(prog="dot")
    agraph.graph_attr["dpi"] = str(dpi)
    node_positions = {
        str(node): tuple(
            float(value) for value in cast(Any, node).attr["pos"].split(",")
        )
        for node in agraph.nodes()
    }
    width, height = (
        float(v) for v in agraph.graph_attr["bb"].replace(",", " ").split()[2:]
    )

    png = cast(bytes, agraph.draw(format="png", prog="nop"))
    image = mpimg.imread(BytesIO(png))
    if axis is None:
        fig, ax = plt.subplots(figsize=(10, 7))
        fig.subplots_adjust(right=0.7)
    else:
        fig = None
        ax = axis
    ax.imshow(image, extent=(0, width, 0, height), origin="upper", zorder=0)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.set_axis_off()

    if annotate_edges:
        label_groups: list[
            tuple[list[Any], tuple[float, float], tuple[float, float]]
        ] = []
        for source, target, data in tree.edges(data=True):
            edge_measurements = data["measurement"]
            if not isinstance(edge_measurements, list):
                edge_measurements = [edge_measurements]
            outcomes = data.get("outcome", 0)
            if not isinstance(outcomes, list):
                outcomes = [outcomes]
            tokens: list[tuple[str, str]] = []
            for index, (measurement, outcome) in enumerate(
                zip(edge_measurements, outcomes, strict=True),
            ):
                if index:
                    tokens.append((", ", "dimgray"))
                tokens.append(
                    (
                        str(measurement_index[measurement]),
                        OUTCOME_COLORS.get(int(outcome), "black"),
                    ),
                )
            sx, sy = node_positions[str(source)]
            tx, ty = node_positions[str(target)]
            dx, dy = tx - sx, ty - sy
            length = hypot(dx, dy)
            if length == 0:
                continue
            unit = (dx / length, dy / length)
            midpoint = ((sx + tx) / 2, (sy + ty) / 2)
            angle = degrees(atan2(dy, dx))
            texts = [
                ax.text(
                    midpoint[0],
                    midpoint[1],
                    text,
                    rotation=angle,
                    rotation_mode="anchor",
                    ha="center",
                    va="center",
                    fontsize=edge_fontsize,
                    color=color,
                    zorder=5,
                )
                for text, color in tokens
            ]
            label_groups.append((texts, unit, midpoint))

        # Space the tokens along the (rotated) edge direction using their
        # measured widths, so the whole label stays on one line. The font
        # is first rescaled from Graphviz points to display points (the
        # rendered image is scaled to the axes), and widths are measured
        # on an unrotated scratch text (a rotated text's window extent is
        # its axis-aligned bounding box, not its along-edge width).
        canvas_fig = ax.figure
        canvas_fig.canvas.draw()
        origin_px = ax.transData.transform((0, 0))
        unit_px = ax.transData.transform((1, 0))[0] - origin_px[0]
        display_fontsize = edge_fontsize * unit_px * 72 / canvas_fig.dpi
        scratch = ax.text(0, 0, "", fontsize=display_fontsize, alpha=0)
        for texts, _, _ in label_groups:
            for text in texts:
                text.set_fontsize(display_fontsize)
        canvas_fig.canvas.draw()
        renderer = cast(Any, canvas_fig.canvas).get_renderer()
        for texts, unit, midpoint in label_groups:
            widths = []
            for text in texts:
                scratch.set_text(text.get_text())
                widths.append(
                    scratch.get_window_extent(renderer).width / unit_px,
                )
            cursor = -sum(widths) / 2
            for text, text_width in zip(texts, widths, strict=True):
                offset = cursor + text_width / 2
                text.set_position(
                    (midpoint[0] + unit[0] * offset, midpoint[1] + unit[1] * offset),
                )
                cursor += text_width
        scratch.remove()

    _add_legends(
        ax,
        palette,
        _shown_measurements(tree) if annotate_edges else (),
        OUTCOME_COLORS if annotate_edges else None,
        shown_types=_shown_types(tree),
    )

    if fig is not None:
        plt.show()
        plt.close(fig)


def policy_subgraph(
    game: Core | nx.DiGraph,
    policy: Mapping[tuple[int, int], tuple[int, ...]],
    *,
    single_trajectory: bool = False,
) -> nx.DiGraph:
    """DiGraph of only the nodes/edges traversed under ``policy``.

    ``game`` is a compact core (``build_core``) or a DiGraph carrying one.
    Traversal follows the union of tied actions in ``policy`` from the
    root; edge labels list only the traversed measurement indices. With
    ``single_trajectory``, only the first tied action at each state is
    followed (one measurement per depth along any path).
    """
    core = game if isinstance(game, dict) else game.graph.get("core")
    if core is None:
        msg = "policy_subgraph requires a compact core (build_core)"
        raise ValueError(msg)
    node_belief, node_depth = core["node_belief"], core["node_depth"]
    indptr = core["indptr"]
    e_child, e_meas = core["edge_child"], core["edge_meas"]
    e_out, e_prob = core["edge_outcome"], core["edge_prob"]
    measurements = core["measurements"]
    belief_states = core["belief_states"]
    sizes = core["belief_sizes"]
    converged = core["converged"]

    visited: set[int] = {core["root"]}
    queued: set[int] = {core["root"]}
    stack = [core["root"]]
    merged: dict[tuple[int, int], list] = {}
    while stack:
        src = stack.pop()
        actions = policy.get((int(node_belief[src]), int(node_depth[src])), ())
        if not actions:
            continue
        allowed = {actions[0]} if single_trajectory else set(actions)
        for e in range(indptr[src], indptr[src + 1]):
            if int(e_meas[e]) not in allowed:
                continue
            dst = int(e_child[e])
            visited.add(dst)
            if dst not in queued:
                queued.add(dst)
                stack.append(dst)
            entry = merged.get((src, dst))
            if entry is None:
                merged[(src, dst)] = [
                    [int(e_meas[e])],
                    [int(e_out[e])],
                    float(e_prob[e]),
                ]
            else:
                entry[0].append(int(e_meas[e]))
                entry[1].append(int(e_out[e]))

    graph = nx.DiGraph(model="balance-puzzle Bayesian game graph")
    graph.graph.update(
        counterfeit_type=None,
        counterfeit_count=core["counterfeit_count"],
        measurements=measurements,
        belief_states=belief_states,
        root=core["root"],
        core=core,
    )
    for node in sorted(visited):
        bid = int(node_belief[node])
        graph.add_node(
            node,
            belief_state=belief_states[bid],
            belief_index=bid,
            depth=int(node_depth[node]),
            identified=sizes[bid] == 1,
            converged=bool(converged[node]),
        )
    for (src, dst), (indices, outcomes, probability) in merged.items():
        meas = [measurements[i] for i in indices]
        graph.add_edge(
            src,
            dst,
            measurement=meas[0] if len(meas) == 1 else meas,
            outcome=outcomes[0] if len(meas) == 1 else outcomes,
            probability=probability,
            measurement_indices=indices[0] if len(meas) == 1 else indices,
        )
    return graph


def plot_policy(
    game: Core | nx.DiGraph,
    policy: Mapping[tuple[int, int], tuple[int, ...]],
    coins: Sequence[str],
    axis: Axes | None = None,
    annotate_edges: bool = False,
    single_trajectory: bool = False,
    node_size: float = 200.0,
    dpi: int = 300,
) -> None:
    """Plot only the part of the game actually traversed under ``policy``.

    With ``single_trajectory``, only the first tied action at each state
    is followed, giving one measurement per depth along any path.
    """
    plot_tree_dot(
        policy_subgraph(game, policy, single_trajectory=single_trajectory),
        coins,
        axis,
        annotate_edges=annotate_edges,
        node_size=node_size,
        dpi=dpi,
    )
