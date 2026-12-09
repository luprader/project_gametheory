"""Plotting for the type-specific balance-puzzle tree."""

from collections.abc import Mapping, Sequence
from io import BytesIO
from math import pi, sqrt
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

type Color = tuple[float, float, float, float]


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


def plot_tree(
    tree: nx.DiGraph,
    coins: Sequence[str],
    axis: Axes | None = None,
    show_annotations: bool = True,
    node_size: float = 200.0,
    dpi: int = 300,
    layout_engine: str = "twopi",
) -> None:
    """Plot a type-specific tree using twopi positioning."""
    if tree.number_of_nodes() == 0:
        msg = "cannot plot an empty tree"
        raise ValueError(msg)

    belief_states = possible_belief_states(
        coins,
        tree.graph["counterfeit_count"],
    )
    palette = type_palette(belief_states)
    graph = tree.copy()
    graph.graph["ranksep"] = "1.0"
    node_width = 2 * sqrt(node_size / pi) / 72
    edge_fontsize = 7.0 * sqrt(node_size / 300.0)
    cellpadding = edge_fontsize / 7.0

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

    measurements = tree.graph["measurements"]
    measurement_index = {
        measurement: index for index, measurement in enumerate(measurements, start=1)
    }
    edge_labels = {}
    for source, target, data in graph.edges(data=True):
        data["label"] = ""
        if not show_annotations:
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
    if show_annotations:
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

    if show_annotations:
        fontsize = legend_fontsize(ax)
        handles, labels = palette_legend_handles(palette)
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
        ax.legend(
            handles=[
                Line2D([0], [0], color="dimgray", linewidth=1.5) for _ in measurements
            ],
            labels=[
                f"{index}: {format_measurement(measurement)}"
                for index, measurement in enumerate(measurements, start=1)
            ],
            title="Measurements",
            fontsize=fontsize,
            title_fontsize=fontsize,
            loc="lower left",
            bbox_to_anchor=(1.0, 0.0),
        )

    if fig is not None:
        plt.show()
        plt.close(fig)
