"""Plotting for the type-specific balance-puzzle tree."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from networkx.drawing.nx_agraph import graphviz_layout

from balance_puzzle import (
    BeliefState,
    Measurement,
    possible_belief_states,
)


def format_measurement(measurement: Measurement) -> str:
    """Format a measurement as two braced pans."""
    left, right = measurement
    return f"{{{', '.join(left)}}} vs {{{', '.join(right)}}}"


def format_belief_state(belief_state: BeliefState) -> str:
    """Format a belief state as braced, concatenated counterfeit scenarios."""
    scenarios = ("".join(scenario) for scenario in belief_state)
    return "{" + ", ".join(scenarios) + "}"


def plot_tree(tree: nx.DiGraph, coins: Sequence[str]) -> None:
    """Plot a type-specific tree using graphviz positioning."""
    if tree.number_of_nodes() == 0:
        msg = "cannot plot an empty tree"
        raise ValueError(msg)

    belief_states = possible_belief_states(
        coins,
        tree.graph["counterfeit_count"],
    )
    cmap = plt.get_cmap("viridis")
    color_steps = (
        [0.5]
        if len(belief_states) == 1
        else [index / (len(belief_states) - 1) for index in range(len(belief_states))]
    )
    state_colors = {
        state: cmap(step)
        for state, step in zip(belief_states, color_steps, strict=True)
    }

    node_beliefs = nx.get_node_attributes(tree, "belief_state")
    present_states = set(node_beliefs.values())

    measurements = tree.graph["measurements"]
    measurement_index = {
        measurement: index for index, measurement in enumerate(measurements, start=1)
    }
    edge_labels = {}
    for source, target, data in tree.edges(data=True):
        edge_measurements = data["measurement"]
        if not isinstance(edge_measurements, list):
            edge_measurements = [edge_measurements]
        edge_labels[source, target] = ", ".join(
            f"{measurement_index[measurement]}" for measurement in edge_measurements
        )

    pos = graphviz_layout(tree, prog="twopi")
    x_coordinates = [float(x) for x, _ in pos.values()]
    y_coordinates = [float(y) for _, y in pos.values()]
    longest_label = max(
        (len(label) for label in edge_labels.values()),
        default=1,
    )
    padding_points = max(32.0, longest_label * 2.5)
    x_min, x_max = min(x_coordinates), max(x_coordinates)
    y_min, y_max = min(y_coordinates), max(y_coordinates)
    graph_width_inches = (x_max - x_min + 2 * padding_points) / 72
    graph_height_inches = (y_max - y_min + 2 * padding_points) / 72

    state_legend_labels = [
        format_belief_state(state) for state in belief_states if state in present_states
    ]
    measurement_legend_labels = [
        f"{index}: {format_measurement(measurement)}"
        for index, measurement in enumerate(measurements, start=1)
    ]
    legend_labels = (*state_legend_labels, *measurement_legend_labels)
    legend_width_inches = max(
        2.4,
        max((len(label) * 0.075 + 0.5 for label in legend_labels), default=2.4),
    )
    state_legend_height = max(1.5, len(state_legend_labels) * 0.24 + 0.6)
    measurement_legend_height = max(
        1.2,
        len(measurement_legend_labels) * 0.24 + 0.6,
    )
    axes_width_fraction = 0.76
    figure_size = (
        max(8.0, graph_width_inches / axes_width_fraction + legend_width_inches),
        max(
            6.0,
            graph_height_inches + 1.0,
            state_legend_height + measurement_legend_height,
        ),
    )
    fig, ax = plt.subplots(figsize=figure_size)

    nx.draw_networkx_edges(tree, pos, arrows=True, ax=ax)
    nx.draw_networkx_nodes(
        tree,
        pos,
        node_color=[state_colors[node_beliefs[node]] for node in tree],
        ax=ax,
    )
    nx.draw_networkx_edge_labels(
        tree,
        pos,
        edge_labels=edge_labels,
        ax=ax,
        rotate=False,
    )

    state_legend = ax.legend(
        handles=[
            Patch(
                facecolor=state_colors[state],
                edgecolor="black",
                label=format_belief_state(state),
            )
            for state in belief_states
            if state in present_states
        ],
        title="Belief states",
        loc="upper right",
        bbox_to_anchor=(1.02, 1.0),
    )
    ax.add_artist(state_legend)
    measurement_anchor = 1.0 - (state_legend_height + 0.2) / figure_size[1]
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="dimgray",
                linewidth=1.5,
                label=label,
            )
            for label in measurement_legend_labels
        ],
        title="Measurements",
        loc="upper right",
        bbox_to_anchor=(1.02, measurement_anchor),
    )
    ax.set_xlim(x_min - padding_points, x_max + padding_points)
    ax.set_ylim(y_min - padding_points, y_max + padding_points)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.tight_layout(rect=(0, 0, axes_width_fraction, 1))
    plt.show()
    plt.close(fig)
