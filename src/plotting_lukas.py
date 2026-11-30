"""Circular plotting for the type-specific balance-puzzle tree."""

from collections.abc import Sequence
from math import asin, cos, pi, sin
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from balance_puzzle import Measurement


def plot_tree_circular(
    tree: nx.DiGraph,
    *,
    output_path: str | Path | None = None,
    show: bool = False,
    node_size: int = 600,
    node_diameter: float = 0.4,
    arc_length_factor: float = 1.2,
) -> None:
    """Plot depth layers in depth-1 angular sectors around the root.

    Each sibling arc has length ``arc_length_factor * node_diameter *
    sibling_count``. Descendants stay within the sector of their depth-1
    ancestor.
    """
    if tree.number_of_nodes() == 0:
        msg = "cannot plot an empty tree"
        raise ValueError(msg)
    if node_diameter <= 0 or arc_length_factor <= 0:
        msg = "node_diameter and arc_length_factor must be positive"
        raise ValueError(msg)

    measurements: Sequence[Measurement] = tree.graph.get(
        "measurements",
        tuple(sorted({data["measurement"] for _, _, data in tree.edges(data=True)})),
    )
    measurement_index = {
        measurement: index for index, measurement in enumerate(measurements, start=1)
    }

    layers: dict[int, list[int]] = {}
    for node, data in tree.nodes(data=True):
        layers.setdefault(data["depth"], []).append(node)
    for nodes in layers.values():
        nodes.sort()

    root = next(node for node, degree in tree.in_degree() if degree == 0)
    root_angle = pi / 2
    positions = {root: (0.0, 0.0)}
    children = {node: sorted(tree.successors(node)) for node in tree}
    first_layer = children[root]
    max_depth = max(layers)
    branch_by_node = {root: root}
    first_layer_spacing = 2 * pi / len(first_layer) if first_layer else 2 * pi
    first_angle = root_angle - pi + first_layer_spacing / 2

    if first_layer:
        first_radius = max(
            2 * node_diameter,
            arc_length_factor * node_diameter * len(first_layer) / (2 * pi),
        )
        for index, node in enumerate(first_layer):
            angle = first_angle + index * first_layer_spacing
            positions[node] = (first_radius * cos(angle), first_radius * sin(angle))
            branch_by_node[node] = node

    for depth in range(2, max_depth + 1):
        groups: dict[int, list[int]] = {}
        for node in layers[depth]:
            branch = branch_by_node[tree.predecessors(node).__next__()]
            groups.setdefault(branch, []).append(node)
        for nodes in groups.values():
            nodes.sort()

        previous_radius = max(
            (positions[node][0] ** 2 + positions[node][1] ** 2) ** 0.5
            for node in layers[depth - 1]
        )
        radius = max(
            previous_radius + 2 * node_diameter,
            *(
                arc_length_factor
                * node_diameter
                * len(nodes)
                / (2 * pi / len(first_layer))
                for nodes in groups.values()
            ),
        )

        for branch, nodes in groups.items():
            branch_angle = first_angle + first_layer.index(branch) * first_layer_spacing
            sector_width = 2 * pi / len(first_layer)
            edge_margin = asin(min(1.0, node_diameter / (2 * radius)))
            realized_width = max(0.0, sector_width - 2 * edge_margin)
            if len(nodes) == 1:
                node_angles = (branch_angle,)
            else:
                start_angle = branch_angle - realized_width / 2
                spacing = realized_width / (len(nodes) - 1)
                node_angles = tuple(
                    start_angle + index * spacing for index in range(len(nodes))
                )
            for node, angle in zip(nodes, node_angles, strict=True):
                positions[node] = (radius * cos(angle), radius * sin(angle))
                branch_by_node[node] = branch

    max_radius = max((x * x + y * y) ** 0.5 for x, y in positions.values())
    diameter = max(12.0, 2 * (max_radius + 1.0))
    fig, ax = plt.subplots(figsize=(diameter + 7, diameter))

    nx.draw_networkx_edges(
        tree,
        positions,
        ax=ax,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=10,
        node_size=node_size,
        alpha=0.55,
    )
    nx.draw_networkx_nodes(
        tree,
        positions,
        ax=ax,
        node_size=node_size,
        node_color=[
            "#2a8c36" if len(tree.nodes[node]["belief_state"]) == 1 else "#9ecae1"
            for node in tree
        ],
    )
    node_labels = {
        node: "{" + ", ".join(sorted(data["belief_state"])) + "}"
        for node, data in tree.nodes(data=True)
    }
    nx.draw_networkx_labels(
        tree,
        positions,
        labels=node_labels,
        ax=ax,
        font_size=8,
    )
    edge_labels = {
        (source, target): f"M{measurement_index[data['measurement']]}"
        for source, target, data in tree.edges(data=True)
    }
    nx.draw_networkx_edge_labels(
        tree,
        positions,
        edge_labels=edge_labels,
        ax=ax,
        font_size=7,
        rotate=False,
        label_pos=0.5,
    )

    legend = "\n".join(
        f"M{index}: {{{', '.join(left)}}} vs {{{', '.join(right)}}}"
        for index, (left, right) in enumerate(measurements, start=1)
    )
    ax.text(
        1.02,
        1.0,
        "Measurements\n" + legend,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        family="monospace",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
        clip_on=False,
    )

    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.tight_layout(rect=(0, 0, 0.78, 1))
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
