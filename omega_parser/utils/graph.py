from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
from tqdm.std import tqdm

from ..logger import logger


def is_connected(
    G: nx.DiGraph,
    parent_node: str,
    child_node: str,
    max_distance: Optional[int] = None,
) -> bool:
    """
    Checks if parent_node and child_node are connected
    in the directed graph. If max_distance is specified
    then the distance between nodes is also checked - if
    it exceeds max_distance then two nodes are not connected.

    Args:
        G (nx.DiGraph):
            Directed graph.
        parent_node (str):
            Parent node name.
        child_node (str):
            Parent node name.
        max_distance (Optional[int], optional):
            Max distance. Defaults to None.

    Returns:
        bool:
            Whether parent_node and child_node are connected.
    """
    try:
        distance = nx.shortest_path_length(G, parent_node, child_node)
        return distance <= max_distance if max_distance is not None else True
    except nx.NetworkXNoPath:
        return False


def get_leaf_nodes(G: nx.DiGraph, start_node: str) -> List[str]:
    """
    Finds all leaf nodes for a start_node in a directed graph.

    Args:
        G (nx.DiGraph):
            Directed graph.
        start_node (str):
            Mode to search leaf nodes for.

    Returns:
        List[str]:
            List of leaf nodes.
    """
    # Include start node and all its descendants
    reachable_nodes = {start_node} | nx.descendants(G, start_node)

    # Among reachable nodes, find those with out‑degree 0
    leaf_nodes = [node for node in reachable_nodes if G.out_degree(node) == 0]

    return sorted(leaf_nodes)


def get_roots(G: nx.DiGraph) -> List[str]:
    """
    Gets a root for each connectivity component found in the directed graph.
    The graph is assumed to be a pack of possibly mutltiple trees.

    Args:
        G (nx.DiGraph):
            Directed graph to be processed

    Raises:
        nx.NetworkXError:
            If there are any cycles in the undirected form of a graph.
            If there are multiple roots for some tree in the graph.

    Returns:
        List[str]:
            List of roots, each one for a separate tree.
    """

    nodes = list(G.nodes)
    node_id = {k: i for i, k in enumerate(nodes)}

    is_visited = [False for _ in range(G.number_of_nodes())]
    roots = []

    for i in range(G.number_of_nodes()):

        if is_visited[i]:
            continue

        group = [(i, i)]
        _roots = []

        while group:

            ni1, ni2 = group.pop()
            is_visited[ni2] = True
            n1, n2 = nodes[ni1], nodes[ni2]

            if G.in_degree(n2) == 0:
                _roots.append(n2)

            for n in list(G.predecessors(n2)) + list(G.successors(n2)):
                if n == n1:
                    continue
                if is_visited[node_id[n]]:
                    msg = "Undirected form of the graph has cycles"
                    logger.error(msg)
                    raise nx.NetworkXError(msg)
                group.append((ni2, node_id[n]))

        roots.append(_roots)

    extra_roots = [k for k in roots if len(k) > 1]
    if extra_roots:
        msg = f"Found {len(extra_roots)} trees with multiple roots: {extra_roots}"
        logger.error(msg)
        raise nx.NetworkXError(msg)

    return [k[0] for k in roots]


def get_parents_connectivity_matrix(
    G: nx.DiGraph,
    start_node: Optional[str] = None,
    nodes_order: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Forms a parents connectivity matrix for a subtree of an input graph
    (starting from start_node) which tells what are the parents for each
    node in the graph. For example if M(i, j) == 1 then node with ID i has
    a parent node with ID j in the subtree. The input graph is assumed to be
    a single tree.

    Args:
        G (nx.DiGraph):
            Graph to be processed
        nodes_order (Optional[List[str]], optional):
            Order of nodes in graph. If None then the order is derived
            from the graph. Defaults to None.
        start_node(Optional[str], optional):
            Starting node of a subtree. If None then the root node
            is used as a starting node.

    Raises:
        ValueError:
            If nodes in `nodes_order` are not the same as in graph `G`.

    Returns:
        np.ndarray:
            Parents connectivity matrix
    """

    roots = get_roots(G)

    if len(roots) > 1:
        msg = "Found multiple trees in the graph. Only one is allowed"
        logger.error(msg)
        raise nx.NetworkXError(msg)

    if nodes_order:
        if set(nodes_order) != set(G.nodes):
            msg = "Set of nodes in `nodes_order` is not the same as a set of nodes in the graph `G`"
            logger.error(msg)
            raise nx.NetworkXError(msg)
        nodes = nodes_order.copy()
    else:
        nodes = list(G.nodes)

    if start_node is None:
        start_node = roots[0]

    if start_node not in G.nodes:
        msg = f"start_node is not a part of the graph"
        logger.error(msg)
        raise nx.NetworkXError(msg)

    matrix = np.eye(len(nodes))
    node_id = {k: i for i, k in enumerate(nodes)}

    current = [(node_id[start_node], node_id[start_node])]

    while current:

        ni1, ni2 = current.pop()
        matrix[ni2, :] = matrix[ni1, :].copy()
        matrix[ni2, ni1] = 1
        matrix[ni2, ni2] = 1
        for n in G.successors(nodes[ni2]):
            current.append((ni2, node_id[n]))

    return matrix


def get_connectivity_matrix(
    G: nx.DiGraph,
    nodes_order: Optional[List[str]] = None,
    parent_value: int = -1,
    self_value: int = 1,
    child_value: int = 0,
) -> np.ndarray:
    """
    Forms a connectivity matrix for an input tree which tells what
    are the parents and children for each node. For example:
    - M(i, j) == parent_value → node with ID i has a parent node with ID j
    - M(i, j) == child_value → node with ID i has a child node with ID j

    Args:
        G (nx.DiGraph):
            Graph to be processed
        nodes_order (Optional[List[str]], optional):
            Order of nodes in graph. If None then the order is derived
            from the graph. Defaults to None.
        parent_value(int, optional):
            Parent flag value
        self_value(int, optional):
            Self flag value
        child_value(int, optional):
            Child flag value

    Raises:
        ValueError:
            If nodes in `nodes_order` are not the same as in graph `G`.

    Returns:
        np.ndarray:
            Connectivity matrix
    """

    roots = get_roots(G)

    if len(roots) > 1:
        msg = "Found multiple trees in the graph. Only one is allowed"
        logger.error(msg)
        raise nx.NetworkXError(msg)

    if nodes_order:
        if set(nodes_order) != set(G.nodes):
            msg = "Set of nodes in `nodes_order` is not the same as a set of nodes in the graph `G`"
            logger.error(msg)
            raise nx.NetworkXError(msg)
        nodes = nodes_order.copy()
    else:
        nodes = list(G.nodes)
    matrix = np.eye(len(nodes)) * self_value
    node_id = {k: i for i, k in enumerate(nodes)}

    for parent_node, child_node in G.edges:

        matrix[node_id[child_node], node_id[parent_node]] = parent_value
        matrix[node_id[parent_node], node_id[child_node]] = child_value

    return matrix


def merge_graphs(G: nx.DiGraph, G2: nx.DiGraph) -> None:
    """
    Merges graphs G and G2 so that only new paths from G2 are added to G

    Args:
        G (nx.DiGraph):
            Main graph
        G2 (nx.DiGraph):
            Secondary graph
    """

    for edge in G2.edges:
        if any([node not in G.nodes for node in edge]):
            G.add_edges_from([edge])
