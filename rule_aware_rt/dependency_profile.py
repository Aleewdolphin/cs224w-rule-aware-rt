"""E05: at what dependency level are the functions changed by one issue linked to each other?

For every pair of changed functions of an issue (and, as the control, for random pairs of the same issue's shortlisted
candidates) we record, using only facts dated strictly before the issue:

    call distance   shortest path in the undirected call graph over function lineages, 1..MAX_HOPS, else none.
                    The graph is a PyG `Data`; distances come from torch_geometric.utils.k_hop_subgraph
                    (CS224W: k-hop neighbourhood / receptive field of a k-layer GNN, L6-L7)
    same class      same class lineage
    same file       same file lineage
    same directory  same parent directory of the file
    same package    same top-level directory (a leading src/ or lib/ is skipped)
    co-change       the two lineages were changed in one commit before the issue (history, not structure)

`finest_level` orders the structural levels call-1 < call-2 < call-3 < class < file < directory < package < none.
Functions are versioned; everything is mapped to lineages (the first version of a chain of previous_version_id).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph, to_undirected

MAX_HOPS = 3
LEVELS = ["call-1", "call-2", "call-3", "same class", "same file", "same directory", "same package", "none"]


def lineage_roots(ids: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """roots[i] = first version of the chain row i belongs to. `prev[i]` is the row of the previous version or -1.
    Rows are ids (ids == arange)."""
    assert (ids == np.arange(len(ids))).all(), "ids must be row numbers"
    root = np.where(prev >= 0, prev, np.arange(len(prev)))
    while True:
        nxt = np.where(prev[root] >= 0, prev[root], root)
        if (nxt == root).all():
            return root
        root = nxt


def package_of(path: str) -> str:
    parts = [p for p in str(path).split("/") if p]
    if len(parts) > 1 and parts[0] in ("src", "lib"):
        parts = parts[1:]
    return parts[0] if len(parts) > 1 else ""   # a file at the root has no package


def directory_of(path: str) -> str:
    return str(path).rsplit("/", 1)[0]


def call_graph(caller_lin: np.ndarray, callee_lin: np.ndarray, num_nodes: int) -> Data:
    """Undirected call graph over lineages as a PyG Data (self-loops dropped)."""
    keep = caller_lin != callee_lin
    ei = torch.tensor(np.stack([caller_lin[keep], callee_lin[keep]]), dtype=torch.long)
    return Data(edge_index=to_undirected(ei, num_nodes=num_nodes), num_nodes=num_nodes)


def call_distances(g: Data, sources: np.ndarray, max_hops: int = MAX_HOPS) -> dict[int, dict[int, int]]:
    """{source: {node: hop distance}} for nodes within max_hops (source itself at 0), via k_hop_subgraph."""
    out = {}
    for s in np.unique(sources):
        dist = {int(s): 0}
        for h in range(1, max_hops + 1):
            subset, *_ = k_hop_subgraph(int(s), h, g.edge_index, num_nodes=g.num_nodes, flow="target_to_source")
            for v in subset.tolist():
                dist.setdefault(v, h)
        out[int(s)] = dist
    return out


def pair_levels(pairs: np.ndarray, dist: dict, cls: np.ndarray, fil: np.ndarray, dirs: np.ndarray, pkg: np.ndarray,
                cochange: set) -> pd.DataFrame:
    """One row per lineage pair (u, v). `cls`, `fil`, `dirs`, `pkg` are indexed by lineage (-1 / "" = none)."""
    rows = []
    for u, v in pairs:
        u, v = int(u), int(v)
        d = dist.get(u, {}).get(v)
        if d is None:
            d = dist.get(v, {}).get(u)
        same_cls = cls[u] >= 0 and cls[u] == cls[v]
        same_fil = fil[u] >= 0 and fil[u] == fil[v]
        same_dir = dirs[u] != "" and dirs[u] == dirs[v]
        same_pkg = pkg[u] != "" and pkg[u] == pkg[v]
        flags = [d == 1, d == 2, d == 3, same_cls, same_fil, same_dir, same_pkg]
        finest = next((LEVELS[k] for k, f in enumerate(flags) if f), "none")
        rows.append({"u": u, "v": v, "call_distance": d if d is not None else -1, "same_class": same_cls,
                     "same_file": same_fil, "same_directory": same_dir, "same_package": same_pkg,
                     "cochange_before": (min(u, v), max(u, v)) in cochange, "finest_level": finest})
    return pd.DataFrame(rows)
