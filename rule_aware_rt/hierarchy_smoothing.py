"""Hierarchy terms for the graph smoothing scorer (E19, E23), written as PyG message passing.

Graph smoothing (S03, notebook 01) scores a candidate function f as its TF-IDF score s(f) plus weighted neighbour
means over calls, siblings and co-change links. E19 and E23 add terms from levels ABOVE the function:

    score(f) = S03(f) + w_file * pool_file(s)(f) + w_dir * pool_dir(s)(f)            (E19)
    score(f) = S03(f) + w_file * pool_file(s)(f) + w_comp * pool_comp(s)(f)           (E23)

pool_g(s)(f) is the highest TF-IDF score among the OTHER candidate functions in f's group g (its file, its
directory, or its component of files). In CS224W terms this is one round of message passing on a bipartite
function-group graph: functions send their score up to their group (hierarchical pooling, a hard cluster
assignment as in DiffPool, with max as the permutation-invariant aggregation), and the group sends the pooled value
back down to each member (unpooling). The member's own score is left out, so the term says only "a nearby function
looks relevant", never repeats s(f). A function alone in its group gets 0.

Components (E23) are communities (Louvain, course lecture on community detection) of the folded file graph: the
bipartite file-commit graph projected onto files (co-change), plus call links between files.
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.nn import MessagePassing


class GroupMaxPool(MessagePassing):
    """Max of a scalar score over each group's members (members -> groups, aggregation max)."""

    def __init__(self):
        super().__init__(aggr="max", flow="source_to_target")

    def forward(self, x: torch.Tensor, member_index: torch.Tensor, n_groups: int) -> torch.Tensor:
        # bipartite edges member -> group; size=(n_members, n_groups)
        edge_index = torch.stack([torch.arange(len(member_index)), member_index])
        out = self.propagate(edge_index, x=(x.unsqueeze(-1), None), size=(len(x), n_groups))
        return out.squeeze(-1)

    def message(self, x_j: torch.Tensor) -> torch.Tensor:
        return x_j


_POOL = GroupMaxPool()


def pool_others(scores: np.ndarray, groups) -> np.ndarray:
    """For each item, the max score of the OTHER items in its group (0 when it is alone).

    Scores must be >= 0 (TF-IDF cosine), so 0 is the neutral value. Done with two max-pooling passes: the group max,
    then the group max with each group's arg-max member masked, which is the max over others for that member.
    """
    s = np.asarray(scores, dtype=np.float64)
    if len(s) == 0:
        return s.copy()
    if (s < 0).any():
        raise ValueError("pool_others expects non-negative scores")
    _, idx = np.unique(np.asarray(groups, dtype=object).astype(str), return_inverse=True)
    n_groups = int(idx.max()) + 1
    x = torch.from_numpy(s)
    gi = torch.from_numpy(idx.astype(np.int64))
    top1 = _POOL(x, gi, n_groups)
    # one arg-max member per group (lowest position among ties)
    order = np.lexsort((np.arange(len(s)), -s))
    _, at = np.unique(idx[order], return_index=True)   # first position of each group in score order
    first = order[at]
    is_top = np.zeros(len(s), bool)
    is_top[first] = True
    masked = x.clone()
    masked[torch.from_numpy(is_top)] = 0.0
    top2 = _POOL(masked, gi, n_groups)
    # members alone in their group: no other member, so 0
    sizes = np.bincount(idx, minlength=n_groups)
    out = np.where(is_top, top2[gi].numpy(), top1[gi].numpy())
    return np.where(sizes[idx] > 1, out, 0.0)


def shuffled_groups(groups, seed: int) -> np.ndarray:
    """The same group labels randomly reassigned to items: every group keeps its size (the control arm)."""
    g = np.asarray(groups, dtype=object)
    return g[np.random.default_rng(seed).permutation(len(g))]


def file_components(file_links: dict, seed: int = 0, resolution: float = 1.0) -> dict:
    """Louvain communities of the weighted file graph. `file_links` maps (kind, file_a, file_b) -> count; the kinds
    (co-change, calls) are added into one edge weight log1p(count) each. Returns {file path: component id}."""
    import networkx as nx

    g = nx.Graph()
    for (_kind, a, b), n in file_links.items():
        w = float(np.log1p(n))
        if g.has_edge(a, b):
            g[a][b]["weight"] += w
        else:
            g.add_edge(a, b, weight=w)
    comms = nx.community.louvain_communities(g, weight="weight", seed=seed, resolution=resolution) if len(g) else []
    comms = sorted((sorted(c) for c in comms), key=lambda c: c[0])
    return {f: k for k, c in enumerate(comms) for f in c}


def shuffled_components(comp: dict, seed: int) -> dict:
    """Files assigned to components at random, component sizes kept."""
    files = sorted(comp)
    labels = np.array([comp[f] for f in files])
    perm = np.random.default_rng(seed).permutation(len(files))
    return dict(zip(files, labels[perm].tolist()))


def component_labels(files, comp: dict) -> list:
    """Component label per candidate; a file with no pre-validation links is its own component."""
    return [f"c{comp[f]}" if f in comp else f"f:{f}" for f in files]
