"""Graph smoothing scorer (notebook 01's S03) as PyG message passing, plus the E21/E22 variants.

The baseline score of candidate f for one issue is

    s'(f) = s(f) + alpha * AGG_calls(s)(f) + beta * AGG_siblings(s)(f) + gamma * AGG_cochange(s)(f)

where s is the TF-IDF score and AGG is one round of message passing over one link type among the issue's
candidates (CS224W lecture 6: message = neighbour's score times the edge weight, aggregation = weighted mean;
the update adds it to the node's own score, like a skip/self term). It is one layer of a linear GNN with no
learned transform, the same family as SGC/APPNP propagation (lecture 8 "label/feature propagation").

E22 swaps the sibling aggregator: mean (GraphSAGE mean, lecture 6), sum (GIN's injective sum, lecture 7),
max (GraphSAGE pool), or an Adamic-Adar weighted mean (lecture 2 link-prediction heuristic: weight each sibling
by sum over common neighbours z of 1 / log deg(z), on the union of call and sibling links).
E21 keeps the aggregators but lets the issue's kind (has a Python traceback or not) choose (alpha, beta, gamma).
"""

from __future__ import annotations

import re
from itertools import product

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.nn import MessagePassing

from rule_aware_rt.metrics import rank_by_score

NOTEBOOK_GRID = (0.0, 0.1, 0.25, 0.5, 1.0)
AGGREGATORS = ("mean", "sum", "max", "adamic_adar")
TRACEBACK = re.compile(r"Traceback \(most recent call last\)|File \"[^\"]+\", line \d+")


class NeighbourAggregate(MessagePassing):
    """One propagation step: out[i] = AGG_{j in N(i)} w_ij * x_j, with 'mean' the WEIGHTED mean.

    Nodes without neighbours get 0 (notebook 01's neighbour_mean). Edges are given in both directions.
    """

    def __init__(self, aggr: str = "mean"):
        if aggr not in ("mean", "sum", "max"):
            raise ValueError(f"aggr must be mean, sum or max, got {aggr}")
        super().__init__(aggr="sum" if aggr == "mean" else aggr)
        self.mode = aggr

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 1)
        out = self.propagate(edge_index, x=x, w=edge_weight.view(-1, 1))
        if self.mode == "mean":
            deg = torch.zeros_like(x).index_add_(0, edge_index[1], edge_weight.view(-1, 1))
            out = torch.where(deg > 0, out / deg.clamp_min(1e-300), torch.zeros_like(out))
        if self.mode == "max":   # PyG fills isolated nodes with 0 already; keep that explicit
            has = torch.zeros(x.shape[0], dtype=torch.bool).index_fill_(0, edge_index[1], True).view(-1, 1)
            out = torch.where(has, out, torch.zeros_like(out))
        return out.view(-1)

    def message(self, x_j: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return w * x_j


def propagate(adj: sp.spmatrix, s: np.ndarray, aggr: str = "mean") -> np.ndarray:
    """Aggregate the scores `s` over a (symmetric, weighted) scipy adjacency among one issue's candidates."""
    coo = sp.coo_matrix(adj)
    keep = coo.data != 0
    # message from column j to row i: edge_index = [source j, target i]
    edge_index = torch.as_tensor(np.vstack([coo.col[keep], coo.row[keep]]), dtype=torch.long)
    w = torch.as_tensor(coo.data[keep], dtype=torch.float64)
    x = torch.as_tensor(np.asarray(s, dtype=np.float64))
    if edge_index.shape[1] == 0:
        return np.zeros(len(s))
    return NeighbourAggregate(aggr)(x, edge_index, w).numpy()


def adamic_adar(structure: sp.spmatrix, pairs: sp.spmatrix) -> sp.csr_matrix:
    """Adamic-Adar score sum_z 1/log(deg z) over common neighbours in `structure`, kept on the links of `pairs`.

    Neighbours of degree 1 cannot be common neighbours of two nodes, so log(1) = 0 never divides.
    """
    a = (sp.csr_matrix(structure) != 0).astype(np.float64)
    deg = np.asarray(a.sum(1)).ravel()
    inv = np.zeros_like(deg)
    inv[deg > 1] = 1.0 / np.log(deg[deg > 1])
    aa = (a @ sp.diags(inv) @ a).tocsr()
    mask = (sp.csr_matrix(pairs) != 0).astype(np.float64)
    return aa.multiply(mask).tocsr()


def has_traceback(text: str | None) -> bool:
    """True if the issue text contains a Python traceback (header or a 'File "...", line N' frame)."""
    return bool(TRACEBACK.search(text or ""))


def smooth(feat: dict, alpha: float, beta: float, gamma: float, sib: str = "mean") -> np.ndarray:
    """s + alpha * calls + beta * siblings(sib) + gamma * co-change, for one issue's precomputed features."""
    return feat["text"] + alpha * feat["calls"] + beta * feat[f"sib_{sib}"] + gamma * feat["cochange"]


def r10(feat: dict, scores: np.ndarray) -> float:
    """Recall@10 with notebook 01's ordering (score descending, ties by function id); gold are all in candidates."""
    top = rank_by_score(feat["ids"], scores)[:10]
    return float(np.isin(top, feat["gold"]).sum() / len(feat["gold"]))


def grid_search(feats: list[dict], sib: str = "mean", grid=NOTEBOOK_GRID, beta_grid=None) -> tuple[float, tuple]:
    """Notebook 01's search: best mean R@10 over `feats`; ties go to the smallest alpha + beta + gamma, then order.

    Returns (best R@10, (alpha, beta, gamma)). With no issues, returns (nan, (0, 0, 0)).
    """
    if not feats:
        return float("nan"), (0.0, 0.0, 0.0)
    beta_grid = grid if beta_grid is None else beta_grid
    found = []
    for a, b, g in product(grid, beta_grid, grid):
        found.append((np.mean([r10(f, smooth(f, a, b, g, sib)) for f in feats]), a, b, g))
    found.sort(key=lambda x: (-x[0], x[1] + x[2] + x[3]))
    best, a, b, g = found[0]
    return float(best), (a, b, g)
