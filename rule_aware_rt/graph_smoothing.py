"""Graph smoothing (notebook 01, section 5) as PyG layers, with an optional second hop (E17).

One hop is the published baseline S03: each candidate's TF-IDF score plus a weighted mean of its neighbours'
scores, one mean per link type (calls, siblings, co-change), with weights chosen on training issues:

    h1(f) = alpha * mean_calls(s)(f) + beta * mean_siblings(s)(f) + gamma * mean_cochange(s)(f)
    s'(f) = s(f) + h1(f)

Two hops apply the same mixture again to h1, in the spirit of LightGCN (course L11): propagate the scores
layer by layer with no learned transform and sum the layers, so neighbours of neighbours count too:

    h2 = mixture(h1),    s''(f) = s(f) + h1(f) + delta * h2(f)

delta = 0 is S03 exactly, so E17 changes one factor. `mean` is the weighted mean of notebook 01's
`neighbour_mean`: sum of w * s over incoming links divided by the sum of w (0 for a function with no links).
"""

import torch
from torch import nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import from_scipy_sparse_matrix, scatter


class NeighbourMean(MessagePassing):
    """Weighted mean of a scalar score over each node's neighbours along one link type."""

    def __init__(self):
        super().__init__(aggr="add")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        total = self.propagate(edge_index, x=x.unsqueeze(-1), edge_weight=edge_weight).squeeze(-1)
        deg = scatter(edge_weight, edge_index[1], dim=0, dim_size=x.size(0), reduce="sum")
        return torch.where(deg > 0, total / deg.clamp_min(1e-300), torch.zeros_like(total))

    def message(self, x_j: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        return edge_weight.unsqueeze(-1) * x_j


class GraphSmoothing(nn.Module):
    """s + sum over hops k of hop_weights[k] * h_k, where h_k = sum over link types r of w_r * mean_r(h_{k-1})."""

    def __init__(self, link_weights: dict, hop_weights=(1.0,)):
        super().__init__()
        self.link_weights = dict(link_weights)
        self.hop_weights = tuple(hop_weights)
        self.mean = NeighbourMean()

    def hops(self, s: torch.Tensor, graphs: dict) -> list:
        """[h_1, ..., h_K] for K = len(hop_weights); `graphs` maps a link type to (edge_index, edge_weight)."""
        out, h = [], s
        for _ in self.hop_weights:
            h = sum(w * self.mean(h, *graphs[r]) for r, w in self.link_weights.items() if w)
            h = h if torch.is_tensor(h) else torch.zeros_like(s)
            out.append(h)
        return out

    def forward(self, s: torch.Tensor, graphs: dict) -> torch.Tensor:
        return s + sum(c * h for c, h in zip(self.hop_weights, self.hops(s, graphs)))


def graph_from_scipy(a) -> tuple:
    """(edge_index, edge_weight) of a scipy sparse adjacency A, so that NeighbourMean computes (A @ s) / rowsum(A).

    Entry A[i, j] becomes the message j -> i. Weights are float64 to match notebook 01's numpy sums.
    """
    edge_index, edge_weight = from_scipy_sparse_matrix(a)
    return edge_index.flip(0), edge_weight.to(torch.float64)
