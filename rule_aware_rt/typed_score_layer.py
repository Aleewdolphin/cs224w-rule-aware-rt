"""E27: a score layer after RT with one learned scalar weight per link type (the small sibling of E33's RGCN).

One graph per issue (PyG `Data`): nodes are the issue's shortlisted candidates, typed edges link candidates of the
same shortlist. With b = RT's score standardised within the issue,

    final(f) = b(f) + sum_r  w_r * mean_{g -> f of type r} b(g)          (0 for a node with no type-r neighbour)

CS224W terms:
    relational message passing   one message type per edge type r, mean aggregation over in-neighbours (L9, R-GCN),
                                 here with a 1-dimensional message and one scalar weight w_r per relation instead of
                                 a weight matrix; one layer
    skip connection              RT's own score is carried through unchanged (the "root" weight is fixed at 1), so
                                 all w_r = 0 is exactly RT
    listwise loss                per issue, softmax over the shortlist, cross-entropy on the changed functions
                                 (torch_geometric.utils.softmax over the Batch vector)

The "one shared weight" arm (E26's layer) is the same class with all link types merged into one relation.
Parameters: R weights plus one temperature (the temperature changes no ranking; it only scales the loss).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter, softmax


def standardise(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def issue_graph(rt, label, edges: dict[int, tuple[np.ndarray, np.ndarray]], num_relations: int) -> Data:
    """One issue as a PyG graph. `edges[r] = (src, dst)` are shortlist positions; a message goes src -> dst.
    The per-relation neighbour means are precomputed once (`nb`, shape [n, R]), since b never changes."""
    n = len(rt)
    b = torch.tensor(standardise(rt), dtype=torch.float32)
    src, dst, typ = [], [], []
    for r, (s, d) in sorted(edges.items()):
        src.append(np.asarray(s, np.int64)); dst.append(np.asarray(d, np.int64)); typ.append(np.full(len(s), r))
    ei = torch.tensor(np.stack([np.concatenate(src), np.concatenate(dst)]) if src else np.zeros((2, 0), np.int64))
    et = torch.tensor(np.concatenate(typ) if typ else np.zeros(0, np.int64))
    return Data(base=b, y=torch.tensor(np.asarray(label, bool)), edge_index=ei, edge_type=et, num_nodes=n,
                nb=neighbour_means(b, ei, et, n, num_relations))


def neighbour_means(b: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor, n: int, R: int) -> torch.Tensor:
    """[n, R]: for each node and relation, the mean of b over its in-neighbours of that relation (0 if none).
    Mean aggregation is torch_geometric.utils.scatter(reduce="mean"), which gives 0 to nodes with no message."""
    out = torch.zeros(n, R)
    for r in range(R):
        m = edge_type == r
        if m.any():
            out[:, r] = scatter(b[edge_index[0, m]], edge_index[1, m], dim=0, dim_size=n, reduce="mean")
    return out


class TypedScoreLayer(nn.Module):
    def __init__(self, num_relations: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(num_relations))      # starts at RT
        self.log_tau = nn.Parameter(torch.zeros(()))           # loss temperature; no effect on ranking

    def forward(self, data) -> torch.Tensor:
        return data.base + data.nb @ self.w


@dataclass(frozen=True)
class FitConfig:
    steps: int = 300
    lr: float = 0.05
    l2: float = 1e-3        # on w only; fixed before the run, not tuned


def listwise_loss(score, y, batch, tau):
    p = softmax(score * tau, batch)
    logp = torch.log(p.clamp_min(1e-12))
    per_issue = scatter(-logp * y.float(), batch, reduce="sum") / scatter(y.float(), batch, reduce="sum").clamp_min(1)
    return per_issue.mean()


def fit(graphs: list[Data], num_relations: int, cfg: FitConfig = FitConfig()) -> TypedScoreLayer:
    """Full-batch Adam on the listwise loss over `graphs` (issues with no changed function in the shortlist carry no
    signal and are skipped). Deterministic: no sampling, no dropout."""
    torch.manual_seed(0)
    model = TypedScoreLayer(num_relations)
    graphs = [g for g in graphs if bool(g.y.any())]
    if not graphs:
        return model
    batch = Batch.from_data_list(graphs)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    for _ in range(cfg.steps):
        opt.zero_grad()
        loss = listwise_loss(model(batch), batch.y, batch.batch, model.log_tau.exp()) + cfg.l2 * (model.w ** 2).sum()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def predict(model: TypedScoreLayer, graphs: list[Data]) -> list[np.ndarray]:
    return [model(g).numpy().astype(np.float64) for g in graphs]
