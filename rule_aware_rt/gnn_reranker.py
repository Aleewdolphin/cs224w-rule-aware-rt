"""E33: a small relational GNN that re-ranks one issue's shortlist on top of RT's saved scores.

One graph per issue. Nodes are the issue's shortlisted candidate functions; node features are label-free columns
(RT's score and rank, TF-IDF's score and rank, each standardised within the issue). Edges are typed (calls, same
class, same file, co-change, one-link rule links, chain-rule links), so the graph is a multi-relational graph.

CS224W terms:
    message passing      each layer, every node aggregates (mean) messages from its in-neighbours
    relational GNN       RGCNConv: one weight matrix per edge type, plus a root (self) weight
    skip connections     h_{l+1} = h_l + ReLU(conv(h_l)) (same node across layers), and the output is
                         RT's standardised score + a learned correction, so with a zero correction the model is RT
    listwise loss        per issue, softmax over the shortlist, cross-entropy on the changed functions

With no edges, RGCNConv reduces to its root weight (a per-node linear layer), so the same class with an empty edge
set is the "features only" MLP control with the same parameter count.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import RGCNConv
from torch_geometric.utils import scatter, softmax


def standardise(v: np.ndarray) -> np.ndarray:
    """z-score within one issue (0 if the issue's values are all equal)."""
    v = np.asarray(v, dtype=np.float64)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def rank_pct(v: np.ndarray) -> np.ndarray:
    """Rank of each value from the top (0 = highest), divided by the shortlist size, in [0, 1)."""
    v = np.asarray(v, dtype=np.float64)
    order = np.argsort(-v, kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    return r / len(v)


def issue_graph(rt: np.ndarray, tfidf: np.ndarray, label: np.ndarray, edges: dict[int, tuple[np.ndarray, np.ndarray]],
                **meta) -> Data:
    """One issue as a PyG graph. `edges[r] = (src, dst)`: positions in the shortlist; a message goes src -> dst."""
    x = np.stack([standardise(rt), rank_pct(rt), standardise(tfidf), rank_pct(tfidf)], axis=1)
    src, dst, typ = [], [], []
    for r, (s, d) in sorted(edges.items()):
        src.append(np.asarray(s, np.int64)); dst.append(np.asarray(d, np.int64)); typ.append(np.full(len(s), r))
    ei = np.stack([np.concatenate(src), np.concatenate(dst)]) if src else np.zeros((2, 0), np.int64)
    et = np.concatenate(typ) if typ else np.zeros(0, np.int64)
    return Data(x=torch.tensor(x, dtype=torch.float32), base=torch.tensor(x[:, 0], dtype=torch.float32),
                y=torch.tensor(np.asarray(label, bool)), edge_index=torch.tensor(ei, dtype=torch.long),
                edge_type=torch.tensor(et, dtype=torch.long), num_nodes=len(rt), **meta)


class GNNReranker(nn.Module):
    def __init__(self, in_dim: int, num_relations: int, hidden: int = 32, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(RGCNConv(hidden, hidden, num_relations=max(num_relations, 1), aggr="mean")
                                   for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)   # starts as RT's own ranking
        nn.init.zeros_(self.out.bias)

    def forward(self, data) -> torch.Tensor:
        h = torch.relu(self.inp(data.x))
        for conv in self.convs:
            h = h + self.drop(torch.relu(conv(h, data.edge_index, data.edge_type)))
        return data.base + self.out(h).squeeze(-1)


def listwise_loss(scores: torch.Tensor, y: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """Mean over issues with a changed function of -mean log softmax(score) over its changed functions."""
    logp = torch.log(softmax(scores, batch) + 1e-12)
    yf = y.float()
    per_issue = scatter(-logp * yf, batch, reduce="sum") / scatter(yf, batch, reduce="sum").clamp(min=1)
    has = scatter(yf, batch, reduce="sum") > 0
    return per_issue[has].mean()


@dataclass
class TrainConfig:
    hidden: int = 32
    layers: int = 2
    dropout: float = 0.1
    lr: float = 0.01
    weight_decay: float = 1e-4
    max_epochs: int = 200
    patience: int = 20


def train_reranker(train: list[Data], stop: list[Data], num_relations: int, seed: int,
                   cfg: TrainConfig = TrainConfig()) -> GNNReranker:
    """Full-batch training on `train` issues; keep the epoch with the lowest listwise loss on `stop` issues."""
    torch.manual_seed(seed)
    model = GNNReranker(train[0].x.shape[1], num_relations, cfg.hidden, cfg.layers, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    tr, st = Batch.from_data_list(train), Batch.from_data_list(stop)
    with torch.no_grad():
        model.eval()
        best, best_state, bad = listwise_loss(model(st), st.y, st.batch).item(), copy.deepcopy(model.state_dict()), 0
    for _ in range(cfg.max_epochs):
        model.train()
        opt.zero_grad()
        listwise_loss(model(tr), tr.y, tr.batch).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            loss = listwise_loss(model(st), st.y, st.batch).item()
        if loss < best - 1e-6:
            best, best_state, bad = loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict(model: GNNReranker, graphs: list[Data]) -> list[np.ndarray]:
    b = Batch.from_data_list(graphs)
    s = model(b).numpy()
    return [s[b.ptr[i]:b.ptr[i + 1]] for i in range(len(graphs))]
