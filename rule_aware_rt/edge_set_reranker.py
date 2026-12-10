"""E06: a learned graph re-ranker whose only changed factor is the edge set (none / raw / rules / raw+rules /
shuffled). It reuses E33's relational GNN (`gnn_reranker.GNNReranker`, two RGCNConv layers) and adds what E06 needs:

- `text_issue_graph`: the "separate graph model, not RT" condition. Node features are the text-match (TF-IDF)
  score and rank only, and the output is TF-IDF's standardised score + a learned correction, so RT's score never
  enters. (The other condition stacks on RT and uses `gnn_reranker.issue_graph` unchanged.)
- `shuffle_only`: shuffles the rule edge types of an issue and leaves the raw edge types real, so the control for
  "raw + rules" has exactly the same edges, degrees and raw graph, with only the rule links detached.
- `assign_folds`: random issue-level folds (as E33) or leave-one-repo-out folds (a robustness check).
- `protocol_verdict`: the team protocol's section 5 rule ("A beats B" only if the paired 95% interval excludes 0
  and A is ahead in at least 2 of the 3 seeds taken one at a time).

CS224W terms: one graph per issue, nodes = shortlisted functions, typed edges = a multi-relational graph, message
passing with mean aggregation, RGCNConv = relational GCN, skip connections around each layer and from the input
score to the output, listwise (softmax cross-entropy) loss per graph, issues batched as one disjoint graph.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from rule_aware_rt.gnn_reranker import rank_pct, standardise


def text_issue_graph(tfidf: np.ndarray, label: np.ndarray, edges: dict[int, tuple[np.ndarray, np.ndarray]]) -> Data:
    """One issue as a PyG graph with text-match features only (no RT score). `edges[r] = (src, dst)` positions."""
    x = np.stack([standardise(tfidf), rank_pct(tfidf)], axis=1)
    src, dst, typ = [], [], []
    for r, (s, d) in sorted(edges.items()):
        src.append(np.asarray(s, np.int64)); dst.append(np.asarray(d, np.int64)); typ.append(np.full(len(s), r))
    ei = np.stack([np.concatenate(src), np.concatenate(dst)]) if src else np.zeros((2, 0), np.int64)
    et = np.concatenate(typ) if typ else np.zeros(0, np.int64)
    return Data(x=torch.tensor(x, dtype=torch.float32), base=torch.tensor(x[:, 0], dtype=torch.float32),
                y=torch.tensor(np.asarray(label, bool)), edge_index=torch.tensor(ei, dtype=torch.long),
                edge_type=torch.tensor(et, dtype=torch.long), num_nodes=len(tfidf))


def shuffle_only(links: pd.DataFrame, rels: set[str], shuffle) -> pd.DataFrame:
    """Apply `shuffle` (a function of a links frame) to the rows whose `rel` is in `rels`; keep the others as they are."""
    hit = links.rel.isin(rels)
    return pd.concat([links[~hit], shuffle(links[hit])], ignore_index=True)


def assign_folds(keys: list[tuple[str, int]], scheme: str, seed: int, k: int = 5) -> np.ndarray:
    """Fold number per issue key (repo, issue_id). 'issue': random k folds (fold seed = seed, as in E33);
    'repo': one fold per repository (leave-one-repo-out), so no repo is in both training and scoring."""
    if scheme == "issue":
        return np.random.default_rng(seed).permutation(len(keys)) % k
    if scheme == "repo":
        repos = sorted({r for r, _ in keys})
        return np.array([repos.index(r) for r, _ in keys])
    raise ValueError(scheme)


def protocol_verdict(ci_low: float, ci_high: float, seed_new: list[float], seed_base: list[float]) -> str:
    """Protocol section 5: 'beats' only if the paired interval excludes 0 and the arm is ahead in >= 2 of 3 seeds."""
    ahead = sum(n > b for n, b in zip(seed_new, seed_base))
    behind = sum(n < b for n, b in zip(seed_new, seed_base))
    if ci_low > 0 and ahead >= 2:
        return "beats"
    if ci_high < 0 and behind >= 2:
        return "loses"
    return "no detectable difference"
