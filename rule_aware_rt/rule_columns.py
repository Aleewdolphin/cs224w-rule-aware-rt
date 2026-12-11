"""Rule evidence as columns of the `candidates` table (view key `rule_columns: true`, experiment E32).

Why: RT's sampler puts under 1% of a function's own rule links into its 1,024-cell context, but a row's own columns
always reach it. So each candidate's rule evidence is summarised on its own `candidates` row.

The graph: for each issue, one node per shortlisted function (one `candidates` row) and one directed edge g -> f per
rule link (issue, f = function_id, g = other_function_id, rule), read "if g is changed, f probably is too", weighted
by the rule's confidence. Two rules linking the same pair give two edges. All issues together form one graph whose
connected parts never cross issues (a disjoint union, like a PyG mini-batch of graphs), so one message-passing call
covers every issue at once.

One round of message passing, sum aggregation, no learned weights. For each candidate f:
    rule_in_links    number of edges g -> f                               (in-degree)
    rule_in_conf     sum of their confidences
    rule_prop_score  sum over edges g -> f of confidence x text_score(g)  (one step of notebook 03's rule propagation)
    rule_prop_norm   rule_prop_score divided by its largest value in the issue (0 when the issue has none)

Inputs are `candidates` (issue_id, function_id, text_score) and the view's rule links only: no label is read.
`rule_evidence` runs the PyG layer `RuleEvidence` when torch_geometric imports, else a numpy path with the same sums
(the tests check both give the same numbers).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ("rule_in_links", "rule_in_conf", "rule_prop_score", "rule_prop_norm")

try:   # the rented GPU machines and the laptop venv have PyG; the numpy path is a fallback only
    import torch
    from torch_geometric.nn import MessagePassing
    from torch_geometric.utils import scatter

    class RuleEvidence(MessagePassing):
        """One parameter-free message-passing step over rule links, summed at the target (aggr="add").

        x: [N, 2] per node (1, text_score). edge_attr: [E] rule confidence. edge_index: [2, E], row 0 = source g,
        row 1 = target f (PyG's default flow "source_to_target"). Returns [N, 3]: in-links, in-confidence,
        propagated text score."""

        def __init__(self):
            super().__init__(aggr="add", flow="source_to_target")

        def forward(self, x, edge_index, edge_attr):
            return self.propagate(edge_index, x=x, edge_attr=edge_attr, size=(x.size(0), x.size(0)))

        def message(self, x_j, edge_attr):
            one, score = x_j[:, 0], x_j[:, 1]
            return torch.stack([one, edge_attr * one, edge_attr * score], dim=1)

    HAVE_PYG = True
except ImportError:   # pragma: no cover - exercised only where PyG is missing
    HAVE_PYG = False


def edges_of(candidates: pd.DataFrame, links: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    """Edge list over candidate rows: (edge_index [2, E] as row positions in `candidates`, confidence [E], dropped).

    A link whose f or g is not on its issue's shortlist has no node, so it is dropped (and counted)."""
    pos = pd.Series(np.arange(len(candidates)),
                    index=pd.MultiIndex.from_arrays([candidates.issue_id.to_numpy("int64"),
                                                     candidates.function_id.to_numpy("int64")]))
    if not pos.index.is_unique:
        raise ValueError("candidates: one row per (issue_id, function_id) expected")
    issue = links.issue_id.to_numpy("int64")
    f = pos.reindex(pd.MultiIndex.from_arrays([issue, links.function_id.to_numpy("int64")])).to_numpy()
    g = pos.reindex(pd.MultiIndex.from_arrays([issue, links.other_function_id.to_numpy("int64")])).to_numpy()
    ok = ~(np.isnan(f) | np.isnan(g))
    edge_index = np.stack([g[ok], f[ok]]).astype(np.int64)   # source g -> target f
    return edge_index, links.confidence.to_numpy("float64")[ok], int((~ok).sum())


def _sums_pyg(n: int, score: np.ndarray, edge_index: np.ndarray, conf: np.ndarray) -> np.ndarray:
    x = torch.tensor(np.stack([np.ones(n), score], axis=1), dtype=torch.float64)
    out = RuleEvidence()(x, torch.from_numpy(edge_index), torch.tensor(conf, dtype=torch.float64))
    return out.numpy()


def _sums_numpy(n: int, score: np.ndarray, edge_index: np.ndarray, conf: np.ndarray) -> np.ndarray:
    g, f = edge_index
    out = np.zeros((n, 3))
    np.add.at(out[:, 0], f, 1.0)
    np.add.at(out[:, 1], f, conf)
    np.add.at(out[:, 2], f, conf * score[g])
    return out


def _issue_max(values: np.ndarray, issue: np.ndarray, use_pyg: bool) -> np.ndarray:
    """The largest value within each candidate's issue, broadcast back to the candidate."""
    codes, _ = pd.factorize(issue)
    if use_pyg:
        top = scatter(torch.from_numpy(values), torch.from_numpy(codes.astype(np.int64)), dim=0, reduce="max")
        return top.numpy()[codes]
    return pd.Series(values).groupby(codes).transform("max").to_numpy()


def rule_evidence(candidates: pd.DataFrame, links: pd.DataFrame, use_pyg: bool | None = None) -> pd.DataFrame:
    """The four COLUMNS for every row of `candidates`, in its row order (float64; 0 for a candidate with no links).

    `candidates`: issue_id, function_id, text_score. `links`: issue_id, function_id (f), other_function_id (g),
    confidence. `use_pyg`: None = PyG when importable; True / False forces one path (tests)."""
    use_pyg = HAVE_PYG if use_pyg is None else use_pyg
    if use_pyg and not HAVE_PYG:
        raise ImportError("torch_geometric is not installed")
    n = len(candidates)
    score = candidates.text_score.to_numpy("float64")
    edge_index, conf, _ = edges_of(candidates, links)
    sums = (_sums_pyg if use_pyg else _sums_numpy)(n, score, edge_index, conf)
    prop = sums[:, 2]
    top = _issue_max(prop, candidates.issue_id.to_numpy("int64"), use_pyg) if n else prop
    norm = np.divide(prop, top, out=np.zeros(n), where=top > 0)
    return pd.DataFrame({"rule_in_links": sums[:, 0], "rule_in_conf": sums[:, 1], "rule_prop_score": prop,
                         "rule_prop_norm": norm}, index=candidates.index)


def add_rule_columns(candidates: pd.DataFrame, links: pd.DataFrame, use_pyg: bool | None = None) -> pd.DataFrame:
    """`candidates` with the four COLUMNS appended (refused if any is already there)."""
    clash = set(COLUMNS) & set(candidates.columns)
    if clash:
        raise ValueError(f"candidates already has {sorted(clash)}")
    return pd.concat([candidates, rule_evidence(candidates, links, use_pyg)], axis=1)
