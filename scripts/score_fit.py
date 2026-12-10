"""Shared fitting code for the laptop gates that work on saved RT scores (E26 scripts/score_layer.py, E04
scripts/score_fusion.py). Each of those experiments has its own branch and carries an identical copy of this file,
so either branch runs without the other.

An "issue" here is any record with: key, repo, issue_id, rt, label, n_gold, tiebreak.
`other` is a dict {issue key: per-candidate array} holding the second score that is combined with RT's.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from rule_aware_rt.metrics import recall_at_k_from_labels

FIT_K = 10              # the weight maximises mean per-issue Recall@10 on the fitting issues
WIN_GAIN = 0.05         # the team's win rule: gain >= 0.05 with the paired 95% interval above 0


def choose_weight(issues: list, other: dict, grid, combine_fn, k: int = FIT_K) -> float:
    """The grid value with the highest mean per-issue Recall@k over `issues`, scoring each issue with
    combine_fn(rt, other, weight). Ties go to the smallest |weight|, then to the positive one."""
    best = None
    for w in sorted(grid, key=lambda w: (abs(w), w < 0)):     # ties keep the first value tried
        r = np.mean([recall_at_k_from_labels(combine_fn(i.rt, other[i.key], w), i.label, k, n_gold=i.n_gold,
                                             tiebreak=i.tiebreak) for i in issues])
        if best is None or r > best[0] + 1e-12:
            best = (r, w)
    return float(best[1])


def split_halves(issues: list) -> dict[tuple, str]:
    """Two halves A/B, deterministic and balanced by repository: repositories in name order, issues in id order,
    alternating A, B, A, ... with one counter running across repositories (each repository and the total differ by
    at most one issue between halves)."""
    half, n = {}, 0
    for i in sorted(issues, key=lambda i: (i.repo, i.issue_id)):
        half[i.key] = "AB"[n % 2]
        n += 1
    return half


def cross_fit(issues: list, other: dict, choose) -> tuple[dict, dict]:
    """The weight fitted on half A scores half B and the reverse; `choose(fit_issues, other)` returns a weight.
    Returns ({issue key: weight used}, {"A": weight fitted on A, "B": ...})."""
    half = split_halves(issues)
    fitted = {h: choose([i for i in issues if half[i.key] == h], other) for h in "AB"}
    used = {i.key: fitted["B" if half[i.key] == "A" else "A"] for i in issues}
    return used, fitted


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
