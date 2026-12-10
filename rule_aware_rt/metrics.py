"""METRICS HUB: every Recall@K number in this project comes from this file.

What is Recall@K?
    For one issue, the "gold" set G is every function the merged fix changed.
    The model ranks functions; TopK is its first K.

        Recall@K = |G ∩ TopK| / |G|          (proposal eq. 1)

    We report the mean over issues, for K = 1, 5 and 10.
    The denominator is ALL changed functions, including ones our shortlist never retrieved.
    That keeps shortlist re-rankers (RT) comparable with models that rank the whole repository.

    Every experiment (the fine-tuned RT baseline without rules, and every rule-aware variant) is scored
    with these functions, so their numbers are directly comparable.

Which function do I call?

    I have...                                          Call                          Used in
    -------------------------------------------------  ----------------------------  -------------------
    a full ranking of function ids + the gold ids      recall_at_ks(ranked, gold)    notebook 01
    scores + 0/1 labels for one issue's shortlist      recall_at_ks_from_labels(...)  notebooks 02 and 04
    a padded [batch, candidates] torch tensor          batched_recall_at_k(...)      training loops
    raw scores and want a reproducible ranking         rank_by_score(ids, scores)    notebook 01
    a random baseline                                  random_recall_at_k(n, k)      notebook 01
    the best a perfect reranker of the shortlist gets  ceiling_recall_at_k(...)      every RT report
    two methods' per-issue recall, to compare them     paired_comparison(a, b)       every RT report

Quick examples:

    >>> recall_at_ks(ranked=[10, 11, 12], gold=[11, 99], ks=(1, 2))
    {'R@1': 0.0, 'R@2': 0.5}

    >>> # RT on one issue: 3 shortlisted functions, the fix changed 1 of them plus 1 the shortlist missed
    >>> recall_at_ks_from_labels(scores=[0.9, 0.2, 0.7], labels=[0, 1, 0], ks=(1, 3), n_gold=2)
    {'R@1': 0.0, 'R@3': 0.5}

Ground rules:
    * Do not write another Recall@K anywhere else; add what you need here, with a test in tests/test_metrics.py.
    * After editing this file, run `python scripts/sync_colab_package.py` so the Colab notebooks get the
      new copy (pytest fails until you do).
    * The NumPy functions break ties deterministically and are what we REPORT. The torch version is for
      watching training only: torch.topk does not define an order among tied scores.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch

__all__ = [
    "batched_recall_at_k",
    "ceiling_recall_at_k",
    "paired_comparison",
    "random_recall_at_k",
    "rank_by_score",
    "recall_at_k",
    "recall_at_k_from_labels",
    "recall_at_ks",
    "recall_at_ks_from_labels",
]


def _check_k(k: int) -> None:
    """K must be a whole number >= 1 (Recall@0 means nothing)."""
    if int(k) != k or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")


# =====================================================================================================
# 1. From a RANKING of function ids (models that rank every candidate function, like the baselines)
# =====================================================================================================

def recall_at_k(ranked: Sequence | np.ndarray, gold: Iterable, k: int) -> float:
    """Fraction of the gold functions that appear in the first k entries of `ranked`.

    ranked: function ids, best first, no duplicates. May be shorter than k.
    gold:   every function id the fix changed (order and duplicates don't matter).

    Raises ValueError if gold is empty: recall is undefined for an issue whose fix changed nothing,
    and the pipeline already drops such issues.
    """
    _check_k(k)
    gold = set(np.asarray(list(gold)).tolist())  # .tolist() so numpy ints and python ints compare equal
    if not gold:
        raise ValueError("gold is empty: Recall@K is undefined for an issue with no changed functions")
    ranked = np.asarray(ranked).tolist()
    if len(set(ranked)) != len(ranked):
        # A duplicate would take a top-K slot twice and silently lower recall: treat it as a caller bug.
        raise ValueError("ranked contains duplicate ids")
    hits = set(ranked[:k]) & gold
    return len(hits) / len(gold)


def recall_at_ks(ranked: Sequence | np.ndarray, gold: Iterable, ks: Iterable[int] = (1, 5, 10)) -> dict[str, float]:
    """recall_at_k for several K at once: {"R@1": ..., "R@5": ..., "R@10": ...}."""
    gold = list(gold)  # materialise once, in case gold is a one-shot iterator
    return {f"R@{k}": recall_at_k(ranked, gold, k) for k in ks}


def rank_by_score(ids: np.ndarray, scores: np.ndarray, tiebreak: np.ndarray | None = None) -> np.ndarray:
    """Sort `ids` by score, highest first, with ties broken by `tiebreak` ascending.

    The default tiebreak is the id itself, so two runs always give the same ranking.
    This is exactly the ordering notebook 01's baselines used: ids[np.lexsort((ids, -scores))].
    """
    ids, scores = np.asarray(ids), np.asarray(scores)
    tiebreak = ids if tiebreak is None else np.asarray(tiebreak)
    if not (ids.shape == scores.shape == tiebreak.shape) or ids.ndim != 1:
        raise ValueError(f"ids, scores and tiebreak must be 1-D of equal length, got "
                         f"{ids.shape}, {scores.shape}, {tiebreak.shape}")
    # np.lexsort sorts by the LAST key first: primary key -scores (descending score), then tiebreak.
    return ids[np.lexsort((tiebreak, -scores))]


# =====================================================================================================
# 2. From SCORES + LABELS on a shortlist (RT on the `candidate-changed` task, any shortlist re-ranker)
# =====================================================================================================

def recall_at_k_from_labels(
    scores: Sequence | np.ndarray,
    labels: Sequence | np.ndarray,
    k: int,
    n_gold: int | None = None,
    tiebreak: Sequence | np.ndarray | None = None,
) -> float:
    """Recall@K for ONE issue, given a score and a 0/1 "changed" label for each shortlisted candidate.

    scores:   one number per candidate, higher = more likely changed (probabilities or logits).
    labels:   1 if the fix changed that candidate, else 0.
    n_gold:   the issue's TOTAL number of changed functions (from eval_issue_gold.parquet).
              Always pass it for shortlists: if left out it defaults to the positives inside the
              shortlist, which overstates recall whenever the shortlist missed a changed function.
    tiebreak: ascending secondary sort key for tied scores (we use the TF-IDF rank); default = position.
    """
    _check_k(k)
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(bool)
    if scores.shape != labels.shape or scores.ndim != 1:
        raise ValueError(f"scores and labels must be 1-D of equal length, got {scores.shape} and {labels.shape}")

    positives = int(labels.sum())
    n_gold = positives if n_gold is None else int(n_gold)
    if n_gold < positives:
        raise ValueError(f"n_gold={n_gold} is smaller than the {positives} positive candidates")
    if n_gold == 0:
        raise ValueError("no gold functions: Recall@K is undefined")

    # Rank candidate POSITIONS (0..n-1), then count how many of the top k are labelled changed.
    position = np.arange(len(scores))
    order = rank_by_score(position, scores, tiebreak=position if tiebreak is None else tiebreak)
    return float(labels[order[:k]].sum()) / n_gold


def recall_at_ks_from_labels(
    scores: Sequence | np.ndarray,
    labels: Sequence | np.ndarray,
    ks: Iterable[int] = (1, 5, 10),
    n_gold: int | None = None,
    tiebreak: Sequence | np.ndarray | None = None,
) -> dict[str, float]:
    """recall_at_k_from_labels for several K at once. This is the per-issue call for RT.

    How notebooks 02 and 04 call it for one issue's shortlist `g`:

        recall_at_ks_from_labels(g.prob.values, g.changed.values,
                                 n_gold=gold.n_gold[issue_id], tiebreak=g.text_rank.values)

    For the TF-IDF ranking of the same shortlist, pass scores = -g.text_rank.values.
    """
    return {f"R@{k}": recall_at_k_from_labels(scores, labels, k, n_gold=n_gold, tiebreak=tiebreak) for k in ks}


# =====================================================================================================
# 3. Baselines and training-time helpers
# =====================================================================================================

def random_recall_at_k(n_candidates: int, k: int) -> float:
    """Expected Recall@K of a uniformly random ranking (assuming every gold function is a candidate).

    Each gold function lands in the top k with probability k / n, so the expectation is min(k, n) / n.
    """
    _check_k(k)
    if n_candidates < 1:
        raise ValueError("n_candidates must be positive")
    return min(k, n_candidates) / n_candidates


def batched_recall_at_k(
    scores: torch.Tensor,
    labels: torch.Tensor,
    k: int,
    mask: torch.Tensor | None = None,
    n_gold: torch.Tensor | None = None,
) -> torch.Tensor:
    """Recall@K for every issue in a padded GPU batch at once. Returns a float tensor of shape [B].

    scores: [B, N] candidate scores, one row per issue (issues padded to the same N).
    labels: [B, N] True where the fix changed that candidate.
    mask:   [B, N] False on padding; padding is never ranked and never counts as gold.
    n_gold: [B] each issue's total changed functions; defaults to the positives in the row.

    Rows with no gold come back as NaN, so use torch.nanmean over the batch.
    For monitoring only: report final numbers with recall_at_ks_from_labels (deterministic ties).
    """
    _check_k(k)
    if scores.dim() != 2 or scores.shape != labels.shape:
        raise ValueError(f"scores and labels must both be [B, N], got {tuple(scores.shape)} and {tuple(labels.shape)}")
    labels = labels.bool()
    if mask is not None:
        if mask.shape != scores.shape:
            raise ValueError("mask must have the same shape as scores")
        mask = mask.bool()
        scores = scores.masked_fill(~mask, float("-inf"))  # padding sorts last
        labels = labels & mask                             # and is never gold
    if n_gold is None:
        n_gold = labels.sum(dim=1)
    top = scores.detach().float().topk(min(k, scores.shape[1]), dim=1).indices  # [B, k] positions
    hits = labels.gather(1, top).sum(dim=1).float()                              # gold among them
    n_gold = n_gold.to(hits)
    return torch.where(n_gold > 0, hits / n_gold.clamp(min=1), torch.full_like(hits, float("nan")))


# =====================================================================================================
# 4. Reporting: the shortlist ceiling, and whether a difference between two methods is real
# =====================================================================================================
#
# Every RT number should be reported next to the shortlist's ceiling, and every claim "A beats B" with a
# paired comparison over the same issues. With about 111 val+test issues, differences of a few points of
# Recall@10 are usually noise (Nov 10 runs: baseline RT vs TF-IDF -0.024, 95% CI [-0.075, +0.025]).

def ceiling_recall_at_k(n_gold, n_in_shortlist, k: int):
    """Recall@K of a PERFECT reranker of the shortlist: min(k, gold in the shortlist) / all gold.

    Works on single numbers or NumPy arrays (one entry per issue); take the mean over issues to report it.
    Example: 4 changed functions, 2 of them shortlisted -> at most 0.25 at K=1 and 0.5 at K=10.
    """
    _check_k(k)
    n_gold, n_in = np.asarray(n_gold), np.asarray(n_in_shortlist)
    if (n_gold < 1).any() or (n_in < 0).any() or (n_in > n_gold).any():
        raise ValueError("need n_gold >= 1 and 0 <= n_in_shortlist <= n_gold")
    out = np.minimum(k, n_in) / n_gold
    return float(out) if out.ndim == 0 else out


def paired_comparison(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Compare two methods scored on the SAME issues (e.g. per-issue Recall@10 of RT and of TF-IDF).

    Returns:
        mean_diff:          mean of (a - b) over issues
        ci_low, ci_high:    95% bootstrap interval of mean_diff (resampling issues, n_boot times)
        wins, ties, losses: issues where a is above, equal to, below b
        wilcoxon_p:         two-sided Wilcoxon signed-rank p-value on the non-tied issues (NaN if all tie)
        n:                  number of issues

    The interval covers issue-to-issue variation only. Each RT row is one training run, so differences
    between RT variants also need repeated seeds before they are claimed.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("a and b must be non-empty 1-D arrays of equal length (one value per issue)")
    from scipy.stats import wilcoxon  # local import: only reporting code needs scipy.stats

    d = a - b
    boot = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    eps = 1e-12
    nonzero = d[np.abs(d) > eps]
    return {
        "mean_diff": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "wins": int((d > eps).sum()),
        "ties": int((np.abs(d) <= eps).sum()),
        "losses": int((d < -eps).sum()),
        "wilcoxon_p": float(wilcoxon(nonzero).pvalue) if len(nonzero) else float("nan"),
        "n": int(len(d)),
    }


# -----------------------------------------------------------------------------------------------------
# Intervals that also cover training-seed noise, a repository-clustered check, and the minimum
# detectable effect. See notes/eval_intervals.md for the plain-words write-up and the two sources
# (Miller 2024, arXiv 2411.00640; Wang 2025, arXiv 2512.21326).
# -----------------------------------------------------------------------------------------------------


def _as_seeds_by_issues(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("expected per-issue values: shape (n_issues,) or (n_seeds, n_issues)")
    return x


def seed_issue_bootstrap(a, b, n_boot: int = 10_000, seed: int = 0, level: float = 0.95) -> dict:
    """Paired interval for mean(A) - mean(B) that resamples issues AND, where an arm has 2+ seeds, its seeds.

    a, b: per-issue scores, shape (n_issues,) for one seed or (n_seeds, n_issues) for several; the
    columns are the same issues in the same order. Seeds of A and B are separate training runs, so they
    are resampled independently of each other; issues are resampled jointly (that is the pairing).

    One resample: draw n issues with replacement; draw k_A seeds of A and k_B seeds of B with
    replacement; per issue take the mean over the drawn seeds of A minus that of B; average over the
    drawn issues. The interval is the 2.5th and 97.5th percentiles of n_boot such averages.

    With one seed on both sides this is exactly paired_comparison's interval (same random draws).
    Returns mean_diff, ci_low, ci_high, se (standard deviation of the resampled means), n, k_a, k_b.
    """
    A, B = _as_seeds_by_issues(a), _as_seeds_by_issues(b)
    if A.shape[1] != B.shape[1]:
        raise ValueError("a and b must cover the same issues")
    n, ka, kb = A.shape[1], A.shape[0], B.shape[0]
    rng = np.random.default_rng(seed)
    issues = rng.integers(0, n, size=(n_boot, n))  # drawn first, as in paired_comparison

    def per_issue_means(X, k):
        if k == 1:
            return np.broadcast_to(X[0], (n_boot, n))
        return X[rng.integers(0, k, size=(n_boot, k))].mean(axis=1)  # (n_boot, n)

    ma, mb = per_issue_means(A, ka), per_issue_means(B, kb)
    d = ma - mb
    boot = np.take_along_axis(d, issues, axis=1).mean(axis=1)
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(boot, [tail, 100 - tail])
    return {"mean_diff": float(A.mean(axis=0).mean() - B.mean(axis=0).mean()), "ci_low": float(lo),
            "ci_high": float(hi), "se": float(boot.std(ddof=1)), "n": int(n), "k_a": int(ka), "k_b": int(kb)}


def pooled_seed_variance(arms) -> float:
    """Seed-to-seed variance of one run's mean score, pooled over arms that have 2+ seeds.

    arms: iterable of (n_seeds, n_issues) arrays. For each arm, take the sample variance (ddof=1) of its
    per-seed means over issues; pool with weights n_seeds - 1. This is how much a single training run's
    headline number moves when only the training seed changes.
    """
    num = den = 0.0
    for x in arms:
        x = _as_seeds_by_issues(x)
        if x.shape[0] >= 2:
            num += x.mean(axis=1).var(ddof=1) * (x.shape[0] - 1)
            den += x.shape[0] - 1
    if den == 0:
        raise ValueError("need at least one arm with 2+ seeds")
    return float(num / den)


def with_borrowed_seed_noise(result: dict, seed_var: float, level: float = 0.95) -> dict:
    """Primary interval for a comparison where one or both sides have a single seed.

    seed_issue_bootstrap can only measure seed noise for a side that has 2+ seeds. For a one-seed side
    we borrow the pooled seed variance from the arms that have seeds (pooled_seed_variance) and add it:
    se_total^2 = se_bootstrap^2 + seed_var * (number of one-seed sides); interval mean +- z * se_total.
    If both sides have 2+ seeds the bootstrap result is returned unchanged.
    """
    from scipy.stats import norm

    extra = seed_var * ((result["k_a"] == 1) + (result["k_b"] == 1))
    if extra == 0:
        return {**result, "seed_noise": "measured"}
    se = float(np.sqrt(result["se"] ** 2 + extra))
    z = float(norm.ppf(1 - (1 - level) / 2))
    return {**result, "se": se, "ci_low": result["mean_diff"] - z * se, "ci_high": result["mean_diff"] + z * se,
            "seed_noise": "borrowed"}


def clustered_paired_interval(a, b, clusters, level: float = 0.95) -> dict:
    """Paired interval with standard errors clustered by group (e.g. repository), Miller (2024) eq. 8.

    a, b: per-issue scores (already averaged over seeds), same issues in the same order.
    d_i = a_i - b_i; e_c = sum over issues i in cluster c of (d_i - mean d);
    se^2 = G/(G-1) * sum_c e_c^2 / n^2 (G clusters; G/(G-1) is the usual small-sample factor).
    With few clusters the interval uses a t distribution with G-1 degrees of freedom, not 1.96.
    Also returns the unclustered (central limit theorem) se for comparison.
    """
    from scipy.stats import t as t_dist

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    clusters = np.asarray(clusters)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2 or clusters.shape != a.shape:
        raise ValueError("a, b and clusters must be 1-D arrays of equal length (one value per issue)")
    d = a - b
    n, dbar = len(d), d.mean()
    labels = np.unique(clusters)
    g = len(labels)
    if g < 2:
        raise ValueError("need at least 2 clusters")
    sums = np.array([(d[clusters == c] - dbar).sum() for c in labels])
    se = float(np.sqrt(g / (g - 1) * (sums**2).sum()) / n)
    crit = float(t_dist.ppf(1 - (1 - level) / 2, g - 1))
    return {"mean_diff": float(dbar), "ci_low": float(dbar - crit * se), "ci_high": float(dbar + crit * se),
            "se": se, "se_unclustered": float(d.std(ddof=1) / np.sqrt(n)), "n_clusters": int(g),
            "t_crit": crit, "n": int(n)}


def minimum_detectable_effect(se: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true difference a two-sided test at level alpha detects with the given power:
    (z_{1-alpha/2} + z_{power}) * se, about 2.80 * se for 5% and 80% (Miller 2024, section 5)."""
    from scipy.stats import norm

    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se)


# =====================================================================================================
# 5. When the AMIE rules arrive: what changes here, and what does not
# =====================================================================================================
#
# Recall@K itself does NOT change. Rules affect how the model scores candidates (rule tables, rule
# attention, the rule loss in losses.py), but every variant is scored with the same functions above,
# so "plain RT" and "rule-aware RT" numbers stay directly comparable.
#
# What we plan to ADD here (week 6, rule-violation analysis in the project plan):
#
#   rule_violation_rate@K: for each issue, the share of rule links (a => b) where a is in the model's
#   top K but b is not. It is the issue-localization version of the semantic-loss paper's
#   "constraint accuracy", and shows whether the rule loss changes behaviour even when recall moves
#   little. It will take the same per-issue (src, dst, confidence) link tensors as
#   losses.rule_semantic_loss (see section 0 of losses.py), so both read one link format.
#
# It is not written yet on purpose: the RuleLinks columns are not agreed, and the metric should be
# built and tested against the real link format.
