"""E04 laptop gate: fuse RT's saved score with the graph smoothing baseline's score, per candidate.

    final score = (1 - a) * scale(RT) + a * scale(graph smoothing)      a in [0, 1]

`scale` is a per-issue z-score over the issue's candidates (see `scale`). a = 0 ranks like plain RT and a = 1 ranks
like graph smoothing alone. a is chosen on a grid to maximise mean per-issue Recall@10, cross-fitted in two halves
with the shared fitting code in scripts/score_fit.py: each issue is scored with the a fitted on the other half.

Every arm ranks the same candidates: RT's shortlist for each issue. Graph smoothing scores many more candidates per
issue; those outside RT's shortlist are dropped (the script reports how many, and what graph smoothing gets on its own
full candidate set). Ties are broken by the RT file's tiebreak column (the pipeline's TF-IDF rank) in every arm.

Arms (validation only unless --test):
    plain    RT's score
    gs       graph smoothing's score, on RT's shortlist
    fusion   the weighted sum above, a cross-fitted
    rrf      reciprocal rank fusion of the two scores, nothing fitted (the sanity arm)

Validation gate (the default; test rows are dropped as soon as the files are read):

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python scripts/score_fusion.py --scores <RT per_candidate.parquet> --gs <graph smoothing per_candidate.parquet>

One-time test read (fits a on all validation issues, then scores test once):

    python scripts/score_fusion.py --scores ... --gs ... --test

Recall is rule_aware_rt.evaluation.issue_recalls, the paired interval is rule_aware_rt.metrics.paired_comparison,
and the halves split and the grid search are scripts/score_fit.py (split_halves, cross_fit, choose_weight),
the same code E26 uses on its own branch.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import score_fit as fit  # noqa: E402
from rule_aware_rt.evaluation import issue_recalls  # noqa: E402
from rule_aware_rt.metrics import paired_comparison  # noqa: E402

A_GRID = tuple(np.round(np.arange(0.0, 1.0 + 1e-9, 0.05), 2))    # 21 values; ties go to the smallest a
RRF_K = 60                  # the usual constant of reciprocal rank fusion (Cormack et al. 2009); not fitted
ARMS = ("plain", "gs", "fusion", "rrf")
WIN_GAIN = fit.WIN_GAIN   # the team's win rule: gain >= 0.05 with the paired 95% interval above 0


@dataclass
class Issue:
    repo: str
    issue_id: int
    split: str
    tier: str
    function_id: np.ndarray     # RT's shortlist, in a fixed order
    rt: np.ndarray              # RT's score
    gs: np.ndarray              # graph smoothing's score of the same candidates
    label: np.ndarray           # bool
    n_gold: int
    tiebreak: np.ndarray        # the RT file's tiebreak (TF-IDF rank)

    @property
    def key(self) -> tuple[str, int]:
        return (self.repo, self.issue_id)


def issues_from_frames(scores: pd.DataFrame, gs: pd.DataFrame) -> list[Issue]:
    """One Issue per (repo, issue_id) of the RT table, with graph smoothing's score of the same candidates joined in.
    Candidates come from RT's table only; graph smoothing candidates outside RT's shortlist are not used."""
    cols = ["repo", "issue_id", "function_id"]
    df = scores.merge(gs[cols + ["score"]].rename(columns={"score": "gs"}), on=cols, how="left", validate="one_to_one")
    if df.gs.isna().any():
        n_issues = len(df[df.gs.isna()][["repo", "issue_id"]].drop_duplicates())
        raise SystemExit(f"STOPPED: {df.gs.isna().sum()} RT candidates have no graph smoothing score ({n_issues} issues)")
    return [Issue(repo=repo, issue_id=int(issue), split=g.split.iloc[0], tier=g.tier.iloc[0],
                  function_id=g.function_id.to_numpy(np.int64), rt=g.score.to_numpy(float), gs=g.gs.to_numpy(float),
                  label=g.label.to_numpy(bool), n_gold=int(g.n_gold.iloc[0]), tiebreak=g.tiebreak.to_numpy(np.int64))
            for (repo, issue), g in df.groupby(["repo", "issue_id"], sort=True)]


# =====================================================================================================
# the two decisions the user may want to change: `scale` and `fuse`
# =====================================================================================================

def scale(s: np.ndarray) -> np.ndarray:
    """DECISION 1: how one issue's scores are put on a comparable scale. Now: z-score over the issue's candidates
    (subtract the mean, divide by the standard deviation). A constant score becomes all zeros. RT's scores are
    probabilities and graph smoothing's are smoothed TF-IDF similarities, so their raw spreads differ by issue."""
    s = np.asarray(s, float)
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else np.zeros(len(s))


def fuse(rt: np.ndarray, gs: np.ndarray, a: float) -> np.ndarray:
    """DECISION 2: how the two scaled scores are fused. Now: (1 - a) * scale(rt) + a * scale(gs).
    a = 0 is a rising function of RT alone and a = 1 of graph smoothing alone, so they rank exactly like them."""
    return (1 - a) * scale(rt) + a * scale(gs)


def rrf(rt: np.ndarray, gs: np.ndarray, k: int = RRF_K) -> np.ndarray:
    """The parameter-free sanity arm: reciprocal rank fusion, 1/(k + rank by RT) + 1/(k + rank by graph smoothing).
    Rank 1 is the highest score; tied scores share their average rank."""
    return 1.0 / (k + rankdata(-np.asarray(rt, float))) + 1.0 / (k + rankdata(-np.asarray(gs, float)))


def choose_a(issues: list[Issue], gs: dict) -> float:
    """a with the highest mean per-issue Recall@10 on `issues`, over A_GRID."""
    return fit.choose_weight(issues, gs, A_GRID, fuse)


# =====================================================================================================
# scoring
# =====================================================================================================

def table(issues: list[Issue], score_of: dict) -> pd.DataFrame:
    """Final scores as a per_candidate table (the pipeline's columns), so recall is the pipeline's own code."""
    return pd.concat([pd.DataFrame({"repo": i.repo, "tier": i.tier, "split": i.split, "issue_id": i.issue_id,
                                    "function_id": i.function_id, "score": score_of[i.key], "label": i.label,
                                    "n_gold": i.n_gold, "tiebreak": i.tiebreak}) for i in issues], ignore_index=True)


def score_arms(issues: list[Issue], fit_on: list[Issue] | None = None) -> tuple[dict, dict]:
    """Per-issue recalls of every arm. With `fit_on`, a is fitted once on those issues and applied to `issues` (the
    --test path); without it, a is cross-fitted inside `issues`. Returns ({arm: per-issue table}, fitted a values)."""
    gs = {i.key: i.gs for i in issues}
    if fit_on is not None:
        a = choose_a(fit_on, {i.key: i.gs for i in fit_on})
        a_of, fitted = {i.key: a for i in issues}, {"all": a}
    else:
        a_of, fitted = fit.cross_fit(issues, gs, choose_a)
    scores = {"plain": {i.key: i.rt for i in issues},
              "gs": gs,
              "fusion": {i.key: fuse(i.rt, i.gs, a_of[i.key]) for i in issues},
              "rrf": {i.key: rrf(i.rt, i.gs) for i in issues}}
    return {arm: issue_recalls(table(issues, scores[arm])) for arm in ARMS}, fitted


def candidate_summary(issues: list[Issue], gs_frame: pd.DataFrame) -> tuple[str, dict]:
    """How graph smoothing's own candidate set compares with RT's shortlist on the same issues, and what graph
    smoothing scores on its full set (its own file, its own tiebreak column)."""
    keys = pd.DataFrame([i.key for i in issues], columns=["repo", "issue_id"])
    full = gs_frame.merge(keys, on=["repo", "issue_id"])
    n_short = sum(len(i.rt) for i in issues)
    gold_short = sum(int(i.label.sum()) for i in issues)
    n_gold = sum(i.n_gold for i in issues)
    full_r = issue_recalls(full)[["R@1", "R@5", "R@10"]].mean()
    lines = [f"Candidates: RT shortlist {n_short} over {len(issues)} issues (mean {n_short / len(issues):.1f} per issue); "
             f"graph smoothing's own set {len(full)} (mean {len(full) / len(issues):.1f}).",
             f"  graph smoothing candidates outside RT's shortlist: {len(full) - n_short} "
             f"({(len(full) - n_short) / len(full):.1%}), holding {int(full.label.sum()) - gold_short} changed functions.",
             f"  changed functions inside RT's shortlist: {gold_short} of {n_gold} ({gold_short / n_gold:.1%}), "
             f"the ceiling for every arm below; graph smoothing's own set holds {int(full.label.sum())} "
             f"({full.label.sum() / n_gold:.1%})."]
    return "\n".join(lines), dict(full_r)


# =====================================================================================================
# report
# =====================================================================================================

def report(recalls: dict, fitted: dict, gs_full: dict, split: str) -> str:
    n = len(recalls["plain"])
    lines = [f"\nRecall@1/5/10 on {split}, mean over {n} issues (micro), all arms on RT's shortlist:"]
    tab = pd.DataFrame({arm: recalls[arm][["R@1", "R@5", "R@10"]].mean() for arm in ARMS}).T
    tab.loc["gs, own full candidate set (not paired)"] = pd.Series(gs_full)
    lines.append(tab.round(4).to_string())

    lines.append(f"\nFitted a (grid {A_GRID[0]} to {A_GRID[-1]} in steps of {A_GRID[1] - A_GRID[0]:.2f}, "
                 f"maximising mean per-issue Recall@{fit.FIT_K}, ties to the smallest a):")
    if "A" in fitted:
        lines.append(f"  fitted on half A: {fitted['A']:.2f} (scores half B)   fitted on half B: {fitted['B']:.2f} (scores half A)")
    else:
        lines.append(f"  fitted on all validation issues: {fitted['all']:.2f}")
    if any(v in (A_GRID[0], A_GRID[-1]) for v in fitted.values()):
        lines.append("  note: a fitted a is at an end of the grid (0 = plain RT, 1 = graph smoothing alone)")

    lines.append("\nPaired per-issue difference in Recall@10 (rule_aware_rt.metrics.paired_comparison: "
                 "bootstrap over issues, 10,000 resamples, seed 0):")
    pairs = {}
    for a, b in (("fusion", "plain"), ("fusion", "gs"), ("gs", "plain"), ("rrf", "plain"), ("rrf", "gs"), ("rrf", "fusion")):
        x, y = recalls[a], recalls[b]
        assert (x[["repo", "issue_id"]].values == y[["repo", "issue_id"]].values).all()
        pairs[(a, b)] = c = paired_comparison(x["R@10"].values, y["R@10"].values)
        lines.append(f"  {a:6s} - {b:6s} {c['mean_diff']:+.4f}  95% interval [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]  "
                     f"wins/ties/losses {c['wins']}/{c['ties']}/{c['losses']}  Wilcoxon p {c['wilcoxon_p']:.3f}  n {c['n']}")

    lines.append("\nRecall@10 per repository:")
    by = pd.DataFrame({arm: recalls[arm].groupby("repo")["R@10"].mean() for arm in ("plain", "gs", "fusion")})
    by.insert(0, "issues", recalls["plain"].groupby("repo").size())
    by["fusion - plain"] = by.fusion - by.plain
    by["fusion - gs"] = by.fusion - by.gs
    lines.append(by.round(4).to_string())

    lines.append("")
    for arm in ("fusion", "rrf"):
        verdict = []
        for base in ("plain", "gs"):
            c = pairs[(arm, base)]
            met = c["mean_diff"] >= WIN_GAIN and c["ci_low"] > 0
            verdict.append(f"vs {base} {'MET' if met else 'not met'} ({c['mean_diff']:+.4f}, [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}])")
        both = all(pairs[(arm, b)]["mean_diff"] >= WIN_GAIN and pairs[(arm, b)]["ci_low"] > 0 for b in ("plain", "gs"))
        lines.append(f"Win rule for {arm} (gain >= {WIN_GAIN} with paired 95% interval above 0, against plain RT AND "
                     f"graph smoothing): {'MET' if both else 'NOT MET'}; " + "; ".join(verdict) + ".")
    lines.append(f"With {n} issues, differences smaller than about 0.05 cannot be told apart from noise.")
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="E04 laptop gate: RT + graph smoothing score fusion (validation only by default).")
    p.add_argument("--scores", type=Path, required=True, help="RT run's per_candidate.parquet (val + test)")
    p.add_argument("--gs", type=Path, required=True, help="graph smoothing baseline run's per_candidate.parquet (same dataset)")
    p.add_argument("--test", action="store_true",
                   help="ONE-TIME TEST READ: fit a on all validation issues, then score test once. Not for the gate.")
    args = p.parse_args(argv)

    keep = ["val", "test"] if args.test else ["val"]
    frames = {}
    for name, path in (("scores", args.scores), ("gs", args.gs)):
        df = pd.read_parquet(path)
        frames[name] = df[(df.tier == "familiar") & df.split.isin(keep)]     # test rows dropped here unless --test
    print(f"RT scores {args.scores} (sha256 {fit.sha(args.scores)}...)\n"
          f"graph smoothing scores {args.gs} (sha256 {fit.sha(args.gs)}...)")
    issues = issues_from_frames(frames["scores"], frames["gs"])
    val = [i for i in issues if i.split == "val"]
    scale_note = (f"Scaling: per-issue z-score of each score over RT's shortlist. Fusion: (1 - a) * z(RT) + a * z(GS). "
                  f"Parameter-free arm: reciprocal rank fusion with k = {RRF_K}. Ties: the RT file's tiebreak (TF-IDF rank).")

    if not args.test:
        summary, gs_full = candidate_summary(val, frames["gs"])
        print(summary + "\n" + scale_note)
        recalls, fitted = score_arms(val)
        print(report(recalls, fitted, gs_full, "validation (a cross-fitted: each half scored with the a fitted on the other)"))
        return

    test = [i for i in issues if i.split == "test"]
    print("ONE-TIME TEST READ: a fitted on all validation issues, applied to test.")
    summary, gs_full = candidate_summary(test, frames["gs"])
    print(summary + "\n" + scale_note)
    recalls, fitted = score_arms(test, fit_on=val)
    print(report(recalls, fitted, gs_full, "test"))


if __name__ == "__main__":
    main()
