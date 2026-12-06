"""Combine notebook 01's per-repository results into cross-repository tables (validation + test issues).

    python scripts/combine_results.py

Reads   results/<repo>_per_issue.csv  for every repository notebook 01 has been run on
Writes  results/combined_shortlist_coverage.csv   per repository: mean candidates, shortlist size, coverage
        results/combined_baselines.csv            per method: Recall@1/5/10 pooled over repositories,
                                                  for val, test and val+test

Rerun after regenerating any repository's results; tests/test_combine_results.py fails until you do.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL_SPLITS = ("val", "test")
# Note from the pipeline pull request (abraham-pipeline). The committed combined tables, and the tests that pin
# them, are the four-repository milestone tables (111 validation + test issues). The six-repository build added
# results/flask_per_issue.csv and results/poetry_per_issue.csv, which this script then pooled as well (210
# issues), so tests/test_combine_results.py failed. The default is therefore the milestone four; pass
# repos=None (or `--all-repos` on the command line) to pool every per-issue file. Six-repository numbers are
# produced by the evaluator (scripts/evaluate.py) from the baselines_dev6 runs.
MILESTONE_REPOS = ("attrs", "dynaconf", "jupyter-ai", "twine")
COVERAGE_COLUMNS = ["n_candidates", "shortlist_size", "cov_text50", "cov_shortlist", "cov_text_same_size"]


def load_per_issue(results_dir: Path, repos: tuple[str, ...] | None = MILESTONE_REPOS) -> pd.DataFrame:
    files = sorted(results_dir.glob("*_per_issue.csv"))
    files = [f for f in files if not f.name.startswith(("rule_", "combined_"))]
    if repos is not None:
        files = [f for f in files if f.name.removesuffix("_per_issue.csv") in repos]
    if not files:
        raise SystemExit(f"no <repo>_per_issue.csv files in {results_dir}")
    per = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    dupes = per.duplicated(["repo", "issue_key", "method"]).sum()
    if dupes:
        raise SystemExit(f"{dupes} duplicate (repo, issue_key, method) rows: rerun notebook 01 top to bottom")
    return per[per.split.isin(EVAL_SPLITS)]


def combine(results_dir: Path, repos: tuple[str, ...] | None = MILESTONE_REPOS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(coverage per repository, Recall@K per method and split), both over validation and test issues."""
    ev = load_per_issue(results_dir, repos)

    one_row_per_issue = ev.drop_duplicates(["repo", "issue_key"])
    coverage = one_row_per_issue.groupby("repo")[COVERAGE_COLUMNS].mean().round(2).reset_index()

    ks = ["R@1", "R@5", "R@10"]
    parts = []
    for split, rows in [*((s, ev[ev.split == s]) for s in EVAL_SPLITS), ("val+test", ev)]:
        t = rows.groupby("method")[ks].mean()
        t.insert(0, "issues", rows.groupby("method").size())
        t.insert(0, "split", split)
        parts.append(t.reset_index())
    baselines = pd.concat(parts, ignore_index=True).sort_values(["split", "method"], kind="stable")
    baselines = baselines.reset_index(drop=True)
    return coverage, baselines


def main() -> None:
    results = ROOT / "results"
    if "--all-repos" in sys.argv[1:]:   # every per-issue file: print only, the committed tables stay the milestone four
        _, baselines = combine(results, repos=None)
        print(baselines[baselines.split == "val+test"].set_index("method")[["issues", "R@1", "R@5", "R@10"]].round(3).to_string())
        return
    coverage, baselines = combine(results)
    coverage.to_csv(results / "combined_shortlist_coverage.csv", index=False)
    baselines.to_csv(results / "combined_baselines.csv", index=False)
    pooled = baselines[baselines.split == "val+test"].set_index("method")[["issues", "R@1", "R@5", "R@10"]]
    print(pooled.round(3).to_string(), file=sys.stdout)
    print("wrote results/combined_shortlist_coverage.csv and results/combined_baselines.csv")


if __name__ == "__main__":
    main()
