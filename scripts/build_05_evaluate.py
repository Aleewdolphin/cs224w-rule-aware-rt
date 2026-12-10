"""Build notebooks/05_evaluate.ipynb: the evaluator as a notebook.

    python scripts/build_05_evaluate.py            # rewrite the notebook
    python scripts/build_05_evaluate.py --check    # exit 1 if the committed notebook differs from this source

The notebook reads run folders from the shared Drive folder and shows: progress, Recall@1/5/10 per arm (micro and
macro, mean and spread over seeds), the paired test against the baseline arm, and a per-repository view. Every
number comes from rule_aware_rt/evaluation.py, which scripts/evaluate.py also uses, so both print the same.
It needs no GPU: run it on a Colab CPU runtime or in Jupyter on a laptop.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "05_evaluate.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md(r"""
# Evaluate an experiment

**CS224W project: Rule-Aware Relational Transformers for Repository-Level Issue Localization**

Notebook 04 saves a score for every candidate and no metrics. This notebook turns those scores into the numbers we report. It is the only place they are computed (`rule_aware_rt/evaluation.py`; Recall@K itself is `rule_aware_rt/metrics.py`), so two people always get the same number from the same runs. `python scripts/evaluate.py --experiment <name>` prints the same report in a terminal.

**How to run.** No GPU needed: a Colab CPU runtime, or Jupyter on a laptop with `CS224W_DRIVE` set. Set `EXPERIMENT` (and in Colab `BRANCH`) below, then *Run all*.

**What you may see, and why.** The first line says what kind of numbers these are:

- `STUB` or `SMOKE`: a plumbing test. The numbers mean nothing and are never recorded.
- `DEV: val only, branch ...`: at least one run's commit is not on main. Only validation is shown, so nobody tunes on test by accident.
- `CONFIRM`: every run's commit is on main. Test and unseen repositories are shown too.

Runs whose data has different **fingerprints** (another shortlist or split) are shown in separate tables and are never compared.

**Where runs are read from.** New runs are in `CS224W/runs_rounds/`. Runs made before the rounds plan stay in `CS224W/runs/` and are still read (for example the dev6 baselines), but a `NOTE:` line under the banner names every run taken from there, a `WARNING:` line says when old and new runs of different commits are set against each other, and an unfinished old run shows in the progress table as `old runs/: running` (history: nothing is running it). The sheet ledger, `CS224W/runs_rounds/results.csv`, is rebuilt by notebook 04 after each run and by `python scripts/evaluate.py --ledger`.
""")

code(r"""
EXPERIMENT = "smoke"   # the name of a file in experiments/, or baselines_<dataset>
BRANCH = "main"        # Colab only: the branch to clone (it decides which experiment file and evaluator are used)
WRITE_MASTER = False   # True: also write results/master/<run_id>.csv (do this on a laptop, then commit the files)
GITHUB_REPO = "Aleewdolphin/cs224w-rule-aware-rt"

import os
EXPERIMENT = os.environ.get("CS224W_EXPERIMENT") or EXPERIMENT   # a laptop run (nbconvert) can set this instead
""")

code(r"""
# The code: a clone of the branch in Colab, this checkout on a laptop. Then the Drive folder.
import subprocess
import sys
from pathlib import Path

import pandas as pd
from IPython.display import display

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive, userdata
    REPO_DIR = Path("/content/repo")
    token = userdata.get("GH_TOKEN")
    steps = ([["git", "clone", "--quiet", f"https://{token}@github.com/{GITHUB_REPO}.git", str(REPO_DIR)]] if not REPO_DIR.exists() else []) + [
        ["git", "-C", str(REPO_DIR), "fetch", "--quiet", "origin"],
        ["git", "-C", str(REPO_DIR), "checkout", "--quiet", "-B", BRANCH, f"origin/{BRANCH}"]]
    for step in steps:
        if subprocess.run(step, capture_output=True).returncode:
            raise RuntimeError(f"git {step[1] if step[1] != '-C' else step[3]} failed. Check BRANCH and the GH_TOKEN secret.")
    drive.mount("/content/drive")
else:
    REPO_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_DIR))
from rule_aware_rt import evaluation, runs

DRIVE = runs.drive_root()
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print("code:", runs.commit_tag(runs.git_info(REPO_DIR)), "| evaluator last changed at", evaluation.evaluator_commit(REPO_DIR))
""")

md(r"""
## 1. Progress, and what kind of numbers these are

One row per run of the experiment's grid: done, running, failed or not started. If an arm and seed were run at several commits, the most recently finished run is used and the others are listed at the end.
""")

code(r"""
assert EXPERIMENT != "current", 'EXPERIMENT = "current" (the report tables) is not available yet'
REPORT = evaluation.report(EXPERIMENT, DRIVE, REPO_DIR)
USED = REPORT["used"]
print(REPORT["banner"])
if REPORT["old_folder_line"]:   # runs from CS224W/runs/, the history from before the rounds plan
    print(REPORT["old_folder_line"])
print(f"experiment {EXPERIMENT}: {len(REPORT['progress'])} runs: {evaluation.progress_line(REPORT['progress'])}")
display(REPORT["progress"])
""")

md(r"""
## 2. Recall@1, 5 and 10 per arm

**Recall@K** for an issue is the number of its changed functions in the top K divided by **all** of its changed functions, including those the shortlist missed. **Micro** is the mean over issues; **macro** is the mean over repositories of each repository's mean, so a large repository does not dominate. With several seeds the cell shows mean ± standard deviation over seeds.
""")

code(r"""
for fingerprint, group in evaluation.by_fingerprint(USED).items():
    print(f"dataset {', '.join(sorted({r['dataset'] for r in group}))}, fingerprint {fingerprint[:8]}; "
          + "; ".join(dict.fromkeys(f"{r['arm']} = {r['view']}" for r in group)))
    table = REPORT["tables"][fingerprint]
    display(evaluation.format_table(table) if len(table) else "(nothing to show)")
if len(REPORT["tables"]) > 1:
    print("These tables are NOT compared with each other: their data has different fingerprints (another shortlist or split).")
""")

md(r"""
## 3. Paired test against the baseline arm

Each arm against `baseline_arm` of the experiment file, on the same issues: the mean difference in per-issue Recall@10 (averaged over seeds first), a 95% bootstrap interval over issues, wins / ties / losses, and a Wilcoxon signed-rank p-value. The interval covers issue-to-issue variation only; a difference between two trained models also needs several seeds before it is claimed.
""")

code(r"""
if not REPORT["paired"]:
    print("no paired test: the experiment has no baseline_arm with a finished run, or only one arm")
for fingerprint, test in REPORT["paired"].items():
    print(f"against {REPORT['baseline_arm']}, fingerprint {fingerprint[:8]}:")
    display(test.round(4))
""")

md(r"""
## 4. By repository (optional)

Recall@10 per repository and arm, for the splits that may be shown. Small repositories have about ten validation issues, so single rows are noisy.
""")

code(r"""
SHOW = evaluation.visible(USED)
rows = []
for run in USED:
    issues = evaluation.per_issue(run)
    for tier, split in SHOW:
        part = issues[(issues.tier == tier) & (issues.split == split)]
        rows += [{"repo": repo, "split": split, "arm": run["arm"], "seed": run["seed"], "R@10": g["R@10"].mean(), "issues": len(g)}
                 for repo, g in part.groupby("repo")]
if rows:
    by_repo = pd.DataFrame(rows).groupby(["repo", "split", "arm"], sort=False).agg(**{"R@10": ("R@10", "mean"), "issues": ("issues", "first")})
    display(by_repo["R@10"].unstack("arm").round(3).join(by_repo.issues.groupby(["repo", "split"]).first()))
""")

md(r"""
## 5. Runs used, and the results record

Every number above comes from the runs listed here; each id ends with the commit of the code that ran it.

With `WRITE_MASTER = True` the last cell writes `results/master/<run_id>.csv`, one small file per run with one row per tier and split, and everything needed to rerun it (commit, dataset, rule build, view). Commit those files on your branch. Stub, smoke and `-dirty` runs are refused. `python scripts/evaluate.py --experiment <name> --write-master` does the same.
""")

code(r"""
for r in USED:
    print(f"{r['run_id']}  branch {r['branch']}, {r['kind']}, dataset {r['dataset']}, view {r['view']}"
          + (f", rules {r['rule_build']}" if r["view"] != "plain" else ""))
if REPORT["superseded"]:
    print("earlier runs of the same arm and seed, not used:", ", ".join(r["run_id"] for r in REPORT["superseded"]))
if WRITE_MASTER:
    print(evaluation.write_master(USED, REPO_DIR)["line"])
""")


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for i, c in enumerate(nb.cells):
        c.id = f"cell-{i:02d}"
    return nb


def sources(nb) -> list[tuple[str, str]]:
    return [(c["cell_type"], "".join(c["source"])) for c in nb["cells"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build notebooks/05_evaluate.ipynb from this file.")
    parser.add_argument("--check", action="store_true", help="only compare the committed notebook with this source")
    args = parser.parse_args()
    nb = build()
    if args.check:
        same = NOTEBOOK.exists() and sources(nb) == sources(json.loads(NOTEBOOK.read_text(encoding="utf-8")))
        print("notebooks/05_evaluate.ipynb is current" if same else
              "notebooks/05_evaluate.ipynb is out of date: run `python scripts/build_05_evaluate.py`")
        sys.exit(0 if same else 1)
    nbf.write(nb, NOTEBOOK)
    print(len(nb.cells), "cells ->", NOTEBOOK.relative_to(ROOT))


if __name__ == "__main__":
    main()
