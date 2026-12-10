"""The one evaluator: every reported number is computed here, from the run folders on Drive.

Notebook 04 saves a score for every candidate (`per_candidate.parquet`) and no metrics. Notebook 05 and
`scripts/evaluate.py` both call this module, so they print the same numbers. Recall@K itself is
`rule_aware_rt/metrics.py`; nothing here reimplements it.

    load          experiment_runs, annotate               the runs of an experiment, with their kind
    guards        banner, visible, comparable             what may be shown, and what may be compared
    numbers       per_issue, recall_table, paired         Recall@1/5/10, micro and macro, paired test
                  run_scores                              a run's headline validation numbers, saved in its run.json
    record        master_rows, write_master, read_master  results/master/<run_id>.csv

Kinds of run: `stub` and `smoke` (never recorded), `dev` (commit not on main: validation only),
`confirm` (commit on main: test and unseen repositories are shown too).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rule_aware_rt import runs
from rule_aware_rt.metrics import paired_comparison, recall_at_ks_from_labels
from rule_aware_rt.runs import PipelineError

KS = (1, 5, 10)
RECALLS = [f"R@{k}" for k in KS]
MASTER_COLUMNS = [
    "run_id", "experiment", "arm", "seed", "kind", "dataset", "rule_build", "view", "fingerprint",
    "code_commit", "branch", "on_main", "init", "train", "ctx", "steps", "select_by", "eval_seed", "best_step",
    "best_at_end", "gpu",
    "train_min", "score_min", "tier", "split", "n_repos", "n_issues",
    "r1_micro", "r5_micro", "r10_micro", "r1_macro", "r5_macro", "r10_macro", "auroc", "evaluator_commit",
]
EVALUATOR_FILES = ("rule_aware_rt/evaluation.py", "rule_aware_rt/metrics.py")


# =====================================================================================================
# load
# =====================================================================================================

def annotate(run: dict, root: Path) -> dict:
    """Add `on_main` and `kind` to a run record. Whether a commit is on main is asked of this checkout's git."""
    on_main = (not run["dirty"]) and runs.is_on_main(root, run["commit"])
    kind = "stub" if run["stub"] else "smoke" if run["smoke"] else "confirm" if on_main else "dev"
    return {**run, "on_main": on_main, "kind": kind, "commit7": run["commit"][:7] + ("-dirty" if run["dirty"] else "")}


def experiment_runs(experiment: str, drive: Path, root: Path) -> tuple[list[dict], list[dict]]:
    """The finished runs of an experiment to evaluate, and the ones left out.

    If an arm and seed were run at several commits, the most recently finished run is used and the others are
    returned as `superseded`, so they can be listed. Unfinished runs are in neither list (see `progress`).
    """
    done = [annotate(r, root) for r in runs.list_runs(drive, experiment) if r["status"] == "done"]
    latest: dict[tuple, dict] = {}
    for r in sorted(done, key=lambda r: (r["end"], r["run_id"])):
        latest[(r["arm"], r["seed"])] = r
    used = sorted(latest.values(), key=lambda r: (r["arm"], r["seed"]))
    return used, [r for r in done if r["run_id"] not in {u["run_id"] for u in used}]


def progress(experiment: str, drive: Path, root: Path) -> pd.DataFrame:
    """One row per run of the experiment's grid (as in this checkout): done / running / failed / not started.

    A run in the old runs/ folder that is not done is history, not a live run: it shows as `old runs/: <status>`
    (nothing will finish it into the new folder), and only when no run in runs_rounds/ covers that arm and seed.
    """
    found = [{**r, "status": status_label(r)} for r in runs.list_runs(drive, experiment, warn=False)]
    order = {"done": 0, "running": 1, "failed": 2}
    try:
        grid = [(r["arm"], r["seed"]) for r in runs.expand_grid(runs.load_experiment(experiment, root))]
    except PipelineError:   # baselines_<dataset> and experiments of other branches have no file here
        grid = sorted({(r["arm"], r["seed"]) for r in found})
    rows = []
    for arm, seed in grid:
        mine = [r for r in found if (r["arm"], r["seed"]) == (arm, seed)]
        best = next(iter(sorted(mine, key=lambda r: (order.get(r["status"], 3), -(pd.Timestamp(r["start"]).value)))), None)
        rows.append({"arm": arm, "seed": seed, "status": best["status"] if best else "not started",
                     "run_id": best["run_id"] if best else "", "branch": best["branch"] if best else "",
                     "train_min": best.get("train_minutes") if best else None,
                     "folder": Path(best["folder"]).parent.name if best else ""})
    return pd.DataFrame(rows, columns=["arm", "seed", "status", "run_id", "branch", "train_min", "folder"])


def status_label(run: dict) -> str:
    """A run's status as reports show it: an unfinished run in the old runs/ folder is history, never live."""
    if run.get("old_folder") and run["status"] != "done":
        return f"old {runs.OLD_RUNS_FOLDER}/: {run['status']}"
    return run["status"]


def progress_line(table: pd.DataFrame) -> str:
    counts = table.status.value_counts()
    line = ", ".join(f"{int(counts.get(s, 0))} {s}" for s in ("done", "running", "failed", "not started"))
    old = int(table.status.str.startswith("old ").sum()) if len(table) else 0
    return line + (f", {old} unfinished in the old {runs.OLD_RUNS_FOLDER}/ folder (history, not running)" if old else "")


def mixed_folders_line(used: list[dict]) -> str:
    """A warning when the runs compared come from both runs_rounds/ and the old runs/ folder at different commits."""
    old = [r for r in used if r.get("old_folder")]
    new = [r for r in used if not r.get("old_folder")]
    if not old or not new or {r["commit"] for r in old} <= {r["commit"] for r in new}:
        return ""
    return (f"WARNING: these numbers set runs from the old {runs.OLD_RUNS_FOLDER}/ folder "
            f"({', '.join(r['run_id'] for r in old)}) against runs from {runs.runs_folder()}/ "
            f"({', '.join(r['run_id'] for r in new)}), made by different code (different commits).")


# =====================================================================================================
# guards: what may be shown, and what may be compared
# =====================================================================================================

def banner(used: list[dict]) -> str:
    """The first line of every report: what kind of numbers these are."""
    kinds = {r["kind"] for r in used}
    if not used:
        return "NO FINISHED RUNS"
    if "stub" in kinds:
        return "STUB: scores come from a hash, not a model. These numbers mean nothing and are never recorded."
    if "smoke" in kinds:
        return "SMOKE: a few steps on about 20 issues of one repository. A plumbing test; never recorded."
    if kinds == {"confirm"}:
        return "CONFIRM: every run's commit is on main. Validation, test and unseen repositories are shown."
    branches = ", ".join(sorted({r["branch"] for r in used if r["kind"] == "dev"}))
    return f"DEV: val only, branch {branches}"


def visible(used: list[dict]) -> list[tuple[str, str]]:
    """Which (tier, split) pairs may be shown: validation of familiar repositories, unless every run is on main."""
    if used and all(r["on_main"] for r in used):
        return [("familiar", "val"), ("familiar", "test"), ("unseen", "train"), ("unseen", "val"), ("unseen", "test")]
    return [("familiar", "val")]


def comparable(a: dict, b: dict) -> None:
    """Refuse to compare two runs scored on different candidates."""
    if a["fingerprint"] != b["fingerprint"] or a["smoke"] != b["smoke"]:
        why = ("their data has different fingerprints (another shortlist or split)" if a["fingerprint"] != b["fingerprint"]
               else "one is a smoke run (about 20 issues) and the other is not")
        raise PipelineError(f"not compared: {a['run_id']} and {b['run_id']}: {why}. "
                            "Runs are compared only when they scored the same candidates.")


def by_fingerprint(used: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for r in used:
        groups.setdefault(r["fingerprint"], []).append(r)
    return groups


# =====================================================================================================
# numbers
# =====================================================================================================

def load_per_candidate(run: dict) -> pd.DataFrame:
    return pd.read_parquet(Path(run["folder"]) / "per_candidate.parquet")


def per_issue(run: dict) -> pd.DataFrame:
    """Recall@1/5/10 of every issue of one run: repo, tier, split, issue_id, R@1, R@5, R@10.

    Recall divides by ALL changed functions of the issue (`n_gold`), including those the shortlist missed.
    Ties are broken by the run's `tiebreak` column (for RT: the TF-IDF rank, as notebook 04 has always done).
    """
    return issue_recalls(load_per_candidate(run))


def issue_recalls(per_candidate: pd.DataFrame) -> pd.DataFrame:
    """Recall@1/5/10 per issue from a per-candidate table (the columns of `per_candidate.parquet`)."""
    rows = []
    for (repo, issue), g in per_candidate.groupby(["repo", "issue_id"], sort=True):
        rows.append({"repo": repo, "tier": g.tier.iloc[0], "split": g.split.iloc[0], "issue_id": issue,
                     **recall_at_ks_from_labels(g.score.values, g.label.values, ks=KS, n_gold=int(g.n_gold.iloc[0]),
                                                tiebreak=g.tiebreak.values)})
    return pd.DataFrame(rows, columns=["repo", "tier", "split", "issue_id", *RECALLS])


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve over candidates (ties count half); NaN if only one class is present."""
    from scipy.stats import rankdata

    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(np.asarray(scores, dtype=float))
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def micro_macro(issues: pd.DataFrame) -> dict:
    """Micro = mean over issues. Macro = mean over repositories of each repository's mean."""
    out = {"n_repos": issues.repo.nunique(), "n_issues": len(issues)}
    for k in KS:
        out[f"r{k}_micro"] = float(issues[f"R@{k}"].mean())
        out[f"r{k}_macro"] = float(issues.groupby("repo")[f"R@{k}"].mean().mean())
    return out


def run_scores(per_candidate: pd.DataFrame, best_step=None, steps=None, steps_trained=None) -> dict:
    """The headline numbers saved in a run's run.json (`scores`): validation of the familiar repositories only.

    Recall@1/5/10 micro and macro (issue_recalls + micro_macro, the same numbers notebook 05 shows), candidate AUROC,
    and shortlist coverage: the share of the validation issues' changed functions that are in the shortlist at all
    (labelled candidates / n_gold, summed over issues), the ceiling for any re-ranker. Test numbers are never here.
    `steps` is the step budget; `steps_trained` is None unless the trainer reported it (early stopping may end sooner).
    """
    val = per_candidate[(per_candidate.tier == "familiar") & (per_candidate.split == "val")]
    out = {"split": "val", "tier": "familiar", "n_issues": 0, "n_repos": 0, "best_step": best_step,
           "steps": steps, "steps_trained": steps_trained}
    if not len(val):
        return out
    out.update(micro_macro(issue_recalls(val)))
    gold = val.groupby(["repo", "issue_id"]).agg(found=("label", "sum"), n_gold=("n_gold", "first"))
    out["auroc"] = auroc(val.score.values, val.label.values)
    out["shortlist_coverage"] = float(gold.found.sum() / gold.n_gold.sum()) if gold.n_gold.sum() else float("nan")
    out["n_issues"], out["n_repos"] = int(out["n_issues"]), int(out["n_repos"])
    for key, value in out.items():
        if isinstance(value, float):
            out[key] = None if np.isnan(value) else round(value, 6)
    return out


def recall_table(used: list[dict], show: list[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Recall@1/5/10 per arm, tier and split: micro and macro, mean and standard deviation over seeds.

    `show` defaults to what the guard allows (`visible`): validation only unless every run is on main.
    """
    show = visible(used) if show is None else show
    rows = []
    for run in used:
        issues = per_issue(run)
        for tier, split in show:
            part = issues[(issues.tier == tier) & (issues.split == split)]
            if len(part):
                rows.append({"arm": run["arm"], "seed": run["seed"], "tier": tier, "split": split, **micro_macro(part)})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    order = list(dict.fromkeys(r["arm"] for r in used))
    out = []
    for (arm, tier, split), g in df.groupby(["arm", "tier", "split"], sort=False):
        row = {"arm": arm, "tier": tier, "split": split, "seeds": len(g), "repos": int(g.n_repos.iloc[0]),
               "issues": int(g.n_issues.iloc[0])}
        for col in [f"r{k}_{m}" for m in ("micro", "macro") for k in KS]:
            row[col] = g[col].mean()
            row[col + "_sd"] = g[col].std(ddof=1) if len(g) > 1 else 0.0
        out.append(row)
    table = pd.DataFrame(out)
    table["_arm"] = table.arm.map(order.index)
    return table.sort_values(["tier", "split", "_arm"], kind="stable").drop(columns="_arm").reset_index(drop=True)


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    """The recall table as text cells: `0.442 ± 0.010` (the ± part only with several seeds)."""
    if table.empty:
        return table
    out = table[["arm", "tier", "split", "seeds", "repos", "issues"]].copy()
    for m in ("micro", "macro"):
        for k in KS:
            col = f"r{k}_{m}"
            out[f"R@{k} {m}"] = [f"{v:.3f}" + (f" ± {sd:.3f}" if n > 1 else "") for v, sd, n in zip(table[col], table[col + "_sd"], table.seeds)]
    return out


def paired(used: list[dict], baseline_arm: str, show: list[tuple[str, str]] | None = None, metric: str = "R@10") -> pd.DataFrame:
    """Each arm against the baseline arm on the same issues (per-issue Recall@10, averaged over seeds first).

    Refused across fingerprints (`comparable`). One row per arm, tier and split.
    """
    show = visible(used) if show is None else show
    base = [r for r in used if r["arm"] == baseline_arm]
    if not base:
        raise PipelineError(f"baseline arm {baseline_arm!r} has no finished run")

    def mean_per_issue(arm_runs):
        return pd.concat([per_issue(r) for r in arm_runs]).groupby(["repo", "tier", "split", "issue_id"], as_index=False)[metric].mean()

    base_issues, rows = mean_per_issue(base), []
    for arm in dict.fromkeys(r["arm"] for r in used if r["arm"] != baseline_arm):
        arm_runs = [r for r in used if r["arm"] == arm]
        comparable(arm_runs[0], base[0])
        both = mean_per_issue(arm_runs).merge(base_issues, on=["repo", "tier", "split", "issue_id"], suffixes=("", "_base"))
        for tier, split in show:
            part = both[(both.tier == tier) & (both.split == split)]
            if len(part):
                c = paired_comparison(part[metric].values, part[metric + "_base"].values)
                rows.append({"arm": arm, "against": baseline_arm, "tier": tier, "split": split, "issues": c["n"],
                             f"{metric} difference": c["mean_diff"], "95% low": c["ci_low"], "95% high": c["ci_high"],
                             "wins": c["wins"], "ties": c["ties"], "losses": c["losses"], "Wilcoxon p": c["wilcoxon_p"]})
    return pd.DataFrame(rows)


# =====================================================================================================
# record: results/master/<run_id>.csv
# =====================================================================================================

def evaluator_commit(root: Path) -> str:
    """The last commit that changed the evaluator's code (not the checkout's head, so the record is stable)."""
    return runs._git(root, "log", "-1", "--format=%h", "--", *EVALUATOR_FILES) or "unknown"


def master_rows(run: dict, root: Path) -> pd.DataFrame:
    """The record of one run: one row per tier x split, sorted. Test and unseen rows only if the run is on main.

    Derived only from the run folder, with no timestamps, so writing it again gives the same bytes.
    """
    if run["kind"] in ("stub", "smoke"):
        raise PipelineError(f"{run['run_id']} is a {run['kind']} run. Stub and smoke runs are never recorded.")
    if run["dirty"]:
        raise PipelineError(f"{run['run_id']} was made from uncommitted changes (-dirty) and is never recorded.")
    model = run["config"]["model"]
    issues, cands = per_issue(run), load_per_candidate(run)
    rows = []
    for tier, split in visible([run]):
        part = issues[(issues.tier == tier) & (issues.split == split)]
        if not len(part):
            continue
        c = cands[(cands.tier == tier) & (cands.split == split)]
        rows.append({
            "run_id": run["run_id"], "experiment": run["experiment"], "arm": run["arm"], "seed": run["seed"],
            "kind": run["kind"], "dataset": run["dataset"], "rule_build": run["rule_build"] or "", "view": run["view"],
            "fingerprint": run["fingerprint"], "code_commit": run["commit"][:7], "branch": run["branch"],
            "on_main": run["on_main"], "init": model["init"], "train": model["train"], "ctx": model["ctx"],
            "steps": run.get("steps", model.get("steps")), "select_by": model["select_by"], "eval_seed": model["eval_seed"],
            "best_step": run.get("best_step"), "best_at_end": run.get("best_at_end", ""), "gpu": run.get("gpu") or "",
            "train_min": run.get("train_minutes"), "score_min": run.get("score_minutes"),
            "tier": tier, "split": split, **micro_macro(part), "auroc": auroc(c.score.values, c.label.values),
            "evaluator_commit": evaluator_commit(root),
        })
    table = pd.DataFrame(rows, columns=MASTER_COLUMNS).sort_values(["tier", "split"], kind="stable")
    for col in [c for c in MASTER_COLUMNS if c.endswith(("_micro", "_macro")) or c in ("auroc", "train_min", "score_min")]:
        table[col] = pd.to_numeric(table[col]).round(6)
    return table


def write_master(used: list[dict], root: Path, results_dir: Path | None = None) -> dict:
    """Write `results/master/<run_id>.csv` for every run. Returns counts; the caller prints the summary line.

    Refuses (and writes nothing) if any run is a stub, smoke or -dirty run.
    """
    tables = {r["run_id"]: master_rows(r, root) for r in used}   # refuses before anything is written
    folder = Path(results_dir or Path(root) / "results") / "master"
    folder.mkdir(parents=True, exist_ok=True)
    added = changed = same = rows = 0
    for rid, table in tables.items():
        text = table.to_csv(index=False, lineterminator="\n")
        path = folder / f"{rid}.csv"
        if not path.exists():
            added, rows = added + 1, rows + len(table)
        elif path.read_text(encoding="utf-8") != text:
            changed += 1
        else:
            same += 1
        path.write_text(text, encoding="utf-8")
    return {"folder": folder, "added": added, "rows": rows, "changed": changed, "unchanged": same,
            "line": f"results/master/: +{added} files ({rows} rows), {changed} changed" + (f", {same} already there" if same else "")}


def read_master(root: Path, results_dir: Path | None = None) -> pd.DataFrame:
    """The whole record as one table (every file in results/master/)."""
    files = sorted((Path(results_dir or Path(root) / "results") / "master").glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=MASTER_COLUMNS)
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


# =====================================================================================================
# the report, as notebook 05 and scripts/evaluate.py print it
# =====================================================================================================

def all_runs_table(drive: Path, root: Path) -> pd.DataFrame:
    """Every run on Drive, whatever branch made it. Runs in the same `table` scored the same candidates.

    `folder` says where each run was read from: runs_rounds/ (new) or runs/ (the old, read-only history)."""
    rows = [annotate(r, root) for r in runs.list_runs(drive)]
    tables = {fp: i + 1 for i, fp in enumerate(dict.fromkeys(r["fingerprint"] for r in rows))}
    return pd.DataFrame([{"table": tables[r["fingerprint"]], "fingerprint": r["fingerprint"][:8], "dataset": r["dataset"],
                          "run_id": r["run_id"], "branch": r["branch"], "commit": r["commit7"], "kind": r["kind"],
                          "status": status_label(r), "folder": Path(r["folder"]).parent.name} for r in rows],
                        columns=["table", "fingerprint", "dataset", "run_id", "branch", "commit", "kind", "status", "folder"]) \
        .sort_values(["table", "run_id"], kind="stable").reset_index(drop=True)


def report(experiment: str, drive: Path, root: Path, show: list[tuple[str, str]] | None = None) -> dict:
    """Everything notebook 05 shows for one experiment, as data. `text` is the same report as plain text."""
    used, superseded = experiment_runs(experiment, drive, root)
    prog = progress(experiment, drive, root)
    try:
        baseline = runs.load_experiment(experiment, root).get("baseline_arm")
    except PipelineError:
        baseline = used[0]["config"].get("baseline_arm") if used else None
    lines = [banner(used), f"experiment {experiment}: {len(prog)} runs: {progress_line(prog)}", prog.to_string(index=False)]
    old_line = "\n".join(x for x in (runs.old_folder_line(used + superseded), mixed_folders_line(used)) if x)
    if old_line:
        lines.insert(1, old_line)
    groups, tables, tests = by_fingerprint(used), {}, {}
    for fp, group in groups.items():
        lines.append(f"\ndataset {', '.join(sorted({r['dataset'] for r in group}))}, fingerprint {fp[:8]}, "
                     f"view per arm: {', '.join(dict.fromkeys(r['arm'] + ' = ' + r['view'] for r in group))}")
        tables[fp] = recall_table(group, show)
        lines.append(format_table(tables[fp]).to_string(index=False) if len(tables[fp]) else "(nothing to show)")
        if baseline and any(r["arm"] == baseline for r in group) and len({r["arm"] for r in group}) > 1:
            tests[fp] = paired(group, baseline, show)
            lines.append(f"paired test against {baseline} (per-issue Recall@10; the interval covers issues, not seeds):")
            lines.append(tests[fp].round(4).to_string(index=False))
    if len(groups) > 1:
        lines.append("\nThese tables are NOT compared with each other: their data has different fingerprints "
                     "(another shortlist or split).")
    if used:
        lines.append("\nruns used: " + ", ".join(f"{r['run_id']} ({r['branch']})" for r in used))
    if superseded:
        lines.append("earlier runs of the same arm and seed, not used: " + ", ".join(r["run_id"] for r in superseded))
    return {"used": used, "superseded": superseded, "progress": prog, "tables": tables, "paired": tests,
            "baseline_arm": baseline, "banner": lines[0], "old_folder_line": old_line, "text": "\n".join(lines)}
