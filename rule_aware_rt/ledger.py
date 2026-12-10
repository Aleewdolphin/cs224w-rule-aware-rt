"""The results ledger: `runs_rounds/results.csv`, one line per run, and the lines a person pastes into the sheet.

    ledger_table   every run folder in runs_rounds/ as a table (reads only)
    rebuild        ledger_table, written to runs_rounds/results.csv from scratch (atomically)
    paste_block    the cells for one run's row of the team spreadsheet ("Next experiments" tab)
    mark_recorded  note that a run's numbers are in the sheet (a small file in runs_rounds/_sheet_recorded/)
    after_run      what notebook 04 calls when a run is saved: rebuild, then print that run's paste block

The ledger is never appended to: it is rebuilt from the run folders every time, so two Colab tabs finishing at the
same moment cannot corrupt it (the last rebuild wins, and both rebuilds saw complete run folders). The numbers come
from each run's `scores` block (evaluation.run_scores, written by runs.save_run); nothing here defines a metric.
The spreadsheet is an .xlsx file on Drive, so no code writes to it: a person pastes the block printed here.

Baselines. A run's `baseline` is a run id (used exactly; a run id that does not exist is an error in the ledger) or
a sheet ID such as R0: then, among finished, non-stub runs with that sheet_id, the one with the same data fingerprint,
then the same seed, then the same commit, then the latest finished. Seed comes before commit so that seed 1 of an
experiment is compared with seed 1 of the baseline even when another seed of the baseline shares its commit.
`baseline_match` says how it matched. A baseline on other data (another shortlist) still gets a delta, labelled
unpaired, because Round 1 compares shortlists to R0.

Means over seeds. Runs with a sheet_id are averaged with every finished run of the same sheet_id, arm, data and
settings (the experiment file's contents apart from its seed list), whatever the experiment file's name or commit:
seeds 1 and 2 added later in a second file join seed 0. Runs without a sheet_id are grouped as before, by
experiment, arm and commit. `runs_in_mean` lists the runs behind each mean.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

from rule_aware_rt import evaluation, runs
from rule_aware_rt.runs import PipelineError

MARKER_FOLDER = "_sheet_recorded"
ERROR_CHARS = 200
LEDGER_COLUMNS = [
    "run_id", "sheet_id", "round", "experiment", "arm", "seed", "status", "kind", "sheet_recorded",
    "val_r10", "val_r10_mean_over_seeds", "seeds_in_mean",
    "val_r1_micro", "val_r5_micro", "val_r1_macro", "val_r5_macro", "val_r10_macro",
    "val_auroc", "val_shortlist_coverage", "val_issues", "best_step", "steps",
    "baseline", "baseline_run_id", "baseline_val_r10", "baseline_val_r10_mean_over_seeds", "baseline_seeds_in_mean",
    "delta_val_r10_unpaired", "baseline_match", "error", "commit", "branch", "gpu", "start", "end", "runs_in_mean",
]
# The spreadsheet's columns the paste block fills, in the sheet's order. In the "Next experiments" tab, Status and
# the two Val R@10 columns sit side by side (M, N, O in the copy of 2026-12-09), so one tab-separated line fills them;
# "Run ids / link" is further right and gets its own line.
SHEET_COLUMNS = ("Status", "Val R@10 baseline (mean over seeds)", "Val R@10 new arm (mean over seeds)")
DIFFERENT_DATA = "different data: shortlists differ, delta is unpaired and coverage differs"


def _kind(r: dict) -> str:
    return "stub" if r.get("stub") else "smoke" if r.get("smoke") else "run"


def _scores(r: dict) -> dict:
    """A done run's scores block; if it has none (old folder, or the summary failed), computed the same way now."""
    if r.get("scores"):
        return r["scores"]
    if r.get("status") != "done" or not (Path(r["folder"]) / "per_candidate.parquet").exists():
        return {}
    try:
        return evaluation.run_scores(evaluation.load_per_candidate(r), best_step=r.get("best_step"), steps=r.get("steps"))
    except Exception as err:   # noqa: BLE001: one bad file must not stop the ledger
        print(f"WARNING: {r['run_id']}: could not summarise its scores ({type(err).__name__}: {err})")
        return {}


def marker(drive: Path, run_id: str) -> Path:
    return runs.runs_root(drive) / MARKER_FOLDER / f"{run_id}.txt"


def _recipe(r: dict) -> str:
    """What a run was asked to do, apart from its seed: the experiment file's settings and this arm's entry."""
    config = dict(r.get("config") or {})
    grid = config.pop("grid", None) or {}
    return json.dumps({"settings": config, "arm": (grid.get("arm") or {}).get(r["arm"])}, sort_keys=True, default=str)


def _group_key(r: dict) -> tuple:
    """Runs with equal keys are seeds of one thing, and the sheet's Val R@10 columns are means over them."""
    common = (r["arm"], _kind(r), bool(r.get("old_folder")))
    if r.get("sheet_id"):    # one sheet row: same data and settings, whatever the experiment file's name or commit
        return ("sheet", r["sheet_id"], r.get("fingerprint"), _recipe(r), *common)
    return ("experiment", r["experiment"], r.get("commit"), *common)


def seed_group(run: dict, every: list[dict]) -> list[dict]:
    """The finished runs that are seeds of the same thing as `run` (see _group_key), one per seed (the latest), by seed."""
    latest: dict[int, dict] = {}
    key = _group_key(run)
    for r in sorted(every, key=lambda r: (r.get("end") or "", r["run_id"])):
        if r["status"] == "done" and _group_key(r) == key:
            latest[r["seed"]] = r
    return [latest[s] for s in sorted(latest)]


def mean_r10(group: list[dict]) -> float | None:
    values = [_scores(r).get("r10_micro") for r in group]
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 6) if values else None


def find_baseline(run: dict, every: list[dict]) -> tuple[dict | None, str]:
    """The run that `run`'s baseline names, and how it matched (or, with no run, why not). See the module text."""
    want = run.get("baseline")
    if not want:
        return None, ""
    by_id = {r["run_id"]: r for r in every}
    if "__" in want:   # run ids look like <experiment>__<arm>__s<seed>__<commit>; sheet IDs never hold "__"
        base = by_id.get(want)
        if base is None:
            return None, f"no run with id {want} (in {runs.runs_folder()}/ or the old {runs.OLD_RUNS_FOLDER}/)"
        if base["status"] != "done":
            return None, f"baseline run {want} is {base['status']}, not done"
        how = "named by run id"
    else:
        candidates = [r for r in every if r.get("sheet_id") == want and r["status"] == "done" and not r.get("stub")
                      and bool(r.get("smoke")) == bool(run.get("smoke")) and r["run_id"] != run["run_id"]]
        if not candidates:
            return None, f"no finished run with sheet ID {want} yet"
        base = max(candidates, key=lambda r: (r.get("fingerprint") == run.get("fingerprint"),
                                              r.get("seed") == run.get("seed"),
                                              r.get("commit") == run.get("commit"), r.get("end") or "", r["run_id"]))
        how = f"sheet ID {want}" + (f", chosen from {len(candidates)} finished runs" if len(candidates) > 1 else "")
    parts = [how, "same commit" if base.get("commit") == run.get("commit") else "other commit",
             "same data" if base.get("fingerprint") == run.get("fingerprint") else DIFFERENT_DATA]
    if base.get("seed") != run.get("seed"):
        parts.append(f"baseline seed {base.get('seed')}, this run seed {run.get('seed')}")
    if base.get("old_folder"):
        parts.append(f"read from the old {runs.OLD_RUNS_FOLDER}/ folder")
    return base, "; ".join(parts)


def ledger_table(drive: Path) -> pd.DataFrame:
    """One row per run folder in runs_rounds/ (done, running, failed and unreadable), oldest first. Reads only."""
    every, bad = runs.scan_runs(drive)          # runs_rounds/ first, then the old runs/ (for baselines only)
    for b in bad:
        print(f"WARNING: skipped run folder {b['where']}: {b['problem']}")
    rows = []
    for r in (r for r in every if not r.get("old_folder")):
        done = r["status"] == "done"
        s = _scores(r) if done else {}
        group = seed_group(r, every) if done else []
        base, match = find_baseline(r, every) if done else (None, "")
        base_group = seed_group(base, every) if base else []
        mine, theirs = s.get("r10_micro"), (_scores(base).get("r10_micro") if base else None)
        rows.append({
            "run_id": r["run_id"], "sheet_id": r.get("sheet_id"), "round": r.get("round"), "experiment": r["experiment"],
            "arm": r["arm"], "seed": r["seed"], "status": r["status"], "kind": _kind(r),
            "sheet_recorded": ("yes" if marker(drive, r["run_id"]).exists() else "no") if done else "",
            "val_r10": mine, "val_r10_mean_over_seeds": mean_r10(group) if group else None,
            "seeds_in_mean": " ".join(f"s{g['seed']}" for g in group),
            **{f"val_{k}": s.get(k) for k in ("r1_micro", "r5_micro", "r1_macro", "r5_macro", "r10_macro", "auroc",
                                             "shortlist_coverage")},
            "val_issues": s.get("n_issues"), "best_step": s.get("best_step", r.get("best_step")),
            "steps": s.get("steps", r.get("steps")),
            "baseline": r.get("baseline"), "baseline_run_id": base["run_id"] if base else None,
            "baseline_val_r10": theirs, "baseline_val_r10_mean_over_seeds": mean_r10(base_group) if base_group else None,
            "baseline_seeds_in_mean": " ".join(g["run_id"] for g in base_group),
            "delta_val_r10_unpaired": round(mine - theirs, 6) if mine is not None and theirs is not None else None,
            "baseline_match": match, "error": (r.get("error") or "")[:ERROR_CHARS],
            "commit": (r.get("commit") or "")[:7] + ("-dirty" if r.get("dirty") else ""),
            "branch": r.get("branch"), "gpu": r.get("gpu"), "start": r.get("start"), "end": r.get("end"),
            "runs_in_mean": " ".join(g["run_id"] for g in group),
        })
    for b in (b for b in bad if not b["old_folder"]):
        rows.append({"run_id": b["run_id"], "experiment": b["experiment"], "status": "unreadable", "error": b["problem"]})
    return pd.DataFrame(rows, columns=LEDGER_COLUMNS)


def not_recorded(table: pd.DataFrame) -> list[str]:
    done = table[(table.status == "done") & (table.kind == "run") & table.sheet_id.notna()]
    return list(done[done.sheet_recorded == "no"].run_id)


def rebuild(drive: Path) -> dict:
    """Rewrite runs_rounds/results.csv from every run.json there. Returns the table, its path and a summary line."""
    table = ledger_table(drive)
    buf = io.StringIO()
    table.to_csv(buf, index=False, lineterminator="\n")
    path = runs.drive_write(runs.runs_root(drive) / runs.LEDGER_FILE, buf.getvalue(), rebuilt=True)
    todo = not_recorded(table)
    counts = ", ".join(f"{int((table.status == s).sum())} {s}" for s in ("done", "running", "failed", "unreadable"))
    line = (f"{runs.runs_folder()}/{runs.LEDGER_FILE}: {len(table)} runs ({counts}); {len(todo)} finished run(s) not yet "
            f"in the sheet" + (f": {', '.join(todo)}" if todo else ""))
    return {"table": table, "path": path, "not_recorded": todo, "line": line}


def _cell(value) -> str:
    return "" if value is None or pd.isna(value) else f"{float(value):.4f}"


def _blank(value) -> bool:
    return value is None or (not isinstance(value, str) and pd.isna(value)) or value == ""


def paste_block(row: dict, table: pd.DataFrame | None = None) -> str:
    """The text a person pastes into the run's sheet row (`row`: a row of the ledger table, as a dict).

    Values are means over the finished seeds of the same sheet row, data and settings (`runs_in_mean`). A baseline
    value is printed only with the run(s) it came from; with no baseline run, no baseline value is printed at all."""
    rid = row["run_id"]
    if row["status"] != "done":
        return f"{rid}: {row['status']}, nothing to paste yet"
    if row["kind"] != "run":
        return f"{rid}: a {row['kind']} run (plumbing test), never goes in the sheet"
    if _blank(row.get("sheet_id")):
        return f"{rid}: no sheet_id in its experiment file, so no sheet row (val R@10 {_cell(row['val_r10'])})"
    seeds = str(row["seeds_in_mean"]).split()
    group_ids = [rid] if _blank(row.get("runs_in_mean")) else str(row["runs_in_mean"]).split()
    over = f"mean over {len(seeds)} seed{'s' if len(seeds) != 1 else ''} ({', '.join(seeds)})"
    mine = _cell(row["val_r10_mean_over_seeds"])
    is_base = _blank(row.get("baseline"))
    lines = [f"SHEET ROW {row['sheet_id']} (round {row['round'] if not _blank(row.get('round')) else '?'}), "
             f"{len(group_ids)} run(s): {', '.join(group_ids)}"
             + (", already marked as recorded" if row.get("sheet_recorded") == "yes" else "")]
    if is_base:
        lines += [f"  Val R@10 = {mine}, {over}; this run is the round's baseline, so it fills the baseline column",
                  f"  select the Status cell of row {row['sheet_id']} and paste ({', '.join(SHEET_COLUMNS[:2])}; tab-separated):",
                  f"done\t{mine}"]
    elif _blank(row.get("baseline_run_id")):
        lines += [f"  Val R@10 new arm = {mine}, {over}",
                  f"  no baseline value: {row['baseline_match']}. Paste these one cell at a time, so the baseline cell is left alone:",
                  "  into Status:", "done", f"  into \"{SHEET_COLUMNS[2]}\":", mine]
    else:
        base_runs = str(row["baseline_seeds_in_mean"]).split()
        lines += [f"  Val R@10 new arm = {mine}, {over}",
                  f"  Val R@10 baseline = {_cell(row['baseline_val_r10_mean_over_seeds'])}, mean over {len(base_runs)} "
                  f"seed{'s' if len(base_runs) != 1 else ''} of baseline {row['baseline']}: {', '.join(base_runs)}",
                  f"  baseline match: {row['baseline_match']}"]
        if DIFFERENT_DATA in str(row["baseline_match"]):
            lines.append("  NOTE: the baseline was scored on other data (another shortlist): compare with care")
        delta = (float(row["val_r10_mean_over_seeds"]) - float(row["baseline_val_r10_mean_over_seeds"])
                 if not _blank(row["val_r10_mean_over_seeds"]) and not _blank(row["baseline_val_r10_mean_over_seeds"]) else None)
        if delta is not None:
            lines.append(f"  unpaired delta {delta:+.4f} (the paired test is notebook 05)")
        lines += [f"  select the Status cell of row {row['sheet_id']} and paste ({', '.join(SHEET_COLUMNS)}; tab-separated):",
                  f"done\t{_cell(row['baseline_val_r10_mean_over_seeds'])}\t{mine}"]
    lines += ["  paste into \"Run ids / link\":", ", ".join(group_ids),
              f"  then: python scripts/evaluate.py --mark-recorded {' '.join(group_ids)}"]
    return "\n".join(lines)


def paste_blocks(table: pd.DataFrame, run_ids: list[str] | None = None, unrecorded_only: bool = True) -> list[str]:
    """Paste blocks for `run_ids` (an unknown id is refused), or for every finished run not yet in the sheet
    (one block per group of seeds: see _group_key)."""
    rows = {r["run_id"]: r for r in table.to_dict("records")}
    if run_ids is not None:
        unknown = [r for r in run_ids if r not in rows]
        if unknown:
            raise PipelineError(f"no run {', '.join(unknown)} in {runs.runs_folder()}/ (only runs there go in the ledger "
                                "and the sheet; check the id with python scripts/evaluate.py --ledger)")
        chosen = [rows[r] for r in run_ids]
    else:
        todo = set(not_recorded(table)) if unrecorded_only else set(rows)
        chosen, seen = [], set()
        for r in reversed(list(rows.values())):   # the latest seed of a group stands for the group
            key = r["runs_in_mean"] if not _blank(r.get("runs_in_mean")) else r["run_id"]
            if r["run_id"] in todo and key not in seen:
                seen.add(key)
                chosen.append(r)
        chosen.reverse()
    return [paste_block(r, table) for r in chosen]


def mark_recorded(drive: Path, run_id: str) -> str:
    """Note that a finished run's numbers are in the sheet: writes runs_rounds/_sheet_recorded/<run_id>.txt."""
    record, problem = runs.inspect_run(runs.run_dir(drive, run_id))
    if not record:
        raise PipelineError(f"no readable run {run_id} in {runs.runs_folder()}/ ({problem}); only runs there go in the ledger")
    if record["status"] != "done":
        raise PipelineError(f"run {run_id} is {record['status']}; only a finished run is recorded in the sheet")
    path = marker(drive, run_id)
    if path.exists():
        return f"{run_id}: already marked as recorded in the sheet"
    runs.drive_write(path, f"recorded in the sheet ({record.get('sheet_id')}) at {runs.now()}\n")
    return f"{run_id}: marked as recorded in the sheet"


def after_run(drive: Path, run_id: str) -> str:
    """Rebuild the ledger and return its summary line and the paste block of the run that just finished."""
    result = rebuild(drive)
    return "\n".join([result["line"], *paste_blocks(result["table"], [run_id])])
