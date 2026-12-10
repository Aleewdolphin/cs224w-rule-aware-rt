"""The results ledger: `runs_rounds/results.csv`, one line per run, and the line a person pastes into the sheet.

    rebuild        scan every run.json in runs_rounds/ and rewrite results.csv from scratch (atomically)
    paste_block    the cells for one run's row of the team spreadsheet ("Next experiments" tab)
    mark_recorded  note that a run's numbers are in the sheet (a small file in runs_rounds/_sheet_recorded/)
    after_run      what notebook 04 calls when a run is saved: rebuild, then print that run's paste block

The ledger is never appended to: it is rebuilt from the run folders every time, so two Colab tabs finishing at the
same moment cannot corrupt it (the last rebuild wins, and both rebuilds saw complete run folders). The numbers come
from each run's `scores` block (evaluation.run_scores, written by runs.save_run); nothing here scores anything.
The spreadsheet is an .xlsx file on Drive, so no code writes to it: a person pastes the block printed here.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from rule_aware_rt import evaluation, runs
from rule_aware_rt.runs import PipelineError

MARKER_FOLDER = "_sheet_recorded"
SCORE_COLUMNS = ["val_r1_micro", "val_r5_micro", "val_r10_micro", "val_r1_macro", "val_r5_macro", "val_r10_macro",
                 "val_auroc", "val_shortlist_coverage", "val_issues", "best_step", "steps"]
LEDGER_COLUMNS = ["sheet_id", "round", "experiment", "arm", "seed", "status", "kind", "sheet_recorded", *SCORE_COLUMNS,
                  "baseline", "baseline_run_id", "baseline_val_r10_micro", "delta_val_r10_unpaired", "baseline_note",
                  "commit", "branch", "gpu", "start", "end", "run_folder"]
# The spreadsheet's columns that the paste block fills, in the sheet's order. In the "Next experiments" tab, Status
# and the two Val R@10 columns sit side by side (M, N, O in the copy of 2026-12-09), so one tab-separated line fills
# them; "Run ids / link" is further right and gets its own line.
SHEET_COLUMNS = ("Status", "Val R@10 baseline (mean over seeds)", "Val R@10 new arm (mean over seeds)")


def _kind(r: dict) -> str:
    return "stub" if r.get("stub") else "smoke" if r.get("smoke") else "run"


def _scores(r: dict) -> dict:
    """A run's scores block; for a done run saved before scores existed (old folder), computed the same way now."""
    if r.get("scores"):
        return r["scores"]
    if r.get("status") == "done" and (Path(r["folder"]) / "per_candidate.parquet").exists():
        return evaluation.run_scores(evaluation.load_per_candidate(r), best_step=r.get("best_step"), steps=r.get("steps"))
    return {}


def marker(drive: Path, run_id: str) -> Path:
    return runs.runs_root(drive) / MARKER_FOLDER / f"{run_id}.txt"


def find_baseline(run: dict, every: list[dict]) -> tuple[dict | None, str]:
    """The run a run's `baseline` points at, and a note. `baseline` is a run id, or a sheet ID such as R0 (then the
    most recently finished, non-plumbing run with that sheet_id in runs_rounds/). Old runs/ is searched for run ids
    only, and the note says so."""
    want = run.get("baseline")
    if not want:
        return None, ""
    by_id = {r["run_id"]: r for r in every}
    if want in by_id:
        base = by_id[want]
        note = f"baseline read from the old {runs.OLD_RUNS_FOLDER}/ folder" if base.get("old_folder") else ""
    else:
        found = sorted((r for r in every if r.get("sheet_id") == want and r["status"] == "done" and not r.get("old_folder")
                        and _kind(r) == _kind(run)), key=lambda r: (r.get("end") or "", r["run_id"]))
        if not found:
            return None, f"baseline {want}: no finished run yet"
        base = found[-1]
        note = f"baseline {want} has {len(found)} finished runs; used the latest" if len(found) > 1 else ""
    if base["status"] != "done":
        return None, f"baseline {want}: run {base['run_id']} is {base['status']}"
    if base.get("fingerprint") != run.get("fingerprint") or bool(base.get("smoke")) != bool(run.get("smoke")):
        return base, f"baseline {base['run_id']} scored other candidates (another fingerprint): no delta"
    return base, note


def ledger_table(drive: Path) -> pd.DataFrame:
    """One row per run folder in runs_rounds/ (done, running and failed), oldest first."""
    every = runs.list_runs(drive)                      # runs_rounds/ first, then the old runs/ (for baselines only)
    rows = []
    for r in (r for r in every if not r.get("old_folder")):
        s = _scores(r) if r["status"] == "done" else {}
        base, note = find_baseline(r, every) if r["status"] == "done" else (None, "")
        base_r10 = _scores(base).get("r10_micro") if base else None
        same = base is not None and "no delta" not in note
        rows.append({
            "sheet_id": r.get("sheet_id"), "round": r.get("round"), "experiment": r["experiment"], "arm": r["arm"],
            "seed": r["seed"], "status": r["status"], "kind": _kind(r),
            "sheet_recorded": ("yes" if marker(drive, r["run_id"]).exists() else "no") if r["status"] == "done" else "",
            **{f"val_{k}": s.get(k) for k in ("r1_micro", "r5_micro", "r10_micro", "r1_macro", "r5_macro", "r10_macro",
                                             "auroc", "shortlist_coverage")},
            "val_issues": s.get("n_issues"), "best_step": s.get("best_step", r.get("best_step")),
            "steps": s.get("steps", r.get("steps")),
            "baseline": r.get("baseline"), "baseline_run_id": base["run_id"] if base else None,
            "baseline_val_r10_micro": base_r10,
            "delta_val_r10_unpaired": (round(s["r10_micro"] - base_r10, 6)
                                       if same and s.get("r10_micro") is not None and base_r10 is not None else None),
            "baseline_note": note, "commit": (r.get("commit") or "")[:7] + ("-dirty" if r.get("dirty") else ""),
            "branch": r.get("branch"), "gpu": r.get("gpu"), "start": r.get("start"), "end": r.get("end"),
            "run_folder": Path(r["folder"]).name,
        })
    return pd.DataFrame(rows, columns=LEDGER_COLUMNS)


def rebuild(drive: Path) -> dict:
    """Rewrite runs_rounds/results.csv from every run.json there. Returns the table, its path and a summary line."""
    table = ledger_table(drive)
    buf = io.StringIO()
    table.to_csv(buf, index=False, lineterminator="\n")
    path = runs.drive_write(runs.runs_root(drive) / runs.LEDGER_FILE, buf.getvalue(), rebuilt=True)
    done = table[table.status == "done"]
    todo = done[(done.sheet_recorded == "no") & (done.kind == "run") & done.sheet_id.notna()]
    line = (f"{runs.runs_folder()}/{runs.LEDGER_FILE}: {len(table)} runs ({len(done)} done, "
            f"{int((table.status == 'running').sum())} running, {int((table.status == 'failed').sum())} failed); "
            f"{len(todo)} finished run(s) not yet in the sheet" + (f": {', '.join(todo.run_folder)}" if len(todo) else ""))
    return {"table": table, "path": path, "not_recorded": list(todo.run_folder), "line": line}


def _cell(value) -> str:
    return "" if value is None or pd.isna(value) else f"{float(value):.4f}"


def paste_block(row: dict) -> str:
    """The text a person pastes into the run's sheet row (`row`: a row of the ledger table, as a dict)."""
    rid = row["run_folder"]
    if row["status"] != "done":
        return f"{rid}: {row['status']}, nothing to paste yet"
    if row["kind"] != "run":
        return f"{rid}: a {row['kind']} run (plumbing test), never goes in the sheet"
    if not row.get("sheet_id") or pd.isna(row.get("sheet_id")):
        return f"{rid}: no sheet_id in its experiment file, so no sheet row (val R@10 {_cell(row['val_r10_micro'])})"
    is_base = not row.get("baseline") or pd.isna(row.get("baseline"))
    cells = ["done", _cell(row["val_r10_micro"])] if is_base else ["done", _cell(row["baseline_val_r10_micro"]),
                                                                 _cell(row["val_r10_micro"])]
    head = (f"SHEET ROW {row['sheet_id']} (round {row['round'] or '?'}), run {rid}"
            + (", already marked as recorded" if row.get("sheet_recorded") == "yes" else ""))
    which = ", ".join(SHEET_COLUMNS[:len(cells)])
    lines = [head, f"  select the Status cell of row {row['sheet_id']} and paste ({which}; tab-separated):", "\t".join(cells)]
    if not is_base:
        if row.get("delta_val_r10_unpaired") is not None and not pd.isna(row.get("delta_val_r10_unpaired")):
            lines.append(f"  (baseline {row['baseline']} = {row['baseline_run_id']}; unpaired delta "
                         f"{row['delta_val_r10_unpaired']:+.4f}; the paired test is notebook 05)")
        else:
            lines.append(f"  WARNING: {row['baseline_note'] or 'no baseline value'}. The baseline cell above is empty; "
                         "pasting it clears that cell, so fill it by hand or paste the last cell alone.")
    lines += ["  paste into \"Run ids / link\":", rid,
              f"  then: python scripts/evaluate.py --mark-recorded {rid}"]
    return "\n".join(lines)


def paste_blocks(table: pd.DataFrame, run_ids: list[str] | None = None, unrecorded_only: bool = True) -> list[str]:
    rows = table.to_dict("records")
    if run_ids is not None:
        rows = [r for r in rows if r["run_folder"] in run_ids]
    elif unrecorded_only:
        rows = [r for r in rows if r["status"] == "done" and r["sheet_recorded"] == "no" and r["kind"] == "run"
                and r.get("sheet_id") and not pd.isna(r.get("sheet_id"))]
    return [paste_block(r) for r in rows]


def mark_recorded(drive: Path, run_id: str) -> str:
    """Note that a finished run's numbers are in the sheet: writes runs_rounds/_sheet_recorded/<run_id>.txt."""
    record = runs.read_run_json(runs.run_dir(drive, run_id))
    if not record:
        raise PipelineError(f"no run {run_id} in {runs.runs_folder()}/ (only runs there go in the ledger)")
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
