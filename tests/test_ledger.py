"""rule_aware_rt/ledger.py: runs_rounds/results.csv, the sheet paste block, and the sheet_recorded marker."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rule_aware_rt import ledger, runs
from rule_aware_rt.runs import PipelineError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def default_runs_folder(monkeypatch):
    monkeypatch.delenv(runs.RUNS_FOLDER_ENV, raising=False)


def per_candidate(gold_first: bool) -> pd.DataFrame:
    """Two validation issues of one repository, 12 candidates each, one changed function (of n_gold 1) per issue.
    gold_first: the changed function scores highest (Recall@10 = 1), else lowest (rank 12, Recall@10 = 0)."""
    rows = []
    for issue in (1, 2):
        for fn in range(12):
            gold = fn == 0
            rows.append({"repo": "a", "tier": "familiar", "split": "val", "issue_id": issue, "function_id": fn,
                         "score": (1.0 if gold_first else -1.0) if gold else fn / 100, "label": gold, "n_gold": 1,
                         "tiebreak": fn + 1})
    return pd.DataFrame(rows)


def make_run(drive, rid, status="done", gold_first=False, fingerprint="fp1", old=False, **sheet):
    exp, arm, seed, commit = rid.split("__")
    record = {"run_id": rid, "experiment": exp, "arm": arm, "seed": int(seed[1:]), "fingerprint": fingerprint,
              "smoke": False, "stub": False, "branch": "main", "commit": commit + "0" * 33, "dirty": False, "gpu": "NVIDIA L4",
              "start": "2026-12-10T01:00:00+00:00", "end": None, "status": "running", "best_step": None,
              **{k: sheet.get(k) for k in runs.SHEET_KEYS}}
    folder = (Path(drive) / runs.OLD_RUNS_FOLDER / rid) if old else runs.run_dir(drive, rid)
    runs.drive_write(folder / "run.json", json.dumps(record), replace_in_unfinished_run=not old)
    if status == "done" and not old:
        runs.save_run(drive, record, per_candidate(gold_first), best_step=120, steps=960)
    elif status == "done":   # an old run, saved before run.json had scores
        record.update(status="done", end="2026-12-09T03:11:09+00:00")
        (folder / "run.json").write_text(json.dumps(record))
        per_candidate(gold_first).to_parquet(folder / "per_candidate.parquet", index=False)
    elif status == "failed":
        runs.fail_run(drive, record, "RuntimeError: out of memory")
    return rid


@pytest.fixture
def drive(tmp_path):
    d = tmp_path / "drive"
    make_run(d, "dev6_rules__plain__s0__abc1234", gold_first=False, sheet_id="R0", round="R0")
    make_run(d, "dev6_rules__rules__s0__abc1234", gold_first=True, sheet_id="E28", round="R2", baseline="R0")
    make_run(d, "e09__new__s0__abc1234", gold_first=True, sheet_id="E09", round="R1", baseline="R9")   # no R9 run
    make_run(d, "e10__new__s0__abc1234", status="failed", sheet_id="E10", round="R1", baseline="R0")
    make_run(d, "e11__new__s0__abc1234", status="running", sheet_id="E11", round="R1", baseline="R0")
    return d


def test_the_ledger_has_one_line_per_run_with_scores_and_an_unpaired_delta(drive):
    result = ledger.rebuild(drive)
    path = drive / "runs_rounds" / "results.csv"
    assert result["path"] == path and list(pd.read_csv(path).columns) == ledger.LEDGER_COLUMNS
    t = pd.read_csv(path).set_index("run_folder")
    assert len(t) == 5 and set(t.status) == {"done", "failed", "running"}
    plain, rules = t.loc["dev6_rules__plain__s0__abc1234"], t.loc["dev6_rules__rules__s0__abc1234"]
    assert (plain.sheet_id, plain["round"], plain.val_r10_micro, plain.val_issues, plain.best_step) == ("R0", "R0", 0.0, 2, 120)
    assert pd.isna(plain.baseline) and pd.isna(plain.delta_val_r10_unpaired)
    assert (rules.baseline, rules.baseline_run_id, rules.val_r10_micro) == ("R0", "dev6_rules__plain__s0__abc1234", 1.0)
    assert rules.delta_val_r10_unpaired == 1.0 and rules.val_shortlist_coverage == 1.0
    assert (rules.gpu, rules.commit, rules.branch) == ("NVIDIA L4", "abc1234", "main")
    missing = t.loc["e09__new__s0__abc1234"]
    assert pd.isna(missing.delta_val_r10_unpaired) and "no finished run yet" in missing.baseline_note
    failed = t.loc["e10__new__s0__abc1234"]
    assert failed.status == "failed" and pd.isna(failed.val_r10_micro) and pd.isna(failed.sheet_recorded)
    assert result["not_recorded"] == ["dev6_rules__plain__s0__abc1234", "dev6_rules__rules__s0__abc1234", "e09__new__s0__abc1234"]
    assert "5 runs (3 done, 1 running, 1 failed); 3 finished run(s) not yet in the sheet" in result["line"]


def test_the_ledger_is_rebuilt_from_scratch_not_appended(drive):
    first = ledger.rebuild(drive)["path"].read_text()
    assert ledger.rebuild(drive)["path"].read_text() == first
    assert sorted(p.name for p in (drive / "runs_rounds").iterdir() if p.is_file()) == ["results.csv"], "no temp file left"
    make_run(drive, "e12__new__s0__abc1234", status="failed", sheet_id="E12")
    assert len(pd.read_csv(ledger.rebuild(drive)["path"])) == 6


def test_a_baseline_in_the_old_folder_is_used_and_named(drive):
    make_run(drive, "baselines_dev6__tfidf__s0__843d85e", gold_first=False, old=True)
    make_run(drive, "e04__fusion__s0__abc1234", gold_first=True, sheet_id="E04", round="R1",
             baseline="baselines_dev6__tfidf__s0__843d85e")
    t = ledger.rebuild(drive)["table"].set_index("run_folder")
    assert "baselines_dev6__tfidf__s0__843d85e" not in t.index, "the ledger lists runs_rounds/ only"
    row = t.loc["e04__fusion__s0__abc1234"]
    assert row.delta_val_r10_unpaired == 1.0 and row.baseline_note == "baseline read from the old runs/ folder"


def test_a_baseline_on_other_candidates_gives_no_delta(drive):
    make_run(drive, "e05__new__s0__abc1234", gold_first=True, fingerprint="other", sheet_id="E05", baseline="R0")
    row = ledger.rebuild(drive)["table"].set_index("run_folder").loc["e05__new__s0__abc1234"]
    assert pd.isna(row.delta_val_r10_unpaired) and "another fingerprint" in row.baseline_note


def test_paste_blocks_fill_the_right_sheet_columns(drive):
    table = ledger.rebuild(drive)["table"]
    base, new, missing = ledger.paste_blocks(table, ["dev6_rules__plain__s0__abc1234", "dev6_rules__rules__s0__abc1234",
                                                     "e09__new__s0__abc1234"])
    lines = base.splitlines()
    assert lines[0] == "SHEET ROW R0 (round R0), run dev6_rules__plain__s0__abc1234"
    assert "(Status, Val R@10 baseline (mean over seeds); tab-separated)" in lines[1]
    assert lines[2] == "done\t0.0000" and "dev6_rules__plain__s0__abc1234" in lines[4]
    lines = new.splitlines()
    assert lines[2] == "done\t0.0000\t1.0000", "the round's baseline value, then the new arm's"
    assert "unpaired delta +1.0000" in lines[3]
    assert "done\t\t1.0000" in missing and "WARNING: baseline R9: no finished run yet" in missing
    failed = ledger.paste_blocks(table, ["e10__new__s0__abc1234"])[0]
    assert failed == "e10__new__s0__abc1234: failed, nothing to paste yet"


def test_mark_recorded_takes_a_run_off_the_to_paste_list(drive):
    assert ledger.mark_recorded(drive, "dev6_rules__plain__s0__abc1234").endswith("marked as recorded in the sheet")
    assert "already marked" in ledger.mark_recorded(drive, "dev6_rules__plain__s0__abc1234")
    result = ledger.rebuild(drive)
    assert "dev6_rules__plain__s0__abc1234" not in result["not_recorded"]
    assert result["table"].set_index("run_folder").loc["dev6_rules__plain__s0__abc1234"].sheet_recorded == "yes"
    assert len(ledger.paste_blocks(result["table"])) == 2
    with pytest.raises(PipelineError, match="is running"):
        ledger.mark_recorded(drive, "e11__new__s0__abc1234")
    with pytest.raises(PipelineError, match="no run nope"):
        ledger.mark_recorded(drive, "nope")


def test_after_run_and_the_laptop_command(drive):
    text = ledger.after_run(drive, "dev6_rules__rules__s0__abc1234")
    assert text.splitlines()[0].startswith("runs_rounds/results.csv: 5 runs") and "SHEET ROW E28 (round R2)" in text
    env = {**os.environ, "CS224W_DRIVE": str(drive)}
    env.pop(runs.RUNS_FOLDER_ENV, None)
    cmd = [sys.executable, str(ROOT / "scripts" / "evaluate.py")]
    out = subprocess.run(cmd + ["--ledger"], env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "3 finished run(s) not yet in the sheet" in out.stdout and "done\t0.0000\t1.0000" in out.stdout
    out = subprocess.run(cmd + ["--mark-recorded", "dev6_rules__rules__s0__abc1234"], env=env, capture_output=True,
                         text=True, cwd=ROOT)
    assert out.returncode == 0 and "2 finished run(s) not yet in the sheet" in out.stdout, out.stdout + out.stderr
