"""rule_aware_rt/ledger.py: runs_rounds/results.csv, baseline matching, the sheet paste block, sheet_recorded."""

import importlib.util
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


def make_run(drive, rid, status="done", gold_first=False, fingerprint="fp1", old=False, end=None, stub=False, **sheet):
    exp, arm, seed, commit = rid.split("__")
    record = {"run_id": rid, "experiment": exp, "arm": arm, "seed": int(seed[1:]), "fingerprint": fingerprint,
              "smoke": False, "stub": stub, "branch": "main", "commit": commit + "0" * 33, "dirty": False,
              "gpu": "NVIDIA L4", "start": "2026-12-10T01:00:00+00:00", "end": None, "status": "running",
              "best_step": None, **{k: sheet.get(k) for k in runs.SHEET_KEYS}}
    folder = (Path(drive) / runs.OLD_RUNS_FOLDER / rid) if old else runs.run_dir(drive, rid)
    runs.drive_write(folder / "run.json", json.dumps(record), replace_in_unfinished_run=not old)
    if status == "done" and not old:
        runs.save_run(drive, record, per_candidate(gold_first), best_step=120, steps=960)
    elif status == "done":   # an old run, saved before run.json had scores
        record.update(status="done", end="2026-12-09T03:11:09+00:00")
        (folder / "run.json").write_text(json.dumps(record))
        per_candidate(gold_first).to_parquet(folder / "per_candidate.parquet", index=False)
    elif status == "failed":
        runs.fail_run(drive, record, "RuntimeError: CUDA out of memory. " + "x" * 400)
    if end:   # tests choose the finishing order
        saved = json.loads((folder / "run.json").read_text())
        (folder / "run.json").write_text(json.dumps({**saved, "end": end}))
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


def rows(drive):
    return ledger.ledger_table(drive).set_index("run_id", drop=False)


def test_the_ledger_has_one_line_per_run_with_readable_columns(drive):
    result = ledger.rebuild(drive)
    path = drive / "runs_rounds" / "results.csv"
    assert result["path"] == path and list(pd.read_csv(path).columns) == ledger.LEDGER_COLUMNS
    for name in ("run_id", "val_r10", "baseline_run_id", "baseline_val_r10", "delta_val_r10_unpaired", "baseline_match",
                 "sheet_recorded", "error"):
        assert name in ledger.LEDGER_COLUMNS
    t = pd.read_csv(path).set_index("run_id")
    assert len(t) == 5 and set(t.status) == {"done", "failed", "running"}
    plain, rules = t.loc["dev6_rules__plain__s0__abc1234"], t.loc["dev6_rules__rules__s0__abc1234"]
    assert (plain.sheet_id, plain["round"], plain.val_r10, plain.val_issues, plain.best_step) == ("R0", "R0", 0.0, 2, 120)
    assert pd.isna(plain.baseline) and pd.isna(plain.delta_val_r10_unpaired)
    assert (rules.baseline_run_id, rules.val_r10, rules.baseline_val_r10) == ("dev6_rules__plain__s0__abc1234", 1.0, 0.0)
    assert rules.delta_val_r10_unpaired == 1.0 and rules.baseline_match == "sheet ID R0; same commit; same data"
    assert "no finished run with sheet ID R9 yet" in t.loc["e09__new__s0__abc1234"].baseline_match
    failed = t.loc["e10__new__s0__abc1234"]
    assert failed.status == "failed" and pd.isna(failed.val_r10) and failed.error.startswith("RuntimeError: CUDA out")
    assert len(failed.error) == ledger.ERROR_CHARS
    assert result["not_recorded"] == ["dev6_rules__plain__s0__abc1234", "dev6_rules__rules__s0__abc1234", "e09__new__s0__abc1234"]
    assert "5 runs (3 done, 1 running, 1 failed, 0 unreadable); 3 finished run(s) not yet in the sheet" in result["line"]


def test_the_ledger_is_rebuilt_from_scratch_not_appended(drive):
    first = ledger.rebuild(drive)["path"].read_text()
    assert ledger.rebuild(drive)["path"].read_text() == first
    assert sorted(p.name for p in (drive / "runs_rounds").iterdir() if p.is_file()) == ["results.csv"], "no temp file left"
    make_run(drive, "e12__new__s0__abc1234", status="failed", sheet_id="E12")
    assert len(pd.read_csv(ledger.rebuild(drive)["path"])) == 6


# ---------------------------------------------------------------------------------------------------
# baseline matching
# ---------------------------------------------------------------------------------------------------

def test_a_sheet_id_baseline_prefers_same_data_then_same_seed_then_same_commit_then_latest(tmp_path):
    d = tmp_path / "drive"
    make_run(d, "r0other__plain__s0__abc1234", fingerprint="fp2", end="2026-12-10T01:00:00", sheet_id="R0")  # same commit
    make_run(d, "r0b__plain__s0__ddd4444", end="2026-12-10T02:00:00", sheet_id="R0")
    make_run(d, "r0c__plain__s1__eee5555", end="2026-12-10T05:00:00", sheet_id="R0")
    make_run(d, "r0d__plain__s0__fff6666", end="2026-12-10T04:00:00", sheet_id="R0")
    make_run(d, "r0stub__plain__s0__abc1234", stub=True, end="2026-12-10T09:00:00", sheet_id="R0")      # never a baseline
    make_run(d, "e28__rules__s0__abc1234", gold_first=True, sheet_id="E28", baseline="R0")
    row = rows(d).loc["e28__rules__s0__abc1234"]
    assert row.baseline_run_id == "r0d__plain__s0__fff6666", "same data and seed beat the R0 run that shares the commit"
    assert row.baseline_match == "sheet ID R0, chosen from 4 finished runs; other commit; same data"
    make_run(d, "e30__rules__s1__0000000", gold_first=True, sheet_id="E30", baseline="R0")
    assert rows(d).loc["e30__rules__s1__0000000"].baseline_run_id == "r0c__plain__s1__eee5555"
    make_run(d, "e31__rules__s2__0000000", gold_first=True, sheet_id="E31", baseline="R0")   # no R0 run has seed 2: the latest on this data
    assert "baseline seed 1, this run seed 2" in rows(d).loc["e31__rules__s2__0000000"].baseline_match

    make_run(d, "e08__plain__s0__abc1234", gold_first=True, fingerprint="fp9", sheet_id="E08", baseline="R0")  # new shortlist
    row = rows(d).loc["e08__plain__s0__abc1234"]
    assert row.baseline_run_id == "r0other__plain__s0__abc1234", "no R0 on this data: same seed, then same commit"
    assert row.delta_val_r10_unpaired == 1.0, "a baseline on other data still gets a delta, labelled unpaired"
    assert ledger.DIFFERENT_DATA in row.baseline_match
    block = ledger.paste_block(row.to_dict(), rows(d))
    assert "NOTE: the baseline was scored on other data" in block and "of baseline R0: " in block


def test_a_seed_is_compared_with_the_same_seed_of_the_baseline_even_when_another_shares_its_commit(tmp_path):
    """Round 1 as it happened: R0 seed 0 from main, seeds 1 and 2 of R0 and of the new shortlist from a later commit."""
    d = tmp_path / "drive"
    make_run(d, "dev6_rules__plain__s0__e2bc658", gold_first=False, sheet_id="R0", round="R0")
    make_run(d, "r0_seeds__plain__s1__b8d0d7c", gold_first=True, sheet_id="R0", round="R0")
    make_run(d, "r0_seeds__plain__s2__b8d0d7c", gold_first=False, sheet_id="R0", round="R0")
    make_run(d, "e08_sm200__plain__s0__b8d0d7c", gold_first=True, fingerprint="sm200", sheet_id="E08", round="R1", baseline="R0")
    make_run(d, "e08_sm200_seeds__plain__s1__b8d0d7c", gold_first=True, fingerprint="sm200", sheet_id="E08", round="R1", baseline="R0")
    make_run(d, "e08_sm200_seeds__plain__s2__b8d0d7c", gold_first=True, fingerprint="sm200", sheet_id="E08", round="R1", baseline="R0")
    make_run(d, "e08_sm300__plain__s0__b8d0d7c", gold_first=False, fingerprint="sm300", sheet_id="E08", round="R1", baseline="R0")
    t = rows(d)
    assert t.loc["e08_sm200__plain__s0__b8d0d7c"].baseline_run_id == "dev6_rules__plain__s0__e2bc658"
    assert t.loc["e08_sm200_seeds__plain__s1__b8d0d7c"].baseline_run_id == "r0_seeds__plain__s1__b8d0d7c"
    assert t.loc["e08_sm200_seeds__plain__s2__b8d0d7c"].baseline_run_id == "r0_seeds__plain__s2__b8d0d7c"


def test_seeds_from_two_experiment_files_and_commits_are_averaged_as_one_sheet_row(tmp_path):
    d = tmp_path / "drive"
    make_run(d, "dev6_rules__plain__s0__e2bc658", gold_first=False, sheet_id="R0", round="R0")
    make_run(d, "r0_seeds__plain__s1__b8d0d7c", gold_first=True, sheet_id="R0", round="R0")
    make_run(d, "r0_seeds__plain__s2__b8d0d7c", gold_first=False, sheet_id="R0", round="R0")
    make_run(d, "e08_sm200__plain__s0__956c758", gold_first=True, fingerprint="sm200", sheet_id="E08", round="R1", baseline="R0")
    make_run(d, "e08_sm200_seeds__plain__s1__b8d0d7c", gold_first=True, fingerprint="sm200", sheet_id="E08", round="R1", baseline="R0")
    make_run(d, "e08_sm200_seeds__plain__s2__b8d0d7c", gold_first=False, fingerprint="sm200", sheet_id="E08", round="R1", baseline="R0")
    make_run(d, "e08_sm300__plain__s0__956c758", gold_first=False, fingerprint="sm300", sheet_id="E08", round="R1", baseline="R0")
    t = rows(d)
    top200 = t.loc["e08_sm200__plain__s0__956c758"]
    assert top200.seeds_in_mean == "s0 s1 s2" and top200.val_r10_mean_over_seeds == round(2 / 3, 6)
    assert top200.runs_in_mean == ("e08_sm200__plain__s0__956c758 e08_sm200_seeds__plain__s1__b8d0d7c "
                                   "e08_sm200_seeds__plain__s2__b8d0d7c")
    assert top200.baseline_val_r10_mean_over_seeds == round(1 / 3, 6), "R0's three seeds, from two files and two commits"
    assert top200.baseline_seeds_in_mean.split() == ["dev6_rules__plain__s0__e2bc658", "r0_seeds__plain__s1__b8d0d7c",
                                                     "r0_seeds__plain__s2__b8d0d7c"]
    top300 = t.loc["e08_sm300__plain__s0__956c758"]
    assert top300.seeds_in_mean == "s0", "another shortlist of the same sheet row is not averaged in"
    blocks = ledger.paste_blocks(t)
    assert len(blocks) == 3, "one block each for R0, top 200 and top 300"
    assert any("mean over 3 seeds (s0, s1, s2)" in b and "e08_sm200_seeds__plain__s2__b8d0d7c" in b for b in blocks)


def test_runs_with_different_settings_are_not_averaged_even_under_one_sheet_id():
    a = {"arm": "plain", "sheet_id": "E08", "fingerprint": "fp", "config": {"model": {"steps": 960}, "grid": {"seed": [0]}}}
    b = {"arm": "plain", "sheet_id": "E08", "fingerprint": "fp", "config": {"model": {"steps": 960}, "grid": {"seed": [1, 2]}}}
    c = {"arm": "plain", "sheet_id": "E08", "fingerprint": "fp", "config": {"model": {"steps": 1920}, "grid": {"seed": [0]}}}
    assert ledger._group_key(a) == ledger._group_key(b), "the seed list is not part of the settings"
    assert ledger._group_key(a) != ledger._group_key(c)


def test_a_run_id_baseline_is_used_exactly_and_a_missing_one_is_an_error(drive):
    make_run(drive, "baselines_dev6__tfidf__s0__843d85e", gold_first=False, old=True)
    make_run(drive, "e04__fusion__s0__abc1234", gold_first=True, sheet_id="E04", baseline="baselines_dev6__tfidf__s0__843d85e")
    make_run(drive, "e05__new__s0__abc1234", gold_first=True, sheet_id="E05", baseline="r0__plain__s0__0000000")
    t = rows(drive)
    assert "baselines_dev6__tfidf__s0__843d85e" not in t.index, "the ledger lists runs_rounds/ only"
    found = t.loc["e04__fusion__s0__abc1234"]
    assert found.delta_val_r10_unpaired == 1.0
    assert found.baseline_match == "named by run id; other commit; same data; read from the old runs/ folder"
    missing = t.loc["e05__new__s0__abc1234"]
    assert missing.baseline_match.startswith("no run with id r0__plain__s0__0000000") and pd.isna(missing.baseline_val_r10)


def test_the_paste_block_agrees_with_the_ledger(drive):
    t = rows(drive)
    base, new, missing = ledger.paste_blocks(t, ["dev6_rules__plain__s0__abc1234", "dev6_rules__rules__s0__abc1234",
                                                 "e09__new__s0__abc1234"])
    lines = base.splitlines()
    assert lines[0] == "SHEET ROW R0 (round R0), 1 run(s): dev6_rules__plain__s0__abc1234"
    assert lines[1].startswith("  Val R@10 = 0.0000, mean over 1 seed (s0)")
    assert "(Status, Val R@10 baseline (mean over seeds); tab-separated)" in lines[2] and lines[3] == "done\t0.0000"
    row = t.loc["dev6_rules__rules__s0__abc1234"]
    assert f"done\t{row.baseline_val_r10_mean_over_seeds:.4f}\t{row.val_r10_mean_over_seeds:.4f}" in new.splitlines()
    assert f"of baseline R0: {row.baseline_run_id}" in new and "unpaired delta +1.0000" in new
    # no baseline run: no baseline value at all, and the cells come one at a time
    assert "no baseline value: no finished run with sheet ID R9 yet" in missing
    assert "\t" not in missing and "of baseline" not in missing
    assert missing.splitlines()[-5:-3] == ['  into "Val R@10 new arm (mean over seeds)":', "1.0000"]
    assert ledger.paste_blocks(t, ["e10__new__s0__abc1234"])[0] == "e10__new__s0__abc1234: failed, nothing to paste yet"
    with pytest.raises(PipelineError, match="no run nope"):
        ledger.paste_blocks(t, ["nope"])


def test_several_seeds_paste_their_mean(tmp_path):
    d = tmp_path / "drive"
    make_run(d, "e30__new__s0__abc1234", gold_first=True, sheet_id="E30", round="R1")
    make_run(d, "e30__new__s1__abc1234", gold_first=False, sheet_id="E30", round="R1")
    t = rows(d)
    assert list(t.val_r10_mean_over_seeds) == [0.5, 0.5] and list(t.seeds_in_mean) == ["s0 s1", "s0 s1"]
    blocks = ledger.paste_blocks(t)
    assert len(blocks) == 1, "one block per sheet row, however many seeds"
    assert "mean over 2 seeds (s0, s1)" in blocks[0] and "done\t0.5000" in blocks[0]
    assert "e30__new__s0__abc1234, e30__new__s1__abc1234" in blocks[0]
    assert "--mark-recorded e30__new__s0__abc1234 e30__new__s1__abc1234" in blocks[0]


# ---------------------------------------------------------------------------------------------------
# unreadable run folders
# ---------------------------------------------------------------------------------------------------

def test_unreadable_run_folders_are_named_and_never_stop_the_ledger(drive, capsys):
    new = drive / "runs_rounds"
    (new / "bad__corrupt__s0__abc1234").mkdir()
    (new / "bad__corrupt__s0__abc1234" / "run.json").write_text('{"run_id": "bad__corr')          # half-written
    (new / "bad__noid__s0__abc1234").mkdir()
    (new / "bad__noid__s0__abc1234" / "run.json").write_text(json.dumps({"experiment": "bad", "status": "done"}))
    (new / "bad__nostart__s0__abc1234").mkdir()
    (new / "bad__nostart__s0__abc1234" / "run.json").write_text(json.dumps(
        {"run_id": "bad__nostart__s0__abc1234", "experiment": "bad", "arm": "nostart", "seed": 0, "status": "done", "start": None}))
    old = drive / "runs" / "oldbad__plain__s0__843d85e"
    old.mkdir(parents=True)
    (old / "run.json").write_text("not json")
    result = ledger.rebuild(drive)
    out = capsys.readouterr().out
    for where in ("runs_rounds/bad__corrupt__s0__abc1234", "runs_rounds/bad__noid__s0__abc1234",
                  "runs_rounds/bad__nostart__s0__abc1234", "runs/oldbad__plain__s0__843d85e"):
        assert f"WARNING: skipped run folder {where}" in out
    t = result["table"].set_index("run_id")
    assert t.loc["bad__corrupt__s0__abc1234"].status == "unreadable"
    assert t.loc["bad__corrupt__s0__abc1234"].error.startswith("run.json is corrupt or half-written")
    assert t.loc["bad__noid__s0__abc1234"].error == "run.json has no run_id, arm, seed, start"
    assert t.loc["bad__nostart__s0__abc1234"].error == "run.json has no start"
    assert "oldbad__plain__s0__843d85e" not in t.index and "3 unreadable" in result["line"]
    assert t.loc["dev6_rules__rules__s0__abc1234"].delta_val_r10_unpaired == 1.0, "the good runs are all there"


def test_mark_recorded_takes_a_run_off_the_to_paste_list(drive):
    assert ledger.mark_recorded(drive, "dev6_rules__plain__s0__abc1234").endswith("marked as recorded in the sheet")
    assert "already marked" in ledger.mark_recorded(drive, "dev6_rules__plain__s0__abc1234")
    result = ledger.rebuild(drive)
    assert "dev6_rules__plain__s0__abc1234" not in result["not_recorded"]
    assert result["table"].set_index("run_id").loc["dev6_rules__plain__s0__abc1234"].sheet_recorded == "yes"
    assert len(ledger.paste_blocks(result["table"])) == 2
    with pytest.raises(PipelineError, match="is running"):
        ledger.mark_recorded(drive, "e11__new__s0__abc1234")
    with pytest.raises(PipelineError, match="no readable run nope"):
        ledger.mark_recorded(drive, "nope")


# ---------------------------------------------------------------------------------------------------
# the laptop command and the baseline script
# ---------------------------------------------------------------------------------------------------

def test_after_run_and_the_laptop_command(drive):
    text = ledger.after_run(drive, "dev6_rules__rules__s0__abc1234")
    assert text.splitlines()[0].startswith("runs_rounds/results.csv: 5 runs") and "SHEET ROW E28 (round R2)" in text
    env = {**os.environ, "CS224W_DRIVE": str(drive)}
    env.pop(runs.RUNS_FOLDER_ENV, None)
    cmd = [sys.executable, str(ROOT / "scripts" / "evaluate.py")]
    out = subprocess.run(cmd + ["--ledger"], env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "3 finished run(s) not yet in the sheet" in out.stdout and "done\t0.0000\t1.0000" in out.stdout
    ledger_file = drive / "runs_rounds" / "results.csv"
    before = ledger_file.read_text()
    ledger_file.write_text(before + "a line --paste must not touch\n")
    out = subprocess.run(cmd + ["--paste", "dev6_rules__plain__s0__abc1234"], env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0 and "done\t0.0000" in out.stdout
    assert ledger_file.read_text().endswith("a line --paste must not touch\n"), "--paste writes nothing"
    out = subprocess.run(cmd + ["--paste", "no__such__s0__run"], env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode != 0 and "no run no__such__s0__run" in out.stderr
    out = subprocess.run(cmd + ["--mark-recorded", "dev6_rules__rules__s0__abc1234"], env=env, capture_output=True,
                         text=True, cwd=ROOT)
    assert out.returncode == 0 and "2 finished run(s) not yet in the sheet" in out.stdout, out.stdout + out.stderr


def test_a_ledger_error_does_not_stop_the_baseline_script(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("build_data", ROOT / "scripts" / "build_data.py")
    build_data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_data)
    (tmp_path / "drive").mkdir()
    monkeypatch.setenv("CS224W_DRIVE", str(tmp_path / "drive"))
    monkeypatch.setattr(build_data, "BASELINE_ARMS", {})
    monkeypatch.setattr(runs, "load_dataset", lambda name, root: {"name": name, "exports": {}, "fingerprint": "x"})
    monkeypatch.setattr(runs, "dataset_builds", lambda ds, drive: ({}, None, None))

    def broken(drive):
        raise OSError("Drive went away")

    monkeypatch.setattr(ledger, "rebuild", broken)
    build_data.save_baselines("tiny", {"commit7": "ab12cd3", "dirty": False})
    assert "WARNING: results.csv not rebuilt (OSError: Drive went away). The baselines are saved" in capsys.readouterr().out
