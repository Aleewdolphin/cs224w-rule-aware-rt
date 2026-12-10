"""rule_aware_rt/evaluation.py, master_rows: the record carries how the checkpoint was chosen."""

from pathlib import Path

import pandas as pd

from rule_aware_rt import evaluation


def fake_run(**extra):
    model = {"init": "rt-j", "train": True, "ctx": 1024, "steps": 960, "select_by": "val_r10", "eval_seed": 0}
    return {"run_id": "e__plain__s0__ab12cd3", "experiment": "e", "arm": "plain", "seed": 0, "kind": "real",
            "dataset": "dev6", "rule_build": None, "view": "plain", "fingerprint": "f", "commit": "ab12cd3" + "0" * 33,
            "branch": "b", "on_main": False, "dirty": False, "config": {"model": model}, "best_step": 400, **extra}


def test_master_rows_record_the_selection_and_whether_the_last_check_won(monkeypatch):
    cands = pd.DataFrame({"repo": "twine", "tier": "familiar", "split": "val", "issue_id": [0, 0],
                          "function_id": [1, 2], "score": [0.9, 0.1], "label": [1, 0], "n_gold": 1, "tiebreak": [1, 2]})
    monkeypatch.setattr(evaluation, "load_per_candidate", lambda run: cands)
    monkeypatch.setattr(evaluation, "evaluator_commit", lambda root: "abc1234")
    rows = evaluation.master_rows(fake_run(best_at_end=True), Path("."))
    assert list(rows.columns) == evaluation.MASTER_COLUMNS
    assert rows.loc[0, "select_by"] == "val_r10" and rows.loc[0, "best_step"] == 400
    assert bool(rows.loc[0, "best_at_end"])
    old = evaluation.master_rows(fake_run(), Path("."))
    assert old.loc[0, "best_at_end"] == "", "runs saved before the flag existed record it as unknown"
