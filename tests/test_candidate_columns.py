"""rule_aware_rt/candidate_columns.py and the `anchor_columns` / `past_fixes` / `column_shuffle_seed` view keys
(E11, E18): known answers on hand-made data, PyG and numpy agree, no label of the current or a later issue enters,
the control permutes within issues, and existing experiment files are unchanged."""

import json

import numpy as np
import pandas as pd
import pytest

from rule_aware_rt import candidate_columns as cc
from rule_aware_rt import runs
from rule_aware_rt.runs import PipelineError

from test_runs import world, write_experiment  # noqa: F401  (world is a fixture)

T = pd.Timestamp


def anchor_world():
    """Functions 1..6 alive from 2020; files a.py {1, 2, 6}, b.py {3}, c.py {4, 5}. Calls 1-3, 3-4, 4-5, 2-6, and
    5-6 only from mid-2021 (after the issue, so it must not count). Issue 0 (2021-01-01) shortlists all six;
    with top_k=2 the anchors are 1 (rank 1) and 4 (rank 2)."""
    fn = pd.DataFrame({"function_id": [1, 2, 3, 4, 5, 6], "path": ["a.py", "a.py", "b.py", "c.py", "c.py", "a.py"],
                       "valid_from": T("2020-01-01"), "valid_to": pd.NaT})
    calls = pd.DataFrame({"caller_id": [1, 3, 4, 2, 5], "callee_id": [3, 4, 5, 6, 6],
                          "time": [T("2020-01-01")] * 4 + [T("2021-06-01")]})
    cands = pd.DataFrame({"issue_id": 0, "function_id": [1, 2, 3, 4, 5, 6], "text_rank": [1, 3, 4, 2, 5, 6],
                          "text_score": [0.9, 0.5, 0.4, 0.8, 0.3, 0.2], "time": T("2021-01-01")})
    return cands, fn, calls


ANCHOR_EXPECTED = {
    "anchor_hops": [2, 4, 1, 2, 1, 4],                  # 4 = none within MAX_HOPS (3); an anchor skips itself
    "anchor_same_file": [0, 1, 0, 0, 1, 1],
    "anchor_best_neighbour": [0.4, 0.2, 0.9, 0.4, 0.8, 0.5],
}


@pytest.mark.parametrize("use_pyg", [False, True])
def test_anchor_columns_known_answers(use_pyg):
    if use_pyg and not cc.HAVE_PYG:
        pytest.skip("torch_geometric not installed")
    cands, fn, calls = anchor_world()
    out = cc.anchor_columns(cands, fn, calls, max_hops=3, top_k=2, use_pyg=use_pyg)
    for col, want in ANCHOR_EXPECTED.items():
        np.testing.assert_allclose(out[col].to_numpy(), want, err_msg=col)


def test_anchor_columns_pyg_and_numpy_agree_and_read_no_label():
    if not cc.HAVE_PYG:
        pytest.skip("torch_geometric not installed")
    rng = np.random.default_rng(0)
    n = 40
    fn = pd.DataFrame({"function_id": np.arange(n), "path": [f"f{i % 7}.py" for i in range(n)],
                       "valid_from": T("2020-01-01"), "valid_to": pd.NaT})
    calls = pd.DataFrame({"caller_id": rng.integers(0, n, 80), "callee_id": rng.integers(0, n, 80),
                          "time": T("2020-01-01")})
    cands = pd.concat([pd.DataFrame({"issue_id": i, "function_id": rng.choice(n, 15, replace=False),
                                     "text_score": rng.random(15), "time": T("2021-01-01")}) for i in range(3)],
                      ignore_index=True)
    cands["text_rank"] = cands.groupby("issue_id").text_score.rank(ascending=False, method="first").astype(int)
    a = cc.anchor_columns(cands, fn, calls, use_pyg=True)
    pd.testing.assert_frame_equal(a, cc.anchor_columns(cands, fn, calls, use_pyg=False))
    for labels in (rng.integers(0, 2, len(cands)), rng.integers(0, 2, len(cands))):
        pd.testing.assert_frame_equal(cc.anchor_columns(cands.assign(changed=labels), fn, calls), a)


def fix_world():
    """Lineage A: 10 -> 11 -> 12 (versions end 2020-03-01, 2020-06-01, never); B: 20 (never ends).
    Training issues: 1 filed 02-01 changes 10 (fixed 03-01); 2 filed 05-01 changes 11 (fixed 06-01); 3 filed 05-15
    changes 11 (fixed 06-01). Issue 4 (validation, 07-01) has no training gold."""
    fn = pd.DataFrame({"function_id": [10, 11, 12, 20], "previous_version_id": pd.array([None, 10, 11, None], "Int64"),
                       "valid_to": [T("2020-03-01"), T("2020-06-01"), pd.NaT, pd.NaT]})
    gold = pd.DataFrame({"issue_id": [1, 2, 3], "function_id": [10, 11, 11]})
    times = pd.Series([T("2020-02-01"), T("2020-05-01"), T("2020-05-15"), T("2020-07-01")], index=[1, 2, 3, 4])
    cands = pd.DataFrame({"issue_id": [1, 2, 3, 4, 4], "function_id": [10, 11, 11, 12, 20]})
    cands["time"] = cands.issue_id.map(times)
    return cands, fn, gold, times


def test_past_fixes_known_answers():
    cands, fn, gold, times = fix_world()
    # issue 1: nothing before. issue 2: issue 1's fix only (itself excluded). issue 3: issue 1 only, because issue 2
    # was filed earlier but its fix was not done yet. issue 4: all three. function 20: never fixed.
    assert cc.past_fixes(cands, fn, gold, times).tolist() == [0, 1, 1, 3, 0]
    assert cc.lineage_roots(fn).to_dict() == {10: 10, 11: 10, 12: 10, 20: 20}


def test_past_fixes_leakage():
    """Changing the labels of the current issue and of every later issue never changes an issue's column."""
    cands, fn, gold, times = fix_world()
    base = cc.past_fixes(cands, fn, gold, times)
    for i in times.index:
        later = times.index[times >= times[i]]
        for new_fn in (10, 11, 12, 20, None):
            g = gold[~gold.issue_id.isin(later)]
            if new_fn is not None:
                g = pd.concat([g, pd.DataFrame({"issue_id": [j for j in later if j in (1, 2, 3)],
                                                "function_id": new_fn})], ignore_index=True)
            out = cc.past_fixes(cands, fn, g, times)
            rows = cands.issue_id == i
            assert out[rows].tolist() == base[rows].tolist(), (i, new_fn)


def test_shuffle_within_issue_keeps_each_issues_values():
    cols = pd.DataFrame({"x": np.arange(12.0), "y": np.arange(12.0) * 10})
    issue = np.repeat([0, 1, 2], 4)
    out = cc.shuffle_within_issue(cols, issue, 0)
    assert not out.equals(cols)
    assert (out.y == out.x * 10).all(), "one candidate's values stay together"
    for i in range(3):
        assert sorted(out.x[issue == i]) == sorted(cols.x[issue == i])
    pd.testing.assert_frame_equal(out, cc.shuffle_within_issue(cols, issue, 0))


def test_add_candidate_columns_on_a_folder_without_eval_labels(tmp_path):
    """The folder holds training gold only (no candidate-changed task at all), so no validation label can be read."""
    cands, fn, calls = anchor_world()
    d = tmp_path / "grepo-x"
    (d / "db").mkdir(parents=True)
    (d / "tasks" / "issue-functions").mkdir(parents=True)
    cands.assign(candidate_id=range(6)).to_parquet(d / "db" / "candidates.parquet")
    files = pd.DataFrame({"file_id": [0, 1, 2], "path": ["a.py", "b.py", "c.py"]})
    fn.assign(file_id=fn.path.map({"a.py": 0, "b.py": 1, "c.py": 2}), previous_version_id=pd.array([None] * 6, "Int64")) \
        .drop(columns=["path", "valid_to"]).to_parquet(d / "db" / "functions.parquet")
    fn[["function_id", "valid_to"]].to_parquet(d / "function_end.parquet")
    files.to_parquet(d / "db" / "files.parquet")
    calls.to_parquet(d / "db" / "calls.parquet")
    pd.DataFrame({"issue_id": [0], "time": [T("2021-01-01")]}).to_parquet(d / "db" / "issues.parquet")
    pd.DataFrame({"issue_id": pd.Series([], dtype="int64"), "function_id": pd.Series([], dtype=object)}) \
        .to_parquet(d / "tasks" / "issue-functions" / "train.parquet")
    counts = cc.add_candidate_columns(d, {"tables": "plain", "anchor_columns": True, "past_fixes": True})
    out = pd.read_parquet(d / "db" / "candidates.parquet")
    assert list(out.columns[-4:]) == [*cc.ANCHOR_COLUMNS, "past_fixes"]
    np.testing.assert_allclose(out.anchor_hops, [1] * 6)   # top-10 = all six here, each one hop from another
    assert counts["candidates_nonzero_past_fixes"] == 0
    with pytest.raises(ValueError, match="already has"):
        cc.add_candidate_columns(d, {"anchor_columns": True})


def test_view_keys_in_the_experiment_file(world):
    base = runs.load_experiment("exp", world["root"])
    grid = json.loads(json.dumps(world["exp"]["grid"]))
    grid["arm"]["plain"]["view"].update(anchor_columns=True, past_fixes=True, column_shuffle_seed=0)
    exp = runs.load_experiment(write_experiment(world, "cand_cols", grid=grid), world["root"])
    assert runs.config_hash(runs.config_of(exp)) != runs.config_hash(runs.config_of(base))
    assert runs.view_label(exp["grid"]["arm"]["plain"]["view"]) == "plain+anchor+pastfix+colshuffle0"
    assert runs.view_label({"tables": "plain"}) == "plain"
    assert runs.view_label({"tables": "rules", "rule_min_conf": 0.1, "past_fixes": True}) == "rules>=0.1+pastfix"
    for bad, msg in (({"column_shuffle_seed": 0}, "needs one of them"), ({"anchor_columns": 1}, "true or false"),
                     ({"past_fixes": True, "column_shuffle_seed": -1}, "whole number")):
        grid = json.loads(json.dumps(world["exp"]["grid"]))
        grid["arm"]["plain"]["view"].update(bad)
        with pytest.raises(PipelineError, match=msg):
            runs.load_experiment(write_experiment(world, "bad", grid=grid), world["root"])


def test_shipped_experiment_files_load():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for name, labels in (("e11_anchor_columns", {"plain+anchor", "plain+anchor+colshuffle0"}),
                         ("e18_past_fixes", {"plain+pastfix", "plain+pastfix+colshuffle0"})):
        exp = runs.load_experiment(name, root)
        assert {runs.view_label(a["view"]) for a in exp["grid"]["arm"].values()} == labels
        assert exp["dataset"] == "dev6" and exp["grid"]["seed"] == [0] and exp["model"]["steps"] == 960
