"""rule_aware_rt/rule_columns.py and the `rule_columns` view key (E32): known answers on a hand-made graph, the PyG
and numpy paths agree, labels never enter, a shuffled view gives other columns, and the default view is unchanged."""

import json

import numpy as np
import pandas as pd
import pytest

from rule_aware_rt import rule_columns as rc
from rule_aware_rt import runs
from rule_aware_rt.runs import PipelineError

from test_runs import many_links, shortlist, world, write_experiment  # noqa: F401  (world is a fixture)


def tiny():
    """Issue 0: functions 1, 2, 3; issue 1: functions 1, 2 (function 1 in both, to check issues stay apart)."""
    cands = pd.DataFrame({"candidate_id": range(5), "issue_id": [0, 0, 0, 1, 1], "function_id": [1, 2, 3, 1, 2],
                          "text_score": [0.5, 0.2, 0.1, 0.4, 0.6]})
    # (issue, f, g, conf): "if g is changed, f probably is too", an edge g -> f
    rows = [(0, 1, 2, 0.5), (0, 1, 3, 0.2), (0, 1, 2, 0.1), (0, 3, 1, 0.3), (1, 2, 1, 0.4), (0, 1, 99, 0.9)]
    links = pd.DataFrame(rows, columns=["issue_id", "function_id", "other_function_id", "confidence"])
    return cands, links


EXPECTED = {  # row by row, in candidates order
    "rule_in_links": [3, 0, 1, 0, 1],
    "rule_in_conf": [0.8, 0, 0.3, 0, 0.4],
    "rule_prop_score": [0.5 * 0.2 + 0.2 * 0.1 + 0.1 * 0.2, 0, 0.3 * 0.5, 0, 0.4 * 0.4],
    "rule_prop_norm": [0.14 / 0.15, 0, 1, 0, 1],
}


@pytest.mark.parametrize("use_pyg", [False, True])
def test_known_answers_on_a_hand_made_graph(use_pyg):
    if use_pyg and not rc.HAVE_PYG:
        pytest.skip("torch_geometric not installed")
    cands, links = tiny()
    out = rc.rule_evidence(cands, links, use_pyg=use_pyg)
    for col, want in EXPECTED.items():
        np.testing.assert_allclose(out[col].to_numpy(), want, atol=1e-12, err_msg=col)
    assert rc.edges_of(cands, links)[2] == 1, "the link to a function outside the shortlist is dropped"


def test_pyg_and_numpy_paths_give_the_same_numbers():
    if not rc.HAVE_PYG:
        pytest.skip("torch_geometric not installed")
    cands = shortlist().assign(text_score=lambda d: np.random.default_rng(1).random(len(d)))
    links = many_links()
    a, b = rc.rule_evidence(cands, links, use_pyg=True), rc.rule_evidence(cands, links, use_pyg=False)
    pd.testing.assert_frame_equal(a, b, rtol=1e-12, atol=1e-12)
    assert (a.rule_in_links > 0).any()


def test_no_label_enters_the_columns():
    """The columns depend only on (issue_id, function_id, text_score) and the links: adding a label column, or
    flipping it, changes nothing."""
    cands, links = tiny()
    base = rc.rule_evidence(cands, links)
    for labels in ([1, 0, 0, 0, 1], [0, 1, 1, 1, 0]):
        pd.testing.assert_frame_equal(rc.rule_evidence(cands.assign(changed=labels), links), base)


def test_assembled_columns_tables_and_labels(world):
    ds = runs.load_dataset("tiny", world["root"])
    view = {"tables": "rules", "rule_min_conf": 0.01, "rule_columns": True}
    info = runs.assemble_dataset(ds, view, world["tmp"] / "cols", world["drive"])
    assert info["view"] == "rules>=0.01+cols"
    db = world["tmp"] / "cols" / "relbench" / "grepo-alpha" / "db"
    cands = pd.read_parquet(db / "candidates.parquet")
    assert list(cands.columns[-4:]) == list(rc.COLUMNS) and (db / "rule_links.parquet").exists()
    # make_rules: issue 0 links 101 -> 100 (0.5) and 102 -> 101 (0.2); issue 9: 103 -> 102 (0.05); text_score 1/(j+1)
    row = cands.set_index(["issue_id", "function_id"])
    assert row.loc[(0, 100), "rule_in_links"] == 1 and row.loc[(0, 100), "rule_prop_score"] == pytest.approx(0.5 / 2)
    assert row.loc[(0, 101), "rule_prop_score"] == pytest.approx(0.2 / 3)
    assert row.loc[(9, 102), "rule_in_conf"] == pytest.approx(0.05) and row.loc[(1, 100), "rule_in_links"] == 0
    assert info["counts"]["alpha"]["candidates_with_rule_links"] == 3


def test_default_view_is_unchanged_and_columns_only_mode(world):
    ds = runs.load_dataset("tiny", world["root"])
    plain = runs.assemble_dataset(ds, {"tables": "rules", "rule_min_conf": 0.01}, world["tmp"] / "a", world["drive"])
    assert plain["view"] == "rules>=0.01" and "rule_columns" not in str(plain["counts"])
    db = world["tmp"] / "a" / "relbench" / "grepo-alpha" / "db"
    assert not set(rc.COLUMNS) & set(pd.read_parquet(db / "candidates.parquet").columns)
    only = runs.assemble_dataset(ds, {"tables": "plain", "rule_min_conf": 0.01, "rule_columns": True},
                                 world["tmp"] / "b", world["drive"])
    assert only["view"] == "plain+cols>=0.01"
    db = world["tmp"] / "b" / "relbench" / "grepo-alpha" / "db"
    assert not (db / "rule_links.parquet").exists() and not (db / "rules.parquet").exists()
    assert set(rc.COLUMNS) <= set(pd.read_parquet(db / "candidates.parquet").columns)
    assert "rules" not in (world["tmp"] / "b" / "relbench" / "grepo-alpha" / "manifest.yaml").read_text()


def test_shuffled_view_gives_other_columns():
    cands = shortlist().assign(text_score=lambda d: np.random.default_rng(2).random(len(d)))
    links = many_links()
    real = rc.rule_evidence(cands, links)
    shuf = rc.rule_evidence(cands, runs.shuffle_rule_links(links, cands, 0))
    assert not real.equals(shuf)
    assert real.rule_in_links.sum() == shuf.rule_in_links.sum(), "same links, other functions"
    assert real.rule_in_conf.sum() == pytest.approx(shuf.rule_in_conf.sum())


def test_rule_columns_in_the_experiment_file(world):
    base = runs.load_experiment("exp", world["root"])
    grid = json.loads(json.dumps(world["exp"]["grid"]))
    grid["arm"]["rules"]["view"]["rule_columns"] = True
    grid["arm"]["plain"]["view"].update(rule_columns=True, rule_min_conf=0.2, rule_shuffle_seed=0)
    exp = runs.load_experiment(write_experiment(world, "cols", grid=grid), world["root"])
    assert runs.config_hash(runs.config_of(exp)) != runs.config_hash(runs.config_of(base))
    assert runs.view_label(exp["grid"]["arm"]["plain"]["view"]) == "plain+cols>=0.2+shuffle0"
    grid["arm"]["rules"]["view"]["rule_columns"] = "yes"
    with pytest.raises(PipelineError, match="rule_columns must be true or false"):
        runs.load_experiment(write_experiment(world, "bad_cols", grid=grid), world["root"])
    grid = json.loads(json.dumps(world["exp"]["grid"]))
    grid["arm"]["plain"]["view"]["rule_min_conf"] = 0.2   # rule settings on a plain view still need rule_columns
    with pytest.raises(PipelineError, match="a plain view takes no rule settings"):
        runs.load_experiment(write_experiment(world, "plain_conf", grid=grid), world["root"])
