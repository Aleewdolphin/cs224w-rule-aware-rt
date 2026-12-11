"""rule_aware_rt/emb_column.py and the `emb_column` view key (E16): the join, the rank, the within-issue shuffle,
refusals, the shipped scores file, and that views without the key are unchanged."""

import json

import numpy as np
import pandas as pd
import pytest

from rule_aware_rt import emb_column as ec
from rule_aware_rt import runs
from rule_aware_rt.runs import PipelineError

from test_runs import world, write_experiment  # noqa: F401  (world is a fixture)


def tiny():
    cands = pd.DataFrame({"candidate_id": range(5), "issue_id": [0, 0, 0, 1, 1], "function_id": [1, 2, 3, 1, 2],
                          "text_rank": [1, 2, 3, 2, 1]})
    scores = pd.DataFrame({"issue_id": [1, 1, 0, 0, 0, 7], "function_id": [2, 1, 3, 2, 1, 7],
                           "emb_score": [0.1, 0.9, 0.5, 0.5, 0.2, 0.0]})
    return cands, scores


def test_join_and_rank():
    cands, scores = tiny()
    out = ec.add_emb_columns(cands, scores)
    assert out.emb_score.tolist() == [0.2, 0.5, 0.5, 0.9, 0.1]
    # issue 0: functions 2 and 3 tie at 0.5, text_rank 2 beats 3; issue 1: function 1 first
    assert out.emb_rank.tolist() == [3, 1, 2, 1, 2]
    assert list(out.columns[:4]) == list(cands.columns), "existing columns untouched"


def test_missing_scores_and_clashes_are_refused():
    cands, scores = tiny()
    with pytest.raises(ValueError, match="1 of 5 candidates have no emb_score"):
        ec.add_emb_columns(cands, scores[scores.function_id != 3])
    with pytest.raises(ValueError, match="already has"):
        ec.add_emb_columns(cands.assign(emb_score=0.0), scores)


def test_shuffle_keeps_each_issues_values_and_is_deterministic():
    rng = np.random.default_rng(0)
    cands = pd.DataFrame({"issue_id": np.repeat([3, 5, 8], 20), "function_id": np.tile(np.arange(20), 3),
                          "text_rank": np.tile(np.arange(1, 21), 3)})
    scores = cands[["issue_id", "function_id"]].assign(emb_score=rng.random(60))
    real = ec.add_emb_columns(cands, scores)
    a = ec.add_emb_columns(cands, scores, shuffle_seed=0)
    b = ec.add_emb_columns(cands.iloc[::-1], scores, shuffle_seed=0).sort_index()
    pd.testing.assert_frame_equal(a, b)   # independent of row order
    assert not np.allclose(a.emb_score, real.emb_score)
    for i in (3, 5, 8):
        assert sorted(a.emb_score[a.issue_id == i]) == sorted(real.emb_score[real.issue_id == i])
    assert not np.allclose(ec.add_emb_columns(cands, scores, shuffle_seed=1).emb_score, a.emb_score)
    with pytest.raises(ValueError, match="whole number"):
        ec.add_emb_columns(cands, scores, shuffle_seed=-1)


def test_no_label_enters():
    cands, scores = tiny()
    base = ec.add_emb_columns(cands, scores, shuffle_seed=0)
    flipped = ec.add_emb_columns(cands.assign(changed=[1, 0, 1, 0, 1]), scores, shuffle_seed=0)
    pd.testing.assert_frame_equal(flipped.drop(columns="changed"), base)


def test_shipped_scores_file_covers_dev6():
    """data/emb_scores/emb_scores_dev6.parquet holds one score per (export, issue, function) for the six dev6 exports."""
    import yaml
    s = pd.read_parquet(ec.SCORES_FILE)
    assert not s.duplicated(["export_id", "issue_id", "function_id"]).any()
    assert s.emb_score.between(-1, 1).all()
    ds = yaml.safe_load((runs.Path(__file__).resolve().parent.parent / "datasets" / "dev6.yaml").read_text())
    assert set(s.export_id) == {e["id"] for e in ds["exports"].values()}
    with pytest.raises(ValueError, match="no scores for export"):
        ec.load_scores("nope_2026-01-01_0000000")


def _scores_for(world, tmp_path):
    """A scores file for the fake world's exports: emb_score = 1 / function_id."""
    ds = runs.load_dataset("tiny", world["root"])
    rows = []
    for repo, e in ds["exports"].items():
        folder = runs.fetch_build(runs.export_zip(world["drive"], repo, e["id"]), e.get("sha256"))
        c = pd.read_parquet(folder / "db" / "candidates.parquet", columns=["issue_id", "function_id"]).astype("int64")
        rows.append(c.assign(export_id=e["id"], emb_score=1.0 / (c.function_id + 1)))
    path = tmp_path / "emb.parquet"
    pd.concat(rows).to_parquet(path, index=False)
    return ds, path


def test_assembled_columns_and_default_unchanged(world, tmp_path, monkeypatch):
    ds, path = _scores_for(world, tmp_path)
    monkeypatch.setattr(ec, "SCORES_FILE", path)
    plain = runs.assemble_dataset(ds, {"tables": "plain"}, world["tmp"] / "p", world["drive"])
    on = runs.assemble_dataset(ds, {"tables": "plain", "emb_column": True}, world["tmp"] / "e", world["drive"])
    shuf = runs.assemble_dataset(ds, {"tables": "plain", "emb_column": True, "emb_shuffle_seed": 0},
                                 world["tmp"] / "s", world["drive"])
    assert (plain["view"], on["view"], shuf["view"]) == ("plain", "plain+emb", "plain+emb_shuffle0")
    db = lambda d: world["tmp"] / d / "relbench" / "grepo-alpha" / "db" / "candidates.parquet"  # noqa: E731
    p, e, s = (pd.read_parquet(db(d)) for d in "pes")
    assert not set(ec.COLUMNS) & set(p.columns)
    pd.testing.assert_frame_equal(e[p.columns], p)
    np.testing.assert_allclose(e.emb_score, 1.0 / (e.function_id.astype(float) + 1))
    assert on["counts"]["alpha"]["candidates_with_emb_score"] == len(e)
    assert sorted(s.emb_score) == pytest.approx(sorted(e.emb_score))
    rules = runs.assemble_dataset(ds, {"tables": "rules", "rule_min_conf": 0.01, "emb_column": True},
                                  world["tmp"] / "r", world["drive"])
    assert rules["view"] == "rules>=0.01+emb"
    monkeypatch.setattr(ec, "SCORES_FILE", tmp_path / "absent.parquet")
    with pytest.raises(PipelineError, match="emb_column, alpha: .*not in this checkout"):
        runs.assemble_dataset(ds, {"tables": "plain", "emb_column": True}, world["tmp"] / "x", world["drive"])


def test_emb_keys_in_the_experiment_file(world):
    base = runs.load_experiment("exp", world["root"])
    grid = json.loads(json.dumps(world["exp"]["grid"]))
    grid["arm"]["plain"]["view"].update(emb_column=True, emb_shuffle_seed=0)
    exp = runs.load_experiment(write_experiment(world, "emb", grid=grid), world["root"])
    assert runs.config_hash(runs.config_of(exp)) != runs.config_hash(runs.config_of(base))
    assert runs.view_label(exp["grid"]["arm"]["plain"]["view"]) == "plain+emb_shuffle0"
    for bad, msg in (({"emb_column": "yes"}, "emb_column must be true or false"),
                     ({"emb_shuffle_seed": 0}, "needs `emb_column: true`"),
                     ({"emb_column": True, "emb_shuffle_seed": -2}, "whole number")):
        grid = json.loads(json.dumps(world["exp"]["grid"]))
        grid["arm"]["plain"]["view"].update(bad)
        with pytest.raises(PipelineError, match=msg):
            runs.load_experiment(write_experiment(world, "bad_emb", grid=grid), world["root"])
