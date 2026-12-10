"""scripts/score_fusion.py (E04 laptop gate) on made-up scores: no Drive, no real files."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import score_fusion as F  # noqa: E402
from rule_aware_rt.evaluation import issue_recalls  # noqa: E402


def frames(n_issues=6, n_cands=20, n_extra=10, repos=("r1", "r2"), seed=0):
    """An RT table (shortlist of n_cands per issue) and a graph smoothing table that scores the same candidates plus
    n_extra more per issue, for val and test issues. RT scores have ties, as the real ones do."""
    rng = np.random.default_rng(seed)
    rt_rows, gs_rows = [], []
    for repo in repos:
        for split in ("val", "test"):
            for k in range(n_issues):
                issue = k + (100 if split == "test" else 0)
                lab = np.zeros(n_cands + n_extra, bool)
                lab[rng.choice(n_cands + n_extra, 3, replace=False)] = True
                for j in range(n_cands + n_extra):
                    base = {"repo": repo, "tier": "familiar", "split": split, "issue_id": issue, "function_id": j,
                            "label": lab[j], "n_gold": 4}
                    gs_rows.append({**base, "score": rng.random(), "tiebreak": j + 1})
                    if j < n_cands:
                        rt_rows.append({**base, "score": float(np.round(rng.random(), 1)), "tiebreak": n_cands - j})
    return pd.DataFrame(rt_rows), pd.DataFrame(gs_rows)


def val_issues(**kw):
    rt, gs = frames(**kw)
    return [i for i in F.issues_from_frames(rt, gs) if i.split == "val"], rt, gs


def recalls_with(issues, score_of):
    return issue_recalls(F.table(issues, score_of))


def test_a_zero_is_plain_rt_and_a_one_is_graph_smoothing():
    issues, rt, gs = val_issues()
    plain = issue_recalls(rt[rt.split == "val"])
    pd.testing.assert_frame_equal(recalls_with(issues, {i.key: F.fuse(i.rt, i.gs, 0.0) for i in issues}), plain)
    # a = 1 ranks exactly like graph smoothing on the same shortlist with the same tiebreak
    gs_short = rt[rt.split == "val"].drop(columns="score").merge(
        gs[["repo", "issue_id", "function_id", "score"]], on=["repo", "issue_id", "function_id"])
    pd.testing.assert_frame_equal(recalls_with(issues, {i.key: F.fuse(i.rt, i.gs, 1.0) for i in issues}),
                                  issue_recalls(gs_short))
    for i in issues:
        assert (np.argsort(-F.fuse(i.rt, i.gs, 1.0), kind="stable") == np.argsort(-i.gs, kind="stable")).all()
    # and the plain and gs arms of score_arms are those same numbers
    recalls, _ = F.score_arms(issues)
    pd.testing.assert_frame_equal(recalls["plain"], plain)
    pd.testing.assert_frame_equal(recalls["gs"], issue_recalls(gs_short))


def test_scale_is_a_per_issue_z_score():
    z = F.scale(np.array([1.0, 2.0, 3.0, 6.0]))
    assert np.isclose(z.mean(), 0) and np.isclose(z.std(), 1)
    assert F.scale(np.array([0.3, 0.3])).tolist() == [0.0, 0.0]


def test_rrf_needs_no_fitting_and_agrees_when_both_rankings_agree():
    s = np.array([0.9, 0.5, 0.1])
    out = F.rrf(s, s * 10)
    assert (np.argsort(-out) == [0, 1, 2]).all()
    assert np.isclose(out[0], 2 / (F.RRF_K + 1))


def test_graph_smoothing_candidates_outside_the_shortlist_are_dropped():
    issues, rt, _ = val_issues()
    assert sum(len(i.rt) for i in issues) == len(rt[rt.split == "val"])


def test_missing_graph_smoothing_score_stops():
    rt, gs = frames()
    try:
        F.issues_from_frames(rt, gs.iloc[1:])
    except SystemExit as e:
        assert "no graph smoothing score" in str(e)
    else:
        raise AssertionError("a missing graph smoothing score must stop the script")


def test_cross_fit_never_scores_an_issue_with_an_a_fitted_on_it(monkeypatch):
    issues, _, _ = val_issues(n_issues=9)
    seen = {}

    def fake_choose_a(fit_issues, gs):
        a = round(0.1 * (len(seen) + 1), 1)       # a distinct a per fit, so we can tell where it came from
        seen[a] = {i.key for i in fit_issues}
        return a

    key_of = {id(i.rt): i.key for i in issues}
    used = {}
    real_fuse = F.fuse

    def spy_fuse(rt, gs, a):                      # with choose_a faked, only the fusion arm's scoring calls fuse
        used[key_of[id(rt)]] = a
        return real_fuse(rt, gs, a)

    monkeypatch.setattr(F, "choose_a", fake_choose_a)
    monkeypatch.setattr(F, "fuse", spy_fuse)
    _, fitted = F.score_arms(issues)
    assert len(seen) == 2 and set(fitted.values()) == set(seen)
    assert set(used) == {i.key for i in issues}
    for key, a in used.items():
        assert key not in seen[a], f"issue {key} was scored with an a fitted on itself"
    h1, h2 = seen.values()
    assert sorted(h1 | h2) == sorted(i.key for i in issues) and not (h1 & h2)


def test_choose_a_finds_graph_smoothing_when_it_is_the_better_score():
    issues, _, _ = val_issues()
    for i in issues:
        i.gs = i.label.astype(float)              # a perfect graph smoothing score
    a = F.choose_a(issues, {i.key: i.gs for i in issues})
    assert a > 0 and a in F.A_GRID


def run_main(tmp_path, capsys, test):
    rt, gs = frames()
    rt.to_parquet(tmp_path / "rt.parquet")
    gs.to_parquet(tmp_path / "gs.parquet")
    F.main(["--scores", str(tmp_path / "rt.parquet"), "--gs", str(tmp_path / "gs.parquet")] + (["--test"] if test else []))
    return capsys.readouterr().out


def test_validation_gate_drops_test_rows(tmp_path, monkeypatch, capsys):
    built = []
    real = F.issues_from_frames

    def spy(scores, gs):
        built.append((set(scores.split), set(gs.split)))
        return real(scores, gs)

    monkeypatch.setattr(F, "issues_from_frames", spy)
    out = run_main(tmp_path, capsys, test=False)
    assert built == [({"val"}, {"val"})], "test rows must be dropped before anything else sees them"
    assert "on validation" in out and "mean over 12 issues" in out
    assert "fitted on half A" in out and "Win rule for fusion" in out
    assert "ONE-TIME TEST READ" not in out and "on test" not in out


def test_test_flag_fits_on_validation_and_scores_test(tmp_path, monkeypatch, capsys):
    calls = []
    real = F.choose_a

    def spy(fit_issues, gs):
        calls.append({i.split for i in fit_issues})
        return real(fit_issues, gs)

    monkeypatch.setattr(F, "choose_a", spy)
    out = run_main(tmp_path, capsys, test=True)
    assert "ONE-TIME TEST READ" in out and "on test, mean over 12 issues" in out
    assert calls == [{"val"}], "a must be fitted once, on validation issues only"
    assert "fitted on all validation issues" in out
