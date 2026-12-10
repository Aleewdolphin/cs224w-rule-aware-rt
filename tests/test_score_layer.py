"""scripts/score_layer.py (E26 laptop gate) on made-up scores and links: no exports, no Drive."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import score_layer as S  # noqa: E402
from rule_aware_rt.evaluation import issue_recalls  # noqa: E402


def frames(n_issues=6, n_cands=20, repos=("r1", "r2"), seed=0):
    """RT and TF-IDF per_candidate tables for val and test issues of a few repositories."""
    rng = np.random.default_rng(seed)
    rows = []
    for repo in repos:
        for split in ("val", "test"):
            for k in range(n_issues):
                issue = k + (100 if split == "test" else 0)
                lab = np.zeros(n_cands, bool)
                lab[rng.choice(n_cands, 2, replace=False)] = True
                for j in range(n_cands):
                    rows.append({"repo": repo, "tier": "familiar", "split": split, "issue_id": issue, "function_id": j,
                                 "score": rng.random(), "label": lab[j], "n_gold": 3, "tiebreak": j + 1,
                                 "tf": rng.random()})
    df = pd.DataFrame(rows)
    return df.drop(columns="tf"), df.drop(columns="score").rename(columns={"tf": "score"})


def random_links(issues, seed=1, p=0.2):
    rng = np.random.default_rng(seed)
    for i in issues:
        n = len(i.rt)
        i.links = {}
        for t in S.LINK_TYPES:
            a = np.triu(rng.random((n, n)) < p, 1)
            i.links[t] = a | a.T


def make_issues(**kw):
    scores, tfidf = frames(**kw)
    issues = S.issues_from_frames(scores, tfidf)
    random_links(issues)
    return scores, issues


def test_w_zero_is_plain_rt():
    scores, issues = make_issues()
    nb = S.arm_neighbours(issues)
    for arm in nb:
        out = S.per_candidate(issues, nb[arm], {i.key: 0.0 for i in issues})
        pd.testing.assert_frame_equal(issue_recalls(out), issue_recalls(scores))
    # and the plain arm never moves, whatever the fitting does
    recalls, weights = S.score_arms([i for i in issues if i.split == "val"], nb)
    assert weights["plain"] == {"all": 0.0}
    val = scores[scores.split == "val"]
    pd.testing.assert_frame_equal(recalls["plain"], issue_recalls(val))


def test_neighbour_mean_is_zero_without_links():
    adj = np.zeros((3, 3), bool)
    adj[0, 1] = adj[1, 0] = True
    adj[0, 2] = adj[2, 0] = True
    m = S.neighbour_mean(adj, np.array([1.0, 2.0, 4.0]))
    assert m.tolist() == [3.0, 1.0, 1.0]
    assert S.neighbour_mean(np.zeros((2, 2), bool), np.array([5.0, 7.0])).tolist() == [0.0, 0.0]


def test_rewiring_keeps_each_candidates_number_of_links():
    rng = np.random.default_rng(0)
    for trial in range(20):
        n = 30
        a = np.triu(rng.random((n, n)) < 0.15, 1)
        a = a | a.T
        b = S.rewire(a, np.random.default_rng(trial))
        assert (b.sum(0) == a.sum(0)).all() and (b.sum(1) == a.sum(1)).all()
        assert (b == b.T).all() and not b.diagonal().any()
        assert (b != a).any(), "rewiring should change some links"
    # a clique cannot be rewired, and must come back unchanged
    c = ~np.eye(5, dtype=bool)
    assert (S.rewire(c, np.random.default_rng(0)) == c).all()


def test_rewiring_is_fixed_by_the_seed():
    _, issues = make_issues()
    a, b = S.arm_neighbours(issues), S.arm_neighbours(list(reversed(issues)))
    for i in issues:
        assert np.array_equal(a["rewired"][i.key], b["rewired"][i.key])


def test_halves_are_balanced_by_repository():
    _, issues = make_issues(n_issues=7, repos=("a", "b", "c"))
    val = [i for i in issues if i.split == "val"]
    half = S.split_halves(val)
    for repo in ("a", "b", "c"):
        hs = [half[i.key] for i in val if i.repo == repo]
        assert abs(hs.count("A") - hs.count("B")) <= 1
    assert abs(list(half.values()).count("A") - list(half.values()).count("B")) <= 1
    assert S.split_halves(list(reversed(val))) == half


def test_cross_fit_never_scores_an_issue_with_a_weight_fitted_on_it(monkeypatch):
    _, issues = make_issues(n_issues=9)
    val = [i for i in issues if i.split == "val"]
    seen = {}

    def fake_choose_w(fit_issues, neighbours, grid=S.W_GRID, k=S.FIT_K):
        w = float(len(seen) + 1)                 # a distinct weight per fit, so we can tell where it came from
        seen[w] = {i.key for i in fit_issues}
        return w

    monkeypatch.setattr(S, "choose_w", fake_choose_w)
    used, fitted = S.cross_fit(val, S.arm_neighbours(val)["layer"])
    assert len(seen) == 2 and set(fitted.values()) == set(seen)
    for key, w in used.items():
        assert key not in seen[w], f"issue {key} was scored with a w fitted on itself"
    # the two halves together cover every issue once
    assert sorted(seen[1.0] | seen[2.0]) == sorted(i.key for i in val) and not (seen[1.0] & seen[2.0])


def test_choose_w_prefers_the_smallest_weight_on_ties():
    _, issues = make_issues()
    flat = {i.key: np.zeros(len(i.rt)) for i in issues}      # a zero neighbour term: every w ties
    assert S.choose_w(issues, flat) == 0.0


def test_choose_w_finds_a_helpful_weight():
    # labels sit where the neighbour term is high and RT is flat: a positive w must win
    scores, issues = make_issues()
    for i in issues:
        i.rt = np.zeros(len(i.rt))
    nb = {i.key: i.label.astype(float) for i in issues}
    assert S.choose_w(issues, nb) > 0


def test_scaled_tfidf_matches_rt_mean_and_spread():
    _, issues = make_issues()
    i = issues[0]
    s = S.scaled_tfidf(i)
    assert np.isclose(s.mean(), i.rt.mean()) and np.isclose(s.std(), i.rt.std())
    assert np.corrcoef(s, i.tfidf)[0, 1] > 0.999


def run_main(tmp_path, monkeypatch, capsys, test):
    scores, tfidf = frames()
    scores.to_parquet(tmp_path / "rt.parquet")
    tfidf.to_parquet(tmp_path / "tf.parquet")
    splits_linked = []

    def fake_attach(issues, dataset):
        splits_linked.extend(i.split for i in issues)
        random_links(issues)

    monkeypatch.setattr(S, "attach_links", fake_attach)
    S.main(["--scores", str(tmp_path / "rt.parquet"), "--tfidf", str(tmp_path / "tf.parquet")] + (["--test"] if test else []))
    return capsys.readouterr().out, splits_linked


def test_validation_gate_never_reads_test(tmp_path, monkeypatch, capsys):
    out, splits = run_main(tmp_path, monkeypatch, capsys, test=False)
    assert set(splits) == {"val"}
    assert "fitted on half A" in out and "Stop rule" in out and "Win rule" in out
    assert "ONE-TIME TEST READ" not in out and "on test" not in out


def test_test_flag_fits_on_validation_and_scores_test(tmp_path, monkeypatch, capsys):
    calls = []
    real = S.choose_w

    def spy(fit_issues, neighbours, grid=S.W_GRID, k=S.FIT_K):
        calls.append({i.split for i in fit_issues})
        return real(fit_issues, neighbours, grid, k)

    monkeypatch.setattr(S, "choose_w", spy)
    out, splits = run_main(tmp_path, monkeypatch, capsys, test=True)
    assert set(splits) == {"val", "test"}
    assert "ONE-TIME TEST READ" in out and "on test, mean over 12 issues" in out
    assert calls and all(c == {"val"} for c in calls), "w must be fitted on validation issues only"
    assert "fitted on all validation issues" in out


def test_notebook_03_code_is_found():
    ns = S.amie_code(lambda repo: None)
    assert all(name in ns for name in S.AMIE_NAMES)


def test_issue_links_types_and_direct_container():
    import scipy.sparse as sp

    # versions 0..5; 4 is a newer version of 0 (same lineage); 5 is a test function
    R = {"flin": np.array([0, 1, 2, 3, 0, 5]), "class_lin": np.array([7, 7, -1, -1, 7, -1]),
         "file_lin": np.array([9, 9, 9, 9, 9, 9]), "is_test": np.array([False] * 5 + [True])}
    fn = pd.DataFrame({"parent_function_id": pd.array([None, None, None, 2, None, None], dtype="Int64")})

    class TG:   # calls 1 -> 2 only (stored one way), co-change 0 <-> 5 (5 is a test function)
        def adj(self, name, t):
            m = sp.lil_matrix((6, 6))
            if name == "calls":
                m[1, 2] = 1
            else:
                m[0, 5] = m[5, 0] = 1
            return m.tocsr()

    links = S.issue_links(TG(), R, fn, np.array([0, 1, 2, 3, 5]), None)
    calls, cont, co = links["calls"], links["container"], links["cochange"]
    assert calls[1, 2] and calls[2, 1] and calls.sum() == 2          # either direction
    assert cont[0, 1] and cont[1, 0]                                   # same class
    assert not cont[0, 2] and not cont[2, 3]                           # class method vs file-level; nested in 2
    assert not co.any()                                                # test functions get no links
    for a in links.values():
        assert (a == a.T).all() and not a.diagonal().any()


# ---------------------------------------------------------------------------------------------------------------
# E29: `--links rules`. The default (`--links graph`) must stay E26, byte for byte.
# ---------------------------------------------------------------------------------------------------------------

# sha256 of main()'s output on the made-up data above (tmp path blanked), recorded with E26's code at 345afd9
# before `--links` existed. Pins the default path: a change here means E26's output changed. (Recorded with this
# repo's pinned numpy/pandas/scipy; a different library version could change the last printed digit.)
E26_OUTPUT_SHA = {False: "97e92c26621ad07210d3ba0dfc90cb9e6dbc0a096afd0a521405baaf5b177d24",
                  True: "f4dd74c8066f77db5b24691bfab2c1b787cb0795755d2dba09d6fe6d6d685aa8"}


@pytest.mark.parametrize("test", [False, True])
def test_default_output_is_e26_byte_for_byte(tmp_path, monkeypatch, capsys, test):
    import hashlib

    out, _ = run_main(tmp_path, monkeypatch, capsys, test=test)
    assert hashlib.sha256(out.replace(str(tmp_path), "<tmp>").encode()).hexdigest() == E26_OUTPUT_SHA[test]


def test_links_graph_flag_is_the_default(tmp_path, monkeypatch, capsys):
    scores, tfidf = frames()
    scores.to_parquet(tmp_path / "rt.parquet")
    tfidf.to_parquet(tmp_path / "tf.parquet")
    monkeypatch.setattr(S, "attach_links", lambda issues, dataset: random_links(issues))
    monkeypatch.setattr(S, "attach_rule_links", lambda *a: pytest.fail("rule links read on the graph path"))
    base = ["--scores", str(tmp_path / "rt.parquet"), "--tfidf", str(tmp_path / "tf.parquet")]
    S.main(base)
    a = capsys.readouterr().out
    S.main(base + ["--links", "graph"])
    assert capsys.readouterr().out == a


def one_issue(n=5, rows=()):
    i = S.Issue(repo="r", issue_id=1, split="val", tier="familiar", function_id=np.arange(n), rt=np.arange(n, dtype=float),
                tfidf=np.zeros(n), label=np.zeros(n, bool), n_gold=1, tiebreak=np.arange(1, n + 1))
    i.rule_rows = pd.DataFrame(list(rows), columns=["f", "g", "rule_id", "confidence"]).astype(
        {"f": np.int64, "g": np.int64, "rule_id": np.int64, "confidence": float})
    return i


def test_rule_matrix_direction_weights_and_threshold():
    i = one_issue(rows=[(0, 1, 0, 0.5), (0, 1, 1, 0.2), (0, 2, 1, 0.2), (3, 4, 2, 0.06), (4, 4, 0, 0.5)])
    W = S.rule_matrix(i, 0.05)
    assert W[0, 1] == pytest.approx(0.7) and W[0, 2] == pytest.approx(0.2) and W[3, 4] == pytest.approx(0.06)
    assert W[1, 0] == 0 and W[4, 4] == 0 and W.sum() == pytest.approx(0.96)     # f is the row; no self-link
    assert S.rule_matrix(i, 0.11).sum() == pytest.approx(0.9)                       # the 0.06 rule is dropped
    # f receives the confidence-weighted mean of its linked candidates' RT scores
    assert S.neighbour_mean(W, i.rt)[0] == pytest.approx((0.7 * 1 + 0.2 * 2) / 0.9)


def test_rule_shuffle_permutes_targets_within_each_rule():
    rng = np.random.default_rng(0)
    rows = [(int(f), int(g), int(r), c) for f, g, r, c in zip(rng.integers(0, 30, 200), rng.integers(0, 30, 200),
                                                              rng.integers(0, 3, 200), [0.1] * 200) if f != g]
    i = one_issue(n=30, rows=rows)
    a = S.rule_matrix(i, 0.05, np.random.default_rng(1))
    b = S.rule_matrix(i, 0.05, np.random.default_rng(1))
    assert (a == b).all(), "fixed by the seed"
    assert (a != S.rule_matrix(i, 0.05)).any(), "the shuffle should move some links"
    # each candidate keeps its outgoing weight per rule, less the self-links the shuffle makes (which are dropped)
    r = i.rule_rows
    for rid in range(3):
        sub = one_issue(n=30, rows=r[r.rule_id == rid].itertuples(index=False))
        g = np.random.default_rng(5)
        shuf = S.rule_matrix(sub, 0.05, g)
        plain = S.rule_matrix(sub, 0.05)
        assert (shuf.sum(1) <= plain.sum(1) + 1e-12).all()
        assert shuf.sum() <= plain.sum() + 1e-12


def test_rule_mode_is_validation_only(tmp_path, monkeypatch, capsys):
    scores, tfidf = frames()
    scores.to_parquet(tmp_path / "rt.parquet")
    tfidf.to_parquet(tmp_path / "tf.parquet")
    seen = []

    def fake_attach(issues, dataset, min_conf):
        seen.extend(i.split for i in issues)
        rng = np.random.default_rng(0)
        for i in issues:
            n = len(i.rt)
            f, g = rng.integers(0, n, 60), rng.integers(0, n, 60)
            rid = rng.integers(0, 3, 60)
            i.rule_rows = pd.DataFrame({"f": f, "g": g, "rule_id": rid, "confidence": np.array([0.3, 0.1, 0.06])[rid]})
        return pd.DataFrame({"rule_id": [0, 1, 2], "template": ["calls", "sameClass", "sameFile"],
                             "std_confidence": [0.3, 0.1, 0.06]})

    monkeypatch.setattr(S, "attach_rule_links", fake_attach)
    base = ["--scores", str(tmp_path / "rt.parquet"), "--tfidf", str(tmp_path / "tf.parquet"), "--links", "rules",
            "--shuffles", "3"]
    S.main(base)
    out = capsys.readouterr().out
    assert set(seen) == {"val"}
    assert "rules>=0.05 - plain" in out and "rules>=0.11 - plain" in out and "shuffled (mean of 3)" in out
    assert "Win rule for rules>=0.05" in out and "on test" not in out
    with pytest.raises(SystemExit, match="validation gate only"):
        S.main(base + ["--test"])
