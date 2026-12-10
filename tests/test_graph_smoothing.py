import numpy as np
import pytest
import scipy.sparse as sp

from rule_aware_rt import graph_smoothing as gs


def adj(n, pairs, w=None):
    pairs = np.asarray(pairs)
    w = np.ones(len(pairs)) if w is None else np.asarray(w, float)
    a = sp.coo_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    return a + a.T


def numpy_mean(a, s):   # notebook 01's neighbour_mean
    deg = np.asarray(a.sum(1)).ravel()
    return np.divide(a @ s, deg, out=np.zeros_like(s), where=deg > 0)


def test_mean_matches_notebook_weighted_mean():
    a = adj(4, [(0, 1), (0, 2), (2, 3)], [1.0, np.log(3), 2.0])
    s = np.array([0.1, 0.5, 0.2, 0.9])
    np.testing.assert_allclose(gs.propagate(a, s), numpy_mean(a, s))


def test_sum_max_and_isolated_nodes():
    a = adj(4, [(0, 1), (0, 2)])
    s = np.array([0.1, 0.5, 0.2, 0.9])
    np.testing.assert_allclose(gs.propagate(a, s, "sum"), [0.7, 0.1, 0.1, 0.0])
    np.testing.assert_allclose(gs.propagate(a, s, "max"), [0.5, 0.1, 0.1, 0.0])
    np.testing.assert_allclose(gs.propagate(sp.csr_matrix((4, 4)), s), np.zeros(4))


def test_max_with_negative_scores_is_not_clipped_to_zero():
    a = adj(2, [(0, 1)])
    np.testing.assert_allclose(gs.propagate(a, np.array([-1.0, -2.0]), "max"), [-2.0, -1.0])


def test_adamic_adar_on_a_path_and_a_triangle():
    # triangle 0-1-2 plus 2-3: common neighbour of 0 and 1 is 2 (degree 3)
    structure = adj(4, [(0, 1), (1, 2), (0, 2), (2, 3)])
    aa = gs.adamic_adar(structure, structure).toarray()
    assert aa[0, 1] == pytest.approx(1 / np.log(3))
    assert aa[0, 2] == pytest.approx(1 / np.log(2))   # common neighbour 1, degree 2
    assert aa[2, 3] == 0.0                            # no common neighbour
    assert aa[0, 3] == 0.0                            # not a link of `pairs`


def test_traceback_detector():
    assert gs.has_traceback('Traceback (most recent call last):\n  File "x.py", line 3, in f')
    assert gs.has_traceback('  File "/usr/lib/a.py", line 10')
    assert not gs.has_traceback("The docs say line 3 of the file is wrong")
    assert not gs.has_traceback(None)


def feat(ids, gold, text, calls=None):
    z = np.zeros(len(ids))
    return {"ids": np.array(ids), "gold": np.array(gold), "text": np.array(text, float),
            "calls": z if calls is None else np.array(calls, float), "cochange": z, "sib_mean": z}


def test_r10_ties_break_by_function_id():
    f = feat(list(range(20, 0, -1)), [1], [0.0] * 20)   # all tied: lowest ids first, so id 1 is in the top 10
    assert gs.r10(f, f["text"]) == 1.0
    f = feat(list(range(1, 21)), [20], [0.0] * 20)
    assert gs.r10(f, f["text"]) == 0.0


def test_grid_search_prefers_smallest_weights_on_ties_and_finds_the_useful_link():
    ids = list(range(12))
    text = [1.0] * 11 + [0.0]          # the gold function 11 has no text match ...
    calls = [0.0] * 11 + [5.0]         # ... but its call neighbours do
    f = feat(ids, [11], text, calls)
    best, w = gs.grid_search([f], grid=(0.0, 0.5, 1.0))
    assert best == 1.0 and w == (0.5, 0.0, 0.0)
    best, w = gs.grid_search([feat(ids, [0], [1.0] + [0.0] * 11)], grid=(0.0, 1.0))
    assert best == 1.0 and w == (0.0, 0.0, 0.0)
    assert np.isnan(gs.grid_search([])[0])


def test_bad_aggregator():
    with pytest.raises(ValueError):
        gs.NeighbourAggregate("median")
