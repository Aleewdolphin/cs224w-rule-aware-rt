"""E27 typed score layer and E05 dependency profile: made-up data, no exports needed."""

import numpy as np
import torch

from rule_aware_rt.dependency_profile import (call_distances, call_graph, lineage_roots, package_of, pair_levels)
from rule_aware_rt.typed_score_layer import fit, issue_graph, neighbour_means, predict


def test_neighbour_means_per_relation_and_zero_without_links():
    b = torch.tensor([1.0, 2.0, 3.0, 4.0])
    ei = torch.tensor([[1, 2, 3], [0, 0, 1]])       # 1->0, 2->0 (rel 0), 3->1 (rel 1)
    et = torch.tensor([0, 0, 1])
    m = neighbour_means(b, ei, et, 4, 2)
    assert torch.allclose(m[0], torch.tensor([2.5, 0.0]))
    assert torch.allclose(m[1], torch.tensor([0.0, 4.0]))
    assert torch.all(m[2:] == 0)


def test_untrained_layer_is_rt():
    from rule_aware_rt.typed_score_layer import TypedScoreLayer
    rt = np.array([0.1, 0.9, 0.5])
    g = issue_graph(rt, [0, 1, 0], {0: (np.array([0]), np.array([1]))}, 1)
    s = predict(TypedScoreLayer(1), [g])[0]
    assert (np.argsort(-s) == np.argsort(-rt)).all()


def test_learns_positive_weight_on_informative_relation_and_ignores_noise():
    rng = np.random.default_rng(0)
    graphs = []
    for _ in range(40):
        n = 20
        rt = rng.normal(size=n)
        gold = rng.choice(n, 2, replace=False)
        lab = np.zeros(n, bool); lab[gold] = True
        rt[gold[0]] += 3.0                                   # RT finds one gold, the other is linked to it by rel 0
        e0 = (np.array([gold[0]]), np.array([gold[1]]))
        e1 = (rng.integers(0, n, 5), rng.integers(0, n, 5))  # rel 1: random links
        graphs.append(issue_graph(rt, lab, {0: e0, 1: e1}, 2))
    w = fit(graphs, 2).w.detach().numpy()
    assert w[0] > 0.3 and abs(w[1]) < w[0]


def test_lineage_roots_follow_chains():
    prev = np.array([-1, 0, 1, -1, 3])
    assert lineage_roots(np.arange(5), prev).tolist() == [0, 0, 0, 3, 3]


def test_package_skips_src_and_root_files():
    assert package_of("/src/flask/app.py") == "flask"
    assert package_of("/flask/app.py") == "flask"
    assert package_of("/setup.py") == ""


def test_call_distances_and_levels():
    # path 0-1-2-3, node 4 isolated
    g = call_graph(np.array([0, 1, 2]), np.array([1, 2, 3]), 5)
    dist = call_distances(g, np.array([0]))
    assert dist[0] == {0: 0, 1: 1, 2: 2, 3: 3}
    cls = {0: 7, 1: -1, 2: -1, 3: -1, 4: 7}
    fil = {0: 1, 1: 1, 2: 2, 3: 3, 4: 1}
    dirs = {0: "/a", 1: "/a", 2: "/a", 3: "/b", 4: "/a"}
    pkg = {k: "a" for k in range(5)}
    df = pair_levels(np.array([[0, 1], [0, 3], [0, 4]]), dist, cls, fil, dirs, pkg, {(0, 4)})
    assert df.finest_level.tolist() == ["call-1", "call-3", "same class"]
    assert df.cochange_before.tolist() == [False, False, True]
