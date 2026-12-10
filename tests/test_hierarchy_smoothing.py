import numpy as np
import pytest

from rule_aware_rt.hierarchy_smoothing import (component_labels, file_components, pool_others, shuffled_components,
                                               shuffled_groups)


def brute(s, g):
    return np.array([max([s[j] for j in range(len(s)) if g[j] == g[i] and j != i], default=0.0) for i in range(len(s))])


def test_pool_others_excludes_self_and_matches_brute_force():
    s = np.array([0.9, 0.2, 0.5, 0.0, 0.7, 0.7])
    g = ["a", "a", "a", "b", "c", "c"]
    out = pool_others(s, g)
    assert np.allclose(out, [0.5, 0.9, 0.9, 0.0, 0.7, 0.7])
    rng = np.random.default_rng(1)
    for _ in range(20):
        s = rng.random(30).round(1)
        g = rng.integers(0, 6, 30).astype(str)
        assert np.allclose(pool_others(s, g), brute(s, g))


def test_pool_others_rejects_negative_and_handles_empty():
    with pytest.raises(ValueError):
        pool_others(np.array([-0.1, 0.2]), ["a", "a"])
    assert len(pool_others(np.array([]), [])) == 0


def test_shuffles_keep_group_sizes():
    g = np.array(["a"] * 5 + ["b"] * 3 + ["c"])
    sh = shuffled_groups(g, seed=0)
    assert sorted(sh.tolist()) == sorted(g.tolist())
    comp = {"f1": 0, "f2": 0, "f3": 1, "f4": 1, "f5": 1}
    shc = shuffled_components(comp, seed=0)
    assert sorted(shc.values()) == sorted(comp.values()) and set(shc) == set(comp)


def test_file_components_and_labels():
    links = {("cochange", "a.py", "b.py"): 5, ("calls", "a.py", "b.py"): 2, ("cochange", "c.py", "d.py"): 3}
    comp = file_components(links, seed=0)
    assert comp["a.py"] == comp["b.py"] and comp["c.py"] == comp["d.py"] and comp["a.py"] != comp["c.py"]
    labels = component_labels(["a.py", "b.py", "new.py"], comp)
    assert labels[0] == labels[1] and labels[2] == "f:new.py"
