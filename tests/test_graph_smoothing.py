import numpy as np
import pytest
import scipy.sparse as sp

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from rule_aware_rt.graph_smoothing import GraphSmoothing, graph_from_scipy  # noqa: E402


def neighbour_mean(a, s):
    """Notebook 01's version, the reference."""
    deg = np.asarray(a.sum(1)).ravel()
    return np.divide(a @ s, deg, out=np.zeros_like(s), where=deg > 0)


def test_matches_notebook_01_one_and_two_hops():
    rng = np.random.default_rng(0)
    n = 40
    mats = {r: sp.random(n, n, density=d, random_state=k, format="csr")
            for k, (r, d) in enumerate([("calls", 0.05), ("siblings", 0.2), ("cochange", 0.1)])}
    s = rng.random(n)
    w = {"calls": 0.25, "siblings": 0.5, "cochange": 1.0}
    h1 = sum(w[r] * neighbour_mean(mats[r], s) for r in w)
    h2 = sum(w[r] * neighbour_mean(mats[r], h1) for r in w)
    layer = GraphSmoothing(w, hop_weights=(1.0, 0.5))
    graphs = {r: graph_from_scipy(m) for r, m in mats.items()}
    got1, got2 = layer.hops(torch.from_numpy(s), graphs)
    np.testing.assert_allclose(got1.numpy(), h1, atol=1e-12)
    np.testing.assert_allclose(got2.numpy(), h2, atol=1e-12)
    np.testing.assert_allclose(layer(torch.from_numpy(s), graphs).numpy(), s + h1 + 0.5 * h2, atol=1e-12)


def test_zero_weights_and_isolated_nodes_leave_scores_unchanged():
    s = torch.tensor([0.3, 0.1, 0.0])
    empty = (torch.empty(2, 0, dtype=torch.long), torch.empty(0, dtype=torch.float64))
    layer = GraphSmoothing({"calls": 1.0}, hop_weights=(1.0, 1.0))
    assert torch.equal(layer(s.double(), {"calls": empty}), s.double())
    assert torch.equal(GraphSmoothing({"calls": 0.0})(s.double(), {}), s.double())
