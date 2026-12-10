import numpy as np
import pandas as pd
import torch

from rule_aware_rt.edge_set_reranker import assign_folds, protocol_verdict, shuffle_only, text_issue_graph
from rule_aware_rt.gnn_reranker import TrainConfig, predict, train_reranker


def toy_issue(rng):
    """8 candidates; candidate 0 has the top text score; the changed one is linked from 0 by edge type 0."""
    n = 8
    tf = rng.uniform(0, 0.5, n)
    tf[0] = 1.0
    gold = int(rng.integers(1, n))
    label = np.zeros(n, bool)
    label[gold] = True
    return text_issue_graph(tf, label, {0: (np.array([0]), np.array([gold]))})


def test_text_graph_has_no_rt_and_untrained_model_keeps_text_order():
    g = text_issue_graph(np.array([0.1, 0.9, 0.5]), np.array([0, 1, 0], bool), {})
    assert g.x.shape == (3, 2) and g.edge_index.shape == (2, 0)
    model = train_reranker([g], [g], 1, seed=0, cfg=TrainConfig(max_epochs=0))
    assert list(np.argsort(-predict(model, [g])[0])) == [1, 2, 0]


def test_message_passing_learns_a_typed_link_on_text_features():
    rng = np.random.default_rng(0)
    train = [toy_issue(rng) for _ in range(60)]
    test = [toy_issue(rng) for _ in range(20)]
    model = train_reranker(train[:48], train[48:], 1, seed=0, cfg=TrainConfig(max_epochs=150, patience=150))
    hits = sum(int(torch.argmax(torch.tensor(s[1:]))) + 1 == int(torch.nonzero(g.y)[0])
               for s, g in zip(predict(model, test), test))
    assert hits >= 16


def test_shuffle_only_touches_rule_rows():
    links = pd.DataFrame({"issue_id": [1, 1, 1], "function_id": [10, 11, 12], "other_function_id": [11, 12, 10],
                          "rel": ["calls", "rule1", "chain"]})
    out = shuffle_only(links, {"rule1", "chain"}, lambda x: x.assign(function_id=x.function_id + 100))
    assert out[out.rel == "calls"].function_id.tolist() == [10]
    assert sorted(out[out.rel != "calls"].function_id) == [111, 112]


def test_folds():
    keys = [("a", 1), ("a", 2), ("b", 3), ("c", 4), ("c", 5)]
    assert assign_folds(keys, "repo", 0).tolist() == [0, 0, 1, 2, 2]
    f = assign_folds(keys * 4, "issue", 3)
    assert sorted(np.bincount(f)) == [4, 4, 4, 4, 4]
    assert (assign_folds(keys * 4, "issue", 3) == f).all()


def test_protocol_verdict():
    assert protocol_verdict(0.01, 0.05, [0.5, 0.5, 0.4], [0.4, 0.4, 0.5]) == "beats"
    assert protocol_verdict(0.01, 0.05, [0.5, 0.3, 0.3], [0.4, 0.4, 0.4]) == "no detectable difference"
    assert protocol_verdict(-0.01, 0.05, [0.5, 0.5, 0.5], [0.4, 0.4, 0.4]) == "no detectable difference"
    assert protocol_verdict(-0.05, -0.01, [0.3, 0.3, 0.5], [0.4, 0.4, 0.4]) == "loses"
