import numpy as np
import torch
from torch_geometric.data import Batch

from rule_aware_rt.gnn_reranker import (GNNReranker, TrainConfig, issue_graph, listwise_loss, predict, rank_pct,
                                        standardise, train_reranker)


def toy_issue(rng, with_edges=True):
    """8 candidates. Candidate 0 has the top base score; the changed one is the candidate linked from 0 (type 0)."""
    n = 8
    rt = rng.uniform(0, 0.5, n)
    rt[0] = 1.0
    gold = int(rng.integers(1, n))
    label = np.zeros(n, bool)
    label[gold] = True
    noise = [x for x in range(1, n) if x != gold]
    edges = {0: (np.array([0]), np.array([gold])), 1: (np.array(noise[:3]), np.array(noise[1:4]))} if with_edges else {}
    return issue_graph(rt, rng.uniform(0, 1, n), label, edges)


def test_features_and_untrained_model_keep_rt_order():
    assert np.allclose(standardise([1, 1, 1]), 0)
    assert list(rank_pct([0.1, 0.9, 0.5])) == [2 / 3, 0, 1 / 3]
    g = toy_issue(np.random.default_rng(0))
    assert g.edge_index.shape == (2, 4) and g.edge_type.tolist() == [0, 1, 1, 1]
    model = GNNReranker(4, num_relations=2)
    s = predict(model, [g])[0]
    assert np.argsort(-s).tolist() == np.argsort(-g.base.numpy()).tolist()


def test_empty_edge_set_runs_as_mlp():
    g = toy_issue(np.random.default_rng(1), with_edges=False)
    model = GNNReranker(4, num_relations=2)
    b = Batch.from_data_list([g, g])
    loss = listwise_loss(model(b), b.y, b.batch)
    assert torch.isfinite(loss)


def test_message_passing_learns_a_typed_link():
    rng = np.random.default_rng(0)
    train = [toy_issue(rng) for _ in range(60)]
    stop = [toy_issue(rng) for _ in range(20)]
    test = [toy_issue(rng) for _ in range(40)]
    model = train_reranker(train, stop, num_relations=2, seed=0, cfg=TrainConfig(max_epochs=300, patience=50))
    top1 = [int(np.argmax(s)) == int(g.y.nonzero()) for s, g in zip(predict(model, test), test)]
    assert np.mean(top1) > 0.8          # RT alone (candidate 0 on top) gets 0
