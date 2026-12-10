"""Tests for rule_aware_rt/issue_training.py: the training step that scores whole issues.

Everything here runs on CPU without RT's model: a stub scorer stands in for RT-J, so the loop, the
chunked gradients, the optimizer recipe, selection, resume and the outputs are checked exactly. The RT
adapter's own checks (seed alignment, labels) are tested against fake sampler output; the end-to-end run
with RT's real sampler is in the notebook's preflight.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from rule_aware_rt import issue_training as it
from rule_aware_rt.losses import PLAIN_RT, RT_NO_RULES, RT_WITH_RULES, LossConfig, training_loss_over_issues
from rule_aware_rt.metrics import recall_at_ks_from_labels

# ------------------------------------------------------------------------------------------------------
# a tiny export with notebook 01's file layout
# ------------------------------------------------------------------------------------------------------


def write_export(root, *, with_rules=False):
    """Two train issues, one val issue. Task rows are in candidate_id order, as notebook 01 writes them."""
    d = root / "grepo-toy"
    (d / "db").mkdir(parents=True)
    (d / "tasks" / "candidate-changed").mkdir(parents=True)
    cands = pd.DataFrame({
        "candidate_id": np.arange(9),
        "issue_id": pd.array([0, 0, 0, 0, 1, 1, 1, 2, 2], dtype="Int64"),
        "function_id": pd.array([10, 11, 12, 13, 10, 14, 15, 11, 16], dtype="Int64"),
        "text_score": np.linspace(0.9, 0.1, 9),
        "text_rank": [1, 2, 3, 4, 1, 2, 3, 1, 2],
        "time": pd.to_datetime(["2010-01-01"] * 4 + ["2010-02-01"] * 3 + ["2011-01-01"] * 2),
    })
    cands.to_parquet(d / "db" / "candidates.parquet", index=False)
    changed = [0, 1, 0, 1, 1, 0, 0, 0, 1]
    task = pd.DataFrame({"candidate_id": cands.candidate_id, "timestamp": cands.time, "changed": changed})
    task.iloc[:7].to_parquet(d / "tasks" / "candidate-changed" / "train.parquet", index=False)
    task.iloc[7:].to_parquet(d / "tasks" / "candidate-changed" / "val.parquet", index=False)
    task.iloc[0:0].to_parquet(d / "tasks" / "candidate-changed" / "test.parquet", index=False)
    pd.DataFrame({"issue_id": [0, 1, 2], "issue_key": [5, 6, 7], "split": ["train", "train", "val"],
                  "n_gold": [2, 1, 3]}).to_parquet(d / "eval_issue_gold.parquet", index=False)
    if with_rules:
        pd.DataFrame({"rule_id": [0, 1], "template": ["calls", "sameClass"]}).to_parquet(d / "db" / "rules.parquet")
        pd.DataFrame({"issue_id": [0, 0, 1], "function_id": [11, 13, 14], "other_function_id": [10, 11, 10],
                      "rule_id": [0, 1, 0], "confidence": [0.4, 0.2, 0.4]}).to_parquet(d / "db" / "rule_links.parquet")
    return d


def test_load_issues_orders_by_candidate_and_maps_rt_rows(tmp_path):
    d = write_export(tmp_path)
    train = it.load_issues(d, "toy", "train", node_idx_offset=100)
    assert [i.issue_id for i in train] == [0, 1]
    first = train[0]
    assert first.repo == "toy" and first.split == "train"
    np.testing.assert_array_equal(first.candidate_ids, [0, 1, 2, 3])
    np.testing.assert_array_equal(first.function_ids, [10, 11, 12, 13])
    np.testing.assert_array_equal(first.labels, [False, True, False, True])
    np.testing.assert_array_equal(first.node_idxs, [100, 101, 102, 103])  # offset + row of the task table
    np.testing.assert_array_equal(first.tiebreak, [1, 2, 3, 4])
    assert first.n_gold == 2 and first.n == 4 and first.rule_links is None
    val = it.load_issues(d, "toy", "val", node_idx_offset=7)
    np.testing.assert_array_equal(val[0].node_idxs, [7, 8])  # val rows start again at the val table's offset
    assert val[0].n_gold == 3  # changed functions the shortlist missed still count


def test_load_issues_uses_task_row_positions_not_candidate_ids(tmp_path):
    # RT numbers task rows by their position in the parquet file; if a file were ever not sorted by
    # candidate_id, the node index must still follow the file position of each candidate.
    d = write_export(tmp_path)
    p = d / "tasks" / "candidate-changed" / "train.parquet"
    pd.read_parquet(p).iloc[::-1].to_parquet(p, index=False)
    issue = it.load_issues(d, "toy", "train", node_idx_offset=0)[0]
    np.testing.assert_array_equal(issue.candidate_ids, [0, 1, 2, 3])
    np.testing.assert_array_equal(issue.node_idxs, [6, 5, 4, 3])


def test_load_issues_refuses_inconsistent_exports(tmp_path):
    d = write_export(tmp_path)
    p = d / "tasks" / "candidate-changed" / "train.parquet"
    pd.read_parquet(p).iloc[1:].to_parquet(p, index=False)  # issue 0 loses a candidate
    with pytest.raises(it.IssueDataError, match="issue 0"):
        it.load_issues(d, "toy", "train", node_idx_offset=0)


def test_load_issues_refuses_gold_count_below_labels(tmp_path):
    d = write_export(tmp_path)
    g = pd.read_parquet(d / "eval_issue_gold.parquet")
    g.loc[g.issue_id == 0, "n_gold"] = 1
    g.to_parquet(d / "eval_issue_gold.parquet", index=False)
    with pytest.raises(it.IssueDataError, match="n_gold"):
        it.load_issues(d, "toy", "train", node_idx_offset=0)


def test_load_issues_attaches_rule_links_in_logit_order(tmp_path):
    d = write_export(tmp_path, with_rules=True)
    issues = it.load_issues(d, "toy", "train", node_idx_offset=0, loss=RT_WITH_RULES)
    src, dst, conf = issues[0].rule_links
    # rule_links row (f=11, g=10, calls) -> link from position of 10 (0) to position of 11 (1); sameClass dropped
    assert src.tolist() == [0] and dst.tolist() == [1] and conf.tolist() == pytest.approx([0.4])
    src, dst, _ = issues[1].rule_links
    assert src.tolist() == [0] and dst.tolist() == [1]
    with pytest.raises(it.IssueDataError, match="rule"):
        it.load_issues(write_export(tmp_path / "plain"), "toy", "train", node_idx_offset=0, loss=RT_WITH_RULES)


# ------------------------------------------------------------------------------------------------------
# a stub model: one learnable weight vector over fixed per-node features
# ------------------------------------------------------------------------------------------------------

N_NODES, N_FEAT = 400, 6


class StubNet(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.proj = torch.nn.Linear(N_FEAT, 8)
        self.mix = torch.nn.Linear(8, 8, bias=False)   # a weight matrix, so Muon has something to take
        self.out = torch.nn.Linear(8, 1)
        for p in self.parameters():  # every parameter from the seed, none from the global RNG
            torch.nn.init.normal_(p, generator=g)


def node_features(context):
    g = torch.Generator().manual_seed(1)
    base = torch.randn(N_NODES, N_FEAT, generator=g)
    noise = torch.randn(N_NODES, N_FEAT, generator=torch.Generator().manual_seed(1000 + context))
    return base + 0.01 * noise   # a "context" changes the input slightly, as RT's sampled neighbourhood does


def stub_score(net, repo, split, node_idxs, context):
    x = node_features(context)[torch.as_tensor(node_idxs, dtype=torch.long)].to(net.proj.weight.dtype)
    return net.out(torch.tanh(net.mix(torch.tanh(net.proj(x))))).squeeze(-1)


def toy_issues(n_issues, split, rng, start=0, n_range=(5, 40)):
    """Issues whose gold functions have a large first feature, so a model can learn them."""
    feats = node_features(0)
    out = []
    for k in range(n_issues):
        n = int(rng.integers(*n_range))
        nodes = rng.choice(N_NODES, size=n, replace=False)
        score = feats[nodes, 0].numpy()
        labels = score >= np.sort(score)[-min(3, n)]
        out.append(it.Issue(repo="toy", split=split, issue_id=start + k, candidate_ids=np.arange(n) + 1000 * k,
                            function_ids=nodes.astype(np.int64), node_idxs=nodes.astype(np.int64), labels=labels,
                            n_gold=int(labels.sum()) + int(rng.integers(0, 2)), tiebreak=np.arange(1, n + 1)))
    return out


def full_grads(net, issues, config, context):
    net.zero_grad()
    logits = [stub_score(net, i.repo, i.split, i.node_idxs, context) for i in issues]
    loss = training_loss_over_issues(logits, [torch.as_tensor(i.labels) for i in issues], config,
                                     [i.rule_links for i in issues] if config.uses_rules else None)
    loss.backward()
    return loss.item(), {n: p.grad.clone() for n, p in net.named_parameters()}


def with_random_links(issues, rng):
    out = []
    for i in issues:
        m = min(6, i.n - 1)
        src = torch.as_tensor(rng.integers(0, i.n, m))
        dst = (src + 1 + torch.as_tensor(rng.integers(0, i.n - 1, m))) % i.n
        out.append(i.replace(rule_links=(src, dst, torch.full((m,), 0.3))))
    return out


@pytest.mark.parametrize("config", [PLAIN_RT, RT_NO_RULES, RT_WITH_RULES.replace(rule_exclude_templates=()),
                                    LossConfig(task_loss="bce+listwise", count_weight=0.2)],
                         ids=["plain", "count", "rules", "listwise"])
@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_chunked_gradients_equal_one_full_backward(config, chunk_size):
    rng = np.random.default_rng(3)
    issues = toy_issues(3, "train", rng)
    if config.uses_rules:
        issues = with_random_links(issues, rng)
    net = StubNet().double()
    want_loss, want = full_grads(net, issues, config, context=2)
    net.zero_grad()
    got_loss = it.accumulate_issue_gradients(net, stub_score, issues, config, chunk_size=chunk_size, context=2)
    assert got_loss == pytest.approx(want_loss, rel=1e-12)
    for n, p in net.named_parameters():
        torch.testing.assert_close(p.grad, want[n], rtol=1e-10, atol=1e-12, msg=n)


def test_gradients_accumulate_across_calls():
    rng = np.random.default_rng(4)
    a, b = toy_issues(2, "train", rng), toy_issues(2, "train", rng)
    net = StubNet().double()
    _, ga = full_grads(net, a, PLAIN_RT, 0)
    _, gb = full_grads(net, b, PLAIN_RT, 0)
    net.zero_grad()
    it.accumulate_issue_gradients(net, stub_score, a, PLAIN_RT, chunk_size=4, context=0)
    it.accumulate_issue_gradients(net, stub_score, b, PLAIN_RT, chunk_size=4, context=0)
    for n, p in net.named_parameters():
        torch.testing.assert_close(p.grad, ga[n] + gb[n])


def test_nondeterministic_scorer_is_refused():
    calls = {"n": 0}

    def flaky(net, repo, split, node_idxs, context):
        calls["n"] += 1
        return stub_score(net, repo, split, node_idxs, context) + calls["n"]  # as if another context every call

    issues = toy_issues(1, "train", np.random.default_rng(0), n_range=(20, 21))
    with pytest.raises(it.ScorerError, match="same"):
        it.accumulate_issue_gradients(StubNet(), flaky, issues, PLAIN_RT, chunk_size=8, context=0)


def test_scorer_must_return_one_logit_per_candidate():
    def short(net, repo, split, node_idxs, context):
        return stub_score(net, repo, split, node_idxs[:-1], context)

    issues = toy_issues(1, "train", np.random.default_rng(0))
    with pytest.raises(it.ScorerError, match="logits"):
        it.accumulate_issue_gradients(StubNet(), short, issues, PLAIN_RT, chunk_size=8, context=0)


# ------------------------------------------------------------------------------------------------------
# batching
# ------------------------------------------------------------------------------------------------------


def test_each_pass_visits_every_issue_once_in_steps_of_about_the_target_size():
    issues = toy_issues(30, "train", np.random.default_rng(5))
    sizes = np.array([i.n for i in issues])
    stream = it.IssueBatches(sizes, candidates_per_step=60, seed=0)
    passes = {}
    for step in range(200):
        pass_idx, batch = stream.at(step)
        passes.setdefault(pass_idx, []).append(batch)
    for p, batches in list(passes.items())[:-1]:  # the last pass may be cut off by the step count
        seen = np.concatenate(batches)
        assert sorted(seen) == list(range(30)), f"pass {p}"
        for b in batches[:-1]:
            assert sizes[b].sum() >= 60 and sizes[b[:-1]].sum() < 60  # stop as soon as the target is reached
    assert list(passes[0][0]) != list(passes[1][0])  # reshuffled every pass


def test_batches_are_a_pure_function_of_seed_and_step():
    sizes = np.array([i.n for i in toy_issues(25, "train", np.random.default_rng(6))])
    a = it.IssueBatches(sizes, 50, seed=1)
    b = it.IssueBatches(sizes, 50, seed=1)
    for step in [0, 7, 3, 120, 7]:  # any order: resuming at step k gives step k's batch
        pa, ba = a.at(step)
        pb, bb = b.at(step)
        assert pa == pb and list(ba) == list(bb)
    assert list(it.IssueBatches(sizes, 50, seed=2).at(0)[1]) != list(a.at(0)[1])


def test_an_issue_larger_than_the_target_ends_its_step():
    for seed in range(5):
        stream = it.IssueBatches(np.array([500, 3, 3]), candidates_per_step=100, seed=seed)
        batches = [list(stream.at(s)[1]) for s in range(stream.steps_per_pass(0))]
        assert sorted(sum(batches, [])) == [0, 1, 2]
        assert any(b[-1] == 0 for b in batches)  # the step closes as soon as the big issue joins it


# ------------------------------------------------------------------------------------------------------
# RT's fine-tuning recipe: optimizer, delta pull, weight average
# ------------------------------------------------------------------------------------------------------


def test_weight_average_matches_rt_swa():
    swa_mod = pytest.importorskip("rt.train.swa")
    net = StubNet()
    ours = it.WeightAverage(net.named_parameters(), momentum=0.9)
    theirs = swa_mod.SwaState(net.named_parameters(), momentum=0.9)
    for k in range(5):
        with torch.no_grad():
            for p in net.parameters():
                p.add_(0.1 * (k + 1))
        ours.update(net.named_parameters())
        theirs.update(net.named_parameters())
    for n, v in theirs.params.items():
        torch.testing.assert_close(ours.params[n], v)
    assert ours.n == theirs.n == 5


def test_weight_average_is_nearly_uniform_at_rt_momentum():
    # momentum 0.9999 over a few hundred steps: bias correction makes it close to a plain mean
    net = StubNet()
    avg = it.WeightAverage(net.named_parameters(), momentum=0.9999)
    vals = []
    for k in range(300):
        with torch.no_grad():
            net.out.bias.fill_(float(k))
        vals.append(float(k))
        avg.update(net.named_parameters())
    assert avg.params["out.bias"].item() == pytest.approx(np.mean(vals), rel=0.02)


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_recipe_optimizer_steps_master_weights_and_pulls_toward_base(optimizer):
    if optimizer == "muon":
        pytest.importorskip("rt.train.muon")
    net = StubNet()
    base = {n: p.detach().clone() for n, p in net.named_parameters()}
    opt = it.RecipeOptimizer(net, base_state=base, optimizer=optimizer, lr=1e-2, wd=0.5, grad_norm_max=1.0)
    for _ in range(3):
        net.zero_grad()
        stub_score(net, "toy", "train", np.arange(50), 0).sum().backward()
        opt.step()
    moved = {n: (p.detach() - base[n]).abs().max().item() for n, p in net.named_parameters()}
    assert all(v > 0 for v in moved.values())
    assert all(p.grad is None for p in net.parameters())  # grads cleared for the next step
    # the master copy is fp32 and the net holds the same values
    for n, p in net.named_parameters():
        torch.testing.assert_close(p.detach().float(), opt.master[n].detach())


def test_delta_pull_matches_rt_formula():
    # RT (delta_finetune): after the optimizer step, every decayed tensor t <- t + lr*wd*(base - t)
    net = StubNet()
    base = {n: torch.zeros_like(p) for n, p in net.named_parameters()}
    opt = it.RecipeOptimizer(net, base_state=base, optimizer="adamw", lr=0.1, wd=0.5, grad_norm_max=1.0)
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    for p in net.parameters():
        p.grad = torch.zeros_like(p)  # no gradient: only the pull moves decayed weights
    opt.step()
    torch.testing.assert_close(net.mix.weight.detach(), before["mix.weight"] * (1 - 0.1 * 0.5))
    torch.testing.assert_close(net.out.bias.detach(), before["out.bias"])  # biases are not decayed


def test_gradients_are_clipped_to_the_norm_limit():
    net = StubNet()
    opt = it.RecipeOptimizer(net, base_state=None, optimizer="adamw", lr=1e-3, wd=0.0, grad_norm_max=0.5)
    for p in net.parameters():
        p.grad = torch.full_like(p, 10.0)
    norm = opt.step()
    assert norm > 0.5
    assert opt.last_clipped_norm == pytest.approx(0.5, rel=1e-5)


# ------------------------------------------------------------------------------------------------------
# scoring, records and the loop
# ------------------------------------------------------------------------------------------------------


def test_issue_recalls_use_n_gold_and_tiebreak():
    issues = toy_issues(4, "val", np.random.default_rng(7))
    net = StubNet()
    scores = it.score_issues(net, stub_score, issues, chunk_size=6, context=0)
    table = it.issue_recalls(issues, scores)
    for issue, s, (_, row) in zip(issues, scores, table.iterrows(), strict=True):
        want = recall_at_ks_from_labels(s, issue.labels, ks=(1, 5, 10), n_gold=issue.n_gold, tiebreak=issue.tiebreak)
        assert row["R@10"] == pytest.approx(want["R@10"]) and row.issue_id == issue.issue_id


def test_per_candidate_frame_has_the_evaluation_contract_columns():
    issues = toy_issues(2, "val", np.random.default_rng(8))
    scores = it.score_issues(StubNet(), stub_score, issues, chunk_size=6, context=0)
    frame = it.per_candidate_frame(issues, scores)
    assert list(frame.columns) == ["repo", "split", "issue_id", "candidate_id", "function_id", "score", "label",
                                   "n_gold", "tiebreak"]
    assert len(frame) == sum(i.n for i in issues)


def make_run(tmp_path, *, total_steps=30, patience=None, loss=PLAIN_RT, eval_every=5, seed=0):
    rng = np.random.default_rng(11)
    train, val = toy_issues(40, "train", rng), toy_issues(12, "val", rng, start=100)
    net, eval_net = StubNet(seed), StubNet(seed)
    settings = it.TrainSettings(loss=loss, total_steps=total_steps, candidates_per_step=80, chunk_size=16,
                                eval_every=eval_every, patience=patience, lr=3e-2, wd=0.1, swa_momentum=0.9,
                                optimizer="adamw", seed=seed)
    return dict(net=net, eval_net=eval_net, train_score=stub_score, eval_score=stub_score, train_issues=train,
                val_issues=val, settings=settings, out_dir=tmp_path, base_state=None, log=lambda *_: None)


def test_training_improves_validation_recall_and_keeps_the_best(tmp_path):
    run = make_run(tmp_path, total_steps=60)
    start = it.issue_recalls(run["val_issues"], it.score_issues(run["eval_net"], stub_score, run["val_issues"],
                                                                 16, 0))["R@10"].mean()
    result = it.train_on_issues(**run)
    hist = result.history
    assert hist.step.iloc[-1] == 60 and set(hist.columns) >= {"step", "pass", "loss", "val_R@10"}
    evals = hist.dropna(subset=["val_R@10"])
    assert list(evals.step) == list(range(5, 61, 5))
    assert result.best_metric == evals["val_R@10"].max() > start
    assert result.best_step == int(evals.step[evals["val_R@10"].idxmax()])
    # the saved best weights score the best validation Recall@10 again
    best = StubNet()
    best.load_state_dict(torch.load(result.best_path, weights_only=True))
    again = it.issue_recalls(run["val_issues"], it.score_issues(best, stub_score, run["val_issues"], 16, 0))
    assert again["R@10"].mean() == pytest.approx(result.best_metric)
    saved = pd.read_parquet(tmp_path / "best_val_per_candidate.parquet")
    assert len(saved) == sum(i.n for i in run["val_issues"])


def test_early_stopping_after_patience(tmp_path):
    run = make_run(tmp_path, total_steps=400, patience=10, eval_every=5)
    run["settings"] = run["settings"].replace(lr=0.0)  # nothing improves after the first evaluation
    result = it.train_on_issues(**run)
    assert result.best_step == 5 and result.history.step.iloc[-1] == 15 and result.stopped_early


def test_resume_gives_the_same_weights_as_an_uninterrupted_run(tmp_path):
    full = make_run(tmp_path / "full", total_steps=24, loss=RT_NO_RULES)
    it.train_on_issues(**full)

    part = make_run(tmp_path / "part", total_steps=24, loss=RT_NO_RULES)
    with pytest.raises(KeyboardInterrupt):
        it.train_on_issues(**part, stop_after_step=13)  # stands in for a lost Colab session
    resumed = make_run(tmp_path / "part", total_steps=24, loss=RT_NO_RULES)  # fresh objects, same folder
    result = it.train_on_issues(**resumed)
    assert result.resumed_from == 10  # the last saved step (every evaluation saves)
    for (n, a), (_, b) in zip(full["net"].named_parameters(), resumed["net"].named_parameters(), strict=True):
        torch.testing.assert_close(a, b, msg=n)
    pd.testing.assert_frame_equal(it.read_history(tmp_path / "full"), it.read_history(tmp_path / "part"))


def test_resume_refuses_a_folder_from_other_settings(tmp_path):
    it.train_on_issues(**make_run(tmp_path, total_steps=10))
    with pytest.raises(it.ResumeError, match="settings"):
        it.train_on_issues(**make_run(tmp_path, total_steps=10, loss=RT_NO_RULES))


def test_finished_run_is_not_retrained(tmp_path):
    first = it.train_on_issues(**make_run(tmp_path, total_steps=10))
    again = it.train_on_issues(**make_run(tmp_path, total_steps=10))
    assert again.resumed_from == 10 and again.best_step == first.best_step


# ------------------------------------------------------------------------------------------------------
# the RT adapter's alignment checks (fake sampler output; the real sampler runs in the notebook preflight)
# ------------------------------------------------------------------------------------------------------


def fake_batch(requested, served, labels, seq_len=6):
    bs = len(requested)
    node_idxs = np.full((bs, seq_len), -1, dtype=np.int32)
    is_targets = np.zeros((bs, seq_len), dtype=bool)
    number_values = np.zeros((bs, seq_len, 1), dtype=np.float32)
    for r in range(bs):
        node_idxs[r, :3] = [served[r], 900, 901]
        is_targets[r, 0] = True
        number_values[r, 0, 0] = 1.0 if labels[r] else -1.0
    return {"node_idxs": torch.from_numpy(node_idxs), "is_targets": torch.from_numpy(is_targets),
            "number_values": torch.from_numpy(number_values)}


def test_rt_alignment_check_accepts_the_requested_rows():
    it.check_rt_batch(fake_batch([5, 6, 7], [5, 6, 7], [1, 0, 1]), np.array([5, 6, 7]),
                      labels=np.array([True, False, True]))


def test_rt_alignment_check_catches_a_silently_swapped_row():
    # RT's sampler replaces a row whose context fails to build with a random other row, without saying so
    with pytest.raises(it.ScorerError, match="swapped"):
        it.check_rt_batch(fake_batch([5, 6, 7], [5, 42, 7], [1, 0, 1]), np.array([5, 6, 7]))


def test_rt_alignment_check_catches_wrong_labels():
    with pytest.raises(it.ScorerError, match="label"):
        it.check_rt_batch(fake_batch([5, 6], [5, 6], [1, 1]), np.array([5, 6]), labels=np.array([True, False]))


# ---------------------------------------------------------------------------------------------------
# E01-E03: the step's issues as one PyG graph batch, and selection by validation AUROC
# ---------------------------------------------------------------------------------------------------

LOSS_PATHS = [PLAIN_RT, LossConfig(task_loss="bce+listwise"), RT_NO_RULES,
              LossConfig(task_loss="bce+listwise", count_weight=0.1), LossConfig(bce_pos_weight=5.0),
              RT_WITH_RULES.replace(rule_exclude_templates=())]
LOSS_IDS = ["bce", "bce+listwise", "bce+count", "bce+listwise+count", "bce-posweight", "rules"]


def made_up_batch(dtype, seed=0, with_empty=True):
    g = torch.Generator().manual_seed(seed)
    sizes = [7, 1, 30, 12]
    logits = [(3 * torch.randn(n, generator=g)).to(dtype).requires_grad_(True) for n in sizes]
    labels = [torch.rand(n, generator=g) < 0.3 for n in sizes]
    labels[2][0] = True
    if with_empty:
        labels[3][:] = False   # an issue whose shortlist holds no changed function: listwise gives 0
    m = 3
    links = [(torch.tensor([0, 0, 0][:min(m, n)]) % n, torch.tensor([1, 2, 3][:min(m, n)]) % n,
              torch.full((min(m, n),), 0.4)) for n in sizes]
    return logits, labels, links


@pytest.mark.parametrize("config", LOSS_PATHS, ids=LOSS_IDS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_graph_batch_loss_equals_the_per_issue_loss(config, dtype):
    pytest.importorskip("torch_geometric")
    logits, labels, links = made_up_batch(dtype)
    use = links if config.uses_rules else None
    want = training_loss_over_issues(logits, labels, config, use)
    want_grads = torch.autograd.grad(want, logits)
    got = it.issue_batch_loss(logits, labels, config, use)
    got_grads = torch.autograd.grad(got, logits)
    assert got.dtype == want.dtype
    tol = dict(rtol=1e-10, atol=1e-12) if dtype == torch.float64 else dict(rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got, want, **tol)
    for a, b in zip(got_grads, want_grads, strict=True):
        torch.testing.assert_close(a, b, **tol)


def test_graph_batch_loss_falls_back_without_pyg(monkeypatch):
    import sys

    logits, labels, _ = made_up_batch(torch.float64)
    config = LossConfig(task_loss="bce+listwise", count_weight=0.1)
    monkeypatch.setitem(sys.modules, "torch_geometric.utils", None)   # import fails, as on a Colab without PyG
    got = it.issue_batch_loss(logits, labels, config)
    torch.testing.assert_close(got, training_loss_over_issues(logits, labels, config), rtol=1e-12, atol=1e-12)


def test_graph_batch_listwise_stays_finite_far_below_the_best_logit():
    pytest.importorskip("torch_geometric")
    x = torch.tensor([0.0, -500.0, -900.0], requires_grad=True)
    loss = it.issue_batch_loss([x], [torch.tensor([False, True, False])], LossConfig(task_loss="bce+listwise"))
    assert torch.isfinite(loss)
    loss = it.issue_batch_loss([x], [torch.tensor([False, False, True])], LossConfig(task_loss="bce+listwise"))
    assert torch.isfinite(loss) and torch.isfinite(torch.autograd.grad(loss, x)[0]).all()


def test_graph_batch_loss_refuses_mismatched_labels():
    pytest.importorskip("torch_geometric")
    with pytest.raises(ValueError):
        it.issue_batch_loss([torch.zeros(3)], [torch.zeros(4, dtype=torch.bool)], PLAIN_RT)


def test_auroc_counts_ties_half_and_is_nan_with_one_class():
    assert it.auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)
    assert it.auroc(np.array([1.0, 1.0]), np.array([0, 1])) == pytest.approx(0.5)
    assert np.isnan(it.auroc(np.array([0.1, 0.2]), np.array([1, 1])))
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    s, y = rng.normal(size=200).round(1), rng.random(200) < 0.2
    assert it.auroc(s, y) == pytest.approx(sk.roc_auc_score(y, s))


def test_selection_auroc_is_per_repository_then_the_mean():
    def issue(repo, labels, k):
        n = len(labels)
        return it.Issue(repo=repo, split="val", issue_id=k, candidate_ids=np.arange(n), function_ids=np.arange(n),
                        node_idxs=np.arange(n), labels=np.array(labels, dtype=bool), n_gold=max(1, sum(labels)),
                        tiebreak=np.arange(1, n + 1))
    issues = [issue("a", [1, 0], 0), issue("a", [0, 1], 1), issue("b", [1, 0, 0], 2), issue("c", [0, 0], 3)]
    scores = [np.array([0.9, 0.1]), np.array([0.8, 0.2]), np.array([0.3, 0.2, 0.1]), np.array([0.5, 0.4])]
    # a: pooled over its two issues, 3 of 4 pairs right, 0.75; b: 1.0; c: one class, skipped as RT skips it
    assert it.mean_repo_auroc(issues, scores) == pytest.approx(0.875)


def test_training_can_select_by_validation_auroc(tmp_path):
    run = make_run(tmp_path, total_steps=30)
    run["settings"] = run["settings"].replace(select_metric="val_auroc")
    result = it.train_on_issues(**run)
    evals = result.history.dropna(subset=["val_auroc"])
    assert list(evals.step) == list(range(5, 31, 5))
    assert result.best_metric == evals["val_auroc"].max()
    assert result.best_step == int(evals.step[evals["val_auroc"].idxmax()])
    best = StubNet()
    best.load_state_dict(torch.load(result.best_path, weights_only=True))
    again = it.score_issues(best, stub_score, run["val_issues"], 16, 0)
    assert it.mean_repo_auroc(run["val_issues"], again) == pytest.approx(result.best_metric)


def test_unknown_selection_metric_is_refused():
    with pytest.raises(ValueError, match="select_metric"):
        it.TrainSettings(loss=PLAIN_RT, total_steps=10, select_metric="val_R@5")


def test_packed_chunks_cover_every_candidate_once_one_repository_per_chunk():
    rng = np.random.default_rng(7)
    issues = toy_issues(5, "train", rng) + [i.replace(repo="other") for i in toy_issues(4, "train", rng, start=50)]
    issues = [issues[k] for k in rng.permutation(len(issues))]
    chunks = it._packed_chunks(issues, 16)
    seen = {k: [] for k in range(len(issues))}
    for repo, split, pieces in chunks:
        assert sum(b - a for _, a, b in pieces) <= 16
        assert {issues[k].repo for k, _, _ in pieces} == {repo}
        for k, a, b in pieces:
            seen[k].extend(range(a, b))
    assert all(seen[k] == list(range(issues[k].n)) for k in seen)
    total = sum(i.n for i in issues)
    assert len(chunks) <= -(-sum(i.n for i in issues if i.repo == "toy") // 16) + -(-(total - sum(
        i.n for i in issues if i.repo == "toy")) // 16)


@pytest.mark.parametrize("config", [PLAIN_RT, LossConfig(task_loss="bce+listwise", count_weight=0.1)], ids=["bce", "all"])
def test_packed_gradients_equal_one_full_backward_across_repositories(config):
    rng = np.random.default_rng(8)
    issues = toy_issues(3, "train", rng) + [i.replace(repo="other") for i in toy_issues(2, "train", rng, start=9)]
    net = StubNet().double()
    want_loss, want = full_grads(net, issues, config, context=1)
    net.zero_grad()
    got_loss = it.accumulate_issue_gradients(net, stub_score, issues, config, chunk_size=13, context=1)
    assert got_loss == pytest.approx(want_loss, rel=1e-12)
    for n, p in net.named_parameters():
        torch.testing.assert_close(p.grad, want[n], rtol=1e-10, atol=1e-12, msg=n)
    scores = it.score_issues(net, stub_score, issues, 13, 1)
    for i, s in zip(issues, scores, strict=True):
        np.testing.assert_allclose(s, stub_score(net, i.repo, i.split, i.node_idxs, 1).detach().numpy())
