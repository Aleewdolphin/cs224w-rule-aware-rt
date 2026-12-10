"""TRAINING ON WHOLE ISSUES: the training step every loss in losses.py except plain BCE needs.

RT's own training loop (`rt.train.main`, notebook 04) samples labelled rows independently, so a batch holds
candidates of many issues and never all candidates of one. Every loss that looks at an issue as a whole does
need all of them at once: the listwise loss (a softmax over the issue's candidates), the count loss ("a fix
changes 1 to 10 shortlisted functions") and the rule loss ("if g changes, f changes too"). This module is a
training loop whose unit is the issue:

    1. issues      load_issues          one Issue per issue: its candidates in candidate_id order (the order
                                        of the logits, the labels and the rule links), RT's row index of each
                                        candidate, labels, n_gold, TF-IDF rank, rule links
    2. batches     IssueBatches         each step takes whole issues until it holds about 256 candidates
                                        (RT's batch size in notebook 04); every pass visits each issue once
    3. gradients   accumulate_issue_gradients
                                        the loss of whole issues, in memory-bounded chunks (see below)
    4. recipe      RecipeOptimizer, WeightAverage
                                        RT's fine-tuning recipe as notebook 04 runs it: fp32 master weights,
                                        Muon + AdamW, gradient clipping, the pull back toward RT-J's weights
                                        (delta fine-tuning), and the running weight average (SWA) that is the
                                        model scored and selected
    5. the loop    train_on_issues      validation Recall@10 (notebook 06) or AUROC (notebook 04's rule, used
                                        by experiment mode) every few steps, keeps the best, early stopping,
                                        resumes from Drive after a lost Colab session
    6. outputs     score_issues, issue_recalls, per_candidate_frame
    7. RT adapter  RTScorer, check_rt_batch, rt_node_offset
                                        RT-J through RT's own sampler, with the checks it needs

Everything except section 7 is plain PyTorch and is tested on CPU with a stub model
(tests/test_issue_training.py). Recall@K comes from metrics.py and every loss from losses.py; nothing here
reimplements them.

HOW ONE STEP COMPUTES THE GRADIENT OF WHOLE-ISSUE LOSSES (section 3)
    The rule loss couples an issue's candidates, so the gradient needs all of their logits at once. An issue
    can have more candidates than fit through the model in one go (about 128 contexts of 1024 cells on an
    A100), so each step runs in two passes:
        pass 1   logits of every candidate, chunk by chunk, without a graph (cheap)
                 loss of the step's issues from those logits; backward gives d loss / d logit
        pass 2   each chunk again, this time with a graph, and backward(d loss / d logit) into the model
    By the chain rule this is exactly the gradient of one big backward pass (tested), with the memory of one
    chunk. A chunk packs the candidates of several issues of one repository (`_packed_chunks`), so a step
    needs about (candidates / chunk size) forward passes, not one padded pass per issue. The cost is one extra forward pass: about 4/3 of a plain step. Pass 2 must reproduce pass 1's
    logits, which holds because RT samples a candidate's context from (context seed, row) only; the step
    checks it and refuses to train on a scorer that does not.

DIFFERENCES FROM RT'S OWN LOOP (notebook 04), on purpose
    * The loss is averaged per issue, then over issues (losses.training_loss_over_issues); RT's BCE averages
      over the candidates in its batch, which weights large issues more. Same objective otherwise.
    * Selection: notebook 06 selects by validation Recall@10 per issue; notebook 04's experiment mode
      (`select_metric="val_auroc"`) by validation AUROC, computed as RT's evaluator does (AUROC of each
      repository's validation candidates, then the mean over repositories).
    * A candidate's sampled context changes every pass (RTScorer rebuilds the sampler with a new context
      seed), as RT's loop changes it every step. Within a pass it is fixed, which pass 2 needs.
    * Constant learning rate, as notebook 04 runs RT (no warm-up, no decay).
    So the baseline (PLAIN_RT) is trained again in this loop, and all four experiment rows use the same loop
    and differ only in the loss and the export. Check that PLAIN_RT here lands near notebook 04's plain RT.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rule_aware_rt.losses import (LossConfig, RuleLinks, rule_links_by_issue, semantic_loss,
                                  training_loss_over_issues)
from rule_aware_rt.metrics import recall_at_ks_from_labels

KS = (1, 5, 10)
TASK = "candidate-changed"

# A scorer gives one logit per requested candidate row: score(model, repo, split, node_idxs, context).
# `context` picks which sampled neighbourhood RT uses (the pass number in training, fixed in evaluation).
Scorer = Callable[[torch.nn.Module, str, str, np.ndarray, int], torch.Tensor]


class IssueDataError(ValueError):
    """The export does not hold what an issue needs (missing rows, inconsistent counts, missing tables)."""


class ScorerError(RuntimeError):
    """The scorer's output does not line up with the candidates it was asked for."""


class ResumeError(RuntimeError):
    """The output folder holds a run with other settings or other data."""


# =====================================================================================================
# 1. ISSUES
# =====================================================================================================

@dataclass(frozen=True, eq=False)
class Issue:
    """One issue's shortlist. Every array is in candidate_id order: the order of logits, labels and rule links."""

    repo: str
    split: str
    issue_id: int
    candidate_ids: np.ndarray   # int64, ascending
    function_ids: np.ndarray    # int64
    node_idxs: np.ndarray       # RT's node index of each candidate's row in the task table
    labels: np.ndarray          # bool: the fix changed this function
    n_gold: int                 # ALL changed functions of the issue, including those the shortlist missed
    tiebreak: np.ndarray        # TF-IDF rank (1 = best): breaks score ties, as notebook 04 does
    rule_links: RuleLinks | None = None

    @property
    def n(self) -> int:
        return len(self.candidate_ids)

    def replace(self, **changes) -> Issue:
        return dataclasses.replace(self, **changes)


def load_issues(
    export_dir: str | Path,
    repo: str,
    split: str,
    node_idx_offset: int,
    loss: LossConfig | None = None,
) -> list[Issue]:
    """The issues of one split of one RelBench export (notebook 01), in issue_id order.

    export_dir:      data/relbench/grepo-<repo>
    node_idx_offset: where RT's preprocessed copy of tasks/candidate-changed/<split>.parquet starts
                     (`rt_node_offset`); RT numbers the task rows by their position in that file.
    loss:            if it uses rules, each issue gets its rule links (notebook 03's tables, filtered by
                     the config's template exclusions and minimum confidence).
    """
    d = Path(export_dir)
    task = pd.read_parquet(d / "tasks" / TASK / f"{split}.parquet")
    cands = pd.read_parquet(d / "db" / "candidates.parquet")
    gold = pd.read_parquet(d / "eval_issue_gold.parquet").set_index("issue_id")

    cands = cands.astype({"candidate_id": "int64", "issue_id": "int64", "function_id": "int64", "text_rank": "int64"})
    row_of = pd.Series(np.arange(len(task)), index=task.candidate_id.to_numpy(dtype=np.int64))
    if not row_of.index.is_unique:
        raise IssueDataError(f"{repo} {split}: duplicate candidate_id in the task table")
    label_of = pd.Series(task.changed.to_numpy() > 0, index=row_of.index)

    in_split = cands[cands.candidate_id.isin(row_of.index)]
    if len(in_split) != len(task):
        raise IssueDataError(f"{repo} {split}: {len(task) - len(in_split)} task rows have no row in candidates")
    issue_ids = np.sort(in_split.issue_id.unique())
    mine = cands[cands.issue_id.isin(issue_ids)].sort_values("candidate_id")

    links = None
    if loss is not None and loss.uses_rules:
        paths = [d / "db" / "rules.parquet", d / "db" / "rule_links.parquet"]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise IssueDataError(f"{repo}: this loss uses rule links, but the export has no {', '.join(missing)} "
                                 "(use the rules export from notebook 03)")
        links = rule_links_by_issue(pd.read_parquet(paths[1]), pd.read_parquet(paths[0]), mine, loss)

    issues = []
    for issue_id, g in mine.groupby("issue_id", sort=True):
        cid = g.candidate_id.to_numpy(dtype=np.int64)
        outside = ~np.isin(cid, row_of.index)
        if outside.any():
            raise IssueDataError(f"{repo} {split}: issue {issue_id} has {int(outside.sum())} candidates outside the "
                                 f"{split} task table; an issue must sit in one split with all of its candidates")
        if issue_id not in gold.index or gold.split[issue_id] != split:
            raise IssueDataError(f"{repo}: issue {issue_id} is not a {split} issue in eval_issue_gold.parquet")
        labels = label_of.loc[cid].to_numpy()
        n_gold = int(gold.n_gold[issue_id])
        if n_gold < labels.sum():
            raise IssueDataError(f"{repo} {split}: issue {issue_id} has n_gold {n_gold} below its "
                                 f"{int(labels.sum())} changed candidates")
        issues.append(Issue(
            repo=repo, split=split, issue_id=int(issue_id), candidate_ids=cid,
            function_ids=g.function_id.to_numpy(dtype=np.int64),
            node_idxs=node_idx_offset + row_of.loc[cid].to_numpy(dtype=np.int64),
            labels=labels, n_gold=n_gold, tiebreak=g.text_rank.to_numpy(dtype=np.int64),
            rule_links=None if links is None else links[int(issue_id)],
        ))
    return issues


# =====================================================================================================
# 2. BATCHES: whole issues, about `candidates_per_step` candidates per step
# =====================================================================================================

class IssueBatches:
    """Which issues each training step takes. A pure function of (sizes, target, seed, step), so a resumed
    run takes exactly the batches an uninterrupted one would have.

    Each pass shuffles the issues (seeded by seed and pass) and fills a step with issues until it holds at
    least `candidates_per_step` candidates; the pass's last step takes what is left.
    """

    def __init__(self, sizes: Sequence[int], candidates_per_step: int, seed: int):
        self.sizes = np.asarray(sizes, dtype=np.int64)
        if len(self.sizes) == 0 or (self.sizes <= 0).any():
            raise ValueError("need at least one issue, each with at least one candidate")
        self.target = int(candidates_per_step)
        self.seed = int(seed)
        self._passes: list[list[np.ndarray]] = []

    def _pass(self, p: int) -> list[np.ndarray]:
        while len(self._passes) <= p:
            order = np.random.default_rng([self.seed, len(self._passes)]).permutation(len(self.sizes))
            batches, current, total = [], [], 0
            for i in order:
                current.append(i)
                total += self.sizes[i]
                if total >= self.target:
                    batches.append(np.array(current))
                    current, total = [], 0
            if current:
                batches.append(np.array(current))
            self._passes.append(batches)
        return self._passes[p]

    def steps_per_pass(self, p: int) -> int:
        return len(self._pass(p))

    def at(self, step: int) -> tuple[int, np.ndarray]:
        """(pass number, issue positions) of the 0-based training step `step`."""
        p = 0
        while step >= self.steps_per_pass(p):
            step -= self.steps_per_pass(p)
            p += 1
        return p, self._pass(p)[step]


# =====================================================================================================
# 3. GRADIENTS of whole-issue losses, chunk by chunk (see the top of the file)
# =====================================================================================================

# A chunk is one forward pass: up to `chunk_size` candidates of ONE repository and split, packed from the
# candidates of several issues (in the issues' order), so few passes are padded. Each piece is
# (position of the issue in the list, start, stop) within that issue's candidates.
Chunk = tuple[str, str, list[tuple[int, int, int]]]


def _packed_chunks(issues: Sequence[Issue], chunk_size: int) -> list[Chunk]:
    groups: dict[tuple[str, str], list[int]] = {}
    for k, issue in enumerate(issues):
        groups.setdefault((issue.repo, issue.split), []).append(k)
    chunks: list[Chunk] = []
    for (repo, split), members in groups.items():
        pieces, room = [], chunk_size
        for k in members:
            start, n = 0, issues[k].n
            while start < n:
                take = min(room, n - start)
                pieces.append((k, start, start + take))
                start, room = start + take, room - take
                if room == 0:
                    chunks.append((repo, split, pieces))
                    pieces, room = [], chunk_size
        if pieces:
            chunks.append((repo, split, pieces))
    return chunks


def _score_chunk(net, score: Scorer, issues: Sequence[Issue], chunk: Chunk, context: int) -> torch.Tensor:
    repo, split, pieces = chunk
    nodes = np.concatenate([issues[k].node_idxs[a:b] for k, a, b in pieces])
    out = score(net, repo, split, nodes, context)
    if out.dim() != 1 or out.shape[0] != len(nodes):
        raise ScorerError(f"the scorer returned logits of shape {tuple(out.shape)} for {len(nodes)} candidates "
                          f"({repo} issues {sorted({issues[k].issue_id for k, _, _ in pieces})})")
    return out


def _score_all(net, score: Scorer, issues: Sequence[Issue], chunk_size: int, context: int) -> list[torch.Tensor]:
    """Every issue's logits (in candidate_id order), from packed chunks."""
    parts: list[list[torch.Tensor]] = [[] for _ in issues]
    for chunk in _packed_chunks(issues, chunk_size):
        out = _score_chunk(net, score, issues, chunk, context)
        at = 0
        for k, a, b in chunk[2]:
            parts[k].append(out[at:at + b - a])
            at += b - a
    return [torch.cat(p) for p in parts]


def issue_batch_loss(
    logits_per_issue: Sequence[torch.Tensor],
    labels_per_issue: Sequence[torch.Tensor],
    config: LossConfig,
    rule_links_per_issue: Sequence[RuleLinks] | None = None,
) -> torch.Tensor:
    """The same number as `losses.training_loss_over_issues`, computed on the step's issues as ONE graph batch.

    In PyG terms each issue is a small graph whose nodes are its candidates, and the step is a mini-batch of
    graphs: the candidates of every issue are concatenated and `batch[i]` says which issue candidate i belongs
    to (the `batch` vector of `torch_geometric.data.Batch`). The task losses then are per-graph operations:
        BCE       torch_geometric.utils.scatter(per-candidate BCE, batch, reduce="mean")
        listwise  -log scatter(softmax(logits, batch) * labels, batch, reduce="sum"): a softmax over each
                  issue's candidates, the same per-group softmax GAT uses over a node's neighbours
    computed in float64 (a softmax probability underflows only 708 nats below an issue's best logit). The
    semantic losses (count, rules) stay per issue (losses.semantic_loss). The mean over issues is returned.
    Without torch_geometric installed it falls back to losses.training_loss_over_issues (equal; tested).
    """
    try:
        from torch_geometric.utils import scatter, softmax
    except ImportError:
        return training_loss_over_issues(logits_per_issue, labels_per_issue, config, rule_links_per_issue)
    if not logits_per_issue:
        raise ValueError("no issues in the batch")
    if not config.uses_rules:
        rule_links_per_issue = [None] * len(logits_per_issue)
    elif rule_links_per_issue is None:
        raise ValueError("this config needs rule links for every issue; use RT_NO_RULES for the no-rules scenario")
    out_dtype = torch.float64 if logits_per_issue[0].dtype == torch.float64 else torch.float32
    sizes = torch.tensor([len(x) for x in logits_per_issue], device=logits_per_issue[0].device)
    n_issues = len(logits_per_issue)
    batch = torch.repeat_interleave(torch.arange(n_issues, device=sizes.device), sizes)
    x = torch.cat([t.reshape(-1) for t in logits_per_issue]).to(torch.float64)
    y = torch.cat([torch.as_tensor(t, device=x.device).reshape(-1) for t in labels_per_issue]).to(torch.float64)
    if x.shape != y.shape:
        raise ValueError("logits and labels must have the same length in every issue")
    task = x.new_zeros(n_issues) + 0.0 * x.sum()
    if "bce" in config.task_loss:
        pw = None if config.bce_pos_weight is None else torch.tensor(float(config.bce_pos_weight), dtype=x.dtype,
                                                                      device=x.device)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(x, y, pos_weight=pw, reduction="none")
        task = task + scatter(bce, batch, dim=0, dim_size=n_issues, reduce="mean")
    if "listwise" in config.task_loss:
        p = softmax(x, batch, num_nodes=n_issues)
        on_changed = scatter(p * y, batch, dim=0, dim_size=n_issues, reduce="sum")
        has_changed = scatter(y, batch, dim=0, dim_size=n_issues, reduce="sum") > 0
        tiny = torch.finfo(x.dtype).tiny
        task = task + torch.where(has_changed, -torch.log(on_changed.clamp_min(tiny)), torch.zeros_like(on_changed))
    sem = torch.stack([semantic_loss(t, config, links)
                       for t, links in zip(logits_per_issue, rule_links_per_issue, strict=True)])
    return (task.to(out_dtype) + sem.to(out_dtype)).mean()


def accumulate_issue_gradients(
    net: torch.nn.Module,
    score: Scorer,
    issues: Sequence[Issue],
    config: LossConfig,
    chunk_size: int,
    context: int,
    recompute_atol: float = 0.05,
    recompute_rtol: float = 0.02,
) -> float:
    """Add d(training loss of these issues)/d(parameters) to the parameters' .grad. Returns the loss.

    The loss is `issue_batch_loss(...)` (= `losses.training_loss_over_issues(...)`) of all issues together. Gradients add up across
    calls, like loss.backward(). `recompute_*` bound how far pass 2's logits may drift from pass 1's (bf16
    kernels are not bit-exact); a scorer that samples another context on the second call is refused.
    """
    # pass 1: every logit, no graph
    leaves = []
    with torch.no_grad():
        for out in _score_all(net, score, issues, chunk_size, context):
            dtype = torch.float64 if out.dtype == torch.float64 else torch.float32
            leaves.append(out.detach().to(dtype).requires_grad_(True))
    # torch.tensor copies: the label arrays come from pandas and are read-only
    labels = [torch.tensor(i.labels, device=x.device) for i, x in zip(issues, leaves, strict=True)]
    links = [i.rule_links for i in issues] if config.uses_rules else None
    loss = issue_batch_loss(leaves, labels, config, links)
    loss.backward()

    # pass 2: each chunk with a graph, backpropagating d loss / d logit
    for chunk in _packed_chunks(issues, chunk_size):
        out = _score_chunk(net, score, issues, chunk, context)
        before = torch.cat([leaves[k].detach()[a:b] for k, a, b in chunk[2]]).to(out.dtype)
        if not torch.allclose(out.detach(), before, atol=recompute_atol, rtol=recompute_rtol):
            worst = (out.detach() - before).abs().max().item()
            raise ScorerError(f"the scorer did not give the same logits twice for the same candidates and context "
                              f"(largest difference {worst:.3g}, {chunk[0]} issues "
                              f"{sorted({issues[k].issue_id for k, _, _ in chunk[2]})}); "
                              "chunked gradients need a deterministic scorer")
        out.backward(torch.cat([leaves[k].grad[a:b] for k, a, b in chunk[2]]).to(out.dtype))
    return float(loss.item())


# =====================================================================================================
# 4. RT'S FINE-TUNING RECIPE: master weights, Muon + AdamW, clipping, delta pull, weight average
# =====================================================================================================
#
# Copied from rt/train/_train.py (RT v1.11.0, the version notebook 04 installs), with the settings
# notebook 04 uses: optimizer "muon", lr 5e-4, wd 0.1, grad_norm_max 1.0, delta_finetune True,
# swa_momentum 0.9999, no warm-up or decay.

def _is_muon(name: str, p: torch.Tensor) -> bool:
    if p.ndim != 2 or min(p.shape) == 1:
        return False
    return not name.startswith(("enc_dict.", "dec_dict."))


def _is_decayed(name: str, p: torch.Tensor) -> bool:
    return p.ndim >= 2 and min(p.shape) > 1


class RecipeOptimizer:
    """RT's optimizer step for a (bf16) model: gradients go to fp32 master weights, which are clipped,
    stepped, pulled back toward the base model and copied back into the model.

    base_state: RT-J's weights for delta fine-tuning (every decayed tensor t <- t + lr*wd*(base - t) after
                each step, and no weight decay inside the optimizer); None for plain weight decay.
    optimizer:  "muon" (Muon on weight matrices, AdamW on the rest; needs RT installed) or "adamw".
    """

    def __init__(self, net: torch.nn.Module, base_state: dict | None, optimizer: str = "muon", lr: float = 5e-4,
                 wd: float = 0.1, grad_norm_max: float = 1.0, compile: bool = False):
        if optimizer not in ("muon", "adamw"):
            raise ValueError(f"optimizer must be 'muon' or 'adamw', got {optimizer!r}")
        self.net, self.lr, self.wd, self.grad_norm_max = net, lr, wd, grad_norm_max
        self.master = {n: p.detach().float().clone().requires_grad_(True) for n, p in net.named_parameters()}
        named = list(self.master.items())
        opt_wd = 0.0 if base_state is not None else wd
        decayed = [p for n, p in named if not _is_muon(n, p) and _is_decayed(n, p)]
        plain = [p for n, p in named if not _is_muon(n, p) and not _is_decayed(n, p)]
        fused = next(net.parameters()).is_cuda
        adamw = {"lr": lr, "betas": (0.9, 0.999), "eps": 1e-8, "fused": fused}
        if optimizer == "muon":
            from rt.train.muon import Muon

            self.opts = [
                Muon([p for n, p in named if _is_muon(n, p)], lr=lr, momentum=0.95, weight_decay=opt_wd,
                     adjust_lr_fn="match_rms_adamw", ns_steps=5, compile=compile),
                torch.optim.AdamW([{"params": decayed, "weight_decay": opt_wd},
                                   {"params": plain, "weight_decay": 0.0}], **adamw),
            ]
        else:
            matrices = [p for n, p in named if _is_muon(n, p)]
            self.opts = [torch.optim.AdamW([{"params": matrices + decayed, "weight_decay": opt_wd},
                                            {"params": plain, "weight_decay": 0.0}], **adamw)]
        self.delta_base = None
        if base_state is not None:
            self.delta_base = {n: base_state[n].detach().to(p.device, torch.float32)
                               for n, p in named if _is_decayed(n, p)}
        self.last_clipped_norm = float("nan")

    def step(self) -> float:
        """One optimizer step from the model's .grad. Returns the gradient norm before clipping."""
        for n, p in self.net.named_parameters():
            self.master[n].grad = None if p.grad is None else p.grad.detach().float()
        grads = [t.grad for t in self.master.values() if t.grad is not None]
        norm = torch.nn.utils.get_total_norm(grads)
        torch.nn.utils.clip_grads_with_norm_(list(self.master.values()), self.grad_norm_max, norm)
        self.last_clipped_norm = float(torch.nn.utils.get_total_norm(
            [t.grad for t in self.master.values() if t.grad is not None]))
        for o in self.opts:
            o.step()
        with torch.no_grad():
            if self.delta_base is not None and self.wd:
                for n, t in self.master.items():
                    if n in self.delta_base:
                        t.add_(self.delta_base[n] - t, alpha=self.lr * self.wd)
            for n, p in self.net.named_parameters():
                p.copy_(self.master[n])
        for o in self.opts:
            o.zero_grad(set_to_none=True)
        self.net.zero_grad(set_to_none=True)
        return float(norm)

    def state_dict(self) -> dict:
        return {"master": {n: t.detach().cpu().clone() for n, t in self.master.items()},
                "opts": [o.state_dict() for o in self.opts]}

    def load_state_dict(self, state: dict) -> None:
        with torch.no_grad():
            for n, t in self.master.items():
                t.copy_(state["master"][n].to(t.device))
            for n, p in self.net.named_parameters():
                p.copy_(self.master[n])
        for o, sd in zip(self.opts, state["opts"], strict=True):
            o.load_state_dict(sd)


class WeightAverage:
    """RT's SWA: a bias-corrected exponential average of the weights (rt/train/swa.py, same formula).

    At momentum 0.9999 over a few hundred steps it is close to the plain mean of every step's weights.
    """

    def __init__(self, named_tensors, momentum: float):
        self.momentum = momentum
        self.params = {n: t.detach().float().clone() for n, t in named_tensors}
        self.n = 0

    @torch.no_grad()
    def update(self, named_tensors) -> None:
        self.n += 1
        m = self.momentum
        alpha = 1.0 / self.n if m == 1.0 else (1.0 - m) / (1.0 - m ** self.n)
        src = dict(named_tensors)
        for n, t in self.params.items():
            t.lerp_(src[n].detach().float(), alpha)

    @torch.no_grad()
    def sync_to(self, net: torch.nn.Module) -> None:
        for n, p in net.named_parameters():
            p.copy_(self.params[n])

    def state_dict(self) -> dict:
        return {"momentum": self.momentum, "n": self.n, "params": {k: v.cpu().clone() for k, v in self.params.items()}}

    @torch.no_grad()
    def load_state_dict(self, state: dict) -> None:
        if state["momentum"] != self.momentum:
            raise ResumeError(f"weight average momentum {state['momentum']} saved, {self.momentum} now")
        self.n = state["n"]
        for k, v in self.params.items():
            v.copy_(state["params"][k].to(v.device))


# =====================================================================================================
# 5. THE LOOP
# =====================================================================================================

SELECT_METRICS = ("val_R@10", "val_auroc")


@dataclass(frozen=True)
class TrainSettings:
    """Every setting of a run. Saved with the run; a folder is only resumed with the same settings."""

    loss: LossConfig
    total_steps: int
    candidates_per_step: int = 256      # RT's total_bs in notebook 04
    chunk_size: int = 128               # contexts per forward pass: RT's tokens_per_gpu // context size
    eval_every: int = 40
    patience: int | None = 240          # stop when validation has not improved for this many steps
    lr: float = 5e-4
    wd: float = 0.1
    grad_norm_max: float = 1.0
    swa_momentum: float = 0.9999
    optimizer: str = "muon"
    select_weights: str = "swa"         # "swa": score and select the weight average, as notebook 04 does
    seed: int = 0
    select_metric: str = "val_R@10"     # "val_R@10" (notebook 06) or "val_auroc" (notebook 04's rule, RT's evaluator)

    def __post_init__(self):
        if self.select_weights not in ("swa", "live"):
            raise ValueError("select_weights must be 'swa' or 'live'")
        if self.select_metric not in SELECT_METRICS:
            raise ValueError(f"select_metric must be one of {SELECT_METRICS}, got {self.select_metric!r}")
        if self.total_steps < 1 or self.eval_every < 1 or self.chunk_size < 1:
            raise ValueError("total_steps, eval_every and chunk_size must be positive")

    def replace(self, **changes) -> TrainSettings:
        return dataclasses.replace(self, **changes)

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["loss"] = {k: list(v) if isinstance(v, tuple) else v for k, v in d["loss"].items()}
        return d


@dataclass
class TrainResult:
    best_step: int
    best_metric: float
    best_path: Path
    history: pd.DataFrame
    stopped_early: bool
    resumed_from: int | None


def _data_fingerprint(train_issues: Sequence[Issue], val_issues: Sequence[Issue]) -> str:
    h = hashlib.sha256()
    for i in [*train_issues, *val_issues]:
        h.update(f"{i.repo}|{i.split}|{i.issue_id}|{i.n_gold}|".encode())
        h.update(i.node_idxs.tobytes())
        h.update(i.labels.astype(np.uint8).tobytes())
    return h.hexdigest()[:16]


def _atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def read_history(out_dir: str | Path) -> pd.DataFrame:
    """The per-step record of a run: step, pass, issues, candidates, loss, grad_norm, val_R@1/5/10."""
    return pd.read_csv(Path(out_dir) / "history.csv")


def train_on_issues(
    *,
    net: torch.nn.Module,
    eval_net: torch.nn.Module,
    train_score: Scorer,
    eval_score: Scorer,
    train_issues: Sequence[Issue],
    val_issues: Sequence[Issue],
    settings: TrainSettings,
    out_dir: str | Path,
    base_state: dict | None,
    log: Callable[..., None] = print,
    stop_after_step: int | None = None,
) -> TrainResult:
    """Train `net` on whole issues; select by settings.select_metric on validation. Resumes from `out_dir`.

    net / eval_net:  the model trained, and a second copy of it that the weight average (or the live
                     weights) is copied into for scoring validation.
    train_score:     scorer used in training (context = pass number); eval_score: for validation.
    base_state:      RT-J's weights, for delta fine-tuning (None: plain weight decay).
    out_dir:         settings.json, history.csv, resume.pt, best.pt (state dict of the selected weights),
                     best_val_per_candidate.parquet. On Drive, so a lost session resumes.
    stop_after_step: testing only: raise KeyboardInterrupt after this step, as a lost session would.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"settings": settings.as_dict(), "data": _data_fingerprint(train_issues, val_issues),
            "train_issues": len(train_issues), "val_issues": len(val_issues)}
    meta_path = out / "settings.json"
    if meta_path.exists():
        saved = json.loads(meta_path.read_text())
        if saved != meta:
            diff = sorted(k for k in meta if saved.get(k) != meta[k])
            raise ResumeError(f"{out} holds a run with other settings or data ({', '.join(diff)} differ); "
                              "use a new folder")
    else:
        meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")

    opt = RecipeOptimizer(net, base_state, optimizer=settings.optimizer, lr=settings.lr, wd=settings.wd,
                          grad_norm_max=settings.grad_norm_max)
    avg = WeightAverage(opt.master.items(), momentum=settings.swa_momentum)
    batches = IssueBatches([i.n for i in train_issues], settings.candidates_per_step, settings.seed)
    state = {"step": 0, "best_metric": -math.inf, "best_step": 0, "history": [], "finished": False,
             "stopped_early": False}
    resume_path, best_path = out / "resume.pt", out / "best.pt"
    resumed_from = None
    if resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        opt.load_state_dict(ck["opt"])
        avg.load_state_dict(ck["avg"])
        state = ck["state"]
        resumed_from = state["step"]
        log(f"resumed {out.name} at step {resumed_from}" + (" (finished)" if state["finished"] else ""))

    def save():
        _atomic_torch_save({"opt": opt.state_dict(), "avg": avg.state_dict(), "state": state}, resume_path)
        pd.DataFrame(state["history"]).to_csv(out / "history.csv", index=False)

    step = state["step"]
    while not state["finished"] and step < settings.total_steps:
        pass_idx, batch = batches.at(step)
        step += 1
        chosen = [train_issues[i] for i in batch]
        net.train()
        loss = accumulate_issue_gradients(net, train_score, chosen, settings.loss, settings.chunk_size, pass_idx)
        norm = opt.step()
        avg.update(opt.master.items())
        row = {"step": step, "pass": pass_idx, "issues": len(chosen), "candidates": int(sum(i.n for i in chosen)),
               "loss": loss, "grad_norm": norm}

        if step % settings.eval_every == 0 or step == settings.total_steps:
            if settings.select_weights == "swa":
                avg.sync_to(eval_net)
            else:
                eval_net.load_state_dict(net.state_dict())
            eval_net.eval()
            scores = score_issues(eval_net, eval_score, val_issues, settings.chunk_size, context=0)
            recalls = issue_recalls(val_issues, scores)
            row.update({f"val_R@{k}": float(recalls[f"R@{k}"].mean()) for k in KS})
            row["val_auroc"] = mean_repo_auroc(val_issues, scores)
            metric = row[settings.select_metric]
            if not math.isfinite(metric):
                raise ScorerError(f"validation {settings.select_metric} is undefined at step {step} (no repository "
                                  "has both changed and unchanged validation candidates)")
            if metric > state["best_metric"]:
                state["best_metric"], state["best_step"] = metric, step
                _atomic_torch_save({k: v.detach().cpu() for k, v in eval_net.state_dict().items()}, best_path)
                per_candidate_frame(val_issues, scores).to_parquet(out / "best_val_per_candidate.parquet",
                                                                   index=False)
            log(f"step {step}: loss {loss:.4f}, val R@10 {row['val_R@10']:.3f}, val AUROC {row['val_auroc']:.4f}; "
                f"selected by {settings.select_metric}: best {state['best_metric']:.4f} at step {state['best_step']}")
            if settings.patience is not None and step - state["best_step"] >= settings.patience:
                state["stopped_early"] = True
            state["history"].append(row)
            state["step"] = step
            state["finished"] = state["stopped_early"] or step == settings.total_steps
            save()
        else:
            state["history"].append(row)
            state["step"] = step
        if stop_after_step is not None and step == stop_after_step:
            raise KeyboardInterrupt(f"stopped after step {step} (testing)")

    return TrainResult(best_step=state["best_step"], best_metric=state["best_metric"], best_path=best_path,
                       history=pd.DataFrame(state["history"]), stopped_early=state["stopped_early"],
                       resumed_from=resumed_from)


# =====================================================================================================
# 6. OUTPUTS: scores, Recall@K per issue, the per-candidate table
# =====================================================================================================

@torch.no_grad()
def score_issues(net, score: Scorer, issues: Sequence[Issue], chunk_size: int, context: int) -> list[np.ndarray]:
    """One float64 score array per issue, in candidate_id order."""
    return [x.detach().double().cpu().numpy() for x in _score_all(net, score, issues, chunk_size, context)]


def issue_recalls(issues: Sequence[Issue], scores: Sequence[np.ndarray]) -> pd.DataFrame:
    """Recall@1/5/10 per issue (metrics.recall_at_ks_from_labels: divides by n_gold, ties by TF-IDF rank)."""
    rows = [{"repo": i.repo, "split": i.split, "issue_id": i.issue_id,
             **recall_at_ks_from_labels(s, i.labels, ks=KS, n_gold=i.n_gold, tiebreak=i.tiebreak)}
            for i, s in zip(issues, scores, strict=True)]
    return pd.DataFrame(rows, columns=["repo", "split", "issue_id", *[f"R@{k}" for k in KS]])


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve (ties count half), as sklearn's roc_auc_score; nan with only one class."""
    y = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(np.asarray(scores, dtype=np.float64)).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def mean_repo_auroc(issues: Sequence[Issue], scores: Sequence[np.ndarray]) -> float:
    """RT's selection metric: the AUROC of each repository's candidates, then the mean over repositories
    (rt/train/_train.py, eval_avg_metrics: one value per task, i.e. per repository, then "mean"). A repository
    whose candidates are all one class is skipped, as RT skips it."""
    by_repo: dict[str, tuple[list, list]] = {}
    for i, s in zip(issues, scores, strict=True):
        sc, lab = by_repo.setdefault(i.repo, ([], []))
        sc.append(np.asarray(s, dtype=np.float64))
        lab.append(np.asarray(i.labels, dtype=bool))
    values = [auroc(np.concatenate(sc), np.concatenate(lab)) for sc, lab in by_repo.values()]
    values = [v for v in values if math.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def per_candidate_frame(issues: Sequence[Issue], scores: Sequence[np.ndarray]) -> pd.DataFrame:
    """One row per candidate: the columns the evaluator needs to recompute any metric from scores alone."""
    parts = [pd.DataFrame({"repo": i.repo, "split": i.split, "issue_id": i.issue_id, "candidate_id": i.candidate_ids,
                           "function_id": i.function_ids, "score": s, "label": i.labels, "n_gold": i.n_gold,
                           "tiebreak": i.tiebreak})
             for i, s in zip(issues, scores, strict=True)]
    return pd.concat(parts, ignore_index=True)


# =====================================================================================================
# 7. RT ADAPTER: RT-J through RT's own sampler (needs RT installed; used by notebook 06)
# =====================================================================================================

def rt_node_offset(pre_dir: str | Path, repo: str, split: str) -> int:
    """Where RT's preprocessed copy of tasks/candidate-changed/<split>.parquet starts in its node index."""
    info = json.loads((Path(pre_dir) / f"grepo-{repo}" / "table_info.json").read_text())
    return int(info[f"{TASK}:{split.capitalize()}"]["node_idx_offset"])


def check_rt_batch(batch: dict, requested: np.ndarray, labels: np.ndarray | None = None) -> None:
    """Refuse a sampler batch whose rows are not the requested candidates (or not their labels).

    RT's sampler silently replaces a row whose context fails to build (or times out) with a random other
    row (`Sampler::seq` in rustler/src/fly.rs). For per-issue losses that would pair one candidate's label
    with another's logit, so every batch is checked: each row has one target cell, on the requested node.
    """
    node_idxs, is_targets = batch["node_idxs"], batch["is_targets"].bool()
    per_row = is_targets.sum(dim=1)
    if not bool((per_row == 1).all()):
        raise ScorerError(f"expected one target cell per row, got counts {per_row.tolist()} (mask_prob_max must be 0)")
    served = node_idxs[is_targets].cpu().numpy()
    bad = np.flatnonzero(served != np.asarray(requested))
    if len(bad):
        raise ScorerError(f"RT's sampler swapped {len(bad)} of {len(served)} rows for other rows (first: asked for "
                          f"node {requested[bad[0]]}, got {served[bad[0]]}); their contexts failed to build. "
                          "Raise timeout_per_item or lower local_ctx_size_list / bfs_width_list")
    if labels is not None:
        target = batch["number_values"][..., 0][is_targets].float().cpu().numpy() > 0
        wrong = np.flatnonzero(target != np.asarray(labels, dtype=bool))
        if len(wrong):
            raise ScorerError(f"{len(wrong)} rows carry another label in RT's preprocessed data than in the export "
                              f"(first: node {requested[wrong[0]]}); RT's preprocessing does not match the export")


def _bucket(n: int, cap: int) -> int:
    """Pad chunk sizes to a few powers of two, so a compiled model sees a handful of shapes."""
    return min(cap, max(8, 1 << (n - 1).bit_length()))


class RTScorer:
    """score(model, repo, split, node_idxs, context): RT-J's logit for each requested candidate row.

    Builds contexts with RT's own sampler (`batch_for_nodes_py`) at the settings given, checks every batch
    (`check_rt_batch`) and runs the model. With vary_context=True, `context` picks the sampler's context
    seed (context_seed + context), so training sees a new neighbourhood for each candidate every pass, as
    RT's loop does; samplers are rebuilt when `context` changes (the last one is kept).
    cache_batches > 0 keeps that many recent sampled batches (on the CPU, about 0.2 GB each at 128 contexts of
    1024 cells), so a training step's second pass reuses the first pass's contexts instead of sampling them again.
    """

    def __init__(self, pre_dir, repos: Sequence[str], splits: Sequence[str], *, embedder: str, d_text: int,
                 ctx_size: int, local_ctx_size_list: Sequence[int], bfs_width_list: Sequence[int],
                 prefer_latest_list: Sequence[bool], num_walks: int, walk_length: int, chunk_cap: int,
                 context_seed: int = 0, vary_context: bool = True, device: str = "cuda",
                 timeout_per_item: float = 10.0, mmap_populate: bool = True, cache_batches: int = 0):
        from rt.data import get_tasks

        self.pre_dir, self.ctx_size, self.device, self.chunk_cap = str(pre_dir), ctx_size, device, chunk_cap
        self.context_seed, self.vary_context = context_seed, vary_context
        self.tasks = get_tasks(self.pre_dir, [(f"grepo-{r}", TASK) for r in repos], tuple(splits))
        self.index = {(t.db_name.removeprefix("grepo-"), t.split): k for k, t in enumerate(self.tasks)}
        missing = [(r, s) for r in repos for s in splits if (r, s) not in self.index]
        if missing:
            raise ScorerError(f"RT's preprocessed data has no {TASK} task for {missing}")
        self.kwargs = dict(
            tasks=self.tasks, pre_dir=self.pre_dir, global_rank=0, local_rank=0, world_size=1,
            local_ctx_size_list=list(local_ctx_size_list), bfs_width_list=list(bfs_width_list),
            num_walks=num_walks, walk_length=walk_length, prefer_latest_list=list(prefer_latest_list),
            mask_prob_max=0.0, embedder=embedder, d_text=d_text, shuffle_seed=0, items_per_task=-1, quiet=True,
            ignore_data_errors=False, mmap_populate=mmap_populate, legacy_boolean=False,
            timeout_per_item=timeout_per_item, vector_db_path=None, db_cutoff=None,
        )
        self.d_text = d_text
        self.labels: dict[tuple[str, str], dict[int, bool]] = {}
        self._sampler, self._sampler_seed = None, None
        self.cache_batches, self._cache = int(cache_batches), {}

    def expect(self, issues: Sequence[Issue]) -> None:
        """Remember the export's labels, so every batch is also checked against them."""
        for i in issues:
            known = self.labels.setdefault((i.repo, i.split), {})
            known.update(zip(i.node_idxs.tolist(), i.labels.tolist(), strict=True))

    def _dataset(self, context: int):
        from rt.data.datasets import RustlerDataset

        seed = self.context_seed + (context if self.vary_context else 0)
        if seed != self._sampler_seed:
            self._sampler, self._sampler_seed = RustlerDataset(context_seed=seed, **self.kwargs), seed
        return self._sampler

    def batch(self, repo: str, split: str, node_idxs: np.ndarray, context: int) -> dict:
        """The sampler's processed batch for these rows (padded to a bucket size by repeating the last row)."""
        from rt.data.datasets import process_batch

        n = len(node_idxs)
        padded = np.concatenate([node_idxs, np.repeat(node_idxs[-1:], _bucket(n, self.chunk_cap) - n)])
        ds = self._dataset(context)
        raw = ds.sampler.batch_for_nodes_py([int(x) for x in padded], self.index[(repo, split)], self.ctx_size)
        batch = process_batch(raw, self.d_text)
        known = self.labels.get((repo, split))
        labels = None if known is None else np.array([known[int(x)] for x in padded])
        check_rt_batch(batch, padded, labels)
        return batch

    def __call__(self, model, repo: str, split: str, node_idxs: np.ndarray, context: int) -> torch.Tensor:
        node_idxs = np.asarray(node_idxs, dtype=np.int64)
        key = (repo, split, context if self.vary_context else 0, node_idxs.tobytes())
        batch = self._cache.get(key)
        if batch is None:
            batch = self.batch(repo, split, node_idxs, context)
            if self.cache_batches > 0:
                while len(self._cache) >= self.cache_batches:
                    self._cache.pop(next(iter(self._cache)))   # the oldest
                self._cache[key] = batch
        batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
        _, yhat, _, sorted_is_targets = model(batch, return_embeddings=False)
        logits = (yhat["number"].squeeze(-1) * sorted_is_targets.to(yhat["number"].dtype)).sum(dim=1)
        return logits[: len(node_idxs)].float()
