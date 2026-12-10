"""LOSSES HUB: every training loss in this project lives here. Every model should import it from this file.

The training objective for one issue is

    loss = task loss (BCE, listwise, or both)  +  count_weight * count loss  +  rule_weight * rule loss
           -------------------------------        ----------------------------------------------------
           supervises WHICH functions changed     semantic losses: add what we know about fixes

and LossConfig (section 1) holds every knob. training_loss / training_loss_over_issues compute it.

What is a semantic loss, in one paragraph?
    For one issue, the model gives each shortlisted function a probability p of being changed by the fix.
    Suppose we flipped a coin for every function with those probabilities. How likely is the resulting
    set of "changed" functions to obey what we know about fixes? The semantic loss is minus the log of
    that probability. Obeying the knowledge costs nothing; confidently breaking it costs a lot.
    (Xu et al., ICML 2018, arXiv 1711.11157, adapted here to soft, uncertain knowledge.)

THE EXPERIMENTS (team decision, Nov 10: our ONLY baseline is fine-tuned RT without rules; no other
baseline architecture is used for task evaluation):

    run                                   notebook 04 VARIANT   loss config      role
    ------------------------------------  --------------------  ---------------  ---------------------------
    fine-tuned RT, no rules               "plain"               PLAIN_RT         THE BASELINE
    + semantic loss, still no rules       "plain"               RT_NO_RULES      ablation: loss without rules
    + rule tables                         "rules"               PLAIN_RT         ablation: tables only
    + rule tables + consistency loss      "rules"               RT_WITH_RULES    full model (with rule attn.)

    All presets share one task loss (BCE), so the rows differ only in what they add about rules.
    Every run reranks the same shortlist and is scored with rule_aware_rt.metrics.
    TF-IDF and zero-shot RT-J still appear in notebooks as reference rows, not as baselines.

WHICH TASK LOSS FOR THE BASELINE? (BCE, and why the semantic losses are add-ons, not replacements)

    * BCE is what the Nov 10 baseline ran (RT's built-in loss_fn="bce" in notebook 04), and it is itself
      a semantic loss: the semantic loss of the constraint "the changed functions are exactly the gold
      set" is the summed BCE (Lemma 4 of Xu et al.; tested in tests/test_losses.py). So swapping BCE for a
      semantic loss does not make sense. A semantic loss without labels, like the count loss, only says
      HOW MANY functions change, never WHICH, so it cannot train the ranking on its own.
    * BCE's real weakness is that it is pointwise: it scores every candidate on its own, while Recall@K
      ranks an issue's candidates against each other. listwise_loss fixes that: a softmax over the issue's
      candidates, minus the log of the probability that lands on a gold function. It is the proposal's
      step loss at step 0, and it matches what Recall@K rewards.
    * A softmax ignores shifts of all logits, so after listwise alone sigmoid(logit) is no probability,
      and the semantic losses (which read sigmoid(logit)) would be meaningless. Hence the three options:
          "bce"           the baseline as run; works with every semantic loss
          "listwise"      ranking only; NO semantic losses allowed (LossConfig rejects the combination)
          "bce+listwise"  ranking-aware and still calibrated; works with every semantic loss
    * Recommendation: keep "bce" for the milestone baseline (it is what ran, and RT's own training loop
      supports nothing else). Once we have our own training step that scores whole issues (needed for any
      loss here except "bce"), compare "bce" against "bce+listwise" on the PLAIN variant by validation
      Recall@10, BEFORE any rule run, and then use the winner for the baseline AND every rule variant.
      The count loss likewise: if RT_NO_RULES beats PLAIN_RT on validation, it becomes part of every row.

THE MENU: which semantic loss can I use in which experiment?

    function / preset          needs AMIE rules?   RT, no rules      RT, with rules
    -------------------------  ------------------  ----------------  ----------------
    count_semantic_loss        NO                  YES, usable now   yes
    rule_semantic_loss         YES                 no                yes
    training_loss(config)      only if the config  config=           config=
                               turns rules on      RT_NO_RULES       RT_WITH_RULES

    * count_semantic_loss  ->  "a fix changes between 1 and 10 of the shortlisted functions".
                               Needs nothing but the model's logits, so it is the one to use in the
                               RT-no-rules scenario.
    * rule_semantic_loss   ->  "if g changes, f changes too", for each rule link of the issue. Needs
                               notebook 03's `rules` and `rule_links` tables, read with
                               rule_links_by_issue (section 4).

Quick start (one training step over a batch of whole issues):

    from rule_aware_rt.losses import (PLAIN_RT, RT_NO_RULES, RT_WITH_RULES, rule_links_by_issue,
                                      training_loss_over_issues)

    # baseline, or RT with no rules (VARIANT "plain"): logits and 0/1 labels per issue
    loss = training_loss_over_issues(logits_per_issue, labels_per_issue, PLAIN_RT)      # or RT_NO_RULES

    # RT with rules (VARIANT "rules"): read the export's rule tables once, then per batch
    links = rule_links_by_issue(db["rule_links"], db["rules"], db["candidates"], RT_WITH_RULES)
    loss = training_loss_over_issues(logits_per_issue, labels_per_issue, RT_WITH_RULES, [links[i] for i in issue_ids])

    # adjust any knob without touching this file
    cfg = RT_WITH_RULES.replace(task_loss="bce+listwise", rule_weight=0.05, rule_exclude_templates=())

    `logits_per_issue[k]` and `labels_per_issue[k]` must list issue k's candidates in candidate_id order,
    the order rule_links_by_issue uses. semantic_loss_over_issues gives the semantic part alone, to add to
    a task loss computed elsewhere.

Ground rules:
    * Do not copy these losses into notebooks; import them. Add new losses here, with tests in tests/.
    * After editing this file, run `python scripts/sync_colab_package.py` so the Colab notebooks get the
      new copy (pytest fails until you do).
    * The design reasoning and open questions are in notes/semantic_loss_design.md.
"""

# =====================================================================================================
# 0. HOW THE AMIE RULES FLOW INTO THE RULE LOSS (live since PR #3, notebook 03)
# =====================================================================================================
#
#   STEP 1  AMIE mines rules from TRAINING fixes only                        (notebook 03, Abraham)
#           Every rule has the shape  changed(i, g) AND link(f, g)  =>  changed(i, f):
#           "if the fix changes g, and f is linked to g, it also changes f".
#           Exported now: the 5 pooled one-link rules with confidence >= 0.1:
#               overrides^-1 0.44   overrides 0.40   calls 0.26   calls^-1 0.16   sameClass 0.11
#
#   STEP 2  Each rule is grounded per issue, on the graph as of the issue's commit, without labels.
#           Notebook 03 writes two tables into every RelBench export:
#
#             db/rules.parquet       rule_id | template | shape | description | support | std_confidence | ...
#             db/rule_links.parquet  issue_id | function_id (f) | other_function_id (g) | rule_id | confidence | time
#
#           Both f and g are in that issue's shortlist (`candidates` table), and the ids are the export's
#           function ids, the same ones `candidates.function_id` uses.
#
#   STEP 3  Glue (section 4 of this file): one issue's rows become three tensors
#               src = position of g in the issue's candidates   (the function that changed)
#               dst = position of f                             (the function the rule predicts)
#               confidence = the rule's confidence
#           with the filters from the config (template exclusions, minimum confidence).
#
#   STEP 4  Training adds  semantic_loss_over_issues(logits_per_issue, RT_WITH_RULES, links_per_issue).
#
# What the rule loss assumes (all true of notebook 03's export today):
#   * Only one-step rules "g changed => f changed". Rules with two changed functions in the condition
#     are not supported. Two-relation rules (chains, parallel relations) are fine as long as notebook 03
#     grounds them into (f, g) rows, which it already does.
#   * No leakage: grounded on facts dated at or before the issue, mined from training fixes only
#     (notebook 03 asserts both).
#
# Open question from notes/amie_rules.md, answered here for the loss (team to confirm):
#   sameClass is 80-90% of all links (365-994 links per issue) at confidence 0.11. With the per-link
#   mean it would drown out the 0.4-confidence rules, and it turns every class into one large group of
#   linked functions, which pushes "exact" mode onto its fallback. RT already sees class membership
#   through functions.class_id. So RT_WITH_RULES skips sameClass; flip it back with
#   RT_WITH_RULES.replace(rule_exclude_templates=()).
#
# FOR BOTH LOSSES (with or without rules):
#   * Whole issues per batch. Both losses look at all of an issue's candidates together, so they must
#     be scored in the same forward pass. RT's own training loop (rt.train.main, notebook 04) samples
#     rows independently and uses its own loss, so these losses need a training step that batches by
#     issue. Until it exists, notebook 04 can run the PLAIN_RT rows of the experiment table only.
#   * Which logits. RT on `candidate-changed`: its logits as they are. The next-function step model
#     (proposal eq. 4): s0(a) - s0(STOP). A softmax only cares about score differences, so raw s0(a)
#     has no fixed meaning as a probability; anchoring on STOP fixes that.
#
# =====================================================================================================

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.sparse.csgraph import connected_components

__all__ = [
    "PLAIN_RT",
    "RT_NO_RULES",
    "RT_WITH_RULES",
    "TASK_LOSSES",
    "LossConfig",
    "bce_loss",
    "count_semantic_loss",
    "listwise_loss",
    "rule_links_by_issue",
    "rule_links_for_issue",
    "rule_semantic_loss",
    "semantic_loss",
    "semantic_loss_over_issues",
    "training_loss",
    "training_loss_over_issues",
]

TASK_LOSSES = ("bce", "listwise", "bce+listwise")
MODES = ("exact", "factorized", "linear")
REDUCTIONS = ("mean", "sum")

RuleLinks = tuple  # (src, dst, confidence) tensors for one issue: see sections 0 and 4


# =====================================================================================================
# 1. THE KNOBS: one config, three presets, one call
# =====================================================================================================

@dataclass(frozen=True)
class LossConfig:
    """Every adjustable setting of the training loss, in one place.

    A weight of 0 switches that semantic loss off. Weights are starting points inside the range the
    semantic-loss paper tuned (0.005 to 0.5); tune them on VALIDATION, never on test.
    """

    # --- Task loss: supervises WHICH functions changed (section 1b; see the docstring at the top) ---
    task_loss: str = "bce"            # "bce" | "listwise" | "bce+listwise"
    bce_pos_weight: float | None = None  # weight on positives in BCE (about 1 in 20 candidates is positive)

    # --- Count loss: works WITHOUT rules ("a fix changes between min_changed and max_changed functions") ---
    count_weight: float = 0.0
    min_changed: int = 1
    max_changed: int | None = 10      # None = no upper limit
    count_confidence: float = 0.87    # share of training issues that obey [1, 10] (151 issues, twine + attrs;
    #                                   re-measure on all repos). Breaking the constraint costs at most
    #                                   -log(1 - count_confidence), because some real fixes do break it.

    # --- Rule loss: NEEDS notebook 03's rules / rule_links tables (sections 0 and 4) ---
    rule_weight: float = 0.0
    rule_mode: str = "exact"          # "exact" | "factorized" | "linear" (proposal eq. 5): the ablation
    max_exact_vars: int = 14
    rule_min_confidence: float = 0.0  # drop rule links below this confidence (the export keeps >= 0.1)
    rule_exclude_templates: tuple[str, ...] = ()  # drop whole templates, e.g. ("sameClass",)

    def __post_init__(self):
        if self.task_loss not in TASK_LOSSES:
            raise ValueError(f"task_loss must be one of {TASK_LOSSES}, got {self.task_loss!r}")
        if self.count_weight < 0 or self.rule_weight < 0:
            raise ValueError("weights must be >= 0")
        if "bce" not in self.task_loss and (self.count_weight > 0 or self.rule_weight > 0):
            raise ValueError("semantic losses read sigmoid(logit) as a probability, which only a bce term "
                             "calibrates: use task_loss='bce' or 'bce+listwise' with count_weight / rule_weight > 0")
        if self.rule_mode not in MODES:
            raise ValueError(f"rule_mode must be one of {MODES}, got {self.rule_mode!r}")
        if isinstance(self.rule_exclude_templates, str):
            raise ValueError("rule_exclude_templates must be a tuple of names, e.g. ('sameClass',)")

    @property
    def uses_rules(self) -> bool:
        """True if this config needs rule links. False configs are usable in the RT-no-rules scenario."""
        return self.rule_weight > 0

    def replace(self, **changes) -> LossConfig:
        """A copy with some settings changed, e.g. RT_WITH_RULES.replace(rule_weight=0.05)."""
        return dataclasses.replace(self, **changes)


# The experiment settings (see the table at the top). All use task_loss="bce", the baseline's loss as run.
# Change a preset only with the team; for one run, use .replace().
PLAIN_RT = LossConfig()                      # BCE only, no semantic loss: THE BASELINE (and "+ rule tables")
RT_NO_RULES = LossConfig(count_weight=0.1)   # USABLE NOW: needs no rules
RT_WITH_RULES = LossConfig(                  # needs notebook 03's rule tables
    count_weight=0.1,
    rule_weight=0.1,
    rule_exclude_templates=("sameClass",),           # see "Open question" in section 0
)


def training_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    config: LossConfig,
    rule_links: RuleLinks | None = None,
) -> torch.Tensor:
    """The full training loss for ONE issue: task loss + the semantic losses the config switches on.

    logits:     [n] one logit per shortlisted function of this issue.
    labels:     [n] 1 where the fix changed that function (the `changed` column of candidate-changed).
    config:     PLAIN_RT, RT_NO_RULES, RT_WITH_RULES, or your own.
    rule_links: (src, dst, confidence) for this issue. Required when config.uses_rules, ignored otherwise.
    """
    task = logits.to(torch.float64 if logits.dtype == torch.float64 else torch.float32).sum() * 0.0
    if "bce" in config.task_loss:
        task = task + bce_loss(logits, labels, pos_weight=config.bce_pos_weight)
    if "listwise" in config.task_loss:
        task = task + listwise_loss(logits, labels)
    return task + semantic_loss(logits, config, rule_links)


def training_loss_over_issues(
    logits_per_issue: Sequence[torch.Tensor],
    labels_per_issue: Sequence[torch.Tensor],
    config: LossConfig,
    rule_links_per_issue: Sequence[RuleLinks] | None = None,
) -> torch.Tensor:
    """Mean of `training_loss` over the issues in a batch: what to call .backward() on."""
    if not logits_per_issue:
        raise ValueError("no issues in the batch")
    if not config.uses_rules:
        rule_links_per_issue = [None] * len(logits_per_issue)
    elif rule_links_per_issue is None:
        raise ValueError("this config needs rule links for every issue; use RT_NO_RULES for the no-rules scenario")
    per_issue = [training_loss(x, y, config, links) for x, y, links
                 in zip(logits_per_issue, labels_per_issue, rule_links_per_issue, strict=True)]
    return torch.stack(per_issue).mean()


def semantic_loss(
    logits: torch.Tensor,
    config: LossConfig,
    rule_links: RuleLinks | None = None,
) -> torch.Tensor:
    """The weighted semantic loss for ONE issue, as switched on by `config`.

        count_weight * count_semantic_loss(...)  +  rule_weight * rule_semantic_loss(...)

    logits:     [n] one logit per shortlisted function of this issue.
    config:     PLAIN_RT, RT_NO_RULES, RT_WITH_RULES, or your own.
    rule_links: (src, dst, confidence) for this issue. Required when config.uses_rules, ignored otherwise.
    """
    if config.uses_rules and rule_links is None:
        raise ValueError("this config has rule_weight > 0, so it needs the issue's rule links (src, dst, confidence). "
                         "For the RT-no-rules scenario use RT_NO_RULES, which needs none.")
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    total = logits.to(dtype).sum() * 0.0  # zero that stays connected to logits, so backward always works

    if config.count_weight > 0:
        total = total + config.count_weight * count_semantic_loss(
            logits, config.min_changed, config.max_changed, config.count_confidence)

    if config.uses_rules:
        src, dst, conf = rule_links
        total = total + config.rule_weight * rule_semantic_loss(
            logits, src, dst, conf, mode=config.rule_mode, max_exact_vars=config.max_exact_vars)

    return total


def semantic_loss_over_issues(
    logits_per_issue: Sequence[torch.Tensor],
    config: LossConfig,
    rule_links_per_issue: Sequence[RuleLinks] | None = None,
) -> torch.Tensor:
    """Mean of `semantic_loss` over the issues in a batch. This is what you add to the task loss.

    logits_per_issue:     one [n_i] tensor per issue (issues have different shortlist sizes).
    rule_links_per_issue: one (src, dst, confidence) per issue, in the same order; only for rule configs.
    """
    if not logits_per_issue:
        raise ValueError("no issues in the batch")
    if not config.uses_rules:
        rule_links_per_issue = [None] * len(logits_per_issue)
    elif rule_links_per_issue is None:
        raise ValueError("this config needs rule links for every issue; use RT_NO_RULES for the no-rules scenario")
    per_issue = [semantic_loss(x, config, links)
                 for x, links in zip(logits_per_issue, rule_links_per_issue, strict=True)]
    return torch.stack(per_issue).mean()


# =====================================================================================================
# 1b. TASK LOSSES: supervise WHICH functions changed (see "WHICH TASK LOSS" at the top)
# =====================================================================================================

def _check_labels(logits: torch.Tensor, labels) -> torch.Tensor:
    labels = torch.as_tensor(labels, device=logits.device)
    if logits.dim() != 1 or labels.shape != logits.shape:
        raise ValueError(f"logits and labels must be 1-D of equal length, got {tuple(logits.shape)} and "
                         f"{tuple(labels.shape)}")
    return labels.to(torch.float64 if logits.dtype == torch.float64 else torch.float32)


def bce_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight: float | None = None) -> torch.Tensor:
    """Binary cross-entropy, averaged over ONE issue's candidates: the baseline's loss.

    Each candidate is a yes/no question on its own. This is the same objective as RT's loss_fn="bce" in
    notebook 04 (RT averages over the candidates in its batch instead of per issue). `pos_weight` > 1
    up-weights the rare changed functions.
    """
    y = _check_labels(logits, labels)
    x = logits.to(y.dtype)
    pw = None if pos_weight is None else torch.tensor(float(pos_weight), dtype=y.dtype, device=x.device)
    return F.binary_cross_entropy_with_logits(x, y, pos_weight=pw)


def listwise_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Listwise loss for ONE issue: -log of the softmax probability that falls on a changed function.

        loss = -log( sum over changed g of exp(s_g) / sum over all candidates c of exp(s_c) )

    The candidates compete with each other, as they do in Recall@K. With one changed function this is
    ordinary cross-entropy over the shortlist; it is also the proposal's step loss (eq. 4) at step 0,
    without STOP. An issue whose shortlist holds no changed function gives 0: nothing to learn from it.
    """
    y = _check_labels(logits, labels).bool()
    x = logits.to(torch.float64 if logits.dtype == torch.float64 else torch.float32)
    if not y.any():
        return x.sum() * 0.0
    return torch.logsumexp(x, dim=0) - torch.logsumexp(x[y], dim=0)


# =====================================================================================================
# 2. COUNT LOSS: NO RULES NEEDED (usable in the RT-no-rules scenario)
# =====================================================================================================
#
# Knowledge used: a fix changes a small number of the shortlisted functions, at least one and rarely
# many. On 151 training issues (twine + attrs) the shortlist held a median of 3 changed functions,
# 98% had at least 1, and 87% had between 1 and 10.
#
# Why it can help a model that scores every function independently (like plain RT): independent yes/no
# scores have no notion of "how many". A model can say 0.4 for 40 functions (expecting 16 changes) or
# 0.01 for every function (expecting none). This loss tells it that whole answers look like 1 to 10
# changes. It needs no labels, so it also gives a training signal on issues we have no labels for.
#
# Honest limit: on labelled training issues the task loss already pins each function's label, so the
# paper's experience says the effect there is small; the gain is largest where labels are missing.

def count_semantic_loss(
    logits: torch.Tensor,
    min_changed: int = 1,
    max_changed: int | None = 10,
    confidence: float = 0.87,
) -> torch.Tensor:
    """Semantic loss of "between min_changed and max_changed of these functions are changed", for ONE issue.

        loss = -log[ (1 - c) + c * P(min_changed <= number changed <= max_changed) ]

    With confidence c = 1 the constraint is hard; c < 1 lets real fixes that break it cost at most
    -log(1 - c). Computed exactly in O(n * max_changed) with a running count distribution (below).
    """
    if int(min_changed) != min_changed or min_changed < 0:
        raise ValueError("min_changed must be a non-negative integer")
    if max_changed is not None and max_changed < min_changed:
        raise ValueError("max_changed must be >= min_changed")
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must lie in [0, 1]")
    if logits.dim() != 1:
        raise ValueError(f"logits must be 1-D (one issue's candidates), got shape {tuple(logits.shape)}")

    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    x = logits.to(dtype)
    zero = x.sum() * 0.0                        # keeps the result connected to logits
    n = x.shape[0]
    hi = n if max_changed is None else min(max_changed, n)

    if min_changed > hi:
        # Not enough functions to ever satisfy the constraint, so P(constraint) = 0.
        return zero - (math.log1p(-confidence) if confidence < 1 else math.inf)

    log_p = F.logsigmoid(x)                     # log P(function i changed)
    log_q = F.logsigmoid(-x)                    # log P(function i unchanged)

    # Running distribution of "how many changed so far", in log space, for counts 0..hi.
    # Counts above hi can never come back into range, so their probability is simply dropped.
    # FLOOR stands in for log(0): a true -inf would turn gradients into NaN.
    FLOOR = -1e30
    log_dist = torch.full((hi + 1,), FLOOR, dtype=dtype, device=x.device)
    log_dist[0] = 0.0                           # before looking at any function, 0 changed with probability 1
    for i in range(n):
        stay = log_dist + log_q[i]                                   # function i unchanged: count stays
        shift = torch.cat([log_dist.new_full((1,), FLOOR), log_dist[:-1]]) + log_p[i]  # changed: count + 1
        log_dist = torch.logaddexp(stay, shift)

    log_sat = torch.logsumexp(log_dist[min_changed:hi + 1], dim=0)  # log P(min <= count <= hi)
    if confidence == 1:
        return zero - log_sat
    # log[(1 - c) + c * P]: the constraint is "switched on" with probability c.
    log_prob = torch.logaddexp(log_sat + math.log(confidence) if confidence > 0 else log_sat.new_tensor(-math.inf),
                               log_sat.new_tensor(math.log1p(-confidence)))
    return zero - log_prob


# =====================================================================================================
# 3. RULE LOSS: NEEDS AMIE RULES (RT-with-rules scenario only)
# =====================================================================================================

def rule_semantic_loss(
    logits: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    confidence: torch.Tensor | None = None,
    *,
    mode: str = "exact",
    max_exact_vars: int = 14,
    reduction: str = "mean",
) -> torch.Tensor:
    """Rule-consistency loss for ONE issue: how badly the model's predictions break the rule links.

    Worked example, one rule a => b with confidence c = 0.8:
        the model says p_a = 0.9 and p_b = 0.1
        chance the rule is broken = p_a * (1 - p_b) = 0.81
        loss = -log(1 - c * 0.81) = 1.04   (with p_b = 0.9 instead, the loss would be 0.07)

    Args:
        logits:     [n] one logit per shortlisted function: "the fix changes this function".
                    Any float dtype (bf16 from RT is fine); computed in float32 (float64 if given float64).
        src, dst:   [L] the rule links, as shortlist positions: link r means
                    "function src[r] changed => function dst[r] changed". Self-links are ignored.
        confidence: [L] each link's rule confidence in [0, 1] (from AMIE). None = every rule is certain.
                    Treated as fixed data: no gradient flows into it.
        mode:       "exact"      all the issue's rules together (the real semantic loss)
                    "factorized" each rule on its own, summed (ignores rules sharing a function)
                    "linear"     proposal eq. (5) as written: sum of c * p_a * (1 - p_b)
        max_exact_vars: "exact" computes groups of linked functions up to this size exactly
                    (2^k combinations); bigger groups fall back to "factorized" for their links.
        reduction:  "mean" divides by the number of links, as proposal eq. (5), so an issue with 1,000
                    links does not drown out one with 3. "sum" does not divide.

    Returns:
        A scalar tensor. 0 when the issue has no links (still connected to `logits`, so backward works).
    """
    # ---- 3a. Check the inputs, so a wrong link table fails loudly instead of training on garbage ----
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if reduction not in REDUCTIONS:
        raise ValueError(f"reduction must be one of {REDUCTIONS}, got {reduction!r}")
    if logits.dim() != 1:
        raise ValueError(f"logits must be 1-D (one issue's candidates), got shape {tuple(logits.shape)}")
    if max_exact_vars < 2:
        raise ValueError("max_exact_vars must be at least 2")

    n = logits.shape[0]
    src = torch.as_tensor(src, dtype=torch.long, device=logits.device).reshape(-1)
    dst = torch.as_tensor(dst, dtype=torch.long, device=logits.device).reshape(-1)
    if src.shape != dst.shape:
        raise ValueError(f"src and dst must have the same length, got {src.numel()} and {dst.numel()}")
    if src.numel() and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= n):
        # Usually means the glue used function ids instead of shortlist positions.
        raise ValueError(f"link indices must lie in [0, {n})")

    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    x = logits.to(dtype)
    if confidence is None:
        conf = torch.ones(src.shape, dtype=dtype, device=x.device)
    else:
        conf = torch.as_tensor(confidence, device=x.device).to(dtype).detach().reshape(-1)
        if conf.shape != src.shape:
            raise ValueError(f"confidence must have one entry per link ({src.numel()}), got {conf.numel()}")
        if conf.numel() and (conf.min() < 0 or conf.max() > 1):
            raise ValueError("confidence must lie in [0, 1]")

    # ---- 3b. Drop self-links ("a changed => a changed" is always true) ----
    keep = src != dst
    src, dst, conf = src[keep], dst[keep], conf[keep]
    n_links = src.numel()
    if n_links == 0:
        return x.sum() * 0.0

    # ---- 3c. Work in log space so nothing underflows when probabilities get close to 0 or 1 ----
    log_p = F.logsigmoid(x)        # log p        (p = probability the function is changed)
    log_q = F.logsigmoid(-x)       # log (1 - p)
    log_keep = torch.log1p(-conf)  # log (1 - c): how much a world that breaks the rule still counts.
    #                                c = 1 gives -inf, i.e. breaking a certain rule is impossible.

    # ---- 3d. Score the links in the chosen mode ----
    if mode == "linear":
        total = (conf * torch.exp(log_p[src] + log_q[dst])).sum()
    elif mode == "factorized":
        total = -_per_link_log_sat(log_p, log_q, log_keep, src, dst).sum()
    else:
        total = _exact(log_p, log_q, log_keep, src, dst, n, max_exact_vars)

    return total / n_links if reduction == "mean" else total


# =====================================================================================================
# 4. GLUE: notebook 03's rule tables -> (src, dst, confidence) per issue
# =====================================================================================================
#
# A rule_links row (issue_id, function_id = f, other_function_id = g, rule_id, confidence) means
# "if the fix changes g, it also changes f". For the loss that is the link  src = g  ->  dst = f,
# with both written as positions in the issue's candidate list (the order of the logits).

def rule_links_for_issue(
    rule_links: pd.DataFrame,
    rules: pd.DataFrame,
    issue_id: int,
    candidate_function_ids: Sequence[int],
    config: LossConfig,
) -> RuleLinks:
    """One issue's rule links as (src, dst, confidence) tensors, in the order of `candidate_function_ids`.

    rule_links:             db/rule_links.parquet of a RelBench export (notebook 03).
    rules:                  db/rules.parquet of the same export (for template names).
    candidate_function_ids: the issue's shortlisted function ids, IN THE SAME ORDER AS THE LOGITS.
    config:                 its rule_min_confidence and rule_exclude_templates filter the links.

    Links whose functions are not in `candidate_function_ids` are dropped (for example when a batch
    holds only part of a shortlist). Self-links never occur in the export.
    """
    cand = np.asarray(candidate_function_ids, dtype=np.int64)
    if len(np.unique(cand)) != len(cand):
        raise ValueError("candidate_function_ids contains duplicates")
    pos = pd.Series(np.arange(len(cand)), index=cand)

    rows = rule_links[rule_links.issue_id == issue_id]
    rows = _filter_rule_links(rows, rules, config)
    f = rows.function_id.to_numpy(dtype=np.int64)          # predicted function
    g = rows.other_function_id.to_numpy(dtype=np.int64)    # changed function
    inside = np.isin(f, cand) & np.isin(g, cand)
    src = torch.tensor(pos.loc[g[inside]].to_numpy(), dtype=torch.long)
    dst = torch.tensor(pos.loc[f[inside]].to_numpy(), dtype=torch.long)
    conf = torch.tensor(rows.confidence.to_numpy(dtype=np.float64)[inside], dtype=torch.float32)
    return src, dst, conf


def rule_links_by_issue(
    rule_links: pd.DataFrame,
    rules: pd.DataFrame,
    candidates: pd.DataFrame,
    config: LossConfig,
) -> dict[int, RuleLinks]:
    """`rule_links_for_issue` for every issue of an export at once: {issue_id: (src, dst, confidence)}.

    candidates: db/candidates.parquet (notebook 01). Each issue's candidates are taken in candidate_id
    order, so the logits for issue i must follow that same order. Issues with no links get empty tensors.
    """
    filtered = _filter_rule_links(rule_links, rules, config)
    by_issue = dict(tuple(filtered.groupby("issue_id", sort=False)))
    empty = filtered.iloc[0:0]
    out = {}
    for issue_id, grp in candidates.sort_values("candidate_id").groupby("issue_id", sort=True):
        out[int(issue_id)] = rule_links_for_issue(by_issue.get(issue_id, empty), rules, issue_id,
                                                  grp.function_id.to_numpy(dtype=np.int64),
                                                  config.replace(rule_min_confidence=0.0, rule_exclude_templates=()))
    return out


# The relations notebook 03 mines rules from. A template is these names joined by " & " or " . ", each
# optionally ending in "^-1". Used to tell a misspelt template from one an experiment view already removed.
RULE_RELATIONS = frozenset({"calls", "overrides", "sameClass", "sameFile", "cochange", "cochangeOften", "usesClass"})


def _template_relations(template: str) -> set[str]:
    parts = template.replace(" . ", " & ").split(" & ")
    return {p.strip().removesuffix("^-1") for p in parts}


def _filter_rule_links(rule_links: pd.DataFrame, rules: pd.DataFrame, config: LossConfig) -> pd.DataFrame:
    """Apply the config's template exclusions and minimum confidence.

    Excluding a template the rules table does not hold is allowed when it is a well-formed template: an
    experiment view (runs.apply_view, e.g. rule_min_conf 0.11) may already have removed it. A name built from
    unknown relations (a typo such as "sameclass") still raises.
    """
    known = set(rules.template)
    vocabulary = RULE_RELATIONS.union(*(_template_relations(t) for t in known))
    unknown = {t for t in set(config.rule_exclude_templates) - known if not _template_relations(t) <= vocabulary}
    if unknown:
        raise ValueError(f"unknown rule templates {sorted(unknown)}; the rules table has {sorted(known)}")
    rows = rule_links[rule_links.confidence >= config.rule_min_confidence]
    if config.rule_exclude_templates:
        dropped = rules.rule_id[rules.template.isin(config.rule_exclude_templates)]
        rows = rows[~rows.rule_id.isin(dropped)]
    return rows


# =====================================================================================================
# 5. INTERNALS OF THE RULE LOSS
# =====================================================================================================
#
# One rule at a time (mode="factorized", and the fallback for very large groups).
# For a single soft rule a => b with confidence c, the possible worlds for the pair (a, b) are:
#
#     a unchanged                    probability (1 - p_a)               rule holds
#     a changed,   b changed         probability p_a * p_b               rule holds
#     a changed,   b unchanged       probability p_a * (1 - p_b)         rule BROKEN: counts with weight (1 - c)
#
# So P(rule holds) = (1 - p_a) + p_a * p_b + (1 - c) * p_a * (1 - p_b) = 1 - c * p_a * (1 - p_b).
# "Weight (1 - c)" comes from treating the rule as switched on with probability c: when it is off,
# breaking it is fine. That is what turns AMIE's confidence into a soft constraint, and it caps the
# loss of one sure violation at -log(1 - c), so one wrong rule cannot dominate training.

def _per_link_log_sat(log_p, log_q, log_keep, src, dst):
    """log P(rule holds) for each link, computed as a log-sum-exp of the three worlds above."""
    terms = torch.stack([
        log_q[src],                          # a unchanged
        log_p[src] + log_p[dst],             # a changed, b changed
        log_keep + log_p[src] + log_q[dst],  # a changed, b unchanged, weighted by (1 - c)
    ])
    return torch.logsumexp(terms, dim=0)


# All rules together, exactly (mode="exact").
#
# Why not just add up the per-rule terms? Because rules share functions. In a chain a => b => c,
# function b appears in both rules, and the sum is not the probability that BOTH rules hold.
#
# The exact answer sums over every combination ("world") of changed / unchanged functions. That is
# 2^n combinations for n functions, far too many for a 150-function shortlist. But rules only interact
# through shared functions, so we:
#   1. split the link graph into connected groups (groups never share a function, so their losses
#      simply add up; this is exact, not an approximation);
#   2. enumerate all 2^k worlds of each group of k <= max_exact_vars functions;
#   3. fall back to one-rule-at-a-time for groups that are bigger than that.
#
# On real shortlists with a stand-in co-change rule, most groups had 5 or 6 functions, but dense
# co-change clusters reached 68 (those use the fallback). Re-measure once the AMIE rules exist; see
# notes/semantic_loss_design.md.

_WORLDS: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}


def _worlds(k: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Every combination of k yes/no values, as a [2^k, k] tensor of 0/1 (cached per size)."""
    key = (k, dtype, device)
    if key not in _WORLDS:
        codes = torch.arange(2 ** k, device=device)
        _WORLDS[key] = ((codes[:, None] >> torch.arange(k, device=device)) & 1).to(dtype)  # binary digits
    return _WORLDS[key]


def _exact(log_p, log_q, log_keep, src, dst, n, max_exact_vars):
    """Sum over linked groups of -log P(all the group's rules hold)."""
    # Find the connected groups of the link graph (on CPU; the links are data, not learned).
    s, d = src.cpu().numpy(), dst.cpu().numpy()
    adj = sp.coo_matrix((np.ones(len(s)), (s, d)), shape=(n, n))
    _, comp_of_node = connected_components(adj, directed=False)
    comp_of_link = comp_of_node[s]

    total = log_p.new_zeros(())
    fallback = []  # links in groups too big to enumerate
    for comp in np.unique(comp_of_link):
        links = np.flatnonzero(comp_of_link == comp)                 # this group's links
        nodes = np.unique(np.concatenate([s[links], d[links]]))      # this group's functions
        if len(nodes) > max_exact_vars:
            fallback.append(links)
            continue

        # Renumber the group's functions 0..k-1 so they index the columns of `worlds`.
        local = {int(v): i for i, v in enumerate(nodes)}
        dev = log_p.device
        nodes_t = torch.as_tensor(nodes, device=dev)
        links_t = torch.as_tensor(links, device=dev)
        a = torch.as_tensor([local[int(v)] for v in s[links]], device=dev)
        b = torch.as_tensor([local[int(v)] for v in d[links]], device=dev)

        worlds = _worlds(len(nodes), log_p.dtype, dev)                    # [W, k] every combination
        log_w = worlds @ log_p[nodes_t] + (1 - worlds) @ log_q[nodes_t]  # [W] log P(world) under the model
        violated = (worlds[:, a] == 1) & (worlds[:, b] == 0)             # [W, links] which rules each world breaks
        lk = log_keep[links_t].expand_as(violated)
        # Each broken rule multiplies the world's weight by (1 - c). torch.where, not multiplication,
        # because log(1 - c) is -inf for c = 1 and -inf * 0 would give NaN.
        log_w = log_w + torch.where(violated, lk, torch.zeros_like(lk)).sum(dim=1)
        total = total - torch.logsumexp(log_w, dim=0)                    # -log P(group's rules hold)

    if fallback:
        links_t = torch.as_tensor(np.concatenate(fallback), device=log_p.device)
        total = total - _per_link_log_sat(log_p, log_q, log_keep[links_t], src[links_t], dst[links_t]).sum()
    return total
