"""The project's single source of Recall@K and the training losses (task loss + semantic losses).

Two hub files; open them first, they are written to be read top to bottom:

    rule_aware_rt/metrics.py   every Recall@K function     ("which function do I call?" table at the top)
    rule_aware_rt/losses.py    every training loss          (task loss + semantic losses; "the menu" at the top)

The baseline (team decision, Nov 10): fine-tuned RT without rules. No other baseline architecture.

Every config shares the baseline's task loss (BCE); see "WHICH TASK LOSS FOR THE BASELINE?" at the top
of losses.py for why BCE stays and the semantic losses are add-ons. Which loss config goes with which
experiment (notebook 04's VARIANT in brackets):

    fine-tuned RT, no rules  ("plain")  ->  losses.PLAIN_RT        THE BASELINE: no semantic loss
    + semantic loss          ("plain")  ->  losses.RT_NO_RULES     count_semantic_loss only; needs no rules
    + rule tables            ("rules")  ->  losses.PLAIN_RT
    + consistency loss       ("rules")  ->  losses.RT_WITH_RULES   count + rule loss; reads notebook 03's
                                                                   tables via losses.rule_links_by_issue

Training on whole issues (every loss above except plain BCE needs it): rule_aware_rt/issue_training.py,
run by notebook 06. Import it as a module: `from rule_aware_rt import issue_training`.

Where the code comes from:
    * Locally: notebooks add the project root to `sys.path`; scripts can `pip install -e .`.
    * In Colab: notebooks 02, 04 and 06 carry a generated copy of this package in one cell, written by
      `scripts/sync_colab_package.py`. After changing anything here, rerun that script;
      `tests/test_colab_sync.py` fails until the notebooks are in sync.
"""

from rule_aware_rt.losses import (
    PLAIN_RT,
    RT_NO_RULES,
    RT_WITH_RULES,
    TASK_LOSSES,
    LossConfig,
    bce_loss,
    count_semantic_loss,
    listwise_loss,
    rule_links_by_issue,
    rule_links_for_issue,
    rule_semantic_loss,
    semantic_loss,
    semantic_loss_over_issues,
    training_loss,
    training_loss_over_issues,
)
from rule_aware_rt.metrics import (
    batched_recall_at_k,
    ceiling_recall_at_k,
    paired_comparison,
    random_recall_at_k,
    rank_by_score,
    recall_at_k,
    recall_at_k_from_labels,
    recall_at_ks,
    recall_at_ks_from_labels,
)

__all__ = [
    # metrics
    "batched_recall_at_k",
    "ceiling_recall_at_k",
    "paired_comparison",
    "random_recall_at_k",
    "rank_by_score",
    "recall_at_k",
    "recall_at_k_from_labels",
    "recall_at_ks",
    "recall_at_ks_from_labels",
    # losses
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
