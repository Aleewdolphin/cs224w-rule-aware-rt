# Rule-consistency loss: adapting semantic loss (Xu et al., 2018) to issue localization

Owen, Nov 9; updated Nov 10 for PRs #1-#4 (AMIE rule tables, notebook 04) and the baseline decision.
Code: `rule_aware_rt/losses.py`, tests: `tests/test_losses.py`.

## Status

**Baseline (team decision, Nov 10): fine-tuned RT without rules** (notebook 04, `VARIANT = "plain"`, loss config `PLAIN_RT`).
No other baseline architecture is trained for task evaluation; GATv2 is dropped, and TF-IDF and zero-shot RT-J are reference rows only.

| run | notebook 04 `VARIANT` | loss config | role |
|---|---|---|---|
| fine-tuned RT, no rules | `"plain"` | `PLAIN_RT` | the baseline |
| + semantic loss, still no rules | `"plain"` | `RT_NO_RULES` | what the loss adds without rules |
| + rule tables | `"rules"` | `PLAIN_RT` | rule tables only |
| + rule tables + consistency loss (+ rule attention) | `"rules"` | `RT_WITH_RULES` | full model |

Two semantic losses live in `rule_aware_rt/losses.py`:

* `count_semantic_loss` needs no rules: "a fix changes between 1 and 10 shortlisted functions", soft with confidence 0.87 (the share of 151 training issues on twine and attrs that obey it; re-measure on all repos). It is the semantic loss usable in the RT-no-rules setting (`RT_NO_RULES`), and comparing it with the baseline separates the effect of the semantic loss from the effect of the rules.
* `rule_semantic_loss` reads notebook 03's rule tables (`RT_WITH_RULES`), through `rule_links_by_issue`.

Starting weights are 0.1 for each, inside the paper's tuned range (0.005 to 0.5); tune on validation.
The rows that use a semantic loss need a training step that scores all of an issue's candidates together; RT's own loop (`rt.train.main`, notebook 04) samples rows independently and has its own fixed loss, so today notebook 04 can run the two `PLAIN_RT` rows only.

## Task loss: is BCE the right loss for the baseline?

The Nov 10 runs (plain and with rule tables) trained with RT's built-in `loss_fn="bce"`: one yes/no question per candidate, averaged.
Short answer: **keep BCE for the baseline; the semantic losses are add-ons, not replacements; the upgrade worth testing is a listwise term.**

* **BCE already is a semantic loss.**
  The semantic loss of the constraint "the changed functions are exactly the gold set" is the summed cross-entropy (Lemma 4 of Xu et al.; checked in `tests/test_losses.py`).
  A semantic loss without labels, like the count loss, says how many functions change, never which, so it cannot replace BCE.
* **BCE's real weakness is that it is pointwise.**
  Recall@K ranks an issue's candidates against each other, but BCE never compares them.
  The Nov 10 results fit this: RT ties TF-IDF on Recall@10 overall (difference −0.024, 95% CI [−0.075, +0.025]) and trails it on one-function issues, where TF-IDF already puts the one changed function first.
  `listwise_loss` (softmax over the issue's candidates, the proposal's step loss at step 0) trains exactly the comparison Recall@K scores.
* **Listwise alone breaks the semantic losses.**
  A softmax ignores shifts of all logits, so after listwise-only training sigmoid(logit) is not a probability, and the semantic losses read it as one.
  `LossConfig` therefore allows `"bce"`, `"listwise"` (no semantic losses) or `"bce+listwise"`, and rejects semantic losses without a BCE term.
* **Fairness.**
  Every preset (`PLAIN_RT`, `RT_NO_RULES`, `RT_WITH_RULES`) uses the same task loss, so the experiment rows differ only in what they add about rules.
  Whatever we pick must be picked once, on the plain variant and validation Recall@10, before any rule run, and then used for the baseline and every rule variant.
  The same goes for the count loss: if `RT_NO_RULES` beats `PLAIN_RT` on validation, it joins every row.
* **Order of work.**
  1. Milestone: the BCE baseline as run (R@10 0.442).
  2. A training step that scores whole issues (needed by every loss here except plain BCE, which RT's own loop already runs).
  3. On the plain variant: `"bce"` vs `"bce+listwise"`, then with and without the count loss; pick on validation.
  4. Rule variants with the chosen task loss.
* **Also worth fixing regardless of the loss:** checkpoints are selected on validation AUROC; select on validation Recall@10, the metric we report.

## How the rule tables feed the rule loss (live since PR #3)

1. Notebook 03 mines rules with AMIE from training fixes only, all of the shape `changed(i,g) ∧ link(f,g) ⇒ changed(i,f)`. The export holds the 5 pooled one-link rules with confidence ≥ 0.1: `overrides^-1` 0.44, `overrides` 0.40, `calls` 0.26, `calls^-1` 0.16, `sameClass` 0.11.
2. It grounds them per issue on facts dated at or before the issue and writes `db/rules.parquet` and `db/rule_links.parquet` (`issue_id`, `function_id` = f, `other_function_id` = g, `rule_id`, `confidence`, `time`), both functions in the issue's shortlist.
3. `rule_links_by_issue(rule_links, rules, candidates, config)` turns them into per-issue `(src = g, dst = f, confidence)` tensors in `candidate_id` order, with the config's filters (`rule_min_confidence`, `rule_exclude_templates`).
4. Training adds `semantic_loss_over_issues(logits_per_issue, RT_WITH_RULES, links_per_issue)` to the task loss.

The glue is tested on tables with the export's exact columns and dtypes.
It has not yet been run on a real export from notebook 03, which needs Java and the AMIE jar; that check is still to do.
At dynaconf's size (about 150,000 links) it takes 0.05 s for all issues, and loss plus backward takes about 140 ms per batch of 32 issues on a laptop CPU.

**Answer to open question 1 in `notes/amie_rules.md` (link density), for the consistency loss.**
`sameClass` is 80 to 90% of all links, at confidence 0.11.
Under the per-link mean it would drown out the 0.4-confidence rules: a sure violation of a `sameClass` link costs at most −log(0.89) = 0.12, against 0.58 for `overrides^-1`, yet it would make up most of the denominator.
It also links every pair in a class, so classes become large groups that the exact computation hands to its per-link fallback.
RT already sees class membership through `functions.class_id`.
So `RT_WITH_RULES` skips `sameClass` (`rule_exclude_templates=("sameClass",)`); `RT_WITH_RULES.replace(rule_exclude_templates=())` keeps it, which makes a cheap ablation.
The export does not need to change for the loss; whether rule attention should see `sameClass` is Annie's call.

## What the paper gives us

Semantic loss turns a Boolean constraint α over the network's outputs into a loss: minus the log probability that a world sampled from independent Bernoulli(p) outputs satisfies α.

$$L_s(\alpha, p) = -\log \sum_{x \models \alpha} \prod_{i: x_i = 1} p_i \prod_{i: x_i = 0} (1 - p_i)$$

It is the only loss satisfying a set of axioms, and the useful consequences for us are these.
A satisfied deterministic output costs nothing (Proposition 3).
A single literal reduces to cross-entropy (Axiom 3).
It depends on what the constraint means, not how it is written (Proposition 2), unlike fuzzy-logic penalties.
Constraints on disjoint variables add up (Axiom 6), which is what makes our component decomposition exact.
In the paper it helps most in two places: semi-supervised learning, and structured outputs where the per-output loss alone rarely yields a valid object.
With full supervision and a simple constraint it does almost nothing, because the model fits the labels and the constraint is already satisfied.

## Our constraint

For one issue, the shortlist has n functions and the model gives each a probability p_a that the fix changes it.
Each mined rule r yields links (a, b) inside the shortlist meaning "a changed ⇒ b changed", with AMIE confidence c_r.
The constraint is the conjunction of all these implications.

## Adaptations

### 1. Mined rules are soft, so confidence goes inside the log

The paper assumes hard constraints.
AMIE rules hold with confidence well below 1, and a hard constraint would push against the labels with an unbounded loss whenever the ground truth breaks a rule.
Proposal eq. (5) multiplies each term by c_r outside the loss, which keeps the penalty but loses the probabilistic meaning.

Instead, each rule gets a latent switch that is on with probability c_r, and the constraint is "every switched-on rule holds".
Summing the switches out gives

$$P(\alpha) = \sum_x P_p(x) \prod_{r \text{ violated by } x} (1 - c_r)$$

which is still a semantic loss (a weighted model count) over the outputs.
For a single rule it is −log(1 − c·p_a·(1 − p_b)).
With c = 1 it is the paper's hard constraint, c = 0 removes the rule, and a sure violation costs at most −log(1 − c), so a wrong rule cannot dominate training.
Two rules on the same pair act as two independent switches, so their support adds up naturally.

### 2. Rules share functions, so the conjunction is not a sum

The proposal sums one term per link.
That is exact only when links touch disjoint functions; on a chain a ⇒ b ⇒ c, function b appears in both terms and the sum is not the semantic loss of the conjunction.
The tests show the two differ.

The implementation splits the rule-link graph into connected components (exact, by additive independence).
A component with at most `max_exact_vars` functions (default 14) is computed exactly by enumerating its 2^k worlds in one batched tensor operation.
Larger components fall back to the per-link product, which is the semantic loss of each rule on its own.
The paper compiles constraints to circuits (SDDs) instead; enumeration is simpler, needs no extra dependency, and is checked against a brute-force implementation of Definition 1 in the tests.

### 3. The loss needs Bernoulli marginals, and a softmax does not give them

Semantic loss reads each output as the probability of an independent binary event.
RT's `candidate-changed` head gives exactly that: pass its logits.
The step model of proposal eq. (4) does not: a softmax over candidates plus STOP is a single categorical draw, and it is shift-invariant, so σ(s₀(a)) as written in eq. (5) has no fixed meaning (adding a constant to every score changes it without changing the model).
The fix is to anchor on STOP and pass s₀(a) − s₀(STOP), the log-odds of picking a over stopping at the first step.

### 4. Normalization

With `reduction="mean"` the loss is divided by the number of links |L|, as in eq. (5), so λ means the same thing on issues with 3 links and with 1,000.
A batch loss is the mean over issues.

### 5. The original penalty is kept as an ablation

`mode="linear"` computes eq. (5) as written: Σ c·p_a·(1 − p_b), the expected number of violated rules (the Hu et al. 2016 style).
It is the first-order expansion of the factorized semantic loss and never exceeds it.
The semantic loss keeps growing as a violation becomes certain, whereas the linear penalty's gradient flattens there.
Comparing `linear`, `factorized` and `exact` is a cheap ablation that maps directly onto the paper's claim.

## What we found on real shortlists (before AMIE)

Before notebook 03 existed I used the proposal's example rule as a stand-in: functions co-changed in 3 or more past commits change together (both directions).
AMIE later found this rule weak (`cochangeOften` 0.068 pooled), and it is not in the export.

| repo | links per issue (median) | component size (median / p95 / max) | linked functions in exact components |
|---|---|---|---|
| twine | 1,096 | 6 / 57 / 68 | 35% |
| attrs | 382 | 5 / 24 / 35 | 59% |

Loss plus backward takes under 1 ms per issue (median) on a laptop CPU.
Raising the cap from 14 to 18 adds only about 2 points of exact coverage and costs several times more, because the large components are near-cliques of co-changed functions.
So on dense rule graphs most of the loss currently comes from the per-link fallback.

## Open decisions and blind spots

1. **Dense components.**
   The AMIE export's dense template is `sameClass`, which `RT_WITH_RULES` now skips (see "How the rule tables feed the rule loss").
   Still to measure on a real export: group sizes of the remaining `calls` / `overrides` links, and the share that falls back from exact.
   If large groups remain, the options are pruning links (top-m by confidence per function), compiling with an SDD as the paper does (PySDD), or accepting the per-link fallback.
2. **Circularity.**
   Rules are mined from the training fixes, and the loss is then applied to those same training issues.
   A rule's confidence partly comes from the very issue it is penalizing, so the loss can end up restating the labels instead of adding knowledge.
   Mining rules on one half of the training issues and applying the loss on the other (or leaving each issue out of its own rule counts) would avoid this.
   Notebook 03's self-support filter (dropping co-change facts created by an issue's own fix) removes the worst case, but each training issue still counts towards the confidence of the rules applied to it.
3. **Where the loss can actually help.**
   The paper's gains come from unlabeled data and hard structured outputs.
   On labelled training issues with soft rules, expect a small effect.
   A larger effect may come from applying it to issues without labels: training issues whose fix touches only new functions (currently dropped), or the unseen-repository issues' inputs at training time.
   The second is transductive, so it must be reported as such.
4. **Conflicts with labels.**
   When the gold set breaks a rule (a changed, b did not), the loss pulls against cross-entropy.
   Soft confidences bound this, and λ should stay small; the paper's tuned weights range from 0.005 to 0.5.
   It is worth measuring how often training gold sets violate each rule before tuning λ.
5. **Shortlist truncation.**
   A link whose partner b is outside the shortlist is dropped, so the loss cannot pull a missed function in.
   The shortlist covers only 47 to 66% of changed functions on the larger repositories, which caps this as well.
6. **Later steps.**
   The proposal applies the loss only at the first step.
   It extends to later steps by clamping picked functions to p = 1 (a large logit), which turns "a picked ⇒ b changed" into plain cross-entropy on b (Axiom 3).
7. **Evaluation.**
   The paper's "constraint accuracy" corresponds to our planned rule-violation analysis: the share of top-10 lists that break a rule.
   Reporting it next to Recall@K shows whether the loss changes behaviour even when recall moves little.
