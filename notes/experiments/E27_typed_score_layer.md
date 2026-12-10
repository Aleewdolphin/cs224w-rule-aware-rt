# E27: one learned weight per link type, applied after RT (laptop, validation only)

**Question (sheet row E27).** After RT has scored an issue's shortlist, add to each candidate's score a learned
weight times the mean RT score of its linked candidates. Does giving each link type (calls, same container,
co-change) its own weight beat one weight shared by all links? Do real links beat shuffled links?

**Gate.** The row says to run E27 only if E26 passes. E26 did not pass: it stopped at 0.377 against 0.407 for
RT (branch `exp/e26-score-layer`). E27 was run anyway, as the row defines it, to close the row.

**Answer: no.** Three weights give 0.3938 R@10. One shared weight gives 0.4194 under the same protocol. The
difference is -0.026, with a 95% interval of -0.062 to +0.005. Three weights also lose to RT alone (-0.014) and
to the same three weights on shuffled links (-0.016). The calls and co-change weights change sign between fits.
Both of the row's stop rules fire: there is no gain over one weight, and a weight flips sign. The test split was
not read.

## Method, with the CS224W term for each part (`rule_aware_rt/typed_score_layer.py`)
- **Graph.** One PyG `Data` per validation issue. The nodes are the issue's shortlisted candidates. Typed edges
  join candidates of the same shortlist, which makes it a multi-relational graph.
- **Layer.** Let b be RT's score, z-scored within the issue. The layer computes
  `final(f) = b(f) + sum_r w_r * mean_{g->f of type r} b(g)`, and a candidate with no neighbour of type r gets 0
  (the issue mean) for that term.
  - This is **one layer of relational message passing (R-GCN, L9)**: mean aggregation per relation
    (`torch_geometric.utils.scatter(reduce="mean")`), with a scalar weight per relation in place of a weight
    matrix.
  - RT's own score goes through with its weight fixed at 1, which is a **skip connection**. With all w = 0 the
    layer is RT.
- **Loss.** A listwise softmax cross-entropy per issue (`torch_geometric.utils.softmax` over the `Batch`
  vector), plus a temperature, which changes no ranking, and L2 1e-3 on w. Training is full-batch Adam for 300
  steps at learning rate 0.05, deterministic. All of these settings were fixed before the run.
- **Arms.** The same layer with different groupings of edges into relations:

  | Arm | Weights | Relations |
  |---|---|---|
  | shared | 1 | calls, same class, same file and co-change merged into one relation; a neighbour linked twice counts once. This is E26's layer. |
  | typed3 | 3 | calls; same container (same class or same file); co-change. This is the sheet's arm. |
  | typed5 | 5 | calls; same class; same file; co-change; one-link rule links at confidence >= 0.10. This adds the rule links. |
  | `*_shuf` | as the arm | `runs.shuffle_rule_links`: one random permutation of each issue's shortlist relabels every edge type, so the link structure is kept and only which functions it joins is wrong (seed = fold seed). |
- **Links.** These are E33's links. They come from the one-link rule build's `rule_links` at confidence >= 0.01,
  read through `runs.apply_view`. Templates calls/calls^-1, sameClass, sameFile and cochange/cochangeOften are
  the code facts, dated at or before the issue. Two differences from E26's links:
  - "Same container" here is same class OR same file. E26 used the direct container only.
  - The scores are z-scored RT, not raw probabilities.

## Protocol, and why it is leakage-free
- R0's `per_candidate.parquet` holds only validation and test rows. Test rows are dropped when the file is read.
- The weights are fitted by **5-fold cross-fitting over the 104 validation issues**, as in E33. Folds are random
  at the issue level, and the fold seed is 0 to 4. Each issue is scored by weights fitted on the other four folds
  only, so no issue's labels touch its own score.
- Per-issue R@10 is averaged over the 5 fold seeds, then compared with a paired bootstrap
  (`metrics.paired_comparison`: 10,000 resamples over issues). Ties are broken by TF-IDF rank
  (`evaluation.issue_recalls`). Arm `rt` reproduces R0: 0.4073.
- No feature uses labels. Links are dated at or before the issue. The rule build's validation-chosen threshold is
  not used; the 0.10 cut-off was set in advance.
- Weakness: the folds share repositories. The row asked for 2-fold. 5-fold follows E33 so the two can be compared.

## Results (validation R@10, 104 issues; mean over 5 fold seeds)

| Arm | R@10 (sd over seeds) | vs RT [95% CI] | wins/ties/losses |
|---|---|---|---|
| RT alone (R0) | 0.4073 | | |
| shared (1 weight) | 0.4194 (0.001) | +0.012 [-0.007, +0.038] | 5/95/4 |
| typed3 (3 weights) | 0.3938 (0.009) | -0.014 [-0.054, +0.023] | 7/86/11 |
| typed5 (5 weights) | 0.3897 (0.013) | -0.018 [-0.054, +0.014] | 9/82/13 |
| shared, shuffled | 0.4127 (0.012) | +0.005 [-0.008, +0.020] | 10/85/9 |
| typed3, shuffled | 0.4094 (0.014) | +0.002 [-0.020, +0.026] | 13/79/12 |
| typed5, shuffled | 0.4084 (0.017) | +0.001 [-0.020, +0.025] | 13/76/15 |

| Comparison | Difference [95% CI] | wins/ties/losses |
|---|---|---|
| typed3 - shared (**the row's test**) | -0.0256 [-0.0621, +0.0050] | 6/86/12 |
| typed5 - shared | -0.0297 [-0.0665, +0.0013] | 9/82/13 |
| typed3 - typed3 shuffled | -0.0156 [-0.0587, +0.0237] | 13/71/20 |
| typed5 - typed5 shuffled | -0.0187 [-0.0569, +0.0153] | 15/68/21 |
| shared - shared shuffled | +0.0067 [-0.0126, +0.0301] | 10/83/11 |
| typed5 - typed3 | -0.0041 [-0.0156, +0.0059] | 6/88/10 |

**Fitted weights** over the 25 fits (5 seeds x 5 folds; `weights.csv`):

| Arm | Relation | Mean weight | Range | Sign flips? |
|---|---|---|---|---|
| shared | all code links | 0.66 | 0.49 to 0.83 | no |
| typed3 | calls | 0.12 | -0.09 to 0.32 | **yes** |
| typed3 | same container | 0.65 | 0.50 to 0.87 | no |
| typed3 | co-change | 0.22 | -0.02 to 0.41 | **yes** |
| typed5 | rule links | -0.26 | -0.66 to 0.44 | **yes** |

Same container carries the only stable weight. Every weight of the shuffled arms flips sign.

**What it shows.** Splitting the weight by link type does not help. It hurts, by about 0.026 (the interval just
reaches 0). Per-type means over sparse types (calls: 6,620 links on the validation shortlists) are noisy, and the
extra weights overfit about 83 training issues per fold. Adding the rule links as a fifth type does not help
either (-0.004 against typed3). These results agree with E29 (fixed smoothing along rule links: +0.002, real links
no better than shuffled) and E33 (learned RGCN: best arm +0.015, real links no better than shuffled).

The single shared weight comes out at +0.012 over RT. That is not significant, and it is only +0.007 over its
shuffled control, so it is no evidence that links help. It also differs from E26's -0.030 in two ways: here the
scores are z-scored and the links are class-or-file. That difference is unexplained beyond those two changes.

**What it does not show.** Per-repository weights (18 of them) were not tested. The listwise loss is a stand-in
for R@10, and it may favour weights that R@10 does not reward. With 104 issues, differences under about 0.05 are
noise.

## Command
```bash
source ~/github/cs224w-run/pipeline_scratch/env.sh      # gives $CS224W_WORK (exports, rule builds)
S=/private/tmp/claude-501/s/475669385130/scratchpad     # local copy of R0's run file (not Drive)
python scripts/typed_score_layer.py \
  --scores $S/e28/in/dev6_rules__plain__s0__e2bc658/per_candidate.parquet --out $S/e27/r0_s0
```
It takes about 2 minutes on a laptop CPU. It writes `summary.csv`, `pairs.csv`, `weights.csv` and
`per_issue_r10_seedmean.csv`. Tests: `python -m pytest tests/test_typed_score_layer.py`.

## Inputs
| Input | Id | sha256 |
|---|---|---|
| RT scores (R0) | `dev6_rules__plain__s0__e2bc658` | `08858ef0f553f744f9bb488c5eb878572b3f274d63899cf2fd298a0f64cac739` |
| Exports | as in `datasets/dev6.yaml` (fingerprints checked) | |
| One-link rule build | `pool-dev6_2026-11-11_7e23136` | manifest starts `60c3df66fe5072dc` |
