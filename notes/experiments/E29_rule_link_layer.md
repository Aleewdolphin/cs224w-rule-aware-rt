# E29: the E26 layer on rule links (how to rerun)

The sheet id E29 is provisional: there is no E29 row in the experiment sheet yet.

**What it tests.** Same layer as E26 (`notes/experiments/E26_score_layer.md`): after RT has scored a shortlist,
add `w` times a neighbour term to each candidate's score, with `w` fitted by the same two-halves cross-fit on
validation. The links now come from the mined rules (`rule_links` of the dataset's rule build), not raw graph
links. A row (f, g, rule) means "if g is changed, f probably is too", so f receives g's score. The neighbour term
is the confidence-weighted mean `sum_g c(f,g) RT(g) / sum_g c(f,g)`, where `c(f,g)` adds up the standard
confidence of every rule linking f to g. A candidate with no rule link gets 0. The control shuffles the links:
inside each (issue, rule) group, `other_function_id` is permuted (fixed seeds 0 to 19, one per shuffle). Each f
keeps its number of links per rule and each g keeps its number of incoming links. Self-links created by the
shuffle are dropped.

**Result on R0's scores (validation, 104 issues): no gain, win rule not met.**

| Arm | R@1 | R@5 | R@10 |
|---|---|---|---|
| a. plain R0 | 0.1230 | 0.2970 | 0.4073 |
| b. rule layer, conf >= 0.05 (9 rules) | 0.1182 | 0.2994 | 0.4091 |
| c. rule layer, conf >= 0.11 (4 rules) | 0.1244 | 0.2846 | 0.3866 |
| d. shuffled links at 0.05, mean of 20 (R@10 range 0.3897 to 0.4357) | 0.1236 | 0.2896 | 0.4088 |
| e. E26 raw-link layer (rerun, unchanged) | 0.1271 | 0.2698 | 0.3769 |

Paired Recall@10 differences (bootstrap over issues, 10,000 resamples, seed 0):
- b - a: +0.0018, 95% interval [-0.0272, +0.0322], wins/ties/losses 3/97/4
- c - a: -0.0207, [-0.0523, +0.0024], 2/97/5
- b - d (d = per-issue mean over the 20 shuffles): +0.0003, [-0.0338, +0.0352], 15/74/15. b is above 9 of 20 shuffles.

Fitted `w`: b +0.30 / +0.20 (halves A / B), c +0.20 / -0.50 (sign flip). Shuffles: 12 of 20 flip sign.

On R0 seeds 1 and 2 (arm b, same command, other `--scores`): plain 0.3768 to b 0.3717 (b - a -0.0051,
[-0.0348, +0.0214], w flips sign) and plain 0.4041 to b 0.4058 (+0.0017, [-0.0107, +0.0160]). b vs shuffled: -0.0058
and +0.0106, both intervals across 0.

**What it shows.** Spreading R0's scores along rule links does not raise validation Recall@10. On every seed the
gain is within ±0.01, and the shuffled links do just as well. So the rules add nothing that random links of the
same shape don't. Almost every issue ties (97 of 104 for b): the fitted weights are small relative to how R0's
scores are spread. The 0.11 threshold leaves 4 rules (overrides both ways, calls both ways), and 70% of
candidates get no link.

**What it does not show.** That rule links are useless inside RT, where they are attention biases and are trained.
This layer is one fixed form (weighted mean, one weight), fitted on 52 issues per half. With 104 issues,
differences under about 0.05 are noise. The test split was not read.

## Are the links safe at scoring time? Yes

- Rules are mined from training fixes only: `changed` facts come from training issues, and every structural fact
  is dated before the validation timestamp (`scripts/build_03_amie.py` lines 293-296, 316-340, with asserts at
  354-376). A training fix cannot support its own rule (lines 298, 324-326).
- A rule link for an issue uses facts dated at or before that issue's time and no labels: `TimeGraph.adj` keeps
  events with `tt <= t` (lines 642, 648), `rule_links` is called with the issue's time (lines 654-673, 692), and
  the written row's time is the issue's time (lines 948-949). Every one-step link (all 10 rules here are one link)
  is checked to be backed by facts dated <= the issue time (`check_links_dated`, lines 900-923, called at 947).
- The issue time is the commit the issue was filed at (`notebooks/01_grepo_pipeline.ipynb`, cell 2,
  `anchor_node.json`). The functions the fix changed are still alive at that commit, which is asserted in cell 9:
  `start[g] <= t < end[g]`. So the fix commit comes later. Co-change events are dated by the commit that modified
  the code (cell 13), so the fix's own co-change is after t and is excluded.
- An independent check on this build, run for this note on all 104 validation issues: every rule link's time
  equals its issue's time. All 221,708 cochange/cochangeOften links are backed by at least 1 (or 3) co-change
  commits dated <= the issue time (lineage level, from each export's `cochange` table).
- The thresholds 0.05 and 0.11 were set before the run, not tuned here. (The rule build's own `chosen`
  threshold was tuned on validation with a TF-IDF propagation baseline. It is not used here.)

## What you need

| Item | Value |
|---|---|
| Code | branch `exp/rule-link-score-layer` (local, not pushed), from `exp/e26-score-layer` at `345afd9`. Numbers above came from commit `5435c9f`. `main`'s 9 newer commits (ledger, CONTRIBUTING) are not needed and not merged. |
| RT scores (input) | run `dev6_rules__plain__s0__e2bc658` (R0), `CS224W/runs_rounds/dev6_rules__plain__s0__e2bc658/per_candidate.parquet`, sha256 `08858ef0f553f744f9bb488c5eb878572b3f274d63899cf2fd298a0f64cac739` |
| RT seeds 1, 2 (input) | `r0_seeds__plain__s1__b8d0d7c` sha256 `cb0274d47ff029bf3f65c81fb366027e0458833a0b417602d15718b77686403d`; `r0_seeds__plain__s2__b8d0d7c` sha256 `fa3831aefd9a77acd9f679c8a63e66552dc7be47015cd77678224cb204058c55` (same folder) |
| TF-IDF scores (input, required by the script, unused by the rule arms) | `CS224W/runs/baselines_dev6__tfidf__s0__843d85e/per_candidate.parquet`, sha256 `91260b8939bcfc47e47e11b49addb721251176a6a42f6f3a1018519e691f666b` |
| Rule links (input) | rule build `pool-dev6_2026-11-11_7e23136` (named in `datasets/dev6.yaml`), `CS224W/builds/rules/pool-dev6_2026-11-11_7e23136.zip`, sha256 `639dd6585b0f85c0a39a6bf40c1fd6f353209e306ad500c45610dd9fa191b9c6` (the script checks it). Inside: `<repo>/rule_links.parquet` sha256 attrs `3ac1fd26…`, dynaconf `ecd29ca3…`, flask `0be77bfd…`, jupyter-ai `2cb8f010…`, poetry `31697921…`, twine `c27d4b3c…`; `rules.parquet` (same in every repo) `942a7cc8…` |
| Exports | only for arm e (E26): the dev6 exports in `datasets/dev6.yaml`, sha256 checked by the script |

## Command

```bash
git checkout exp/rule-link-score-layer
export CS224W_DRIVE="$HOME/Library/CloudStorage/GoogleDrive-<your account>/My Drive/CS224W"
python scripts/score_layer.py --links rules \
  --scores "$CS224W_DRIVE/runs_rounds/dev6_rules__plain__s0__e2bc658/per_candidate.parquet" \
  --tfidf  "$CS224W_DRIVE/runs/baselines_dev6__tfidf__s0__843d85e/per_candidate.parquet"
# defaults: --min-conf 0.05,0.11 --shuffles 20. Arm e: the same command without --links rules (E26).
```

It takes about 5 seconds once the rule build is unpacked (`$CS224W_CACHE`). It only reads from Drive. The output
should show the table and intervals above. `--links rules` refuses `--test`.

Tests: `python -m pytest tests/test_score_layer.py`. `test_default_output_is_e26_byte_for_byte` pins the
default path's output to E26's at `345afd9`. On the real R0 inputs, the default output was also byte-identical
before and after the change.
