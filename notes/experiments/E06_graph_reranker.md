# E06: learned graph re-ranker, raw relations against rule links (laptop, validation only)

**Row E06 (sheet "Next experiments", owner Owen, run by the laptop agent at Abe's request).**
Question: *Do rule links add anything a learned GNN cannot get from raw relations?* Where it acts: a separate graph
model, not RT. Factor changed: the edge set (none / raw / rules / raw+rules / shuffled). Baseline A1 = raw
relations; new arm A3 = raw + rules. Hypothesis and pass rule: **A3 > A1 and A2 > A2-shuffled**, each by protocol
section 5 ("beats" only if the paired 95% bootstrap interval excludes 0 and the arm is ahead in at least 2 of 3
seeds). Dataset dev6, 3 seeds.

**Answer: the row's pass rule fails in all four settings. No arm meets the team win rule (+0.05, interval above 0).**
In the row's own setting (graph model on text-match features, not RT, random issue folds), adding rule links to raw
links *hurts*: A3 - A1 = -0.020 [-0.040, -0.003], behind in 3 of 3 seeds. Rule links beat their shuffled control
in 3 of 3 seeds in three settings (+0.012 to +0.014), but no interval excludes 0. The test split was not read.

## Graph and model (CS224W terms)
- One graph per validation issue; nodes are the issue's shortlist (66 to 150 functions); typed edges make it a
  **multi-relational graph**. Edges are only between candidates of the same shortlist and dated at or before the
  issue (they come from the rule builds' `rule_links`, read through `runs.apply_view`, exactly as in E33):
  - **raw relations (A1):** calls (both directions), sameClass, sameFile, co-change (cochange, cochangeOften),
    i.e. the one-link templates of build `pool-dev6_2026-11-11_7e23136` at confidence >= 0.01, which list every
    such code fact on the shortlist.
  - **rule links (A2):** one-link rules at confidence >= 0.10 (`rule1`) and chain rules at >= 0.10 from the
    two-link build `pool-dev6_2026-12-10_8024db3` (two-hop **virtual edges**). A rule link (f, g) sends a message g -> f.
- **Model:** E33's `GNNReranker`: a linear input layer to 32 hidden units, two **`RGCNConv`** layers (relational
  GCN, one weight per edge type plus a root weight, mean aggregation), **skip connections** around each layer and
  from the input score to the output (output = base score + learned correction, starting at zero), **listwise
  softmax cross-entropy** per graph, issues batched with PyG `Batch` as one disjoint graph. A0 is the same class
  with no edges (RGCNConv reduces to its root weight: a per-node MLP with the same parameters).
- **Two input conditions:**
  - **text (the row's "separate graph model, not RT"; primary):** node features are only the TF-IDF score and
    rank; base score = TF-IDF. RT's score never enters. Model seeds 0, 1, 2.
  - **rt (stacked on RT, as E33):** node features are RT's and TF-IDF's scores and ranks; seed i uses R0 seed i's
    saved scores, so the 3 seeds include RT's own seed variation.
- **Controls:** `rules_shuf` (A2 with rule links shuffled) and `raw_rules_shuf` (raw edges real, rule links
  shuffled: the matched control for A3, same edge counts). Shuffling is `runs.shuffle_rule_links` (one permutation
  of each issue's shortlist, degrees kept), applied to the rule edge types only (`edge_set_reranker.shuffle_only`).

## Protocol, and why it is leakage-free
- No R0 or TF-IDF scores exist for training issues in these files, so the re-ranker is **cross-fitted over the 104
  validation issues**: each issue is scored by a model trained on other issues only (20% of those held out for
  early stopping on listwise loss). Nothing fitted on an issue's labels touches its own score.
- Folds: **issue** (5 random folds, fold seed = model seed) and **repo** (leave-one-repo-out, 6 folds: no repo is
  both trained on and scored, a robustness check).
- Test rows are dropped as soon as a file is read; the rule builds' validation-tuned `chosen` thresholds are not
  used (0.10 fixed in advance, as E33). Links are dated at or before the issue (checked in E29). Hyper-parameters
  are E33's, not tuned. All arms share folds within a seed.
- Intervals: `metrics.paired_comparison` (10,000 bootstrap resamples of issues) on per-issue R@10 averaged over the
  3 seeds; ties broken by TF-IDF rank (`evaluation.issue_recalls`).

## How it differs from the row and from E33
- **From the row:** the row is Owen's and planned no inputs; here (1) "raw relations" are the code facts as listed
  in the one-link rule build's link table (calls, sameClass, sameFile, co-change), not read from the raw
  `db/*.parquet` tables; (2) "separate graph model" was read two ways, so both input conditions are reported, with
  the text condition as primary; (3) seeds are model seeds (text) or R0 seeds (rt), and the score is cross-fitted
  on validation because no training-issue scores exist; (4) the A3 shuffled-rules control and the
  leave-one-repo-out folds are additions; (5) validation only (no familiar or unseen test).
- **From E33:** E33 asked "does a GNN beat RT?" on R0 seed 0 with 5 model seeds and reported only real vs
  shuffled for all links or rule links alone. E06 asks the row's question (A3 vs A1 and A2 vs A2-shuffled) with
  the protocol section 5 verdict, adds the text-only (not RT) condition, uses all 3 R0 seeds' scores, adds a
  raw-real/rules-shuffled control, and adds leave-one-repo-out folds. Code is new (`rule_aware_rt/edge_set_reranker.py`,
  `scripts/edge_set_reranker.py`) and reuses E33's model and link loading.

## Results (validation R@10, 104 issues, 3 seeds)
Arm means (sd over seeds). "Alone" is the base scorer: TF-IDF (0.4067) or R0 (0.4073 / 0.3768 / 0.4041).

| Arm | text, issue folds | text, repo folds | rt, issue folds | rt, repo folds |
|---|---|---|---|---|
| base scorer alone | 0.4067 | 0.4067 | 0.3961 (0.017) | 0.3961 (0.017) |
| A0 none (MLP) | 0.4067 (0.000) | 0.4067 (0.000) | 0.4109 (0.015) | 0.4041 (0.021) |
| A1 raw | 0.3927 (0.012) | 0.3838 (0.012) | 0.4107 (0.010) | 0.3951 (0.022) |
| A2 rules | 0.4025 (0.021) | 0.4041 (0.009) | 0.4158 (0.012) | 0.4136 (0.010) |
| A2 rules shuffled | 0.4076 (0.000) | 0.3918 (0.003) | 0.4014 (0.002) | 0.3992 (0.022) |
| A3 raw + rules | 0.3726 (0.023) | 0.3883 (0.015) | 0.4012 (0.011) | 0.4133 (0.018) |
| A3 with rules shuffled | 0.3996 (0.006) | 0.3818 (0.016) | 0.3926 (0.012) | 0.4044 (0.027) |

The row's two conditions (difference [95% CI], wins/ties/losses, seeds ahead, protocol verdict):

| Setting | A3 - A1 (primary) | A2 - A2 shuffled |
|---|---|---|
| text, issue folds | -0.020 [-0.040, -0.003], 11/76/17, 0/3, **A1 beats A3** | -0.005 [-0.019, +0.008], 10/84/10, 2/3, none |
| text, repo folds | +0.005 [-0.013, +0.022], 14/82/8, 2/3, none | +0.012 [-0.007, +0.030], 19/79/6, 3/3, none |
| rt, issue folds | -0.010 [-0.024, +0.004], 6/84/14, 1/3, none | +0.014 [-0.007, +0.039], 15/76/13, 3/3, none |
| rt, repo folds | +0.018 [-0.003, +0.041], 14/80/10, 3/3, none | +0.014 [-0.008, +0.040], 19/74/11, 3/3, none |

"none" = no detectable difference. Other comparisons (exploratory) are in each run's `comparisons.csv`; the
largest gain over the base scorer anywhere is rules-only on RT, +0.020 [-0.008, +0.051].

**What it shows.** Rule links do not add anything detectable to raw relations in a learned GNN on this set; with
text-only features, raw + rules is reliably worse than raw alone. Dense raw edges (co-change, same-file: about 365k
of 527k links) tend to hurt. Rule links alone lean ahead of shuffled rule links (3/3 seeds in three settings), the
same weak signal E33 saw, but every interval includes 0. The text-only MLP reproduces TF-IDF exactly (its learned
correction keeps TF-IDF's order), so the text condition is a clean test of the edges alone.

**What it does not show.** That rule links are useless inside RT, or with more training issues: each fold trains
on about 66 to 90 issues, and with 104 issues differences under about 0.04 are not detectable.

## Commands
```bash
source ~/github/cs224w-run/pipeline_scratch/env.sh
S=/private/tmp/claude-501/s/475669385130/scratchpad
for c in text rt; do for f in issue repo; do
  python scripts/edge_set_reranker.py --condition $c --folds $f \
    --scores $S/e28/in/dev6_rules__plain__s0__e2bc658/per_candidate.parquet \
             $S/e28/in/r0_seeds__plain__s1__b8d0d7c/per_candidate.parquet \
             $S/e28/in/r0_seeds__plain__s2__b8d0d7c/per_candidate.parquet \
    --tfidf $S/e07/inputs/baselines_dev6__tfidf__s0__843d85e/per_candidate.parquet --out $S/e06/${c}_${f}
done; done
```
Each run takes about 5 minutes on a laptop CPU. Tests: `python -m pytest tests/test_edge_set_reranker.py`.

## Inputs
| Input | Id | sha256 |
|---|---|---|
| RT scores, R0 seed 0 | `dev6_rules__plain__s0__e2bc658` | `08858ef0f553f744f9bb488c5eb878572b3f274d63899cf2fd298a0f64cac739` |
| RT scores, R0 seed 1 | `r0_seeds__plain__s1__b8d0d7c` | `cb0274d47ff029bf3f65c81fb366027e0458833a0b417602d15718b77686403d` |
| RT scores, R0 seed 2 | `r0_seeds__plain__s2__b8d0d7c` | `fa3831aefd9a77acd9f679c8a63e66552dc7be47015cd77678224cb204058c55` |
| TF-IDF scores | `baselines_dev6__tfidf__s0__843d85e` | `91260b8939bcfc47e47e11b49addb721251176a6a42f6f3a1018519e691f666b` |
| Exports | as in `datasets/dev6.yaml` (fingerprints checked) | |
| One-link rule build | `pool-dev6_2026-11-11_7e23136` | manifest starts `60c3df66fe5072dc` |
| Two-link rule build | `pool-dev6_2026-12-10_8024db3` | manifest starts `18be57f3216f1d42` |
