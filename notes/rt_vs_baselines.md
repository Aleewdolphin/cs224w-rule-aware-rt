# Fine-tuned RT against every baseline, and where recall is lost

Abraham, 2026-11-10. For Annie and Owen, and for the milestone write-up. Everything here is recomputed from per-issue results already in `results/` by `scripts/compare_rt_baselines.py` (no GPU; the RT runs are Annie's notebook 04 runs `rt_finetune_{plain,rules}_ctx1024_steps480`). Outputs: `results/rt_vs_baselines*.csv` and `results/recall_loss_by_cause.csv`. The script is a stopgap: it should fold into Owen's evaluator and ablation runner once that exists.

## Summary

- **Fine-tuned RT (Recall@10 0.442) is below all three non-RT methods**: TF-IDF 0.465, TF-IDF + graph smoothing 0.484, rule propagation 0.482. On test alone: RT 0.359, TF-IDF 0.407, graph smoothing 0.424.
- **None of these gaps is significant.** Every 95% interval for RT against a baseline contains 0 (Wilcoxon p 0.26 to 0.82). The only significant RT result is fine-tuning against zero-shot (+0.186, p < 0.001).
- **Most issues tie**, so the test has little power: RT and TF-IDF give the same Recall@10 on 69 of 111 issues. Differences under about 0.05 cannot be told apart on this evaluation set.
- **Rule tables do nothing measurable** (−0.004, interval −0.054 to 0.048; 82 ties).
- **RT and TF-IDF win on different issues.** Picking the better of the two per issue would give 0.515 (an oracle, not a method), so fusion has about +0.05 to find.
- **Ranking, not the shortlist, is where most recall is lost**: pooled, 0.36–0.38 of Recall@10 is lost to ranking and 0.11 to the shortlist. The shortlist matters on jupyter-ai and dynaconf (0.16–0.20 each).

## Setup

111 validation and test issues (55 val, 56 test) over twine, jupyter-ai, dynaconf and attrs, on the fixed export (PR #1). All methods rank the same shortlist except random. Recall@K divides by all of an issue's changed functions, including ones outside the shortlist. Checks the script makes: every method covers every issue, and the TF-IDF scores stored in notebook 04's files equal notebook 01's on every issue, so the shortlists and gold sets agree.

## Pooled results

| method | R@1 | R@5 | R@10 | R@10 val | R@10 test |
|---|---|---|---|---|---|
| random (all candidates) | 0.004 | 0.021 | 0.042 | 0.043 | 0.042 |
| TF-IDF text match | 0.125 | 0.365 | 0.465 | 0.524 | 0.407 |
| TF-IDF + graph smoothing (01) | 0.122 | **0.382** | **0.484** | 0.546 | **0.424** |
| rule propagation (03) | **0.131** | 0.361 | 0.482 | **0.558** | 0.407 |
| RT-J zero-shot | 0.038 | 0.170 | 0.255 | 0.324 | 0.188 |
| RT-J zero-shot, rule tables | 0.063 | 0.157 | 0.227 | 0.230 | 0.224 |
| RT-J fine-tuned, plain | 0.105 | 0.303 | 0.442 | 0.526 | 0.359 |
| RT-J fine-tuned, rule tables | 0.104 | 0.293 | 0.438 | 0.515 | 0.362 |

Graph smoothing and rule propagation chose their settings on validation, and RT chose its checkpoint by validation AUROC, so the validation column flatters all three; **test is the fair column**.

## Paired differences (Recall@10, 111 issues)

Per-issue differences A − B; 95% interval from 10,000 bootstrap resamples of issues; Wilcoxon signed-rank test on the non-tied issues.

| A − B | diff | 95% CI | wins / losses / ties | p |
|---|---|---|---|---|
| RT plain − TF-IDF | −0.024 | [−0.077, 0.024] | 26 / 16 / 69 | 0.82 |
| RT plain − graph smoothing | −0.043 | [−0.098, 0.009] | 27 / 23 / 61 | 0.26 |
| RT plain − rule propagation | −0.040 | [−0.094, 0.012] | 24 / 18 / 69 | 0.31 |
| RT rule tables − TF-IDF | −0.027 | [−0.080, 0.023] | 28 / 17 / 66 | 0.78 |
| RT rule tables − RT plain | −0.004 | [−0.054, 0.048] | 15 / 14 / 82 | 0.84 |
| RT plain − RT zero-shot | **+0.186** | [0.117, 0.258] | 50 / 12 / 49 | < 0.001 |
| graph smoothing − TF-IDF | +0.019 | [−0.002, 0.045] | 10 / 5 / 96 | 0.09 |
| rule propagation − TF-IDF | +0.017 | [0.000, 0.040] | 9 / 3 / 99 | 0.10 |

RT wins more issues than it loses against TF-IDF (26 to 16) but loses by more when it loses, so its mean is lower. Per split (`rt_vs_baselines_paired.csv`): validation RT − TF-IDF +0.002, test −0.048, neither significant.

## By repository (Recall@10, test / validation)

| repo | TF-IDF | graph smoothing | rule propagation | RT plain | RT rule tables |
|---|---|---|---|---|---|
| attrs | 0.650 / 0.616 | 0.650 / 0.616 | 0.650 / 0.628 | 0.570 / 0.627 | 0.505 / 0.559 |
| dynaconf | 0.273 / 0.343 | 0.297 / 0.406 | 0.281 / 0.433 | 0.205 / 0.401 | 0.231 / 0.368 |
| jupyter-ai | 0.233 / 0.431 | 0.245 / 0.431 | 0.224 / 0.432 | **0.314 / 0.465** | 0.298 / 0.457 |
| twine | 0.597 / 0.817 | 0.636 / 0.842 | 0.597 / 0.850 | 0.389 / 0.667 | 0.492 / 0.767 |

RT beats every baseline on jupyter-ai, where TF-IDF is weakest, and loses most on twine, where issues tend to name the code they are about.

## Where Recall@10 is lost

Each method's shortfall from 1.0 splits into three parts:

- **K = 10 cap**: issues that change more than 10 functions; a perfect ranking of all candidates reaches 0.929.
- **Shortlist**: changed functions outside the shortlist; a perfect ranking of the shortlist reaches 0.821.
- **Ranking**: the rest, i.e. the model.

| repo | gold in shortlist | ceiling: all → shortlist | lost to cap | lost to shortlist | lost to ranking: TF-IDF / smoothing / RT plain |
|---|---|---|---|---|---|
| attrs | 82% | 0.893 → 0.875 | 0.107 | 0.018 | 0.242 / 0.242 / 0.276 |
| dynaconf | 68% | 0.962 → 0.765 | 0.038 | **0.197** | 0.458 / 0.415 / 0.465 |
| jupyter-ai | 60% | 0.888 → 0.724 | 0.112 | **0.164** | 0.395 / 0.389 / 0.337 |
| twine | 100% | 1.000 → 1.000 | 0 | 0 | 0.287 / 0.256 / **0.465** |
| **pooled** | 71% | 0.929 → 0.821 | 0.071 | 0.108 | 0.356 / 0.336 / 0.379 |

"Gold in shortlist" counts functions (699 in all); the mean per-issue coverage is higher (85%) because issues that change many functions are covered worst. Three issues (two dynaconf, one jupyter-ai) have no changed function in the shortlist at all.

- **The shortlist is not RT's main problem.** On twine the shortlist holds every changed function and RT still loses by the most.
- **The shortlist is built from TF-IDF** (top 50 text matches plus call and co-change neighbours), so the changed functions TF-IDF cannot find are the ones most often left out, and those are where RT could add something. jupyter-ai has both the worst shortlist and RT's only clear win. A shortlist less tied to TF-IDF may help RT more than it helps TF-IDF; untested.

## Suggestions

1. **Milestone write-up:** compare RT against the strongest baseline (graph smoothing, 0.484; test 0.424), not only TF-IDF; report the intervals; say "no significant difference from the baselines" rather than "trails TF-IDF". Replace "the shortlist caps every model" with the loss split above: ranking costs about three times what the shortlist does.
2. **Ranking first** (biggest loss): fuse RT with TF-IDF (Annie's TODO; needs per-candidate scores saved by notebook 04), choose checkpoints by validation Recall@10, and add a ranking loss over each issue's candidates.
3. **Shortlist second, on jupyter-ai and dynaconf:** try a larger or embedding-based shortlist (notebook 01's `shortlist-vs-text` TODO; the proposal's code-embedding model). Worth up to 0.16–0.20 there, and it gives RT room to find what TF-IDF misses.
4. **More issues before more seeds.** With 60–70% of issues tied, seeds reduce training noise but not the small number of informative issues. Larger repos (see `notes/rt_relations.md`, Scope) would help both.
5. **Zero-shot RT is unstable under context changes**: adding the rule tables flips it (val 0.324 → 0.230, test 0.188 → 0.224) with no training. RT is sensitive to what fills the 1024-cell context, which supports thinning `sameClass` links before judging the rule tables.

## Caveats

- Each RT row is one training run; the plain run was on an L4 and its best checkpoint was step 280 (see TODO.md, "Please double-check").
- Bootstrap resamples issues, not repositories; with four repos, per-repo claims are anecdotes.
- Shortlist coverage is recovered as `cov_shortlist × n_gold` from notebook 01's per-issue file, rounded to whole functions.
