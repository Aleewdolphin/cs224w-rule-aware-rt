# How we report confidence intervals

## What an interval means here
Every comparison is "arm A minus baseline B" in validation Recall@10, on the same 104 validation issues from 6 repositories. The 95% interval is the range of differences we would expect if we could rerun the comparison with fresh issues like these and fresh training seeds. If the interval contains 0, we cannot tell the two arms apart. The interval does **not** give the probability that A is better. It does not cover other repositories or the test split, and it does not cover choices we made by looking at validation (for example, picking the checkpoint by AUROC).

## The method (primary): a paired interval that includes seed noise
1. Per issue i, take each arm's Recall@10. If an arm has several seeds, keep all of them.
2. Resample 104 issues with replacement, the same draw for both arms (this is the pairing). If an arm has 2 or more seeds, also draw that many of its seeds with replacement, separately for each arm, because seeds of different arms are different training runs. Per issue: d_i = mean over A's drawn seeds - mean over B's drawn seeds. Average d_i over the drawn issues. Repeat 10,000 times. The 2.5th and 97.5th percentiles give the interval, and their standard deviation gives the standard error SE.
3. If a side has only **one** seed, we cannot see its seed noise, so we borrow it: s^2 = the pooled seed-to-seed variance of one run's mean Recall@10 over every arm with 2 or more seeds (13 arms on 2026-12-10, s = 0.015). Then SE_total^2 = SE^2 + s^2 x (number of one-seed sides), and the interval is mean +- 1.96 x SE_total.
4. Sensitivity check, not the headline: the repository-clustered interval. With e_c = sum of (d_i - mean d) over the issues of repository c and G = 6 repositories, SE_repo^2 = G/(G-1) x sum_c e_c^2 / 104^2, and the interval is mean +- t(5 df, 0.975) x SE_repo = mean +- 2.571 x SE_repo.
5. Minimum detectable effect (MDE) at 80% power: MDE = (1.96 + 0.84) x SE_total = 2.80 x SE_total.
6. Win rule (unchanged): the gain is at least 0.05, and the primary interval excludes 0.

## Why this method
- Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations" (Anthropic, 2024), https://arxiv.org/abs/2411.00640 and https://www.anthropic.com/research/statistical-approach-to-model-evals. From this paper: analyse **paired differences** when both models answer the same questions; **cluster** standard errors when questions come in groups (our repositories, his equation 8); use **power analysis** to give the MDE (his section 5). The paper prefers simple central-limit-theorem standard errors and calls the bootstrap unnecessary "unless a complicated sampling scheme... is being used". Resampling seeds and issues together is such a scheme, so we bootstrap.
- Wang, "Measuring all the noises of LLM Evals" (Sida I. Wang, FAIR at Meta, arXiv 2512.21326, Dec 2025, v2 Mar 2026), https://arxiv.org/abs/2512.21326. From this paper: total noise = data noise (which questions you happened to get) + prediction noise (the model answering differently on reruns, which for us is the training seed); paired comparisons are recommended in general; averaging repeats cuts prediction noise; noise levels are similar and predictable across model pairs. That last point is why we may borrow the seed noise from the 3-seed arms for 1-seed arms.
- Why the clustered interval is not the headline: with only 6 repositories, a clustered standard error is itself very noisy. Neither paper covers so few clusters, so we show it only as a check.

## What changed, and did any conclusion change
The old interval (`paired_comparison`, kept unchanged) resampled issues only, after averaging over seeds. That interval leaves out training noise, which turns out to be comparable in size to the issue noise. The new intervals are 1.4 to 1.7 times wider for 3-seed arms and 1.3 to 1.5 times wider for 1-seed arms. **No arm was a win before, and none is now.** Five verdicts change, all from "excludes 0" to "no detectable difference": E15 shared_state vs R0 (3 seeds; +0.032, old [+0.003, +0.065], new [-0.008, +0.077]); E14 no_prev_version vs R0 (3 seeds; +0.028, old [+0.001, +0.057], new [-0.009, +0.068]); E03 issue_count vs E01 (2 seeds; -0.030, new [-0.069, +0.000]); parallel_only vs R0 (1 seed); and, in E31, chain-shuffled vs plain at context 2,048 (1 seed; +0.048, old [+0.006, +0.093], new [-0.012, +0.108]). parallel_only is still worse than its shuffled control (-0.073, new [-0.143, -0.003]). Chain rules against shuffled chain rules: over 3 seeds the interval already included 0 under the old method, and it still does. Only seed 0 on its own (+0.051, old interval [+0.007, +0.101]) ever excluded 0.

| Comparison | Seeds | Mean diff | Old (issues only) | New primary | Repo-clustered | MDE |
|---|---|---|---|---|---|---|
| rules >= 0.05 vs R0 | 3 | -0.000 | [-0.030, +0.031] | [-0.043, +0.040] | [-0.032, +0.031] | 0.059 |
| sparse vs R0 | 3 | +0.008 | [-0.018, +0.034] | [-0.035, +0.054] | [-0.012, +0.027] | 0.063 |
| shuffled vs R0 | 3 | +0.015 | [-0.006, +0.038] | [-0.018, +0.053] | [-0.013, +0.043] | 0.050 |
| chain_only vs R0 | 3 | +0.016 | [-0.011, +0.046] | [-0.027, +0.059] | [-0.006, +0.038] | 0.060 |
| chain_shuffled vs R0 | 3 | -0.008 | [-0.029, +0.010] | [-0.046, +0.025] | [-0.033, +0.016] | 0.049 |
| rules vs shuffled | 3 | -0.015 | [-0.049, +0.016] | [-0.058, +0.024] | [-0.039, +0.008] | 0.058 |
| chain_only vs chain_shuffled | 3 | +0.024 | [-0.003, +0.056] | [-0.017, +0.067] | [-0.007, +0.055] | 0.059 |
| E14 no_prev_version vs R0 | 3 | +0.028 | [+0.001, +0.057] | [-0.009, +0.068] | [-0.011, +0.066] | 0.055 |
| E15 shared_state vs R0 | 3 | +0.032 | [+0.003, +0.065] | [-0.008, +0.077] | [-0.008, +0.072] | 0.060 |
| E31 chain_shuffled vs plain, ctx 2048 | 1 | +0.048 | [+0.006, +0.093] | [-0.012, +0.108] | [-0.022, +0.119] | 0.086 |
| E31 chain_only vs plain, ctx 2048 | 1 | +0.035 | [-0.002, +0.073] | [-0.021, +0.091] | [-0.014, +0.085] | 0.080 |

All 60 comparisons (2026-12-10) are in `interval_report.csv`.

## What "no detectable difference" means with 104 issues
With 3 seeds per arm, the MDE is about 0.05 to 0.06. With 1 seed it is about 0.08 to 0.10. So "no detectable difference" means "smaller than about 0.06 (3 seeds) or 0.09 (1 seed), if there is any effect at all". It does not mean "no effect". Our win bar of 0.05 sits at the edge of what 3 seeds can detect, and a single seed cannot reliably detect a 0.05 gain.

## Limits
- There are only 6 repositories. Clustered intervals are rough, and results may not carry over to other repositories.
- Most arms have 1 seed. Their seed noise is borrowed, not measured. With 3 seeds, a seed bootstrap slightly underestimates seed noise (it scales the variance by about 2/3).
- Recall@10 per issue takes only a few values, and many issues tie (difference exactly 0). The bootstrap handles this, but the intervals move in small steps.
- The checkpoint was chosen by validation AUROC, so validation numbers are slightly optimistic for every arm, the baseline included.
- With 60 comparisons, about 3 would exclude 0 by chance even if nothing worked.

## How to rerun
```
~/github/cs224w-run/.venv/bin/python scripts/interval_report.py \
  --runs /path/to/pod_results /path/to/e28/in --out interval_report.csv
```
The functions are in `rule_aware_rt/metrics.py`: `seed_issue_bootstrap`, `pooled_seed_variance`, `with_borrowed_seed_noise`, `clustered_paired_interval` and `minimum_detectable_effect`. The script reads only validation rows. The arms and pairs are listed at the top of the script. A run folder that no arm lists is still picked up, grouped by `<experiment>__<arm>` and compared with R0 on its seeds. To compare a new arm with its own control, add both to ARMS and the pair to PAIRS.
