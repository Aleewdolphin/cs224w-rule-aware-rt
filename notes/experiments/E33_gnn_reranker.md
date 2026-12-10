# E33: a learned relational GNN re-ranker on top of RT (laptop, validation only)

**Question.** RT reads almost no links (link rows are under 1% of its context). Does a small graph neural network
that passes messages between an issue's shortlisted candidates along code and rule links, with RT's score and the
TF-IDF score as node features, rank better than RT alone? And do real links beat shuffled links?

**Answer: no. Win rule not met.** The best arm (rule links only) is +0.015 over RT, with a 95% interval of
-0.002 to +0.034. The features-only MLP does as well (+0.014). Real links beat shuffled links by +0.009 to
+0.011, and every one of those intervals includes 0. The test split was not read.

## Graph
One graph per validation issue. The nodes are the issue's shortlist (66 to 150 candidates, mean 133).
- **Node features** (no labels used), each computed within the issue: RT's score as a z-score, RT's rank / n,
  the TF-IDF score as a z-score, the TF-IDF rank / n.
- **Typed edges** (a multi-relational graph), only between candidates in the same shortlist, with messages going
  g -> f for a rule row (f, g):
  - From the one-link rule build at confidence >= 0.01 (it holds every one-link template):
    - calls (calls and calls^-1)
    - sameClass
    - sameFile
    - cochange (cochange and cochangeOften)
    - rule1: every one-link rule at confidence >= 0.10 (overrides both ways, calls both ways, sameClass)
  - From the two-link rule build:
    - chain: chain rules at confidence >= 0.10, which are two-hop virtual edges

  All tables are read through `runs.apply_view`. The links are dated at or before the issue's time (checked in
  `E29_rule_link_layer.md`). Link counts on the validation shortlists:
  | Edge type | Links |
  |---|---|
  | cochange | 197,518 |
  | sameFile | 168,006 |
  | rule1 | 67,620 |
  | sameClass | 59,966 |
  | chain | 27,390 |
  | calls | 6,620 |
- **Shuffled control:** `runs.shuffle_rule_links`, with one permutation of each issue's shortlist applied to every
  edge type. The degree structure is kept exactly; only which functions the edges connect is random. Shuffle
  seed = model seed.

## Model (`rule_aware_rt/gnn_reranker.py`), with the CS224W term for each part
- **Input:** a linear layer from the 4 node features to a hidden size of 32, with ReLU.
- **Two message-passing layers.** Each is an `RGCNConv` (a relational GCN: one weight matrix per edge type plus a
  root/self weight, with mean aggregation over neighbours).
- **Skip connections:** each layer computes `h <- h + dropout(ReLU(conv(h)))`, so the same node is carried across
  layers.
- **Output:** RT's z-scored score + `Linear(h)`. The output layer starts at zero, so the untrained model is RT.
  This is a skip connection from the input score.
- **MLP control:** the same class with an empty edge set. RGCNConv then reduces to its root weight, which gives
  the same parameters with no message passing.
- **Loss and training:** a listwise softmax cross-entropy per issue (`torch_geometric.utils.softmax` over the
  batch vector). Issues are batched with `Batch` as one disjoint graph. Training uses Adam (learning rate 0.01,
  weight decay 1e-4), runs up to 200 full-batch epochs, and stops early with patience 20. These settings were
  fixed before the run and not tuned.
- **Unit test:** `tests/test_gnn_reranker.py`. It checks that the untrained model keeps RT's order, that the
  empty-edge MLP runs, and that on a toy graph message passing learns a typed link that RT misses.

## Protocol, and why it is leakage-free
- R0's `per_candidate.parquet` holds only validation and test rows, so no R0 scores exist for training issues. If
  they did, they would be over-fitted, because R0 was trained on those issues. The only honest protocol is
  **5-fold cross-validation over the 104 validation issues.**
- The folds are random at the issue level, with fold seed = model seed. For each fold, the model trains on the
  other 4 folds. 20% of those training issues are held out for early stopping (on listwise loss), and the model
  then scores the held-out fold once. Each issue is therefore scored by a model that never saw its labels.
- The folds are not grouped by repository. No label of another issue enters any feature or edge, but the folds
  do share repositories, as RT's own train/validation split does.
- Test rows are dropped right after each file is read. The rule builds' validation-tuned `chosen` threshold is
  not used; the 0.10 cut-off was set in advance.
- All arms share the same folds for a given seed. Arm (a) reproduces R0 exactly: 0.4073.

## Results
Validation R@10 is listed for each of the 5 seeds. The paired interval is a 95% bootstrap over the 104 issues
(`metrics.paired_comparison`, 10,000 resamples). For each arm it is computed on per-issue R@10 averaged over the
5 seeds. Ties are broken by TF-IDF rank (`evaluation.issue_recalls`).

| Arm | R@10 mean (sd, min to max) | vs RT alone [95% CI] | wins/ties/losses |
|---|---|---|---|
| a. RT alone (R0) | 0.4073 | | |
| b. MLP, no edges | 0.4209 (0.006, 0.415 to 0.429) | +0.014 [-0.007, +0.036] | 13/77/14 |
| c. GNN, all links | 0.4089 (0.021, 0.374 to 0.429) | +0.002 [-0.024, +0.031] | 14/66/24 |
| d. GNN, all links shuffled | 0.3976 (0.023, 0.366 to 0.430) | -0.010 [-0.037, +0.015] | 15/66/23 |
| e. GNN, code links only | 0.4073 (0.005, 0.400 to 0.412) | -0.000 [-0.025, +0.028] | 14/69/21 |
| f. GNN, rule links only | 0.4220 (0.015, 0.404 to 0.440) | +0.015 [-0.002, +0.034] | 13/76/15 |
| g. GNN, rule links shuffled | 0.4134 (0.015, 0.394 to 0.431) | +0.006 [-0.018, +0.032] | 11/72/21 |

Paired comparisons between arms:

| Comparison | Difference [95% CI] |
|---|---|
| c - d (real vs shuffled) | +0.011 [-0.013, +0.040] |
| c - b (graph vs features) | -0.012 [-0.033, +0.009] |
| f - g | +0.009 [-0.013, +0.030] |
| f - b | +0.001 [-0.015, +0.016] |

**What it shows.** A learned GNN over code and rule links does not beat RT alone on validation R@10, and does not
beat the same model without edges. Real links are slightly ahead of shuffled links in every pairing, but no
interval excludes 0. The all-link GNN is the least stable arm across seeds (sd 0.021): dense co-change and
same-file edges add noise. One seed alone would have misled: seed 0 of arm f gives 0.440, which is +0.033.

**What it does not show.** That links are useless inside RT, or for a larger head trained on held-out RT scores
from more issues. Each fold trains on about 66 issues. With 104 issues, differences under about 0.05 are noise.

## Command
```bash
source ~/github/cs224w-run/pipeline_scratch/env.sh     # gives $CS224W_WORK (exports, rule builds)
S=/private/tmp/claude-501/s/475669385130/scratchpad    # local copies of the run files (not Drive)
python scripts/gnn_reranker.py \
  --scores $S/e28/in/dev6_rules__plain__s0__e2bc658/per_candidate.parquet \
  --tfidf  $S/e07/inputs/baselines_dev6__tfidf__s0__843d85e/per_candidate.parquet \
  --seeds 5 --out $S/e33/r0_s0
```
The run takes about 3 minutes on a laptop CPU. Tests: `python -m pytest tests/test_gnn_reranker.py`.

## Inputs
| Input | Id | sha256 |
|---|---|---|
| RT scores (R0) | `dev6_rules__plain__s0__e2bc658` | `08858ef0f553f744f9bb488c5eb878572b3f274d63899cf2fd298a0f64cac739` |
| TF-IDF scores | `baselines_dev6__tfidf__s0__843d85e` | `91260b8939bcfc47e47e11b49addb721251176a6a42f6f3a1018519e691f666b` |
| Exports | as in `datasets/dev6.yaml` (fingerprints checked) | |
| One-link rule build | `pool-dev6_2026-11-11_7e23136` | manifest starts `60c3df66fe5072dc` |
| Two-link rule build | `pool-dev6_2026-12-10_8024db3` | manifest starts `18be57f3216f1d42` |
