# E22: which aggregator for graph smoothing's sibling term (dev6 validation)

**Question.** Does a different aggregator for the sibling term of graph smoothing (S03) beat the mean?

**Result: null. On training issues the mean scores highest, so the arm the row asks for is S03 itself (delta 0, 104 ties). Not adopted.**

## Method (CS224W terms)

S03 is one round of message passing over three link types among an issue's candidate functions, with no learned
weights: `s' = s + a * AGG_calls(s) + b * AGG_siblings(s) + g * AGG_cochange(s)`, where `s` is the TF-IDF score.
The message is the neighbour's score times the edge weight (co-change: log(1 + commits)); the update adds the
aggregate to the node's own score, a self term. It is a one-layer linear GNN, the same family as SGC/APPNP
propagation (feature propagation over the graph). It is written as a PyG `MessagePassing` layer,
`NeighbourAggregate` in `rule_aware_rt/graph_smoothing.py`; the script asserts it equals notebook 01's numpy
neighbour mean on every candidate.

Aggregators compared for the sibling term:

| Aggregator | CS224W concept |
|---|---|
| mean (S03) | GraphSAGE mean aggregator (L6) |
| sum | GIN's injective sum (L7, expressive power) |
| max | GraphSAGE pool aggregator (L6) |
| Adamic-Adar weighted mean | Adamic-Adar link-prediction heuristic (L2), common neighbours on calls + siblings |

Sibling links are cliques (one per file or class), so Adamic-Adar computed on sibling links alone is constant
inside a clique and equals the mean; that is why it is computed on the union of call and sibling links.

## Protocol, and why it is leakage-free

- Features are built by `scripts/smoothing_features.py`, which runs notebook 01's own cells on the raw GREPO data
  (the code that made S03) and stops before its grid search. Test issues are dropped before scoring; no test
  row is scored, saved or printed. Co-change links use only commits up to the issue's commit (notebook 01).
- Weights (a, b, g) are fitted per repository on its TRAINING issues (notebook grid; the sibling weight b also
  gets 0.01, 0.025, 0.05 so that the sum aggregator, whose values are larger, has usable weights).
- The aggregator is picked by pooled TRAINING Recall@10 over the six repositories. Validation is scored once.
- Control: the mean with the same widened grid (separates the aggregator from the grid change).
- Baseline reproduced exactly: S03 validation R@10 = 0.4585 on the 104 issues, and all 104 per-issue values equal
  those from the graph smoothing scores saved in the exports. Per-repository weights equal notebook 01's logs.
- The row says "report val+test once". Test is not read here (team rule: test is read once, at the end).

## Results (validation, 104 issues, paired bootstrap 10,000 resamples)

Training R@10 used to pick: mean 0.3773, Adamic-Adar 0.3714, max 0.3668, sum 0.3619.

| Arm | Val R@10 | vs S03 (95% interval) | wins/ties/losses |
|---|---|---|---|
| S03, mean (baseline) | 0.4585 | | |
| train-picked aggregator (= mean) | 0.4585 | +0.0000 (0.0000 to 0.0000) | 0/104/0 |
| control: mean, widened grid | 0.4585 | +0.0000 (0.0000 to 0.0000) | 0/104/0 |
| sum (not picked; shown only) | 0.4193 | -0.0392 (-0.0824 to -0.0031) | 6/85/13 |
| max (not picked; shown only) | 0.4166 | -0.0419 (-0.0950 to +0.0093) | 8/83/13 |
| Adamic-Adar (not picked; shown only) | 0.4217 | -0.0369 (-0.0785 to -0.0032) | 2/96/6 |

Verdict against the row's pass rule (interval excludes 0, picked > mean): not met. Team win rule (+0.05, interval
excluding 0): not met. Validation agrees with training: every other aggregator is worse than the mean.

## Commands

```bash
source ~/github/cs224w-run/pipeline_scratch/env.sh      # GREPO_DATA = raw GREPO downloads
for r in attrs dynaconf flask jupyter-ai poetry twine; do
  python scripts/smoothing_features.py --repo $r --out $SCRATCH/e21e22/feats; done
python scripts/smoothing_experiments.py --feats $SCRATCH/e21e22/feats \
  --spec $CS224W_WORK/rules/pool-dev6_2026-11-11_7e23136.spec.json --out $SCRATCH/e21e22/out
python -m pytest tests/test_graph_smoothing.py
```

Runs on a laptop CPU: features about 1 minute, experiments (E21 and E22 together) about 10 minutes.

## Input hashes (sha256, first 12)

| Repo | graph .timed.pt | anchor_node.json | test_rewriter_prompt.json | features .pkl |
|---|---|---|---|---|
| attrs | 1bd2d8cc2743 | dae5b0996194 | 54bb43dbca07 | bc69633decd9 |
| dynaconf | fe77b8d46a20 | 361999b20232 | 304ea03e94d5 | f41c815b71b8 |
| flask | 4c3a1f8fdae8 | 8961b9a33802 | 7d45212e0c54 | 359a034cb686 |
| jupyter-ai | d5649a9e0702 | 707b490e05d4 | 038b8becc86e | 364a533909c1 |
| poetry | ec41cb2f6186 | ee22d5672cda | a966f50f07ee | c913c409fcaa |
| twine | 8093bcd2e0ec | dcc1ee2e4550 | e5462a42c13e | 2f9b4cd75bf5 |

The dev6 rule-build spec used for the check against saved scores: `pool-dev6_2026-11-11_7e23136.spec.json`
(625dea2dea0c). Feature pickles are written with pickle, so their hashes can change with library versions; the
raw inputs are the stable reference.
