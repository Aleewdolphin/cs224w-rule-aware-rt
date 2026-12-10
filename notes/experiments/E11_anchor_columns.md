# E11: anchor-relative columns on `candidates`, with a shuffled control

## The sheet row (round R4, acts on "5a RT inputs (columns)")

- Question: "Does RT rank better when each candidate carries its position relative to the top text hits?"
- Factor: "3 structure columns on candidates, added as one set"
- New arm: "adds hops to nearest TF-IDF top-10 hit; no. of top-10 hits sharing its file or class; best neighbour's text score. Control: same columns shuffled within each issue"
- Hypothesis: "columns > no columns, and real columns > shuffled columns". Decision: "Adopt if the paired CI on val excludes 0 against the baseline AND against the shuffled arm". Notes: "No graph smoothing score or rank (that would be E04 again). Check: no column changes when labels change."

## What the columns are

View key `anchor_columns: true` (`rule_aware_rt/candidate_columns.py`, called from `runs.assemble_dataset`). The anchors of an issue are its top-10 TF-IDF hits (`text_rank <= 10`). The graph is the call graph as it stood when the issue was filed: a `calls` edge counts when it existed at the issue's time and both function versions were alive then; edges are made two-way with `torch_geometric.utils.to_undirected`.

- `anchor_hops`: hops to the nearest *other* anchor (an anchor does not count itself), 1 to 3; 4 means none within 3 hops. Computed with `HopDistance`, a PyG `MessagePassing` layer (`aggr="min"`): shortest paths by message passing, one channel per anchor.
- `anchor_same_file`: number of other anchors in the same file (by path). The sheet says "file or class"; a class lives in one file, so this is the same count.
- `anchor_best_neighbour`: largest text score among the candidate's one-hop call neighbours on the shortlist (0 if none), `NeighbourMax` (`aggr="max"`). Not a smoothed score or a rank.
- Control: `column_shuffle_seed: 0` permutes the three columns together within each issue.

How it differs from the row: baseline is R0 (0.407, seed 0), not W3 (W3 does not exist yet). "Neighbour" and "hops" use the call graph only.

## Leakage check

No label is read: the inputs are `candidates`, `functions`, `function_end`, `files`, `calls`. A test adds and flips a label column and gets identical columns.

## Gate (laptop, dev6, validation only: 104 issues, 13,834 candidates, 301 changed; no model)

Text score alone: Recall@10 0.4067. Blends use text + w x column scaled to [-1, 1] (hops negated: closer is better); ties by text rank. "Share" for hops is the share within 1 hop.

| column | mean changed / unchanged | share changed / unchanged | R@10 column alone | text+0.03 | text+0.1 | text+0.3 |
|---|---|---|---|---|---|---|
| anchor_hops, real | 3.57 / 3.81 | 9.0% / 3.3% | 0.339 | 0.407 | 0.396 | 0.375 |
| anchor_hops, shuffled | 3.82 / 3.80 | 2.0% / 3.5% | 0.240 | 0.414 | 0.390 | 0.289 |
| anchor_same_file, real | 2.85 / 0.95 | 75% / 35% | 0.128 | 0.409 | 0.417 | 0.383 |
| anchor_same_file, shuffled | 1.42 / 0.98 | 46% / 36% | 0.114 | 0.404 | 0.397 | 0.290 |
| anchor_best_neighbour, real | 0.041 / 0.024 | 26% / 22% | 0.223 | 0.407 | 0.417 | 0.376 |
| anchor_best_neighbour, shuffled | 0.037 / 0.025 | 32% / 22% | 0.123 | 0.406 | 0.392 | 0.359 |

Verdict: passes as a set. Every real column separates changed from unchanged functions more than its shuffled copy, and two of the three beat their control by about 0.02 at weight 0.1. `anchor_hops` is the weak one: alone it beats its control, but blended it adds nothing over text. 104 issues make 0.01 about one issue's worth of noise.

## Commands

    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python scripts/gate_candidate_columns.py .        # the gate above (validation only)
    python -m pytest -q tests/test_candidate_columns.py
    # GPU: experiments/e11_anchor_columns.yaml, run 0 anchor, run 1 anchor_shuffled; SHARD "0/2" and "1/2"
