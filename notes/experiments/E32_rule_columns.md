# E32: rule evidence as columns of `candidates`

## Idea

Every rule arm so far lands on R0 (validation Recall@10 0.407, seed 0). RT's sampler puts under 1% of a function's own rule links into its 1,024-cell context, and no sampler setting gets that above about 4%. But a row's own columns always reach the context: the target's `candidates` row is in 100% of contexts. So we summarise each candidate's rule evidence as four numbers on its own `candidates` row.

## How the columns are computed (PyG)

View key `rule_columns: true` (`rule_aware_rt/runs.py`, `assemble_dataset`). Absent means today's behaviour exactly: all existing experiment files keep their config hashes and view labels (checked on all 12 files, including `chain_rules` 1ae6a8f4543aecd2 and `dev6_rules` bb880a3e51234795).

`rule_aware_rt/rule_columns.py`:

- Graph: one node per `candidates` row. Each rule link (issue, f, g, rule), read "if g is changed, f probably is too", is a directed edge g -> f with the rule's confidence as its weight. Two rules on one pair give two edges. All issues form one graph of separate parts (like a PyG mini-batch), so one call covers every issue.
- `RuleEvidence(MessagePassing)`: one round, `aggr="add"`, no learned weights. Node features x = (1, text_score); the message from g is (1, c, c x text_score(g)). `torch_geometric.utils.scatter(reduce="max")` gives each issue's largest value for the normalised column.
- Columns: `rule_in_links` (in-degree), `rule_in_conf` (sum of confidences), `rule_prop_score` (sum of c x text_score(g): one step of notebook 03's rule propagation, the S04 idea), `rule_prop_norm` (rule_prop_score over its largest value in the issue, 0 if none).
- The columns come from the view's links after threshold, shapes and shuffle. So a shuffled view gets shuffled columns, and that is the control.
- If PyG does not import, a numpy path computes the same sums. The tests check that both paths give the same numbers.
- `tables: rules` + `rule_columns`: RT gets the rule tables and the columns. `tables: plain` + `rule_columns` (plus rule settings): RT gets only the columns, and no rule tables are written. View labels: `rules>=0.1[chain]+cols`, `rules>=0.1[chain]+shuffle0+cols`, `plain+cols>=0.1[chain]`.

No labels are used. The function reads only `issue_id, function_id, text_score` from `db/candidates.parquet` and the view's rule links, and never opens `tasks/` or `eval_issue_gold.parquet`. A test adds and flips a label column and gets identical columns. On dev6_2link, 0 rule links are dated after their issue.

## Laptop sanity (dev6_2link, chain rules >= 0.10, validation only, 104 issues, no model)

Ranking by one column, with ties broken by text rank:

| | real | shuffled |
|---|---|---|
| candidates with >= 1 rule link: changed | 44.2% | 43.9% |
| same: unchanged | 37.6% | 37.6% |
| mean rule_prop_score: changed / unchanged | 0.049 / 0.031 | 0.035 / 0.030 |
| R@10 text score alone (TF-IDF) | 0.407 | 0.407 |
| R@10 rule_prop_score alone | 0.114 | 0.047 |
| R@10 rule_in_conf alone | 0.108 | 0.061 |
| R@10 text + 1.0 x prop | 0.291 | 0.288 |
| R@10 text + 0.3 x prop | 0.397 | 0.381 |
| R@10 text + 0.1 x prop | **0.432** | 0.413 |

Being linked hardly separates changed from unchanged functions (44% vs 38%), and shuffling barely changes that, because chain links are dense. The propagated score does carry signal: on its own it is weak (0.114) but more than twice the shuffled control. Added to the text score with a small weight (0.1, the weight notebook 03 picked), it reaches 0.432, against 0.413 shuffled and 0.407 for text alone. RT has to learn that mix itself.

## Arms (`experiments/e32_rule_columns.yaml`, seed 0, vs R0 0.407 and E30 chain_only 0.433)

Runs are numbered arms first, then seeds. SHARD "i/n" runs run k when k % n == i.

| run | arm | view |
|---|---|---|
| 0 | chain_cols | chain >= 0.10, rule tables + columns |
| 1 | chain_cols_shuffled | the same, shortlist relabeled (seed 0) |
| 2 | cols_only | chain >= 0.10 columns, no rule tables |

## Commands

    ~/github/cs224w-run/.venv/bin/python -m pytest -q          # 291 passed, 2 skipped
    source ~/github/cs224w-run/pipeline_scratch/env.sh
    python sanity.py <worktree>   # the scratch script behind the table above: apply_view + rule_evidence on val rows
    # GPU: notebook 04 from branch exp/e32-rule-columns, EXPERIMENT = "e32_rule_columns", SHARD "0/3", "1/3", "2/3"

## Not checked yet

RT's preprocessing (`rt.preprocess.one`) is not installed on the laptop. The four new columns are float64, like `text_score`, so they should be read as numbers. This is the first thing to check in the first GPU run's log.
