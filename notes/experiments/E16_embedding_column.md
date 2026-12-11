# E16: an embedding score as a column of `candidates`

## The sheet row (tab "Next experiments", row E16)

- Title: "Code-embedding similarity as a candidate column". Round: "R1 gate (later), then R4". Where: "1 Text match, then 5a RT inputs".
- Question: "Does a meaning-based text score find changed functions TF-IDF misses, and does RT use it?"
- New arm: "emb_score = cosine(issue, function) from one open code-embedding model. Control: emb_score shuffled within each issue".
- Hypothesis: "it ranks some changed functions that TF-IDF ranks below 150 into the top 150".
- Decision rule: "Gate first. Then adopt if the paired CI on val excludes 0 against the baseline AND the shuffled column". Seeds: "1 to screen, 3 if it passes".
- Notes: "Abe wants to discuss first. Not a course technique. RT's own encoder untouched. Needs an install or a Colab session."

Where this differs from the row:

- **Model.** Not a code-embedding model: no installs were allowed, so the score uses `all-MiniLM-L12-v2`, the small general-purpose sentence model RT already uses for its text cells (already on the rented machines). A code model might do better. That is a separate question.
- **Hypothesis.** The shortlist is fixed at 150 TF-IDF candidates, so a column on `candidates` cannot bring in functions TF-IDF ranks below 150. The gate below therefore asks the in-shortlist version: does emb put changed functions into the top 10 that TF-IDF leaves out?
- **Baseline.** The sheet says W3 (the Round 3 winner) on the GPU. W3 is not chosen yet, so this run compares with R0 (plain, 0.407 seed 0).
- **Round.** The file says R4. The gate was run now, without a model.

## How the score is computed, and where

- Text: `issues.text` for the issue and `functions.code` for each shortlisted function. These are the same cells RT embeds (RT embeds each text cell on its own). Each is cut to 4,000 characters, and the model itself truncates at **128 word pieces**. So for most functions only the signature and the first lines count.
- Model: `sentence-transformers/all-MiniLM-L12-v2` (sentence-transformers 6.3.0), on the CPU of rented machine pod-ctxplain (12 cores, nice 19, GPU untouched, HF cache read offline). Each unique text was embedded once (13,073 texts in total), with unit-normalised vectors. `emb_score` is their dot product, which equals the cosine. The run took about 80 s.
- Rows: 129,267 (issue, function) pairs, which is every row of `candidates` in the six dev6 exports: attrs 14,386, dynaconf 20,581, flask 11,611, jupyter-ai 16,561, poetry 59,897, twine 6,231. No labels were read.
- File: `data/emb_scores/emb_scores_dev6.parquet` (0.96 MB, committed). Columns: export_id, issue_id, function_id, emb_score (float32). It is keyed by export id, so it serves dev6 and dev6_2link, which use the same exports. An export not in the file is refused. Remake it with `scripts/e16_embed_scores.py` (steps texts / embed / pack).
- View keys (`rule_aware_rt/runs.py`, `rule_aware_rt/emb_column.py`):
  - `emb_column: true` adds `emb_score` and `emb_rank` (1 = most similar in the issue, ties broken by text_rank) to `candidates`.
  - `emb_shuffle_seed: n` permutes emb_score within each issue (rows sorted by function_id, numpy seeded with (n, issue_id)), then recomputes emb_rank.
  - View labels: `plain+emb` and `plain+emb_shuffle0`.
  - Both keys are off by default. All 12 existing experiment files keep their config hashes and view labels (checked against 6ac9574).

## Gate (no model; validation only: 104 issues, 13,834 candidates, 301 changed on the shortlist)

Every ranking breaks ties by TF-IDF rank. Recall@10 divides by n_gold. The CI is a 95% paired bootstrap over issues against TF-IDF.

| ranking | real R@10 | real vs TF-IDF [CI] | permuted R@10 |
|---|---|---|---|
| TF-IDF text score alone | 0.407 | | |
| emb_score alone | 0.253 | -0.153 [-0.235, -0.070] | 0.072 |
| z(text) + 0.25 z(emb) | 0.415 | +0.008 [-0.006, +0.031] | 0.373 |
| z(text) + 0.5 z(emb) | **0.433** | +0.026 [-0.013, +0.070] | 0.334 |
| z(text) + 1.0 z(emb) | 0.404 | -0.003 [-0.053, +0.050] | 0.263 |
| rank fusion 1/(60+r) | 0.353 | -0.053 [-0.119, +0.015] | 0.195 |

At shortlist level, of the 301 changed functions:

- 106 are in TF-IDF's top 10, 71 in emb's top 10, and 44 in both.
- **27 are in emb's top 10 but not TF-IDF's.** The permuted column puts 15 there by chance.
- 62 are in TF-IDF's top 10 but not emb's.
- Mean emb_score is 0.352 for changed functions and 0.250 for unchanged ones.

**Verdict: a weak pass.** The score carries real signal: alone it reaches 0.253, against 0.072 when permuted. It is also partly complementary to TF-IDF: 27 changed functions reach emb's top 10 without TF-IDF's, against 15 by chance. But it is weaker than TF-IDF on its own. The best fixed mix (+0.026 at weight 0.5) was picked on these same issues, and its CI includes 0. So there is a reason to let RT learn the mix, but no promise of a gain.

## Arms (`experiments/e16_embedding_column.yaml`, dev6, rt-j, ctx 1024, 960 steps, seed 0, vs R0 0.407)

Runs are numbered arms first, then seeds. SHARD "i/n" runs run k when k % n == i.

| run | arm | view |
|---|---|---|
| 0 | emb_col | `{tables: plain, emb_column: true}` |
| 1 | emb_col_permuted | `{tables: plain, emb_column: true, emb_shuffle_seed: 0}` |

## Commands

    ~/github/cs224w-run/.venv/bin/python -m pytest -q                 # 298 passed, 2 skipped
    source ~/github/cs224w-run/pipeline_scratch/env.sh
    ~/github/cs224w-run/.venv/bin/python scripts/e16_gate.py          # the gate table above
    # GPU: notebook 04 / the runner from branch exp/e16-embedding, EXPERIMENT = "e16_embedding_column", SHARD "0/2", "1/2"

## Limits

- One small, general-purpose sentence model (not trained on code). Function text is cut at 128 word pieces, and issue text is cut the same way.
- One seed. The gate weights were picked on the same validation issues they are reported on.
- RT's preprocessing is not installed on the laptop. The two new columns are float64 and int64, like text_score and text_rank, so they should be read as numbers. Check the first GPU run's log for that.
