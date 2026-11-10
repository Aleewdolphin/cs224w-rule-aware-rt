# Milestone draft: model design and RT results (Annie)

For the shared milestone write-up (NeurIPS style, about 2 pages for the whole team). These are the model and RT parts; Abraham's data section and Owen's evaluation section go around them. Results come from `notebooks/04_rt_finetune.ipynb`; the CSVs are in `results/` (`rt_finetune_{plain,rules}_ctx1024_steps480.csv` and the matching `rt_finetune_auroc_*` files). `rt_finetune_ctx1024_steps480.csv`, `rt_finetune_auroc_ctx1024_steps480.csv` and `rt_zero_shot_ctx2048*.csv` predate the issue-text fix (PR #1) and are superseded.

## Model design

**Task as RT sees it.** Each repository is a relational database exported from GREPO's PyG graphs: `files`, `classes` and `functions` (one row per version, with name, signature and code text), the links `calls`, `instantiates`, `inherits` and `cochange` (pairs of functions modified in the same earlier commit), `issues` (issue text) and `candidates` (one row per issue and shortlisted function, with its TF-IDF score and rank). The training table `candidate-changed` asks, for each candidate row, whether the issue's fix changed that function. Splits follow the issue date: the first 80% of each repository's issues for training, the next 10% for validation and the last 10% for test. We rank each issue's candidates by RT's predicted probability and score Recall@1, 5 and 10.

**Relational Transformer.** RT [Ranjan et al. 2025] turns every cell into a token made of its value, column name and table name, samples a context of cells around the row being predicted (following foreign keys, only rows dated before it), and attends over that context with masks that encode the table structure. We use the released RT-J checkpoint (85.6M parameters, pretrained on RelBench databases). Text cells, including issue text and function code, are embedded with `all-MiniLM-L12-v2`.

**Plain RT (rules off) is our baseline.** It scores every candidate independently. The later model adds the three rule mechanisms from the proposal (rule tables, rule-biased attention, rule-consistency loss) and next-function prediction with a Picked table and STOP.

**Fine-tuning.** RT's own recipe: warm start from RT-J, an additive delta regularised toward the pretrained weights, the Muon optimizer (learning rate 5e-4), batches of 256 candidate rows, binary cross-entropy, a running weight average (SWA), and checkpoint selection on validation AUROC. One model is trained jointly on the four repositories (44,040 training candidates) with contexts of 1024 cells. We shorten the published schedule (50,000 steps, about 6.4 A100-hours per task) to 480 steps, about three passes over the training candidates, which took about 21 minutes on one GPU.

**Rule tables (first rule mechanism).** The rules variant adds AMIE's `rules` table (5 one-link rules per repository, mined on training fixes only) and `rule_links` (one row per issue, rule and linked function pair, 31k to 153k rows per repository) to each database. RT reads them like any other table; nothing else changes.

## Results so far

Four repositories (attrs, dynaconf, jupyter-ai, twine), 111 validation and test issues pooled (55 validation, 56 test). Recall@K divides by all of an issue's changed functions, including those the shortlist missed. All rows rank the same shortlist except random, which ranks all candidates; all RT rows use contexts of 1024 cells and are one training run each.

| method | R@1 | R@5 | R@10 |
|---|---|---|---|
| random (all candidates) | 0.004 | 0.021 | 0.042 |
| TF-IDF text match | **0.125** | **0.365** | **0.465** |
| RT-J zero-shot | 0.038 | 0.170 | 0.255 |
| RT-J fine-tuned, plain | 0.105 | 0.303 | 0.442 |
| RT-J fine-tuned, with rule tables | 0.104 | 0.293 | 0.438 |
| perfect ranking of the shortlist (ceiling) | 0.475 | 0.756 | 0.821 |

Recall@10 by split (validation / test): TF-IDF 0.524 / 0.407, plain RT 0.526 / 0.359, RT with rule tables 0.515 / 0.362.

Recall@10 of fine-tuned RT by repository, plain → with rule tables:

| repo | test | validation |
|---|---|---|
| attrs | 0.570 → 0.505 | 0.627 → 0.559 |
| dynaconf | 0.205 → 0.231 | 0.401 → 0.368 |
| jupyter-ai | 0.314 → 0.298 | 0.465 → 0.457 |
| twine | 0.389 → 0.492 | 0.667 → 0.767 |

- **Fine-tuning helps a lot, but plain RT does not yet beat TF-IDF.** Recall@10 rises from 0.255 zero-shot to 0.442, against 0.465 for TF-IDF. RT matches TF-IDF on validation (0.526 against 0.524) and trails it on test (0.359 against 0.407). Candidate AUROC rises from 0.51–0.73 zero-shot to 0.60–0.85 fine-tuned.
- **Why TF-IDF is hard to beat here.** Many issues name the function or file they are about, which exact token matching rewards. RT sees issue and code text only as MiniLM sentence embeddings of roughly the first 128 tokens, and its loss scores each candidate on its own instead of ranking an issue's candidates against each other. Checkpoints are also chosen by AUROC, not Recall@10.
- **Rule tables alone do not change the pooled result** (Recall@10 0.438 against 0.442, well within noise for 111 issues). They help twine (test 0.389 → 0.492) and hurt attrs (0.570 → 0.505). This fits the AMIE analysis: there are only 5 one-link rules per repository, 80–90% of rule links are `sameClass`, which RT already sees through `functions.class_id`, and with 365–994 rule links per issue they compete for the 1024-cell context. This motivates filtering the links and the other two rule mechanisms (rule-biased attention and the consistency loss), which let the model weight rules instead of reading them as plain rows.
- **Training is short.** The plain run's best checkpoint was step 280 and the rules run's was step 480 (its last), so the rules run in particular may improve with more steps.
- **The setup is correct.** RT-J reproduces its published zero-shot AUROC on `rel-f1/driver-dnf` (0.8255 against 0.826), and RT's preprocessing reads our time columns as timestamps, so it hides rows dated after each prediction.
- **The shortlist caps every model.** A perfect ranking of the shortlist reaches Recall@10 of 0.821, so the gap between the models and the ceiling (about 0.36) is much larger than the gaps between models.
- **Caveat:** 111 issues is a small evaluation set and each RT row is one run, so the differences between the RT variants need the significance tests across seeds from the plan before we claim them.

## Next steps (models)

1. Fuse RT and TF-IDF rankings (reciprocal rank fusion), since they win on different repositories.
2. Choose checkpoints by validation Recall@10 instead of AUROC, train longer, and add a ranking loss over each issue's candidates (Owen's step loss).
3. Rule tables: filter `sameClass` and other dense, low-confidence links, and export the strong two-relation rules (e.g. overrides and same file, confidence 0.93).
4. Rule-biased attention: add a bias \(\sum_r \beta_{t(r)} c_r\) to RT's attention scores through `flex_attention`'s `score_mod`, and build the same layer as a PyG `TransformerConv` with each rule's confidence as an edge feature.
5. Next-function prediction: the Picked table and STOP, trained with Owen's step loss.
6. Decision on Nov 24: keep RT, or switch to the fallback transformer (TransformerConv and HGTConv).
