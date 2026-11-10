# Milestone draft: model design and RT results (Annie)

For the shared milestone write-up (NeurIPS style, about 2 pages for the whole team). These are the model and RT parts; Abraham's data section and Owen's evaluation section go around them. Results come from `notebooks/04_rt_finetune.ipynb`; the CSVs are in `results/`.

> **Superseded numbers.** Every result below was produced before the issue-text fix (PR #1), when each issue carried another issue's text, and will be replaced by the rerun of `04_rt_finetune.ipynb` on the fixed export. With the fix, on 111 validation and test issues: TF-IDF Recall@1 / 5 / 10 is 0.125 / 0.365 / 0.465, random 0.004 / 0.021 / 0.042, and a perfect ranking of the shortlist reaches 0.475 / 0.756 / 0.821. The model design text is unaffected.

## Model design

**Task as RT sees it.** Each repository is a relational database exported from GREPO's PyG graphs: `files`, `classes` and `functions` (one row per version, with name, signature and code text), the links `calls`, `instantiates`, `inherits` and `cochange` (pairs of functions modified in the same earlier commit), `issues` (issue text) and `candidates` (one row per issue and shortlisted function, with its TF-IDF score and rank). The training table `candidate-changed` asks, for each candidate row, whether the issue's fix changed that function. Splits follow the issue date: the first 80% of each repository's issues for training, the next 10% for validation and the last 10% for test. We rank each issue's candidates by RT's predicted probability and score Recall@1, 5 and 10.

**Relational Transformer.** RT [Ranjan et al. 2025] turns every cell into a token made of its value, column name and table name, samples a context of cells around the row being predicted (following foreign keys, only rows dated before it), and attends over that context with masks that encode the table structure. We use the released RT-J checkpoint (85.6M parameters, pretrained on RelBench databases). Text cells, including issue text and function code, are embedded with `all-MiniLM-L12-v2`.

**Plain RT (rules off) is our baseline.** It scores every candidate independently. The later model adds the three rule mechanisms from the proposal (rule tables, rule-biased attention, rule-consistency loss) and next-function prediction with a Picked table and STOP.

**Fine-tuning.** RT's own recipe: warm start from RT-J, an additive delta regularised toward the pretrained weights, the Muon optimizer (learning rate 5e-4), batches of 256 candidate rows, binary cross-entropy, a running weight average (SWA), and checkpoint selection on validation AUROC. One model is trained jointly on the four repositories (40,837 training candidates) with contexts of 1024 cells. We shorten the published schedule (50,000 steps, about 6.4 A100-hours per task) to 480 steps, about three passes over the training candidates, which took 20 minutes on one A100.

## Results so far

Four repositories (attrs, dynaconf, jupyter-ai, twine), 93 validation and test issues pooled. Recall@K divides by all of an issue's changed functions, including those the shortlist missed. All rows rank the same shortlist except random, which ranks all candidates; both RT rows use contexts of 1024 cells.

| method | R@1 | R@5 | R@10 |
|---|---|---|---|
| random (all candidates) | 0.004 | 0.021 | 0.043 |
| TF-IDF text match | 0.004 | 0.043 | 0.086 |
| RT-J zero-shot | 0.008 | 0.045 | 0.073 |
| **RT-J fine-tuned (plain RT)** | 0.006 | **0.101** | **0.149** |
| perfect ranking of the shortlist (ceiling) | 0.411 | 0.609 | 0.630 |

Recall@10 by split: validation 0.173 fine-tuned against 0.105 TF-IDF; test 0.128 against 0.069.

- **Fine-tuning helps.** Plain RT reaches Recall@10 of 0.149, about 1.7 times TF-IDF on the same shortlist, and is ahead on both validation and test. Candidate AUROC rises from 0.32–0.63 zero-shot to 0.51–0.73 fine-tuned.
- **It beats TF-IDF on three of four repositories.** On twine, the smallest, TF-IDF stays ahead (test Recall@10 0.227 against 0.134), which suggests that where the issue's words match the code, RT does not yet use that match as well as TF-IDF does.
- **Training had not converged.** The best checkpoint was the last one (step 480), and validation AUROC was still rising (48.5 at step 40, 56.5 at step 280), so longer runs should help.
- **The setup is correct.** RT-J reproduces its published zero-shot AUROC on `rel-f1/driver-dnf` (0.8255 against 0.826). Zero-shot RT-J stays below TF-IDF on our task: it was pretrained on business databases, and matching issue text to code is a different signal.
- **The shortlist caps every model.** The TF-IDF shortlist contains 47 to 66% of the changed functions on the three larger repositories, so even a perfect ranker reaches Recall@10 of only 0.63. The proposal's shortlist uses a code-embedding model plus inheritance neighbours. We currently use TF-IDF plus call and co-change neighbours, so improving the shortlist is a next step.
- **Caveat:** 93 issues is a small evaluation set (about 46 per split), so the differences need the significance tests across seeds from the plan before we claim them.

## Next steps (models)

1. Train longer (960 steps or more), and add a code-embedding similarity between each issue and candidate as a column, so RT gets the text match as a number.
2. Re-run plain RT on the improved shortlist and on more repositories, including the unseen-repository test set.
3. Rule tables: add Rules and RuleLinks tables from AMIE and fine-tune again.
4. Rule-biased attention: add a bias \(\sum_r \beta_{t(r)} c_r\) to RT's attention scores through `flex_attention`'s `score_mod`, and build the same layer as a PyG `TransformerConv` with each rule's confidence as an edge feature.
5. Next-function prediction: the Picked table and STOP, trained with Owen's step loss.
6. Decision on Nov 24: keep RT, or switch to the fallback transformer (TransformerConv and HGTConv).
