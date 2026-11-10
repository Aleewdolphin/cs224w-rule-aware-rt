# Milestone draft: model design and RT results (Annie)

For the shared milestone write-up (NeurIPS style, about 2 pages for the whole team). These are the model and RT parts; Abraham's data section and Owen's evaluation section go around them. Numbers marked TBD come from `notebooks/03_rt_finetune_colab.ipynb`.

## Model design

**Task as RT sees it.** Each repository is a relational database exported from GREPO's PyG graphs: `files`, `classes` and `functions` (one row per version, with name, signature and code text), the links `calls`, `instantiates`, `inherits` and `cochange` (pairs of functions modified in the same earlier commit), `issues` (issue text) and `candidates` (one row per issue and shortlisted function, with its TF-IDF score and rank). The training table `candidate-changed` asks, for each candidate row, whether the issue's fix changed that function. Splits follow the issue date: the first 80% of each repository's issues for training, the next 10% for validation and the last 10% for test. We rank each issue's candidates by RT's predicted probability and score Recall@1, 5 and 10.

**Relational Transformer.** RT [Ranjan et al. 2025] turns every cell into a token made of its value, column name and table name, samples a context of cells around the row being predicted (following foreign keys, only rows dated before it), and attends over that context with masks that encode the table structure. We use the released RT-J checkpoint (85.6M parameters, pretrained on RelBench databases). Text cells, including issue text and function code, are embedded with `all-MiniLM-L12-v2`.

**Plain RT (rules off) is our baseline.** It scores every candidate independently. The later model adds the three rule mechanisms from the proposal (rule tables, rule-biased attention, rule-consistency loss) and next-function prediction with a Picked table and STOP.

**Fine-tuning.** RT's own recipe: warm start from RT-J, an additive delta regularised toward the pretrained weights, the Muon optimizer (learning rate 5e-4), batches of 256 candidate rows, binary cross-entropy, a running weight average (SWA), and checkpoint selection on validation AUROC. One model is trained jointly on the four repositories, with contexts of 1024 cells. We shorten the published schedule (50,000 steps, about 6.4 A100-hours per task) to TBD steps, which takes TBD minutes on one L4.

## Results so far

Four repositories (attrs, dynaconf, jupyter-ai, twine), 93 validation and test issues pooled. Recall@K divides by all of an issue's changed functions, including those the shortlist missed.

| method | R@1 | R@5 | R@10 |
|---|---|---|---|
| random (all candidates) | 0.004 | 0.021 | 0.043 |
| TF-IDF text match | 0.004 | 0.043 | 0.086 |
| RT-J zero-shot | 0.002 | 0.006 | 0.034 |
| RT-J fine-tuned (plain RT) | TBD | TBD | TBD |
| perfect ranking of the shortlist (ceiling) | 0.411 | 0.609 | 0.630 |

- **The RT setup is correct.** RT-J reproduces its published zero-shot AUROC on `rel-f1/driver-dnf` (0.8255 against 0.826).
- **Zero-shot RT-J does not transfer to code.** Its candidate AUROC is 0.37 to 0.62 across repositories and splits, and its Recall@10 is below TF-IDF on the same shortlist. RT-J was pretrained on business databases, and matching issue text to code is a different signal, so fine-tuning is needed.
- **Throughput:** about 80 candidates per second on an L4 at a context of 2048 cells.
- **The shortlist caps every model.** The TF-IDF shortlist contains 47 to 66% of the changed functions on the three larger repositories, so even a perfect ranker reaches Recall@10 of only 0.63. The proposal's shortlist uses a code-embedding model plus inheritance neighbours. We currently use TF-IDF plus call and co-change neighbours, so improving the shortlist is a next step.

## Next steps (models)

1. Re-run plain RT on the improved shortlist and on more repositories, including the unseen-repository test set.
2. Rule tables: add Rules and RuleLinks tables from AMIE and fine-tune again.
3. Rule-biased attention: add a bias \(\sum_r \beta_{t(r)} c_r\) to RT's attention scores through `flex_attention`'s `score_mod`, and build the same layer as a PyG `TransformerConv` with each rule's confidence as an edge feature.
4. Next-function prediction: the Picked table and STOP, trained with Owen's step loss.
5. Decision on Nov 24: keep RT, or switch to the fallback transformer (TransformerConv and HGTConv).
