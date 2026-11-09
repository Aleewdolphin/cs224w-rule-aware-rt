# Annie: notes for the 12pm meeting (Sun Nov 8)

## Update from the overnight runs (read this first)

**Four repositories:** twine, jupyter-ai, dynaconf and attrs. That's 363 training, 45 validation and 48 test issues, and all four RelBench exports pass validation. The tox run stalled during its download and was stopped.

Pooled validation and test results (93 issues):

| method | R@1 | R@5 | R@10 |
|---|---|---|---|
| random | 0.004 | 0.021 | 0.043 |
| TF-IDF text match | 0.004 | 0.043 | 0.086 |
| TF-IDF + graph smoothing | 0.004 | 0.041 | 0.069 |

Shortlist coverage, meaning the fraction of changed functions that make it into the shortlist, averaged over validation and test issues:

| repo | candidates per issue | text top 50 | proposal shortlist (top 50 + neighbours, up to 150) | text top-N, same size |
|---|---|---|---|---|
| attrs | 196 | 0.29 | 0.66 | 0.68 |
| jupyter-ai | 333 | 0.22 | 0.47 | 0.50 |
| dynaconf | 2,341 | 0.20 | **0.60** | 0.40 |
| twine | 96 | 0.78 | 1.00 | 1.00 |

**What this means for the team**

1. **The shortlist is the bottleneck.** With TF-IDF retrieval it catches only about 50 to 65% of the changed functions, so no re-ranker (RT included) can do better than that. We need a stronger retriever: the code-embedding model the proposal mentions, or GREPO's precomputed embeddings and query embeddings.
2. **Graph neighbours help the shortlist on big repos.** On dynaconf (2,341 candidates), adding call and co-change neighbours raises coverage from 0.40 to 0.60 at the same shortlist size. That's early evidence for the proposal's idea that links between functions matter. It's one repo, though.
3. **The TF-IDF baselines are weak** (R@10 0.09, against GATv2's 37.7 reported by GREPO). That's expected; they're sanity checks, not competitors.

**RT status**

- `pip install relational-transformer` works on a Mac. RT's preprocessing ran on the twine database on CPU in about 1 minute.
- **RT supports only binary classification and regression**, not ranking. So I added a `candidates` table (one row per issue and shortlisted function, with its TF-IDF score and rank) and a binary task `candidate-changed`. Twine has 6,699 candidates, 4.5% positive, and it passes RelBench validation. Ranking each issue's candidates by RT's probability gives Recall@K. **The team should adopt this format.**
- **RT needs an Ampere-or-newer GPU (L4 or A100)** because its attention runs in bf16. **Colab's free T4 can't run it.** The zero-shot run on CPU froze (it used about 20 seconds of CPU in 7 hours). Use Colab Pro with an L4 or A100, or the Google Cloud credits with an L4.
- **Milestone RT runs:** open `notebooks/02_rt_colab.ipynb` in Colab with an L4 runtime, upload `colab_upload/grepo_relbench.zip` when asked, and Run all (about 30 to 60 minutes, 1 to 2 compute units). It runs RT's quickstart (to check against the published AUROC of 0.826), then zero-shot RT-J on all four repos, with Recall@K next to TF-IDF and the throughput.
- **Fine-tuning cost:** RT's full fine-tuning recipe costs about 6.4 A100-hours per task (four stages plus an 8-seed ensemble). We'll need a lighter recipe; plan it once the Colab run gives the throughput.
- RT's attention uses PyTorch `flex_attention`, which accepts a `score_mod` function. That's a clean place to add the rule bias from proposal equation 3.

## What I have to show

A notebook, `notebooks/01_grepo_pipeline.ipynb`, that runs our pipeline end to end on one real GREPO repository (`twine`) on a laptop CPU in about 25 seconds:

1. Downloads one repo's graph, code, issues and labels from GREPO on ModelScope (about 23 MB, no waiting on the full dataset).
2. Explains the graph: node and edge types, and how it stores code history.
3. Builds the task: issue text, the commit it was filed at, the functions its fix changed, and an 80/10/10 time split.
4. Text baseline (TF-IDF) and a graph baseline (text scores smoothed over calls, siblings and co-change), with Recall@1, 5 and 10.
5. The proposal's shortlist (top 50 text matches plus call and co-change neighbours, up to 150) and its coverage.
6. Exports the repo as a RelBench database (8 tables plus the `issue-functions` task). **It passes RelBench's own validator**, so RT can read it directly.

Figures are in `figures/` and result tables in `results/`.

To open it in Cursor: open the notebook and pick the `.venv` Python kernel (top right). Run all cells.

## Numbers (twine, 85 labelled issues: 67 train, 9 val, 9 test)

| method | val R@10 | test R@10 |
|---|---|---|
| random | 0.10 | 0.08 |
| TF-IDF text match | 0.28 | 0.23 |
| TF-IDF + graph smoothing | 0.11 | 0.21 |

These are pipeline checks, not results: 9 issues per split is too few, and twine is tiny (about 100 candidate functions per issue), so the 150-function shortlist holds almost everything. For reference, GREPO's GATv2 gets 37.7 R@10 across its repos.

## Things I found in the data (useful for Abraham and Owen)

- **Where the data is:** graphs and issues are on ModelScope (`qingpingmomo/Grepo`), not Hugging Face. The Hugging Face repo `MuLabPKU/GREPO` holds only precomputed embeddings (about 480 GB). Full graphs are about 384 GB, so we pick repos rather than download everything. Many small repos are a few MB each.
- **Node types:** 0 directory, 1 other file, 2 Python file, 3 class, 4 function.
- **Edge types:** 0/1 contains, 2/3 calls, 4/5 inherits, 6/7 previous version (each stored in both directions). Not documented by GREPO; I matched them against the node table's columns.
- **Time:** each node is one *version* of an entity, valid from `start` to `end` (commit indices into `<repo>_sha_path.pkl`). A node exists at commit t when `start <= t < end`.
- **Labels:** `anchor_node.json` gives, per issue, `issue_time` and `patch_related_node_ids` (the changed nodes). All 645 labelled nodes in twine exist at their issue's commit. The issue text is in `test_rewriter_prompt.json` under the same key.
- **Gotcha:** the keys index a filtered PR table (`pulldata/<repo>_postpro`) that ModelScope doesn't have for every repo, which is why the prompt file is the easiest place to get the text.
- **Co-change needs no labels:** I mined it from the version history in the graph (functions modified in the same commit). Twine gives 21,441 co-change events from 326 commits. This is a ready-made input for AMIE.
- **Leakage risk for RT:** a node's end time shows that a later commit changed it (possibly the fix itself), so the export leaves it out. Abraham's export should do the same.

## Decisions for the team

1. **What does the milestone report?** Suggestion: this pipeline, the baselines on 3 to 5 repos, the RelBench export, and RT running on it if we get there by Tuesday.
2. **Which repos?** Choose about 10 small-to-medium training repos plus a few held-out repos for the unseen test set. Twine alone is too small.
3. **RT version:** the RT repo now implements **RT-J** (NeurIPS 2026). The original RT our proposal cites is on the `rt-v1` branch. RT-J is maintained and installs with `pip install relational-transformer`. Decide which one, and update the proposal citation if we switch.
4. **GATv2 baseline:** the proposal says we train it; the plan says we only quote 37.7. Pick one.
5. **Table format:** compare my export (below) with Abraham's planned format and agree on one.
6. **Compute:** everyone redeem the course Google Cloud coupon this week. RT needs a GPU (its quickstart targets an A100 or L4); the data work above runs fine on CPU.

### My exported table format (RelBench)

- `files`, `classes`, `functions`: one row per version, with `valid_from`, `previous_version_id`, and enclosing `file_id`, `class_id` and `parent_function_id`.
- `calls` (function to function), `instantiates` (function to class), `inherits` (class to class), `cochange` (function pairs plus commit time).
- `issues` (text, time).
- Task `issue-functions`: a recommendation task from an issue to the list of changed functions, `eval_k: 10`.
- Still to add: `Rules`, `RuleLinks`, `Picked` (week 3).
- GREPO has commit indices, not dates, so times are written as 2010-01-01 plus the commit index in days. RelBench only uses the order.

## My next steps

1. Run the notebook on 3 to 5 more repos (change `REPO`) and merge them.
2. Run RT on the exported database in Colab with a GPU, starting from RT's bring-your-own-data notebook.
3. Week 3: the `Picked` table and next-function prediction.

---

## Paper links

| paper | link | why |
|---|---|---|
| Relational Transformer (Ranjan et al., ICLR 2026) | [arXiv 2510.06377](https://arxiv.org/abs/2510.06377) | our main model |
| RT-J (Ranjan et al., NeurIPS 2026) | [arXiv 2610.17867](https://arxiv.org/abs/2610.17867), [project page](https://star-project.stanford.edu/rt-j) | the checkpoint we actually run |
| Relational Deep Learning (Fey et al., ICML 2024) | [arXiv 2312.04615](https://arxiv.org/abs/2312.04615) | databases as graphs (lecture 12) |
| RelBench (Robinson et al., NeurIPS 2024) | [arXiv 2407.20060](https://arxiv.org/abs/2407.20060) | the database and task format |
| RelBench v2 | [arXiv 2602.12606](https://arxiv.org/abs/2602.12606) | current version of the format |
| GREPO (Wang et al., 2026) | [arXiv 2602.13921](https://arxiv.org/abs/2602.13921) | our dataset and the GATv2 baseline |
| Graphormer (Ying et al., NeurIPS 2021) | [arXiv 2106.05234](https://arxiv.org/abs/2106.05234) | attention bias, the model for our rule bias |
| HGT (Hu et al., WWW 2020) | [arXiv 2003.01332](https://arxiv.org/abs/2003.01332) | paper behind PyG's `HGTConv` (fallback comparison) |
| GATv2 (Brody et al., ICLR 2022) | [arXiv 2105.14491](https://arxiv.org/abs/2105.14491) | GREPO's best baseline |
| FlexAttention (PyTorch blog) | [pytorch.org/blog/flexattention](https://pytorch.org/blog/flexattention/) | how `score_mod` adds a bias to attention scores, where the rule bias goes |

Docs: [RelBench BYOD guide](https://github.com/stanford-star/relbench/blob/main/byod/README.md), [RT repo](https://github.com/stanford-star/relational-transformer), [PyG `TransformerConv`](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.TransformerConv.html), [PyG `HGTConv`](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.HGTConv.html).

## Reading guide (about 2 hours, in this order)

**1. RelBench bring-your-own-data guide (30 min, most important).**
[github.com/stanford-star/relbench/blob/main/byod/README.md](https://github.com/stanford-star/relbench/blob/main/byod/README.md)
This is the format RT reads and what my notebook exports. Look for:
- The folder layout: `manifest.yaml`, `db/<table>.parquet`, `tasks/<task>/`.
- The key contract: rows sorted by time, primary keys `0..n-1`, foreign keys as row indices.
- The three task kinds. Ours is `external` with task type `recommendation`.
- How `val_timestamp` and `test_timestamp` cut the data.

**2. RT repo README and its two notebooks (30 min).**
[github.com/stanford-star/relational-transformer](https://github.com/stanford-star/relational-transformer)
- Quickstart: evaluates the released RT-J checkpoint on `rel-f1/driver-dnf` with no training (AUROC 0.826 on an A100).
- BYOD notebook: builds a database, preprocesses it and predicts. This is the template for running RT on our export.
- `examples/finetune/` for per-task fine-tuning, and `examples/preprocess/` for turning the database into RT's tensors.
- Note the dev environment is Linux only, so use Colab rather than your Mac.

**3. RT paper, Ranjan et al., ICLR 2026, arXiv 2510.06377 (40 min).**
Focus on what we change:
- How each cell becomes a token tagged with its column and table names.
- The attention masks (which cells may attend to which). Our rule mask and confidence bias (proposal equation 3) get added here.
- How a prediction row is sampled with its context. This decides how the shortlist and `Picked` table enter.
- Also skim the RT-J page (star-project.stanford.edu/rt-j) to see what changed.

**4. GREPO paper, arXiv 2602.13921 (20 min).**
- How graphs and labels are built (matches the notes above).
- The GATv2 setup and its 37.7 R@10, and which repos form their eval set (`configs/repos/` in their GitHub repo).

**5. Later (week 4): Graphormer (Ying et al., NeurIPS 2021) attention bias, and the PyG docs for `TransformerConv` (edge features in attention) and `HGTConv`.**
