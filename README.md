# Rule-Aware Relational Transformers for Repository-Level Issue Localization

CS224W project by Abraham Alappat, Owen Jung and Annie Lee. Given a GitHub issue, rank the functions its fix will change, using the GREPO benchmark and the Relational Transformer (RT).

## What's here

| path | what |
|---|---|
| `rule_aware_rt/` | **The single source of Recall@K and reporting helpers (`metrics.py`) and of every training loss (`losses.py`)**, see below; `issue_training.py` is the training loop on whole issues (notebook 06). |
| `tests/` | Unit tests (`pytest`): the metrics, brute-force checks of both losses against the semantic-loss paper's Definition 1, the rule-table glue, and a check that the Colab notebooks embed the current package. |
| `scripts/sync_colab_package.py` | Copies `rule_aware_rt/` into one generated cell of each Colab notebook (02, 04 and 06). Rerun it after changing the package. |
| `notebooks/01_grepo_pipeline.ipynb` | Data pipeline on one GREPO repository (CPU, about a minute): download, decode the code graph, build issues and labels with a time split, TF-IDF and graph baselines (Recall@K), the shortlist, and export as a RelBench database. Set `GREPO_REPO=<repo>` to run another repository. |
| `notebooks/runs/` | The executed copies of notebook 01 (one per repository) and notebook 03 (one per rule pool), saved by `scripts/build_data.py`. |
| **`notes/pipeline.md`** | **How to build data, run an experiment, evaluate and record results** (the experiment pipeline). Start here. |
| `scripts/build_data.py` | Runs notebook 01 once per repository and notebook 03 once per rule pool, names and fingerprints the builds, writes `datasets/<name>.yaml`, publishes to the shared Drive folder. |
| `scripts/evaluate.py`, `notebooks/05_evaluate.ipynb` | The one evaluator: Recall@1/5/10 per arm from the run folders on Drive, paired tests, and the results record `results/master/`. The notebook is built by `scripts/build_05_evaluate.py`. |
| `scripts/check_setup.py`, `notebooks/00_check_setup.ipynb` | Checks one person's setup: checkout, packages, Drive folder, builds and datasets. |
| `scripts/check_pipeline.py` | Tests the whole pipeline on a laptop with a scratch Drive folder and a stub model (no GPU). |
| `configs/pools.yaml`, `datasets/`, `experiments/` | Rule pools; which exports and rule build make up a dataset; one file per experiment (dataset, model settings, arms, seeds). |
| `rule_aware_rt/runs.py`, `rule_aware_rt/evaluation.py`, `rule_aware_rt/ledger.py` | The bookkeeping, the evaluator and the results ledger (`CS224W/runs_rounds/results.csv`) behind those scripts and notebooks. Imported from a clone of the repository, not embedded in the Colab notebooks. |
| `notebooks/03_amie_rules.ipynb` | AMIE 4.0.0 rule mining on the training fixes of all exported repositories (pooled and per repo), the `rules` and `rule_links` tables written back into each RelBench export, the confidence threshold tuned on validation with a rule-propagation baseline, and shortlist coverage with rule neighbours. Needs Java and the AMIE jar (see CONTRIBUTING.md). Built by `scripts/build_03_amie.py`; edit the script, not the notebook. Run by `scripts/build_data.py --rules` it writes a separate rule build instead of changing the exports. |
| `notebooks/02_rt_colab.ipynb` | Colab, L4 or A100 GPU: RT's quickstart, then zero-shot RT-J on the four repositories with Recall@K. Needs `grepo_relbench.zip` from the team Google Drive folder (see CONTRIBUTING.md). |
| `notebooks/04_rt_finetune.ipynb` | Colab, A100 or L4 GPU: fine-tunes RT-J on the four repositories' training issues and scores Recall@K against zero-shot RT-J and TF-IDF. `VARIANT = "plain"` uses `grepo_relbench_plain.zip` (notebook 01 only, the plain RT baseline); `"rules"` uses `grepo_relbench.zip` (with notebook 03's rule tables). Built by `scripts/build_04_finetune.py`; edit the script, not the notebook. With `EXPERIMENT = "<name>"` it instead runs `experiments/<name>.yaml` and saves one run folder per run on Drive, in `CS224W/runs_rounds/` (`notes/pipeline.md`); `EXPERIMENT = None`, the default, is the old way. |
| `notebooks/06_rt_issue_train.ipynb` | Colab, A100 or L4 GPU: fine-tunes RT-J with the training step that scores whole issues (`rule_aware_rt/issue_training.py`), which every loss except plain BCE needs. Set `VARIANT` (export) and `LOSS` (`PLAIN_RT`, `RT_NO_RULES`, `RT_WITH_RULES`); selects the checkpoint by validation Recall@10, resumes from Drive, and saves Recall@K per issue plus every candidate's score. Built by `scripts/build_06_issue_train.py`; edit the script, not the notebook. |
| `notes/milestone_annie_draft.md` | Draft of the model and RT sections of the milestone. |
| `results/`, `figures/` | Baseline results and plots; `results/amie/` holds the mined rule lists, `results/amie_*.csv` and `results/rule_*.csv` the rule counts, rule propagation and coverage. |
| `notes/semantic_loss_design.md` | How the semantic losses adapt the paper, how the rule tables feed the rule loss, and open decisions. |
| `notes/rt_vs_baselines.md` | Fine-tuned RT against every baseline with paired tests, and where Recall@10 is lost (K cap, shortlist, ranking). Built by `scripts/compare_rt_baselines.py`. |
| `notes/annie_meeting_notes.md` | Findings, decisions for the team, paper links and reading guide. |
| `CS224W Project Plan.txt`, `cs224W_Project_Proposal-3.pdf` | Plan and proposal. |

## Baseline and experiments

Team decision (Nov 10): **the only baseline is fine-tuned RT without rules** (notebook 04, `VARIANT = "plain"`). We do not train any other baseline architecture for task evaluation; TF-IDF and zero-shot RT-J stay in the notebooks as reference rows, and notebook 01's TF-IDF builds the shortlist every model reranks.

| run | notebook 04 `VARIANT` | loss config (`rule_aware_rt.losses`) | role |
|---|---|---|---|
| fine-tuned RT, no rules | `"plain"` | `PLAIN_RT` | **the baseline** |
| + semantic loss, still no rules | `"plain"` | `RT_NO_RULES` | ablation: what the loss adds without rules |
| + rule tables | `"rules"` | `PLAIN_RT` | ablation: rule tables only |
| + rule tables + consistency loss (+ rule attention) | `"rules"` | `RT_WITH_RULES` | full model |

Every run reranks the same shortlist and is scored with `rule_aware_rt.metrics`. The two `PLAIN_RT` rows run in notebook 04 today with RT's own training loop, which samples candidates one at a time. The semantic-loss rows need a training step that scores whole issues together: notebook 06 (`rule_aware_rt/issue_training.py`) runs all four rows that way, retraining the baseline in the same loop so the rows differ only in the loss and the export.

## Recall@K and the training losses: one source

Every notebook, script and model computes Recall@K and its training loss through the `rule_aware_rt` package. `rule_aware_rt/metrics.py` and `rule_aware_rt/losses.py` are the two hubs, written to be read top to bottom. Do not write another copy; if you need something new (for example Hit@K), add it to the package with a test.

| function | use it for |
|---|---|
| `recall_at_k`, `recall_at_ks` | a full ranking of function ids against the gold set (notebook 01) |
| `recall_at_k_from_labels`, `recall_at_ks_from_labels` | a scored shortlist with 0/1 labels, such as RT on `candidate-changed` (notebooks 02, 04 and 06). Pass `n_gold` so changed functions the shortlist missed still count, and `text_rank` as `tiebreak` |
| `batched_recall_at_k` | quick torch monitoring during training; report final numbers with the NumPy functions, which break ties deterministically |
| `rank_by_score`, `random_recall_at_k` | deterministic ranking (ties by id), and the random-ranking expectation |
| `ceiling_recall_at_k` | the best Recall@K a perfect reranker of the shortlist can reach; report it next to every RT number |
| `paired_comparison` | whether "A beats B" holds on the same issues: mean difference, 95% bootstrap interval, wins / ties / losses, Wilcoxon p |

Recall@K for an issue is the number of its changed functions in the top K divided by **all** of its changed functions, including any the shortlist missed (proposal eq. 1).

**The training loss** is a task loss plus optional semantic losses (Xu et al. 2018, adapted to soft knowledge), all set by one `LossConfig`:

| part | function | what it does |
|---|---|---|
| task loss | `bce_loss` | binary cross-entropy per candidate: what the Nov 10 baseline ran (RT's `loss_fn="bce"`), and every preset's default |
| task loss | `listwise_loss` | softmax over the issue's candidates; matches Recall@K. Use as `task_loss="bce+listwise"` |
| semantic | `count_semantic_loss` | "a fix changes 1 to 10 shortlisted functions"; needs no rules |
| semantic | `rule_semantic_loss` | "if g changes, f changes too", per AMIE rule link |

**Is BCE right for the baseline?** Yes for now, and the semantic losses are add-ons, not replacements. BCE is itself the semantic loss of "the changed functions are exactly the gold set", and a semantic loss without labels says how many functions change, never which. BCE's real weakness is that it scores candidates one at a time while Recall@K ranks them against each other; `task_loss="bce+listwise"` adds a ranking term and keeps the probabilities the semantic losses need. Once we train with our own per-issue step, compare `"bce"` and `"bce+listwise"` on the plain variant by validation Recall@10 before any rule run, then use the winner for the baseline and every rule variant. The full reasoning is at the top of `rule_aware_rt/losses.py`.

**Semantic losses: which one works in which experiment**

| loss or preset | needs rule tables? | RT, no rules | RT, with rules |
|---|---|---|---|
| `count_semantic_loss`: "a fix changes 1 to 10 shortlisted functions" | no | **yes** | yes |
| `rule_semantic_loss`: "if g changes, f changes too", per rule link | yes | no | yes |
| `PLAIN_RT` | no | the baseline: no semantic loss | rule tables only |
| `RT_NO_RULES` | no | **count loss only** | |
| `RT_WITH_RULES` | yes | | count loss + rule loss (skips `sameClass` links by default) |

```python
from rule_aware_rt.losses import PLAIN_RT, RT_NO_RULES, RT_WITH_RULES, rule_links_by_issue, training_loss_over_issues

loss = training_loss_over_issues(logits_per_issue, labels_per_issue, PLAIN_RT)       # the baseline (BCE only)
loss = training_loss_over_issues(logits_per_issue, labels_per_issue, RT_NO_RULES)    # VARIANT "plain"
links = rule_links_by_issue(db["rule_links"], db["rules"], db["candidates"], RT_WITH_RULES)
loss = training_loss_over_issues(logits_per_issue, labels_per_issue, RT_WITH_RULES, [links[i] for i in issue_ids])
cfg = RT_WITH_RULES.replace(task_loss="bce+listwise", rule_weight=0.05, rule_exclude_templates=())
```

`rule_links_by_issue` reads notebook 03's `rules` and `rule_links` tables: a row (f = `function_id`, g = `other_function_id`) means "if the fix changes g, it also changes f". Section 0 of `rule_aware_rt/losses.py` walks through the whole path from AMIE to the loss.

**Where the code comes from in each place**

- Notebook 01 and local scripts import it from the project root (or `pip install -e .`).
- Colab notebooks 02, 04 and 06 cannot install our private repository, so each carries a generated copy of the package in one cell near the top. After changing anything in `rule_aware_rt/`, run `python scripts/sync_colab_package.py` and commit the updated notebooks; `pytest` fails until you do.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .   # optional; the notebooks also find the package from the project root
pytest            # unit tests, doctests and the Colab-notebook sync check
jupyter notebook notebooks/01_grepo_pipeline.ipynb
```

RT itself needs an Ampere-or-newer GPU (L4, A100); use `notebooks/02_rt_colab.ipynb` in Colab.
