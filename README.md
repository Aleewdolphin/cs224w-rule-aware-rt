# Rule-Aware Relational Transformers for Repository-Level Issue Localization

CS224W project by Abraham Alappat, Owen Jung and Annie Lee. Given a GitHub issue, rank the functions its fix will change, using the GREPO benchmark and the Relational Transformer (RT).

## What's here

| path | what |
|---|---|
| `notebooks/01_grepo_pipeline.ipynb` | Data pipeline on one GREPO repository (CPU, about a minute): download, decode the code graph, build issues and labels with a time split, TF-IDF and graph baselines (Recall@K), the shortlist, and export as a RelBench database. Set `GREPO_REPO=<repo>` to run another repository. |
| `notebooks/runs/` | The pipeline run on twine, jupyter-ai, dynaconf and attrs. |
| `notebooks/03_amie_rules.ipynb` | AMIE 4.0.0 rule mining on the training fixes of all exported repositories (pooled and per repo), the `rules` and `rule_links` tables written back into each RelBench export, the confidence threshold tuned on validation with a rule-propagation baseline, and shortlist coverage with rule neighbours. Needs Java and the AMIE jar (see CONTRIBUTING.md). |
| `notebooks/02_rt_colab.ipynb` | Colab, L4 or A100 GPU: RT's quickstart, then zero-shot RT-J on the four repositories with Recall@K. Needs `grepo_relbench.zip` from the team Google Drive folder (see CONTRIBUTING.md). |
| `notebooks/04_rt_finetune.ipynb` | Colab, A100 or L4 GPU: fine-tunes RT-J on the four repositories' training issues and scores Recall@K against zero-shot RT-J and TF-IDF. `VARIANT = "plain"` uses `grepo_relbench_plain.zip` (notebook 01 only, the plain RT baseline); `"rules"` uses `grepo_relbench.zip` (with notebook 03's rule tables). Built by `scripts/build_04_finetune.py`. |
| `notes/milestone_annie_draft.md` | Draft of the model and RT sections of the milestone. |
| `results/`, `figures/` | Baseline results and plots; `results/amie/` holds the mined rule lists, `results/amie_*.csv` and `results/rule_*.csv` the rule counts, rule propagation and coverage. |
| `notes/rt_vs_baselines.md` | Fine-tuned RT against every baseline with paired tests, and where Recall@10 is lost (K cap, shortlist, ranking). Built by `scripts/compare_rt_baselines.py`. |
| `notes/annie_meeting_notes.md` | Findings, decisions for the team, paper links and reading guide. |
| `CS224W Project Plan.txt`, `cs224W_Project_Proposal-3.pdf` | Plan and proposal. |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/01_grepo_pipeline.ipynb
```

RT itself needs an Ampere-or-newer GPU (L4, A100); use `notebooks/02_rt_colab.ipynb` in Colab.
