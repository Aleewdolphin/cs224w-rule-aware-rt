# Rule-Aware Relational Transformers for Repository-Level Issue Localization

CS224W project by Abraham Alappat, Owen Jung and Annie Lee. Given a GitHub issue, rank the functions its fix will change, using the GREPO benchmark and the Relational Transformer (RT).

## What's here

| path | what |
|---|---|
| `notebooks/01_grepo_pipeline.ipynb` | Data pipeline on one GREPO repository (CPU, about a minute): download, decode the code graph, build issues and labels with a time split, TF-IDF and graph baselines (Recall@K), the shortlist, and export as a RelBench database. Set `GREPO_REPO=<repo>` to run another repository. |
| `notebooks/runs/` | The pipeline run on twine, jupyter-ai, dynaconf and attrs. |
| `notebooks/02_rt_colab.ipynb` | Colab, L4 or A100 GPU: RT's quickstart, then zero-shot RT-J on the four repositories with Recall@K. Upload `colab_upload/grepo_relbench.zip` when asked. |
| `notebooks/03_rt_finetune_colab.ipynb` | Colab, L4 or A100 GPU, about 1 to 1.5 hours on an L4: fine-tunes RT-J on the four repositories' training issues (plain RT, rules off) and scores Recall@K against zero-shot RT-J and TF-IDF. Built by `scripts/build_03_finetune.py`. |
| `colab_upload/grepo_relbench.zip` | The four RelBench databases written by notebook 01. |
| `results/`, `figures/` | Baseline and RT results, and plots. |
| `notes/milestone_annie_draft.md` | Draft of the model and RT sections of the milestone. |
| `notes/annie_meeting_notes.md` | Findings, decisions for the team, paper links and reading guide. |
| `CS224W Project Plan.txt`, `cs224W_Project_Proposal-3.pdf` | Plan and proposal. |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/01_grepo_pipeline.ipynb
```

RT itself needs an Ampere-or-newer GPU (L4, A100); use `notebooks/02_rt_colab.ipynb` in Colab.
