# E25: sampler settings (how RT picks the rows of a context)

Sheet row E25, round R2, owner Abe. Settings only, no model code.

## Why

RT does not read a whole database. For each target row its sampler (compiled Rust, `rt.rustler`, no source in the
package) builds a context of 1024 cells: a breadth-first search (BFS) from the target fills the first
`local_ctx` cells, taking at most `bfs_width` of the rows that point at a row (its children, for example the
`rule_links` rows of a function), the latest first when `prefer_latest`; random walks (`num_walks`, length 20) fill
the rest. At notebook 04's scoring settings (local context 256, width 32, latest first, 10,000 walks) only 0.71% of
a target's own chain rule links in its issue reach the context. Rule tables the model never sees cannot help it.

## The setting

Experiment files take an optional `sampler:` block (`rule_aware_rt/runs.py`, `SAMPLER_DEFAULTS`):

| key | default (= notebook 04 until now) | used for |
|---|---|---|
| `local_ctx` | 256 | scoring and checkpoint selection |
| `bfs_width` | 32 | scoring and checkpoint selection |
| `prefer_latest` | true | scoring and checkpoint selection |
| `num_walks` | 10000 | scoring (checkpoint selection keeps 1,000) |
| `train_local_ctx` | [128, 256, 512, 1024] (values above `model.ctx` dropped) | training: one drawn per context |
| `train_bfs_width` | [16, 64, 256] | training |
| `train_prefer_latest` | [false, true] | training |

A file without the block runs exactly as before and keeps its config hash (checked: chain_rules `1ae6a8f4543aecd2`,
two_link_rules `a0003b8c8970f7c2`, same as on aa81db4). The block is per experiment, not per arm, so each sampler
setting has its own file.

## Counts (validation targets only, chain >= 0.10 view of dev6_2link, 13,834 targets, 301 changed; context seed 0)

"Own links": rule_links rows of the target's issue with the target function as f or g (68,832 in all).

| setting (scoring) | own links sampled | own, changed functions | targets with >=1 own link (of those with any) | rule_links rows / context | contexts with >=1 | functions / files / classes / candidates, % of cells |
|---|---|---|---|---|---|---|
| today: local 256, width 32 | 488 (0.71%) | 0.16% | 5.9% | 2.33 | 65.6% | 71.4 / 14.4 / 8.6 / 2.3 |
| width 256 | 0.20% | 0.10% | 2.0% | 2.34 | 65.9% | same as today |
| width 8 | 0.85% | 0.63% | 7.3% | 1.98 | 65.9% | same as today |
| no latest-first | 0.71% | 0.16% | 5.9% | 3.02 | 87.8% | 69.5 / 15.5 / 8.9 / 2.2 |
| local 512 | 1.68% | 0.52% | 12.1% | 2.04 | 76.2% | 61.4 / 21.8 / 12.7 / 1.5 |
| **A: local 1024** | **2,761 (4.01%)** | 2.35% | 19.9% | 2.00 | 76.1% | 55.4 / 26.6 / 14.9 / 0.9 |
| local 1024, width 256 | 1.74% | 0.52% | 9.3% | 1.95 | 75.8% | 55.4 / 26.8 / 14.9 / 0.9 |
| **B: local 1024, width 8** | 2,597 (3.77%) | **2.72%** | **25.3%** | 1.81 | 75.6% | 55.4 / 26.5 / 15.0 / 0.9 |
| local 1024, width 16 | 3.85% | 2.51% | 22.1% | 1.92 | 75.8% | 55.5 / 26.6 / 14.9 / 0.9 |
| local 1024, width 4 | 3.03% | 2.98% | 24.4% | 1.73 | 76.0% | 55.4 / 26.5 / 15.0 / 0.9 |
| local 1024, width 8, no latest-first | 3.77% | 2.72% | 25.3% | 1.93 | 78.7% | 54.9 / 26.8 / 15.1 / 1.0 |

rule_links stay about 0.6% of cells and rules about 0.7% in every setting. A whole-BFS context (local 1024)
displaces function rows (71% to 55% of cells) in favour of files (14% to 27%) and classes (9% to 15%); the target's
own candidate row and function row are in every context in every setting.

## Verdict

The best exposed setting raises the share of the target's own rule links about 5.6 times (0.7% to 4%), and a
quarter of targets get at least one. That is still small: no combination of these knobs puts most of a target's own
links in its context. The rest needs a change inside RT's sampler (always take the target's own `rule_links` rows,
or children of a given table, first), which cannot be done from outside the compiled package. The nearest change
outside RT is in the data: summarise each candidate's own links on its `candidates` row (for example count and
highest confidence of its rules), since a row's own columns always reach the context. Not implemented here.

## Runs

`experiments/e25_sampler.yaml` (setting A) and `experiments/e25_sampler_bw8.yaml` (setting B), dataset dev6_2link,
recipe of chain_rules.yaml, seed 0, arms `plain`, `chain_only`, `chain_shuffled`. SHARD "0/3" plain, "1/3"
chain_only, "2/3" chain_shuffled. Training uses local context 1024 only (B: width 8 only) to match scoring.
Same 1024-cell context, so GPU memory is unchanged (about 75 of 80 GB on an H100); not measured.

In Colab, notebook 04 from branch `exp/e25-sampler`: `EXPERIMENT = "e25_sampler"` (or `"e25_sampler_bw8"`), `SHARD`
as above.

## How the counts were made

Scripts in the scratch folder `ctxcount/` (earlier agent) plus `e25/count_s.py` (count.py with the five sampler
settings as arguments), run on the rented machine, CPU only:

    cd /workspace/ctxcount
    CUDA_VISIBLE_DEVICES="" taskset -c 0-7 nice -n 19 python count_s.py chain_ge010 0 1000000000 <local_ctx> <bfs_width> <prefer_latest 0|1> <num_walks> <tag>
    python summ.py out/e25
