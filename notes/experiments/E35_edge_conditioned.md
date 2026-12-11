# E35: edge-conditioned message passing, a function as an operator on what flows through it (laptop, validation only)

**Question.** Symbolic analysis says which shortlisted functions to connect: call links and `shared_state`
data-flow links (writer -> reader of the same attribute). A code embedding of the function the data passes through
(the callee of a call, the writer of a shared_state link) could say what the connection does. If the message along
each edge is computed from that embedding, does re-ranking on top of RT improve, and does the embedding's content
matter?

**Answer: no detectable effect. The decision rule failed for both embeddings.** Edge-conditioned message passing
is worse than the features-only MLP: -0.047 to -0.050 R@10, with intervals below 0. It is not better than the same
model with the embeddings permuted among edges. The test split was not read.

## Setup (everything except the layer and the edges is E33, reused unchanged)
- Same inputs, node features (RT and TF-IDF z-score and rank / n), 5-fold cross-fitting over the 104 validation
  issues, fold seeds 0 to 4, early stopping, listwise loss and metric as `E33_gnn_reranker.md`. The script imports
  E33's loaders and trainer. Arm A uses E33's own class and trainer and reproduces E33's MLP seed for seed:
  0.4241, 0.4170, 0.4288, 0.4200 and 0.4145, mean 0.4209.
- **Edges**, per issue, only between the issue's shortlisted candidates, and only links dated at or before the
  issue's time:
  - call links: the export's `calls` table
  - shared_state links: `rule_aware_rt/dataflow.py` (from exp/e14-e15-links), built from `functions.code`
  Each link gives a forward edge (callee -> caller, writer -> reader) and a reverse edge, so there are 4 edge
  types. No labels are used.
- **Edge feature:** a one-hot of the 4 types, plus a 32-dimensional code embedding of the carrier (the callee or
  the writer). Both directions carry the same embedding.
  - Variant 1 (TF-IDF): sentence-transformers is not installed on the laptop, and E16 kept only cosine scores. The
    embedding is TF-IDF of the code plus TruncatedSVD to 32 dimensions, fit per repository on all of its function
    versions.
  - Variant 2 (MiniLM): `sentence-transformers/all-MiniLM-L12-v2` (384 dimensions, unit-normalised, code cut to
    4,000 characters) for the 5,011 shortlisted functions. It ran on the CPU of rented machine pod-ctxshuf (nice 19,
    CUDA hidden, HF cache offline, GPU job untouched) and was reduced by PCA to 32 dimensions, fit per repository on
    those vectors. No labels were used.
- **Layer:** `torch_geometric.nn.NNConv`, an edge-conditioned convolution: a small MLP (edge dims -> 16 -> 32x32)
  turns each edge's features into the weight matrix of its message, with mean aggregation. Everything else is E33's
  architecture: input Linear+ReLU, 2 layers with skip connections `h + dropout(ReLU(conv))`, and output = RT
  z-score + a zero-initialised Linear. Gradients are clipped at norm 5, otherwise E33's training settings. NNConv
  ran stably and fast (about 15 s per seed), so no fallback layer was needed.
- **Arms:**
  - A: features-only MLP (E33)
  - B: NNConv with the type one-hot only
  - C: NNConv with type plus embedding (the idea)
  - D: C with the embeddings permuted among each issue's edges
  - E: C with both endpoints relabelled by one permutation of the issue's shortlist. This keeps the counts and
    degrees but makes the links random.
  - C2, D2 and E2: the same three arms with the MiniLM embeddings
- **Decision rule, fixed before the run:** the idea passes only if C beats A and C beats D, each with the paired 95%
  bootstrap interval excluding 0. The interval is `metrics.paired_comparison` over the 104 issues, on per-issue
  R@10 averaged over the 5 seeds.

## Edge coverage (validation shortlists)
- 79 of 104 issues have at least one call link, 103 have a shared_state link, and all 104 have at least one link.
- Links per issue: calls mean 27.9 (median 14), shared_state mean 29.6 (median 30). Each link is two directed edges.

Coverage is not why the test is weak.

## Results (validation R@10, 5 seeds)
| Arm | R@10 mean (sd) | vs A [95% CI] | w/t/l vs A |
|---|---|---|---|
| RT alone (R0) | 0.4073 | -0.014 [-0.036, +0.007] | 14/77/13 |
| A. MLP, no edges | 0.4209 (0.006) | | |
| B. NNConv, edge type only | 0.4102 (0.012) | -0.011 [-0.031, +0.010] | 16/64/24 |
| C. NNConv + TF-IDF embedding | 0.3710 (0.022) | -0.050 [-0.079, -0.025] | 14/58/32 |
| D. C, embeddings permuted | 0.3736 (0.018) | -0.047 [-0.075, -0.021] | 15/52/37 |
| E. C, endpoints shuffled | 0.3910 (0.019) | -0.030 [-0.058, -0.005] | 10/67/27 |
| C2. NNConv + MiniLM embedding | 0.3742 (0.016) | -0.047 [-0.075, -0.021] | 12/61/31 |
| D2. C2, embeddings permuted | 0.3891 (0.021) | -0.032 [-0.060, -0.007] | 15/59/30 |
| E2. C2, endpoints shuffled | 0.3899 (0.025) | -0.031 [-0.060, -0.005] | 14/64/26 |

| Comparison | Difference [95% CI] |
|---|---|
| C - D | -0.003 [-0.028, +0.021] |
| C - E | -0.020 [-0.056, +0.013] |
| C - B | -0.039 [-0.068, -0.014] |
| C2 - D2 | -0.015 [-0.037, +0.006] |
| C2 - E2 | -0.016 [-0.039, +0.007] |

**What it shows.**
- On about 66 training issues per fold, an embedding-conditioned message is extra capacity that over-fits: C and
  C2 lose about 0.05 against A and about 0.04 against plain typed message passing (B).
- Real embeddings do not beat permuted ones, and real links do not beat shuffled ones. This holds for both
  embeddings.
- B (typed edges, no embedding) is within noise of A, as E33's GNNs were.

**Limits.**
- 104 issues and about 66 training issues per fold. Differences under about 0.05 are noise, and a bigger head
  trained on more issues was not tried.
- Settings were not tuned: E33's settings, and a 16-unit edge MLP.
- The TF-IDF and SVD vocabulary is fit on all of a repository's function versions, including versions after an
  issue. This uses no labels, but the vocabulary can contain later code. Variant 2 has no such issue beyond the
  shortlist itself.
- MiniLM reads only the first 128 word pieces of each function.
- Shuffled control E uses one random permutation per seed; D permutes the embeddings within an issue.

## Command
```bash
source ~/github/cs224w-run/pipeline_scratch/env.sh
S=/private/tmp/claude-501/s/475669385130/scratchpad
ARGS="--scores $S/e28/in/dev6_rules__plain__s0__e2bc658/per_candidate.parquet \
      --tfidf $S/e07/inputs/baselines_dev6__tfidf__s0__843d85e/per_candidate.parquet --seeds 5"
python scripts/e35_edge_conditioned.py $ARGS --out $S/e35/r0_s0                                  # A-E
python scripts/e35_edge_conditioned.py $ARGS --st-emb $S/e35emb/emb.parquet --out $S/e35/r0_s0_st  # A, C2-E2
```
Each run takes about 4 minutes on a laptop CPU. The MiniLM vectors were made by `$S/e35emb/embed.py` on the pod,
from `$S/e35emb/codes.parquet`: the code of every validation shortlist function, taken from the dev6 exports. The
vectors are kept out of git.

## Inputs
| Input | sha256 |
|---|---|
| R0 scores `dev6_rules__plain__s0__e2bc658` | `08858ef0f553f744f9bb488c5eb878572b3f274d63899cf2fd298a0f64cac739` |
| TF-IDF `baselines_dev6__tfidf__s0__843d85e` | `91260b8939bcfc47e47e11b49addb721251176a6a42f6f3a1018519e691f666b` |
| MiniLM vectors `emb.parquet` (5,011 x 384) | `940caa108d13b8511656dcc6afe95fd0395d7888b6eecd26d4e38893cb1c71f8` |
| Code texts `codes.parquet` | `f73911102cd93041d34c9aa0b00a66c5aa3a66cdb1440e62c08f0c8a524b7256` |
| Exports | as in `datasets/dev6.yaml` (fingerprints checked) |

Branch `exp/e35-edge-conditioned`, from E33's commit f19ba22. It brings in `rule_aware_rt/dataflow.py` from
exp/e14-e15-links.
