"""A dense-embedding similarity as columns of the `candidates` table (view key `emb_column: true`, experiment E16).

Why: RT reads each function's code as one text vector, but the only explicit issue-to-function match it is given is
the TF-IDF `text_score` on the candidate row. E16 adds a second, meaning-based match on the same row (a row's own
columns are always in RT's context):

    emb_score  cosine(issue text, function code), both embedded by sentence-transformers/all-MiniLM-L12-v2 (the
               model RT's own preprocessing uses for text cells), unit-normalised vectors, so the dot product
    emb_rank   1 = the most similar function of the issue's shortlist (ties broken by text_rank)

The scores are computed once, offline (scripts/e16_embed_scores.py, CPU), and ship with the code as one small file,
data/emb_scores/emb_scores_dev6.parquet: export_id, issue_id, function_id, emb_score. Keyed by export id, so any
dataset that uses these six exports (dev6, dev6_2link) can use it; another export is refused, not guessed.

Control, `emb_shuffle_seed: <n>`: within each issue, emb_score is permuted over the shortlist (rows sorted by
function_id, numpy Generator seeded with (n, issue_id)) and emb_rank is recomputed. Same values per issue, detached
from which function they belong to. No label is read anywhere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ("emb_score", "emb_rank")
MODEL = "sentence-transformers/all-MiniLM-L12-v2"
SCORES_FILE = Path(__file__).resolve().parent.parent / "data" / "emb_scores" / "emb_scores_dev6.parquet"


def load_scores(export_id: str, path: Path | None = None) -> pd.DataFrame:
    """The (issue_id, function_id, emb_score) rows of one export. Refused if the file has none for it."""
    path = Path(path or SCORES_FILE)
    if not path.exists():
        raise FileNotFoundError(f"{path}: the E16 embedding scores are not in this checkout")
    s = pd.read_parquet(path)
    s = s[s.export_id == export_id]
    if s.empty:
        have = sorted(pd.read_parquet(path, columns=["export_id"]).export_id.unique())
        raise ValueError(f"{path.name} has no scores for export {export_id} (it has {', '.join(have)}); "
                         "compute them with scripts/e16_embed_scores.py")
    return s[["issue_id", "function_id", "emb_score"]].astype({"issue_id": "int64", "function_id": "int64",
                                                                "emb_score": "float64"})


def shuffle_within_issue(candidates: pd.DataFrame, score: np.ndarray, seed: int) -> np.ndarray:
    """`score` (one value per candidates row) permuted within each issue; deterministic, independent of row order."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"emb_shuffle_seed must be a whole number >= 0, not {seed!r}")
    issue = candidates.issue_id.to_numpy("int64")
    order = np.lexsort((candidates.function_id.to_numpy("int64"), issue))
    out = np.asarray(score, dtype="float64").copy()
    sorted_issue = issue[order]
    starts = np.flatnonzero(np.r_[True, sorted_issue[1:] != sorted_issue[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for a, b in zip(starts, ends):
        rows = order[a:b]
        rng = np.random.default_rng([seed, int(sorted_issue[a])])
        out[rows] = score[rows][rng.permutation(b - a)]
    return out


def issue_rank(candidates: pd.DataFrame, score: np.ndarray) -> np.ndarray:
    """1 = highest score in the issue; ties broken by text_rank (then function_id)."""
    df = pd.DataFrame({"issue": candidates.issue_id.to_numpy("int64"), "s": -np.asarray(score, dtype="float64"),
                       "t": candidates.text_rank.to_numpy("int64") if "text_rank" in candidates else 0,
                       "f": candidates.function_id.to_numpy("int64")})
    df = df.sort_values(["issue", "s", "t", "f"], kind="stable")
    df["rank"] = df.groupby("issue").cumcount() + 1
    return df["rank"].reindex(range(len(df))).to_numpy("int64")


def add_emb_columns(candidates: pd.DataFrame, scores: pd.DataFrame, shuffle_seed: int | None = None) -> pd.DataFrame:
    """`candidates` with COLUMNS appended. Every candidate must have a score (else refused, with the count)."""
    clash = set(COLUMNS) & set(candidates.columns)
    if clash:
        raise ValueError(f"candidates already has {sorted(clash)}")
    if scores.duplicated(["issue_id", "function_id"]).any():
        raise ValueError("emb scores: one row per (issue_id, function_id) expected")
    key = pd.MultiIndex.from_arrays([candidates.issue_id.to_numpy("int64"), candidates.function_id.to_numpy("int64")])
    s = scores.set_index(["issue_id", "function_id"]).emb_score.reindex(key).to_numpy("float64")
    missing = int(np.isnan(s).sum())
    if missing:
        raise ValueError(f"{missing} of {len(s)} candidates have no emb_score (scores made for another shortlist?)")
    plain = candidates.reset_index(drop=True)
    if shuffle_seed is not None:
        s = shuffle_within_issue(plain, s, shuffle_seed)
    out = candidates.copy()
    out["emb_score"] = s
    out["emb_rank"] = issue_rank(plain, s)
    return out
