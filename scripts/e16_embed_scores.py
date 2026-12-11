"""E16: how data/emb_scores/emb_scores_dev6.parquet was made. Three steps; no label is read in any of them.

1. texts (laptop, exports under $CS224W_WORK/repos/<repo>/<export>/): per repository, the shortlist pairs
   (issue_id, function_id from db/candidates.parquet), issues.text and functions.code of every shortlisted
   function, each cut to 4,000 characters (the model reads only its first 128 word pieces anyway).
2. embed (a machine with sentence-transformers and the model in its HF cache; CPU is enough, about 80 s for dev6 on 12 cores):
   sentence-transformers/all-MiniLM-L12-v2, the model RT's preprocessing embeds text cells with; unique texts
   embedded once, unit-normalised, emb_score = dot product = cosine.
3. pack (laptop): one parquet keyed by export id, emb_score as float32.

    python scripts/e16_embed_scores.py texts <out_dir>                       # laptop, after sourcing env.sh
    CUDA_VISIBLE_DEVICES="" HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 \\
      taskset -c 0-11 nice -n 19 python scripts/e16_embed_scores.py embed <texts_dir> <scores_dir>
    python scripts/e16_embed_scores.py pack <scores_dir>                     # writes data/emb_scores/
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
MODEL = "sentence-transformers/all-MiniLM-L12-v2"
MAX_CHARS = 4000


def exports(dataset: str = "dev6") -> dict:
    return {r: e["id"] for r, e in yaml.safe_load((ROOT / "datasets" / f"{dataset}.yaml").read_text())["exports"].items()}


def texts(out: Path) -> None:
    work = Path(os.environ["CS224W_WORK"])
    out.mkdir(parents=True, exist_ok=True)
    for repo, eid in exports().items():
        d = work / "repos" / repo / eid / f"grepo-{repo}" / "db"
        c = pd.read_parquet(d / "candidates.parquet", columns=["issue_id", "function_id"])
        iss = pd.read_parquet(d / "issues.parquet", columns=["issue_id", "text"])
        fn = pd.read_parquet(d / "functions.parquet", columns=["function_id", "code"])
        fn = fn[fn.function_id.isin(set(c.function_id.astype("int64")))].copy()
        fn["code"] = fn.code.fillna("").str.slice(0, MAX_CHARS)
        iss["text"] = iss.text.fillna("").str.slice(0, MAX_CHARS)
        c.to_parquet(out / f"{repo}_pairs.parquet", index=False)
        iss.to_parquet(out / f"{repo}_issues.parquet", index=False)
        fn.to_parquet(out / f"{repo}_functions.parquet", index=False)
        print(repo, eid, "pairs", len(c), "issues", len(iss), "functions", len(fn))


def embed(src: Path, out: Path) -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(12)
    out.mkdir(parents=True, exist_ok=True)
    m = SentenceTransformer(MODEL, device="cpu")
    info = {"model": MODEL, "max_seq_length": m.max_seq_length, "issue_field": "issues.text",
            "function_field": "functions.code", "normalize": True, "repos": {}}
    for f in sorted(glob.glob(f"{src}/*_pairs.parquet")):
        repo = os.path.basename(f)[:-len("_pairs.parquet")]
        t0 = time.time()
        pairs = pd.read_parquet(f).astype("int64")
        iss = pd.read_parquet(src / f"{repo}_issues.parquet")
        fn = pd.read_parquet(src / f"{repo}_functions.parquet")
        uniq = pd.unique(pd.concat([iss.text, fn.code]).to_numpy())
        emb = m.encode(list(uniq), batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        idx = {t: i for i, t in enumerate(uniq)}
        ie = emb[iss.set_index("issue_id").text.map(idx).reindex(pairs.issue_id).to_numpy()]
        fe = emb[fn.set_index("function_id").code.map(idx).reindex(pairs.function_id).to_numpy()]
        pairs.assign(emb_score=(ie * fe).sum(1).astype("float64")).to_parquet(out / f"{repo}.parquet", index=False)
        info["repos"][repo] = {"pairs": len(pairs), "issues": len(iss), "functions": len(fn),
                               "unique_texts": len(uniq), "seconds": round(time.time() - t0, 1)}
        print(repo, info["repos"][repo], flush=True)
    (out / "info.json").write_text(json.dumps(info, indent=2))


def pack(src: Path) -> None:
    frames = [pd.read_parquet(src / f"{repo}.parquet").assign(export_id=eid) for repo, eid in exports().items()]
    a = pd.concat(frames, ignore_index=True)[["export_id", "issue_id", "function_id", "emb_score"]]
    a["emb_score"] = a.emb_score.astype("float32")
    dest = ROOT / "data" / "emb_scores" / "emb_scores_dev6.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    a.to_parquet(dest, index=False, compression="zstd")
    print(dest, len(a), "rows")


if __name__ == "__main__":
    step, *args = sys.argv[1:]
    {"texts": texts, "embed": embed, "pack": pack}[step](*map(Path, args))
