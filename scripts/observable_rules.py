"""E07: observable-body rules (issue mentions, similar past issues, history) against S04's rule propagation.

S04 (run baselines_dev6__rule_propagation__s0__843d85e) scores a shortlisted candidate f of issue i as

    s'(f) = s(f) + lambda * sum over links (f, g, rule r), c_r >= tau, of  c_r * s(g)

with s the TF-IDF score, pooled one-link AMIE rules, tau = 0.05 and lambda = 0.1 (notebook 03, section 7).
Its rule bodies link f to OTHER candidates g. E07 swaps the rule family for rules whose body is known when the
issue is filed (head: changed(i, f)):

    M1 mentionsName   the issue text contains f's own name as an identifier (name of 4+ characters, not a __dunder__)
    M2 mentionsClass  the issue text contains the name of f's class as an identifier (4+ characters)
    M3 mentionsFile   the issue text contains f's file name ("_make.py") or its dotted module ("attr._make")
    H1 similarPast    a training issue j filed strictly before i, among the 5 issues most similar to i
                      (TF-IDF cosine of the issue texts, vectorizer fitted on training texts only, cosine > 0),
                      had a fix that changed f's lineage
    H2 changedOften   f's lineage was changed by the fixes of 2 or more training issues filed strictly before i
    H3 modifiedRecent f's current version was created 1 to 30 days (commit-index days) before i, not on the
                      issue's own day and not in the repository's first snapshot

Standard confidence, as notebook 03 recounts it for AMIE: support / body size, where
    body size = #(i, f) with i a TRAINING issue, f a non-test function existing at i's time, body(i, f) true
    support   = those pairs where the fix of i also changed f.
For val issues the history rules read training issues only (all of them are filed before the val timestamp);
no val or test label is read except val labels for the final Recall@K. Test is never read.

The new arm scores  s'(f) = s(f) + lambda * sum over passing rules r of c_r * w_r(i, f), with the same lambda
as S04 and w = 1 for a true boolean body, w = sum of cosine(i, j) over the grounding issues j for H1 (the analogue
of s(g) in S04). "S04 + new" adds the same bonus to S04's saved score. The E07 arm uses only the rules that
pass the probe (std confidence >= 0.2 and support >= 30 on train). Rows marked "explore" are NOT the E07 decision:
they use the rules that clear S04's own threshold (confidence >= 0.05, support >= 30), with lambda 0.1 or with
lambda chosen on train issues from (1, 0.3, 0.1). Recall@K uses rule_aware_rt.metrics,
ties broken by function id as notebook 03 does; the paired interval is metrics.paired_comparison.

    python scripts/observable_rules.py --s04 <per_candidate.parquet of S04> [--tfidf <per_candidate of tfidf>]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rule_aware_rt.metrics import paired_comparison, recall_at_ks_from_labels  # noqa: E402

KS = (1, 5, 10)
MIN_CONF, MIN_SUPPORT = 0.2, 30           # E07 probe: keep a rule if both hold on train
S04_TAU = 0.05                            # S04's chosen rule threshold
S04_LAMBDA = 0.1                          # S04's chosen lambda (run.json view "rules>=0.05, lambda 0.1")
LAMBDAS_TRAIN = (1.0, 0.3, 0.1)           # secondary arm: lambda chosen on TRAIN issues
SIM_TOPK, RECENT_DAYS, OFTEN = 5, 30, 2
MIN_NAME = 4
WIN_GAIN = 0.05
RULES = ("M1 mentionsName", "M2 mentionsClass", "M3 mentionsFile", "H1 similarPast", "H2 changedOften",
         "H3 modifiedRecent")
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
PYFILE = re.compile(r"[A-Za-z0-9_\-]+\.py\b")
# text that looks like a pull-request description or carries a patch (possible leakage of the fix into the "issue")
PR_LIKE = re.compile(r"(?i)diff --git|^[+-]{3} [ab]/|\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?) #\d+|\bthis (?:PR|pull request)\b", re.M)


# ---------------------------------------------------------------------------------------------------------------
# small, testable pieces
# ---------------------------------------------------------------------------------------------------------------

def text_keys(text: str) -> tuple[set, set, set]:
    """(identifiers, dotted names and every dotted run of 2+ parts inside them, *.py file names) in an issue text."""
    text = text or ""
    idents = set(IDENT.findall(text))
    dotted = set()
    for d in DOTTED.findall(text):
        parts = d.split(".")
        for a in range(len(parts)):
            for b in range(a + 2, len(parts) + 1):
                dotted.add(".".join(parts[a:b]))
    return idents, dotted, set(PYFILE.findall(text))


def short_name(name: str) -> str:
    """'.Attribute.from_counting_attr' -> 'from_counting_attr'."""
    return (name or "").split(".")[-1]


def usable_name(n: str) -> bool:
    return len(n) >= MIN_NAME and not (n.startswith("__") and n.endswith("__"))


def module_keys(path: str) -> tuple[str, list[str]]:
    """'/src/attr/_make.py' -> ('_make.py', ['attr._make', 'src.attr._make'])."""
    path = (path or "").strip("/")
    base = path.split("/")[-1]
    parts = path[:-3].split("/") if path.endswith(".py") else []
    return base, [".".join(parts[a:]) for a in range(len(parts) - 1)]


def lineage_roots(prev: pd.Series) -> np.ndarray:
    """Same as notebook 03: every version gets the id of its first version."""
    prev = prev.to_numpy(dtype="float64", na_value=np.nan)
    root = np.arange(len(prev))
    for i in np.flatnonzero(~np.isnan(prev)):
        p = int(prev[i])
        assert p < i
        root[i] = root[p]
    return root


def std_confidence(body: np.ndarray, head: np.ndarray) -> tuple[int, int, float]:
    """(support, body size, support / body size) over (issue, function) pairs, as AMIE's standard confidence."""
    body, head = np.asarray(body, bool), np.asarray(head, bool)
    n_body, sup = int(body.sum()), int((body & head).sum())
    return sup, n_body, (sup / n_body if n_body else 0.0)


def top_similar_past(sim: np.ndarray, times_q: np.ndarray, times_p: np.ndarray, k: int) -> list[np.ndarray]:
    """For each query issue, indices of the k most similar past issues (time strictly earlier, cosine > 0).
    Ties are broken by the earlier index, so the result is deterministic."""
    out = []
    for q in range(sim.shape[0]):
        ok = np.flatnonzero((times_p < times_q[q]) & (sim[q] > 0))
        order = ok[np.lexsort((ok, -sim[q, ok]))]
        out.append(order[:k])
    return out


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------

def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def subtokens(text):  # same as notebooks 01 and 03
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
    return [t for t in re.split(r"[^A-Za-z0-9]+", text.lower()) if len(t) > 1 and not t.isdigit()]


def export_dir(work: Path, repo: str, export_id: str, fingerprint: str) -> Path:
    d = work / "repos" / repo / export_id / f"grepo-{repo}"
    got = (d / "fingerprint.txt").read_text().strip()
    assert got == fingerprint, f"{repo}: export fingerprint {got} != datasets/dev6.yaml {fingerprint}"
    return d


def load_repo(d: Path) -> dict:
    db = {t: pd.read_parquet(d / "db" / f"{t}.parquet") for t in ("functions", "files", "classes", "issues", "candidates")}
    fn = db["functions"]
    R = {"fn": fn, "N": len(fn), "flin": lineage_roots(fn.previous_version_id),
         "vf": fn.valid_from.values.astype("datetime64[ns]"), "is_test": fn.is_test.values}
    R["valid_to"] = pd.read_parquet(d / "function_end.parquet").set_index("function_id").valid_to \
        .reindex(np.arange(R["N"])).values.astype("datetime64[ns]")
    R["first_snapshot"] = R["vf"].min()
    fid = fn.file_id.to_numpy("float64", na_value=-1).astype(int)
    cid = fn.class_id.to_numpy("float64", na_value=-1).astype(int)
    paths = db["files"].path.values
    R["fname"] = np.array([short_name(n) for n in fn.name.values], dtype=object)
    R["cname"] = np.array([short_name(db["classes"].name.values[c]) if c >= 0 else "" for c in cid], dtype=object)
    mk = [module_keys(paths[f]) if f >= 0 else ("", []) for f in fid]
    R["fbase"] = np.array([m[0] for m in mk], dtype=object)
    R["fmods"] = [m[1] for m in mk]
    gold = pd.concat([pd.read_parquet(d / "tasks" / "issue-functions" / f"{s}.parquet").assign(split=s)
                      for s in ("train", "val")], ignore_index=True)     # test is never read
    iss = db["issues"].set_index("issue_id")
    gold["time"] = iss.time.loc[gold.issue_id].values.astype("datetime64[ns]")
    assert (gold.time.values == gold.timestamp.values.astype("datetime64[ns]")).all()
    gold["text"] = iss.text.loc[gold.issue_id].values
    gold["lins"] = [frozenset(int(R["flin"][f]) for f in fs) for fs in gold.function_id]
    gold["pr_like"] = gold.text.str.contains(PR_LIKE).values
    ng = pd.read_parquet(d / "eval_issue_gold.parquet").set_index("issue_id").n_gold
    gold["n_gold"] = ng.loc[gold.issue_id].values
    R["gold"] = gold.sort_values(["time", "issue_id"]).reset_index(drop=True)
    R["cand"] = db["candidates"]
    return R


def pool_at(R: dict, t) -> np.ndarray:
    """Non-test functions existing at time t (notebook 03's pool)."""
    t = np.datetime64(t, "ns")
    return np.flatnonzero(~R["is_test"] & (R["vf"] <= t) & ~(R["valid_to"] <= t))


def bodies(R: dict, row, f: np.ndarray, past: pd.DataFrame, sims: np.ndarray, sim_idx: np.ndarray) -> dict:
    """Body weight of every rule for issue `row` on functions f (0 = body false). `past` are the training issues
    the history rules may read for this issue (filed strictly earlier); sim_idx indexes `past` rows."""
    idents, dotted, pyfiles = text_keys(row.text)
    t = np.datetime64(row.time, "ns")
    lin = R["flin"][f]
    fname, cname = R["fname"][f], R["cname"][f]
    out = {}
    out["M1 mentionsName"] = np.array([usable_name(n) and n in idents for n in fname], float)
    out["M2 mentionsClass"] = np.array([len(c) >= MIN_NAME and c in idents for c in cname], float)
    out["M3 mentionsFile"] = np.array([(b != "" and b in pyfiles) or any(m in dotted for m in R["fmods"][x])
                                       for b, x in zip(R["fbase"][f], f)], float)
    h1 = np.zeros(len(f))
    for j, s in zip(sim_idx, sims):
        h1 += s * np.isin(lin, list(past.lins.iloc[j]))
    out["H1 similarPast"] = h1
    cnt = {}
    for ls in past.lins:
        for x in ls:
            cnt[x] = cnt.get(x, 0) + 1
    out["H2 changedOften"] = np.array([cnt.get(int(x), 0) >= OFTEN for x in lin], float)
    vf = R["vf"][f]
    age = (t - vf) / np.timedelta64(1, "D")
    out["H3 modifiedRecent"] = ((age >= 1) & (age <= RECENT_DAYS) & (vf != R["first_snapshot"])).astype(float)
    out["(probe) createdOnIssueDay"] = ((age == 0) & (vf != R["first_snapshot"])).astype(float)
    return out


def repo_frames(R: dict, repo: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train pairs over the full pool, candidate rows for train and val issues), with one column per rule body."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    g = R["gold"]
    tr = g[g.split == "train"].reset_index(drop=True)
    vec = TfidfVectorizer(tokenizer=subtokens, lowercase=False, token_pattern=None, sublinear_tf=True)
    T = vec.fit_transform(tr.text.values)                     # fitted on TRAINING texts only
    Q = vec.transform(g.text.values)
    sim = (Q @ T.T).toarray()
    tq = g.time.values.astype("datetime64[ns]")
    tp = tr.time.values.astype("datetime64[ns]")
    top = top_similar_past(sim, tq, tp, SIM_TOPK)
    cand = R["cand"].dropna(subset=["issue_id"])
    by_issue = {int(i): c for i, c in cand.groupby("issue_id")}
    pairs, rows = [], []
    for q, row in g.iterrows():
        past = tr[tp < tq[q]]                                 # history: training issues filed strictly earlier
        assert (past.split == "train").all() and (past.time.values < tq[q]).all()
        idx = top[q]
        assert set(idx) <= set(np.flatnonzero(tp < tq[q]))
        # positions of the top issues inside `past` (past keeps tr's order, so it is a prefix-like subset)
        pos = {k: p for p, k in enumerate(past.index)}
        sidx, sval = np.array([pos[k] for k in idx], int), sim[q, idx]
        c = by_issue[int(row.issue_id)]
        cf = c.function_id.to_numpy(np.int64)
        b = bodies(R, row, cf, past, sval, sidx)
        rows.append(pd.DataFrame({"repo": repo, "issue_id": int(row.issue_id), "split": row.split, "function_id": cf,
                                  "pr_like": row.pr_like, "n_gold_issue": int(row.n_gold),
                                  "text_score": c.text_score.values, "head": np.isin(R["flin"][cf], list(row.lins)), **b}))
        if row.split == "train":
            f = pool_at(R, row.time)
            b = bodies(R, row, f, past, sval, sidx)
            pairs.append(pd.DataFrame({"repo": repo, "issue_id": int(row.issue_id), "in_shortlist": np.isin(f, cf),
                                       "pr_like": row.pr_like,
                                       "head": np.isin(R["flin"][f], list(row.lins)), **b}))
    return pd.concat(pairs, ignore_index=True), pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------------

def bonus(df: pd.DataFrame, conf: dict) -> np.ndarray:
    out = np.zeros(len(df))
    for r, c in conf.items():
        out += c * df[r].values
    return out


def per_issue_recall(df: pd.DataFrame, score_col: str, n_gold: dict) -> pd.DataFrame:
    rows = []
    for (repo, i), g in df.groupby(["repo", "issue_id"], sort=True):
        r = recall_at_ks_from_labels(g[score_col].values, g.label.values, ks=KS, n_gold=n_gold[(repo, i)],
                                     tiebreak=g.function_id.values)
        rows.append({"repo": repo, "issue_id": i, **r})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s04", required=True, help="per_candidate.parquet of baselines_dev6__rule_propagation__s0__843d85e")
    ap.add_argument("--tfidf", help="per_candidate.parquet of baselines_dev6__tfidf__s0__843d85e (optional check)")
    ap.add_argument("--work", default=os.environ.get("CS224W_WORK"), help="folder holding repos/<repo>/<export id>/")
    ap.add_argument("--dataset", default="dev6")
    ap.add_argument("--out", help="optional folder for the rule table and per-issue recalls (csv)")
    a = ap.parse_args(argv)
    assert a.work, "set --work or CS224W_WORK"
    for p in [a.s04] + ([a.tfidf] if a.tfidf else []):
        print(f"input {p}\n  sha256 {sha256(p)}")

    ds = yaml.safe_load(open(ROOT / "datasets" / f"{a.dataset}.yaml"))
    pairs, cands = [], []
    for repo, e in ds["exports"].items():
        d = export_dir(Path(a.work), repo, e["id"], e["fingerprint"])
        R = load_repo(d)
        p, c = repo_frames(R, repo)
        pairs.append(p), cands.append(c)
        print(f"{repo}: {e['id']}, {p.issue_id.nunique()} train issues, {(c.split == 'val').groupby(c.issue_id).any().sum()} val issues")
    pairs, cands = pd.concat(pairs, ignore_index=True), pd.concat(cands, ignore_index=True)

    # ---- step 2: rule table on TRAIN ----
    table = []
    for r in RULES + ("(probe) createdOnIssueDay",):
        sup, nb, conf = std_confidence(pairs[r].values > 0, pairs["head"].values)
        sl = pairs[pairs.in_shortlist]
        sup_s, nb_s, conf_s = std_confidence(sl[r].values > 0, sl["head"].values)
        table.append({"rule": r, "support": sup, "body size": nb, "std confidence": conf,
                      "head coverage": sup / max(int(pairs["head"].sum()), 1),
                      "shortlist support": sup_s, "shortlist body": nb_s, "shortlist confidence": conf_s,
                      "passes": (not r.startswith("(probe)")) and conf >= MIN_CONF and sup >= MIN_SUPPORT})
    table = pd.DataFrame(table)
    base = pairs["head"].mean()
    print(f"\nRule table, TRAIN issues ({pairs.issue_id.groupby(pairs.repo).nunique().sum()} issues, "
          f"{len(pairs):,} (issue, pooled function) pairs, base rate of changed {base:.5f}). "
          f"Keep if std confidence >= {MIN_CONF} and support >= {MIN_SUPPORT}:")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nLeakage probe, TRAIN: std confidence on issue texts that look like a PR description or carry a patch "
          f"({pairs[pairs.pr_like].issue_id.groupby(pairs.repo).nunique().sum()} issues) vs the rest:")
    for r in RULES:
        a1 = std_confidence(pairs[r].values[pairs.pr_like.values] > 0, pairs["head"].values[pairs.pr_like.values])
        a0 = std_confidence(pairs[r].values[~pairs.pr_like.values] > 0, pairs["head"].values[~pairs.pr_like.values])
        print(f"  {r:18s} PR-like {a1[2]:.4f} (support {a1[0]}, body {a1[1]})   rest {a0[2]:.4f} (support {a0[0]}, body {a0[1]})")
    conf = {r.rule: r["std confidence"] for _, r in table.iterrows() if r.passes}
    print("passing rules (E07 probe):", list(conf) or "none")
    # exploratory, NOT the E07 decision: the rules that clear S04's own threshold (tau 0.05) with support >= 30
    conf_x = {r.rule: r["std confidence"] for _, r in table.iterrows()
              if not r.rule.startswith("(probe)") and r["std confidence"] >= S04_TAU and r.support >= MIN_SUPPORT}
    print(f"exploratory rule set (std confidence >= S04's tau {S04_TAU}, support >= {MIN_SUPPORT}):", list(conf_x) or "none")

    # ---- step 3: validation ----
    s04 = pd.read_parquet(a.s04)
    s04 = s04[s04.split == "val"].copy()                      # test rows are dropped before anything else
    val = cands[cands.split == "val"].merge(s04[["repo", "issue_id", "function_id", "score", "label", "n_gold"]],
                                             on=["repo", "issue_id", "function_id"], how="outer", indicator=True)
    assert (val._merge == "both").all(), "candidate sets differ between the exports and S04's saved file"
    assert (val["head"] == val.label).all(), "labels differ between the exports and S04's saved file"
    assert (val.score >= val.text_score - 1e-9).all(), "S04 score should be the TF-IDF score plus a bonus"
    if a.tfidf:
        tf = pd.read_parquet(a.tfidf)
        tf = tf[tf.split == "val"]
        m = val.merge(tf[["repo", "issue_id", "function_id", "score"]], on=["repo", "issue_id", "function_id"],
                      suffixes=("", "_tfidf"))
        assert len(m) == len(val) and np.allclose(m.score_tfidf, m.text_score), "TF-IDF scores differ"
        print("check: TF-IDF run's saved scores equal the exports' text_score on every val candidate")
    n_gold = val.groupby(["repo", "issue_id"]).n_gold.first().to_dict()

    # lambda for the exploratory arm chosen on TRAIN shortlists (train labels only)
    trc = cands[cands.split == "train"].rename(columns={"head": "label"})
    tr_gold = trc.groupby(["repo", "issue_id"]).n_gold_issue.first().to_dict()
    tb = bonus(trc, conf_x)
    best_lam, best_r = S04_LAMBDA, -1.0
    for lam in LAMBDAS_TRAIN:
        trc["_s"] = trc.text_score + lam * tb
        r10 = per_issue_recall(trc, "_s", tr_gold)["R@10"].mean()
        print(f"train issues, exploratory rules alone, lambda {lam}: R@10 {r10:.4f}")
        if r10 > best_r + 1e-12:
            best_lam, best_r = lam, r10
    print(f"lambda chosen on train for the exploratory arm: {best_lam}")

    nb, nx = bonus(val, conf), bonus(val, conf_x)
    val["tfidf"] = val.text_score
    val["s04"] = val.score
    val["new"] = val.text_score + S04_LAMBDA * nb
    val["s04_new"] = val.score + S04_LAMBDA * nb
    val["x"] = val.text_score + S04_LAMBDA * nx
    val["s04_x"] = val.score + S04_LAMBDA * nx
    val["x_lam"] = val.text_score + best_lam * nx
    val["s04_x_lam"] = val.score + best_lam * nx
    arms = {"TF-IDF (reference)": "tfidf", "S04 as saved": "s04",
            "E07 new rules alone": "new", "E07 S04 rules + new rules": "s04_new",
            "explore: new rules (tau 0.05) alone, lambda 0.1": "x",
            "explore: S04 + new rules (tau 0.05), lambda 0.1": "s04_x",
            f"explore: new rules (tau 0.05) alone, lambda {best_lam} (train)": "x_lam",
            f"explore: S04 + new rules (tau 0.05), lambda {best_lam} (train)": "s04_x_lam"}
    per = {name: per_issue_recall(val, col, n_gold) for name, col in arms.items()}
    issues = val.groupby(["repo", "issue_id"])
    cov_issue = (issues.label.sum() / issues.n_gold.first())
    lab = val.label.values
    fire = lambda b: float((b[lab] > 0).mean())  # noqa: E731
    print(f"\nVALIDATION, {len(n_gold)} issues. Shortlist coverage (same candidates for every arm): "
          f"mean over issues {cov_issue.mean():.4f}, all changed functions pooled {issues.label.sum().sum() / issues.n_gold.first().sum():.4f}")
    print("Rule firing coverage, share of in-shortlist changed functions with a nonzero rule bonus: "
          f"S04 {fire(val.score.values - val.text_score.values > 1e-12):.4f}, E07 rules {fire(nb):.4f}, "
          f"exploratory rules {fire(nx):.4f}; same for unchanged candidates: S04 "
          f"{float(((val.score - val.text_score).values[~lab] > 1e-12).mean()):.4f}, exploratory {float((nx[~lab] > 0).mean()):.4f}")
    for r in conf_x:
        print(f"  {r}: fires on {float((val[r].values[lab] > 0).mean()):.4f} of changed, {float((val[r].values[~lab] > 0).mean()):.4f} of unchanged val candidates")
    rows = [{"arm": n, **p[[f"R@{k}" for k in KS]].mean().round(4).to_dict()} for n, p in per.items()]
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"S04 reproduced from its saved file: val R@10 {per['S04 as saved']['R@10'].mean():.4f} (published 0.4397)")

    print("\nPaired per-issue difference in Recall@10 against S04 (metrics.paired_comparison, 10,000 resamples, seed 0):")
    for name in list(arms)[2:]:
        c = paired_comparison(per[name]["R@10"].values, per["S04 as saved"]["R@10"].values)
        met = c["mean_diff"] >= WIN_GAIN and c["ci_low"] > 0
        print(f"  {name} - S04: {c['mean_diff']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}], "
              f"wins/ties/losses {c['wins']}/{c['ties']}/{c['losses']}, win rule {'MET' if met else 'not met'}")
    print(f"\nE07 decision: {len(conf)} of {len(RULES)} rules pass the probe; "
          + ("STOP at the probe (no rule passes), the arm equals TF-IDF / S04." if not conf else "see the E07 rows above."))

    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "e07_rule_table.csv", index=False)
        pd.concat([p.assign(arm=n) for n, p in per.items()]).to_csv(out / "e07_val_per_issue.csv", index=False)
        print(f"wrote {out}/e07_rule_table.csv and e07_val_per_issue.csv")


if __name__ == "__main__":
    main()
