"""Build the data for experiments: per-repository exports (notebook 01), rule builds (notebook 03), dataset files.

    python scripts/build_data.py --repo twine                      # run notebook 01 for one repository
    python scripts/build_data.py --all-missing --jobs 4            # ... for every repository of configs/pools.yaml
                                                                   #     without a current export here, 4 at a time
    python scripts/build_data.py --rules pool-dev4 --dataset dev4  # run notebook 03 on a pool, write datasets/dev4.yaml
    python scripts/build_data.py --publish --dataset dev4          # copy the dataset's builds to the shared Drive,
                                                                   #     and save the baselines as runs
    python scripts/build_data.py --legacy-zip --dataset dev4       # the old single-zip layout, for notebook 04's old way
    python scripts/build_data.py --all-missing --shortlist smoothing-300                      # exports with another
    python scripts/build_data.py --rules pool-dev6 --dataset dev6-sm300 --shortlist smoothing-300  # shortlist, and
                                                                   #     their dataset (exports and rules both renamed)
    python scripts/build_data.py --no-rules --dataset dev6-sm300 --repos attrs,flask --shortlist smoothing-300
                                                                   # a dataset of exports only (plain view), no AMIE

This script does not reimplement the notebooks. It executes them with nbconvert, one process per repository, and
does the bookkeeping around them: names (`<repo>_<date>_<commit>`), fingerprint, sha256, zip, dataset file.
The executed copy of notebook 01 is saved as `notebooks/runs/<repo>.ipynb`, of notebook 03 as
`notebooks/runs/03_<pool>.ipynb`.

Where things go (see notes/pipeline.md):
    $CS224W_WORK   builds on this machine before they are published (default: data/builds/, not in git)
    $GREPO_DATA    raw GREPO downloads (default: data/grepo/)
    $CS224W_DRIVE  the team's Drive folder; only --publish, --baselines and --legacy-zip touch it
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rule_aware_rt import runs  # noqa: E402
from rule_aware_rt.runs import PipelineError  # noqa: E402

NB01 = ROOT / "notebooks" / "01_grepo_pipeline.ipynb"
NB03 = ROOT / "notebooks" / "03_amie_rules.ipynb"
RUNS_DIR = ROOT / "notebooks" / "runs"
BASELINE_ARMS = {"tfidf": "TF-IDF text match", "graph_smoothing": "TF-IDF + graph smoothing",
                 "rule_propagation": "rule propagation"}


def work_dir() -> Path:
    return Path(os.environ.get("CS224W_WORK") or ROOT / "data" / "builds").expanduser()


def load_pools() -> dict[str, list[str]]:
    path = ROOT / "configs" / "pools.yaml"
    if not path.exists():
        raise PipelineError("configs/pools.yaml is missing: it names the repositories each rule pool is mined on")
    return yaml.safe_load(path.read_text()) or {}


def scrub_paths(notebook: Path) -> None:
    """Replace this machine's folders in a saved notebook by their names, so no local path lands in git."""
    text = notebook.read_text(encoding="utf-8")
    swaps = [(str(work_dir()), "$CS224W_WORK"), (str(ROOT), "<repo>")]
    for env in ("GREPO_DATA", "CS224W_DRIVE", "AMIE_JAR", "JAVA", "RULE_BUILD_SPEC"):
        if os.environ.get(env):
            swaps.append((str(Path(os.environ[env]).expanduser()), f"${env}"))
    swaps += [(str(Path(os.path.realpath(ROOT))), "<repo>"), (str(Path.home()), "~")]
    for old, new in sorted(swaps, key=lambda s: -len(s[0])):
        text = text.replace(old, new)
    notebook.write_text(text, encoding="utf-8")


def execute(notebook: Path, saved_as: Path, env: dict[str, str]) -> tuple[bool, float, str]:
    """Run one notebook top to bottom in its own process. Returns (ok, minutes, last lines of the error)."""
    saved_as.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = subprocess.run(
        [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", str(notebook), "--output", str(saved_as),
         "--ExecutePreprocessor.timeout=-1"],
        cwd=notebook.parent, env={**os.environ, **env}, capture_output=True, text=True)
    minutes = (time.time() - t0) / 60
    if res.returncode == 0 and saved_as.exists():
        scrub_paths(saved_as)
        return True, minutes, ""
    return False, minutes, "\n".join((res.stderr or res.stdout).strip().splitlines()[-25:])


# =====================================================================================================
# exports: notebook 01, one repository per process
# =====================================================================================================

def export_folder(repo: str, export_id: str) -> Path:
    return work_dir() / "repos" / repo / export_id / f"grepo-{repo}"


def new_export_id(repo: str, git: dict, shortlist: str | None) -> str:
    """`<repo>_<date>_<commit7>`, or `<repo>_<date>-<shortlist>_<commit7>` for another shortlist."""
    export_id = runs.build_id(repo, git)
    if shortlist:
        stem, commit = export_id.rsplit("_", 1)
        export_id = f"{stem}-{shortlist}_{commit}"
    return export_id


def shortlist_of(folder: Path) -> str | None:
    """The shortlist an export was built with: None for the proposal's (exports from before --shortlist say nothing)."""
    steps = json.loads((folder / "provenance.json").read_text())["steps"]
    return None if steps[0].get("shortlist", "neighbours") == "neighbours" else steps[0]["shortlist"]


def local_export(repo: str, git: dict, shortlist: str | None = None) -> str | None:
    """The id of an export of `repo` on this machine that the current code would build again unchanged, if any.

    That is an export with this shortlist built at this commit, or at an earlier commit since which notebook 01 has
    not changed. An export from uncommitted changes (-dirty) counts only for the same uncommitted checkout.
    """
    tag, current = runs.commit_tag(git), []
    for marker in (work_dir() / "repos" / repo).glob(f"{repo}_*/grepo-{repo}/fingerprint.txt"):
        if shortlist_of(marker.parent) != shortlist:
            continue
        export_id = marker.parent.parent.name
        built_at = export_id.rsplit("_", 1)[-1]
        if built_at == tag or (not built_at.endswith("-dirty") and not git["dirty"] and subprocess.run(
                ["git", "diff", "--quiet", built_at, "HEAD", "--", "notebooks/01_grepo_pipeline.ipynb"],
                cwd=ROOT, capture_output=True).returncode == 0):
            current.append((marker.stat().st_mtime, export_id))
    return max(current)[1] if current else None


def build_export(repo: str, git: dict, shortlist: str | None = None) -> dict:
    existing = local_export(repo, git, shortlist)
    if existing:
        return {"repo": repo, "status": "exists", "id": existing, "minutes": 0.0}
    export_id = new_export_id(repo, git, shortlist)
    out = work_dir() / "repos" / repo / export_id
    if out.exists():
        shutil.rmtree(out)   # a failed earlier attempt
    saved_as = RUNS_DIR / (f"{repo}-{shortlist}.ipynb" if shortlist else f"{repo}.ipynb")
    ok, minutes, err = execute(NB01, saved_as, {"GREPO_REPO": repo, "GREPO_OUT": str(out), "GIT_COMMIT": runs.commit_tag(git),
                                                "GREPO_SHORTLIST": shortlist or ""})
    folder = export_folder(repo, export_id)
    if ok and "RelBench validation: PASSED" not in saved_as.read_text(encoding="utf-8"):
        ok, err = False, f"RelBench validation did not pass: see notebooks/runs/{saved_as.name}"
    if not ok or not (folder / "fingerprint.txt").exists():
        return {"repo": repo, "status": "failed", "id": export_id, "minutes": minutes, "error": err or "no fingerprint.txt"}
    fingerprint = (folder / "fingerprint.txt").read_text().strip()
    prov = json.loads((folder / "provenance.json").read_text())
    prov.update({"export_id": export_id, "fingerprint": fingerprint})
    (folder / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    zip_path = runs.zip_folder(folder, out.with_suffix(".zip"))
    Path(str(zip_path) + ".sha256").write_text(runs.sha256_file(zip_path) + "\n")
    return {"repo": repo, "status": "ok", "id": export_id, "minutes": minutes}


def describe_export(repo: str, folder: Path) -> str:
    """The numbers to look at before trusting an export: issues, shortlist coverage (the ceiling), TF-IDF, test paths."""
    import pandas as pd

    res = folder / "results"
    base = pd.read_csv(res / f"{repo}_baselines.csv")
    tfidf = base[base.method == "TF-IDF text match"].set_index("split")
    cov = pd.read_csv(res / f"{repo}_shortlist_coverage.csv", index_col=0)
    files = pd.read_parquet(folder / "db" / "files.parquet")
    odd = files[~files.is_test & files.path.str.contains("test", case=False)].path.nunique()
    c = "coverage: shortlist (top 50 + neighbours)"
    return (f"  {repo}: issues {'/'.join(str(int(tfidf.issues[s])) for s in runs.SPLITS)} (train/val/test); "
            f"shortlist coverage = ceiling val {cov.loc['val', c]:.3f}, test {cov.loc['test', c]:.3f}; "
            f"TF-IDF val R@10 {tfidf.loc['val', 'R@10']:.3f}; non-test paths containing 'test': {odd}; "
            f"fingerprint {(folder / 'fingerprint.txt').read_text().strip()[:12]}")


def build_exports(repos: list[str], jobs: int, git: dict, shortlist: str | None = None) -> bool:
    print(f"building {len(repos)} export(s) at {runs.commit_tag(git)}, {jobs} at a time"
          f"{f', shortlist {shortlist}' if shortlist else ''}: {', '.join(repos)}")
    results = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(build_export, repo, git, shortlist): repo for repo in repos}
        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            word = {"ok": "ok", "exists": "already built, skipped", "failed": "FAILED"}[r["status"]]
            print(f"{r['repo']}: {word} ({r['minutes']:.1f} min) {r['id']}", flush=True)
    for r in sorted(results, key=lambda r: repos.index(r["repo"])):
        if r["status"] != "failed":
            print(describe_export(r["repo"], export_folder(r["repo"], r["id"])))
    failed = [r for r in results if r["status"] == "failed"]
    for r in failed:
        print(f"\nFAILED {r['repo']}:\n{r['error']}")
    if failed:
        print(f"\n{len(failed)} of {len(repos)} failed: {', '.join(r['repo'] for r in failed)}. The others are built; "
              "rerun the same command to retry only the failed ones.")
    return not failed


def missing_repos(git: dict, shortlist: str | None = None) -> list[str]:
    repos = sorted({r for pool in load_pools().values() for r in pool})
    return [r for r in repos if not local_export(r, git, shortlist)]


# =====================================================================================================
# rule builds: notebook 03, once per pool
# =====================================================================================================

def resolve_export(repo: str, git: dict, base: dict | None, shortlist: str | None = None) -> dict:
    """Which export of `repo` a new dataset uses: the one built here at this commit, else the one in --exports-from."""
    export_id = local_export(repo, git, shortlist)
    sha = None
    if export_id is None and base is not None and repo in base["exports"]:
        export_id, sha = base["exports"][repo]["id"], base["exports"][repo].get("sha256")
    if export_id is None:
        flag = f" --shortlist {shortlist}" if shortlist else ""
        raise PipelineError(
            f"no export of {repo} made by the current notebook 01 on this machine. Either build one "
            f"(python scripts/build_data.py --repo {repo}{flag}) or reuse the export of an existing dataset "
            "(add --exports-from <dataset>).")
    folder = export_folder(repo, export_id)
    if not folder.exists():   # built elsewhere: take it from Drive
        folder = runs.fetch_build(runs.export_zip(runs.drive_root(), repo, export_id), sha)
    if shortlist_of(folder) != shortlist:
        raise PipelineError(f"export {export_id} of {repo} has shortlist {shortlist_of(folder) or 'neighbours'}, "
                            f"not {shortlist or 'neighbours'}")
    sha_file = Path(str(work_dir() / "repos" / repo / export_id) + ".zip.sha256")
    if sha is None and sha_file.exists():
        sha = sha_file.read_text().strip()
    return {"id": export_id, "folder": folder, "sha256": sha, "fingerprint": (folder / "fingerprint.txt").read_text().strip()}


def describe_rules(folder: Path, manifest: dict, repos: list[str]) -> None:
    import pandas as pd

    chosen = manifest["chosen"]
    secs = sum(c["seconds"] for c in manifest["amie"]["commands"])
    print(f"AMIE: {len(manifest['amie']['commands'])} runs, {secs:.0f} s in total")
    rules = pd.read_parquet(folder / repos[0] / "rules.parquet")
    print(f"rules kept (confidence and support recounted; usable as links, confidence >= {manifest['min_confidence_written']}):")
    print(rules[["rule_id", "template", "shape", "std_confidence", "support"]].round(3).to_string(index=False))
    print(f"chosen on validation: rule length {chosen['maxad']}, confidence >= {chosen['min_std_confidence']} "
          f"({int((rules.std_confidence >= chosen['min_std_confidence']).sum())} rules)")
    for repo in repos:
        links = pd.read_parquet(folder / repo / "rule_links.parquet")
        n_issues = links.issue_id.nunique() or 1
        at = links[links.confidence >= chosen["min_std_confidence"]]
        print(f"  {repo}: {len(links):,} rule links, {len(at) / n_issues:.0f} per issue at the chosen confidence "
              f"({len(links) / n_issues:.0f} at every confidence)")
    prop = pd.read_csv(folder / "results" / "rule_propagation.csv")
    val = prop[(prop.repos == "pooled") & (prop.split == "val")].set_index("method")["R@10"]
    print("rule propagation, validation R@10 (pool repositories): " + "; ".join(f"{m} {v:.3f}" for m, v in val.items()))


def build_rules(pool: str, dataset: str, repos: list[str] | None, exports_from: str | None, unseen: list[str],
                git: dict, shortlist: str | None = None) -> None:
    pools = load_pools()
    if pool not in pools:
        raise PipelineError(f"configs/pools.yaml has no pool {pool!r}. Pools: {', '.join(pools)}")
    pool_repos = list(pools[pool])
    repos = repos or pool_repos
    if set(pool_repos) - set(repos):
        raise PipelineError(f"pool {pool} holds {sorted(set(pool_repos) - set(repos))}, which --repos leaves out")
    if set(unseen) & set(pool_repos):
        raise PipelineError(f"{sorted(set(unseen) & set(pool_repos))}: an unseen repository must not be in the rule pool")
    tiers = {r: "unseen" if r in unseen else "familiar" for r in repos}
    not_mined = [r for r in repos if r not in pool_repos and tiers[r] == "familiar"]
    if not_mined:
        raise PipelineError(f"{not_mined} are not in pool {pool}: add them to a pool, or list them under --unseen")

    base = runs.load_dataset(exports_from, ROOT) if exports_from else None
    exports = {r: resolve_export(r, git, base, shortlist) for r in repos}
    # rule links join shortlisted functions, so a build for another shortlist gets its own name
    name = f"{pool}-{shortlist}" if shortlist else pool
    rule_id = runs.build_id(name, git)
    for old in sorted((work_dir() / "rules").glob(f"{name}_*_{runs.commit_tag(git)}/manifest.json")):
        rule_id = old.parent.name   # built on an earlier day at this commit
    out = work_dir() / "rules" / rule_id
    applied = {r: e["id"] for r, e in exports.items()}
    print(f"mining on {len(pool_repos)} repos ({pool}), applying to {len(repos)}: rule build {rule_id}")

    if (out / "manifest.json").exists():
        manifest = json.loads((out / "manifest.json").read_text())
        if manifest["applied_to"] != applied:
            raise PipelineError(
                f"rule build {rule_id} already exists for other exports ({manifest['applied_to']}).\nA rule build is "
                "never rewritten. Add a new pool name to configs/pools.yaml (same repositories, new name) and use it.")
        print(f"rule build {rule_id}: already built, skipped")
    else:
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        spec = {"id": rule_id, "pool": pool, "pool_repos": pool_repos, "out": str(out), "work": str(out) + "_work",
                "repos": {r: {"export": str(e["folder"]), "export_id": e["id"], "fingerprint": e["fingerprint"],
                              "tier": tiers[r], "results": str(e["folder"] / "results")} for r, e in exports.items()},
                "shortlist": shortlist or "neighbours"}
        spec_path = Path(str(out) + ".spec.json")
        spec_path.write_text(json.dumps(spec, indent=2))
        ok, minutes, err = execute(NB03, RUNS_DIR / f"03_{name}.ipynb",
                                   {"RULE_BUILD_SPEC": str(spec_path), "GIT_COMMIT": runs.commit_tag(git)})
        if not ok or not (out / "manifest.json").exists():
            shutil.rmtree(out, ignore_errors=True)
            raise PipelineError(f"notebook 03 failed after {minutes:.1f} min:\n{err}")
        print(f"notebook 03: ok ({minutes:.1f} min); saved as notebooks/runs/03_{name}.ipynb")
        manifest = json.loads((out / "manifest.json").read_text())
    zip_path = out.with_suffix(".zip")
    if not zip_path.exists():
        runs.zip_folder(out, zip_path)
    describe_rules(out, manifest, repos)

    ds = {"exports": {r: {"id": e["id"], "tier": tiers[r], "fingerprint": e["fingerprint"], "sha256": e["sha256"]}
                      for r, e in exports.items()},
          "rules": rule_id, "rules_sha256": runs.sha256_file(zip_path)}
    runs.check_dataset({**ds, "name": dataset}, manifest)
    flag = f" --shortlist {shortlist}" if shortlist else ""
    write_dataset(dataset, ds, f"--rules {pool} --dataset {dataset}{flag}", f"{len(repos)} exports + {rule_id}")


def build_plain_dataset(dataset: str, repos: list[str], exports_from: str | None, unseen: list[str], git: dict,
                        shortlist: str | None = None) -> None:
    """A dataset of exports only, without mining rules: it has the plain view and no rules view."""
    base = runs.load_dataset(exports_from, ROOT) if exports_from else None
    exports = {r: resolve_export(r, git, base, shortlist) for r in repos}
    ds = {"exports": {r: {"id": e["id"], "tier": "unseen" if r in unseen else "familiar", "fingerprint": e["fingerprint"],
                          "sha256": e["sha256"]} for r, e in exports.items()}}
    flag = f" --shortlist {shortlist}" if shortlist else ""
    write_dataset(dataset, ds, f"--no-rules --dataset {dataset} --repos {','.join(repos)}{flag}",
                  f"{len(repos)} exports, no rule build")


def write_dataset(dataset: str, ds: dict, command: str, summary: str) -> None:
    path = ROOT / "datasets" / f"{dataset}.yaml"
    text = (f"# Written by: python scripts/build_data.py {command}\n"
            "# Which export of each repository, and which rule build. Never edit this file once a run has used it:\n"
            "# copy it to a new name instead (notes/pipeline.md).\n" + yaml.safe_dump(ds, sort_keys=False))
    if path.exists() and yaml.safe_load(path.read_text()) != ds:
        raise PipelineError(f"datasets/{dataset}.yaml already exists and names other builds. A dataset file is never "
                            "edited: choose a new --dataset name.")
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
    print(f"wrote datasets/{dataset}.yaml: {summary}. Commit it, then: "
          f"python scripts/build_data.py --publish --dataset {dataset}")


# =====================================================================================================
# publish to the shared Drive, baselines as runs, the old zip layout
# =====================================================================================================

def publish_one(dest: Path, local_zip: Path, sha: str | None, note: str) -> None:
    rel = dest.relative_to(runs.drive_root()).as_posix()
    if dest.exists():
        actual = runs.sha256_file(dest)
        if sha and actual != sha:
            raise PipelineError(f"{rel} is on Drive with another sha256 ({actual[:12]}..., expected {sha[:12]}...). "
                                "Nothing was overwritten. Find out who built it before going on.")
        print(f"{rel} (sha256 {actual[:12]}…, {note}): already on Drive")
        return
    if not local_zip.exists():
        raise PipelineError(f"{rel} is neither on Drive nor built on this machine ({local_zip.name} not found)")
    actual = runs.sha256_file(local_zip)
    if sha and actual != sha:
        raise PipelineError(f"{local_zip.name}: sha256 {actual[:12]}... differs from the dataset file ({sha[:12]}...)")
    runs.drive_write(dest, src=local_zip)
    print(f"{rel} (sha256 {actual[:12]}…, {note}): copied, {dest.stat().st_size / 1e6:.1f} MB")


def publish(dataset: str) -> None:
    drive = runs.drive_root()
    for folder in runs.drive_folders():
        (drive / folder).mkdir(parents=True, exist_ok=True)
    ds = runs.load_dataset(dataset, ROOT)
    ids = [e["id"] for e in ds["exports"].values()] + ([ds["rules"]] if ds.get("rules") else [])
    if any(i.endswith("-dirty") for i in ids):
        raise PipelineError("this dataset names a build made from uncommitted changes (-dirty). Commit, rebuild, "
                            "then publish: a build on Drive must be traceable to a commit.")
    for repo, e in ds["exports"].items():
        publish_one(runs.export_zip(drive, repo, e["id"]), work_dir() / "repos" / repo / f"{e['id']}.zip",
                    e.get("sha256"), f"fingerprint {e['fingerprint'][:12]}…")
    if ds.get("rules"):
        publish_one(runs.rule_zip(drive, ds["rules"]), work_dir() / "rules" / f"{ds['rules']}.zip",
                    ds.get("rules_sha256"), "rule build")
    print(f"published dataset {dataset}: {len(ds['exports'])} exports"
          f"{' + 1 rule build' if ds.get('rules') else ', no rule build'}; nothing overwritten")


def save_baselines(dataset: str, git: dict) -> None:
    """Save TF-IDF, graph smoothing and rule propagation as runs of `baselines_<dataset>`, one arm per method."""
    import pandas as pd

    drive = runs.drive_root()
    ds = runs.load_dataset(dataset, ROOT)
    exports, rule_folder, manifest = runs.dataset_builds(ds, drive)
    familiar = [r for r, e in ds["exports"].items() if e["tier"] == "familiar"]   # baselines use labels
    name = f"baselines_{dataset}"
    exp = {"name": name, "dataset": dataset, "smoke": False, "baseline_arm": "tfidf",
           "model": {"init": "baseline", "train": False, "ctx": None, "steps": None, "passes": None,
                     "select_by": None, "eval_seed": None},
           "grid": {"arm": {a: {"view": {"tables": "plain"}} for a in BASELINE_ARMS}, "seed": [0]}}
    earlier = {r["arm"]: r for r in runs.list_runs(drive, name)
               if r["status"] == "done" and r["fingerprint"] == ds["fingerprint"] and r["rule_build"] == ds.get("rules")}
    for arm, label in BASELINE_ARMS.items():
        if arm in earlier:
            where = f"the old {runs.OLD_RUNS_FOLDER}/ folder" if earlier[arm]["old_folder"] else f"{runs.runs_folder()}/"
            print(f"{name}, {arm}: already on Drive for these builds ({earlier[arm]['run_id']}, in {where}), skipped")
            continue
        frames = []
        for repo in familiar:
            if arm == "rule_propagation":
                path = rule_folder / repo / "rule_propagation_scores.parquet" if rule_folder else None
                if path is None or not path.exists():
                    continue
                df = pd.read_parquet(path)
            else:
                df = pd.read_parquet(exports[repo] / "results" / f"{repo}_baseline_scores.parquet")
                df = df[df.method == arm]
            df = df[df.split.isin(runs.EVAL_SPLITS)]
            frames.append(pd.DataFrame({
                "repo": repo, "tier": "familiar", "split": df.split.values, "issue_id": df.issue_id.astype("int64").values,
                "function_id": df.function_id.astype("int64").values, "score": df.score.astype("float64").values,
                "label": df.label.astype(bool).values, "n_gold": df.n_gold.astype("int64").values,
                "tiebreak": df["rank"].astype("int64").values}))
        if not frames:
            print(f"{name}, {arm}: no scores in these builds, skipped")
            continue
        run = {"arm": arm, "seed": 0, "run_id": runs.run_id(name, arm, 0, git)}
        view = "plain" if arm != "rule_propagation" else (
            f"rules>={manifest['chosen']['min_std_confidence']}, lambda {manifest['chosen']['propagation_lambda']}")
        record = runs.start_run(drive, exp, run, git, ds, view)
        per = pd.concat(frames, ignore_index=True)
        runs.save_run(drive, record, per, log=f"{label}: scores from the builds of dataset {dataset}\n",
                      train_minutes=0.0, score_minutes=0.0)
        print(f"saved {run['run_id']}, status done ({len(per):,} candidates, {per.groupby(['repo', 'issue_id']).ngroups} issues)")
    from rule_aware_rt import ledger
    try:   # the baselines are saved; the ledger is derived from the run folders, so a failure here loses nothing
        print(ledger.rebuild(drive)["line"])
    except Exception as err:   # noqa: BLE001
        print(f"WARNING: {runs.LEDGER_FILE} not rebuilt ({type(err).__name__}: {err}). The baselines are saved; "
              "rebuild it with: python scripts/evaluate.py --ledger")


def legacy_zip(dataset: str) -> None:
    """The old layout: one zip holding relbench/grepo-<repo>/ for every repository, with or without the rule tables."""
    drive = runs.drive_root()
    ds = runs.load_dataset(dataset, ROOT)
    out_dir = work_dir() / "legacy"
    for variant in ("plain", "rules"):
        tmp = out_dir / f"_{dataset}_{variant}"
        info = runs.assemble_dataset(ds, {"tables": variant}, tmp, drive)
        for repo in info["repos"]:
            check = subprocess.run([sys.executable, "-m", "relbench.validate", str(tmp / "relbench" / f"grepo-{repo}")],
                                   capture_output=True, text=True)
            if check.returncode:
                raise PipelineError(f"RelBench validation failed for {repo} ({variant}):\n{check.stdout[-1500:]}{check.stderr[-1500:]}")
        zip_path = runs.zip_folder(tmp, out_dir / f"grepo_relbench_{dataset}_{variant}.zip")
        shutil.rmtree(tmp)
        print(f"{zip_path.name}: {len(info['repos'])} repositories, view {info['view']}, RelBench validation passed, "
              f"{zip_path.stat().st_size / 1e6:.1f} MB, in {out_dir}")
    print("To use one with notebook 04 the old way: upload it to CS224W/ProjectFiles/ under the name the notebook "
          "expects (see CONTRIBUTING.md, 'Old way').")


def main() -> None:
    p = argparse.ArgumentParser(description="Build exports (notebook 01), rule builds (notebook 03) and dataset files.",
                                epilog="See notes/pipeline.md for the steps in order.")
    p.add_argument("--repo", action="append", default=[], help="build the export of this repository (repeatable)")
    p.add_argument("--all-missing", action="store_true",
                   help="build every repository of configs/pools.yaml that has no current export on this machine")
    p.add_argument("--jobs", type=int, default=1, help="how many repositories to build at the same time (default 1)")
    p.add_argument("--rules", metavar="POOL", help="mine rules on this pool of configs/pools.yaml (needs --dataset)")
    p.add_argument("--dataset", metavar="NAME", help="the dataset file to write (--rules) or to use (--publish, ...)")
    p.add_argument("--repos", help="with --rules: every repository of the dataset, comma-separated (default: the pool)")
    p.add_argument("--unseen", default="", help="with --rules: repositories of --repos that are unseen, comma-separated")
    p.add_argument("--exports-from", metavar="DATASET",
                   help="with --rules: for a repository not built at this commit, use the export this dataset names")
    p.add_argument("--publish", action="store_true", help="copy the dataset's builds to Drive and save its baselines as runs")
    p.add_argument("--baselines", action="store_true", help="only save the dataset's baselines as runs on Drive")
    p.add_argument("--legacy-zip", action="store_true", help="write the dataset as the old plain and rules zips")
    p.add_argument("--no-rules", action="store_true",
                   help="with --dataset and --repos: write a dataset of exports only, without mining rules (plain view only)")
    p.add_argument("--shortlist", metavar="SPEC",
                   help="with --repo, --all-missing, --rules: another shortlist than the proposal's, smoothing-<N> "
                        "(top N by graph smoothing) or tfidf-<N> (top N by TF-IDF)")
    args = p.parse_args()
    if args.shortlist and not re.fullmatch(r"(smoothing|tfidf)-[1-9][0-9]*", args.shortlist):
        p.error(f"--shortlist {args.shortlist}: expected smoothing-<N> or tfidf-<N>, e.g. smoothing-300")
    git = runs.git_info(ROOT)
    did = False
    try:
        repos = list(args.repo) + (missing_repos(git, args.shortlist) if args.all_missing else [])
        if repos:
            did = True
            if git["dirty"]:
                print("note: uncommitted changes, so these builds are named -dirty and cannot be published")
            if not build_exports(list(dict.fromkeys(repos)), args.jobs, git, args.shortlist):
                sys.exit(1)
        elif args.all_missing:
            did = True
            print("every repository of configs/pools.yaml has a current export on this machine: nothing to build")
        if args.rules:
            did = True
            if not args.dataset:
                raise PipelineError("--rules needs --dataset <name>: the dataset file to write")
            build_rules(args.rules, args.dataset, [r for r in (args.repos or "").split(",") if r] or None,
                        args.exports_from, [r for r in args.unseen.split(",") if r], git, args.shortlist)
        if args.no_rules:
            did = True
            if args.rules or not args.dataset or not args.repos:
                raise PipelineError("--no-rules needs --dataset <name> and --repos a,b,c, and no --rules")
            build_plain_dataset(args.dataset, [r for r in args.repos.split(",") if r], args.exports_from,
                                [r for r in args.unseen.split(",") if r], git, args.shortlist)
        for flag, name in ((args.publish, "--publish"), (args.baselines, "--baselines"), (args.legacy_zip, "--legacy-zip")):
            if flag and not args.dataset:
                raise PipelineError(f"{name} needs --dataset <name>")
        if args.publish:
            did = True
            publish(args.dataset)
        if args.publish or args.baselines:
            did = True
            save_baselines(args.dataset, git)
        if args.legacy_zip:
            did = True
            legacy_zip(args.dataset)
    except PipelineError as e:
        sys.exit(f"\nSTOPPED: {e}")
    if not did:
        p.print_help()


if __name__ == "__main__":
    main()
