"""Check one person's setup for the experiment pipeline: the checkout, the packages, the shared Drive folder.

    python scripts/check_setup.py                   # prints what was found; exit code 1 if something is missing
    python scripts/check_setup.py --write-notebook  # rewrite notebooks/00_check_setup.ipynb (the same check in Colab)

It only reads. Run it once after the one-time setup in notes/pipeline.md, and whenever something cannot be found.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rule_aware_rt import runs  # noqa: E402

PACKAGES = ("yaml", "pandas", "pyarrow", "nbconvert", "pytest")   # what the laptop steps need; Colab needs fewer


def check(root: Path = ROOT, laptop: bool = True) -> list[str]:
    """Print the setup and return the list of what is missing (empty = ready)."""
    missing = []
    git = runs.git_info(root)
    print(f"repo: branch {git['branch']} @ {runs.commit_tag(git)}"
          + (" (uncommitted changes: runs and builds from here are named -dirty)" if git["dirty"] else ""))
    found, absent = [], []
    for name in PACKAGES if laptop else PACKAGES[:3]:
        try:
            found.append(f"{name} {getattr(importlib.import_module(name), '__version__', '')}".strip())
        except ImportError:
            absent.append(name)
    print(f"python {sys.version.split()[0]}: {', '.join(found)}")
    if absent:
        missing.append(f"python packages: {', '.join(absent)} (pip install -r requirements.txt)")

    datasets = sorted(p.stem for p in (root / "datasets").glob("*.yaml"))
    experiments = sorted(p.stem for p in (root / "experiments").glob("*.yaml"))
    print(f"datasets in this checkout: {', '.join(datasets) or 'none'}")
    print(f"experiments in this checkout: {', '.join(experiments) or 'none'}")

    value = os.environ.get(runs.DRIVE_ENV)
    if not value and not Path(runs.COLAB_DRIVE).exists():
        print(f"Drive: ${runs.DRIVE_ENV} is not set")
        missing.append(f"${runs.DRIVE_ENV}: set it to the shared CS224W folder, for example\n"
                       f'      export {runs.DRIVE_ENV}="$HOME/Library/CloudStorage/GoogleDrive-<your account>/My Drive/CS224W"\n'
                       "    (needs Google Drive for desktop and the CS224W shortcut in My Drive; notes/pipeline.md, 'One-time setup')")
        return missing
    drive = Path(value).expanduser() if value else Path(runs.COLAB_DRIVE)
    print(f"Drive: ${runs.DRIVE_ENV} = {value}" if value else f"Drive: {drive} (Colab)")
    if not drive.is_dir():
        missing.append(f"the Drive folder {drive} does not exist (is Google Drive for desktop running? is the path right?)")
        return missing
    absent = [f for f in runs.drive_folders() if not (drive / f).is_dir()]
    for folder in runs.drive_folders():
        print(f"  {folder + '/':14s} {'found' if folder not in absent else 'not there yet (the first run makes it)' if folder == runs.runs_folder() else 'MISSING'}")
    absent = [f for f in absent if f != runs.runs_folder()]   # the folder for new runs appears with the first run
    if absent:
        missing.append(f"Drive folders: {', '.join(absent)}. Either {drive} is not the shared CS224W folder, or nothing "
                       "has been published yet (python scripts/build_data.py --publish --dataset <name> creates them)")
    exports = sorted((drive / "builds" / "repos").glob("*/*.zip")) if (drive / "builds" / "repos").is_dir() else []
    rules = sorted((drive / "builds" / "rules").glob("*.zip")) if (drive / "builds" / "rules").is_dir() else []
    by_repo = sorted({p.parent.name for p in exports})
    print(f"builds on Drive: {len(exports)} exports ({', '.join(by_repo) or 'none'}), {len(rules)} rule builds"
          + (f" ({', '.join(p.stem for p in rules)})" if rules else ""))
    for name in datasets:
        ds = runs.load_dataset(name, root)
        gone = [e["id"] for r, e in ds["exports"].items() if not runs.export_zip(drive, r, e["id"]).exists()]
        if ds.get("rules") and not runs.rule_zip(drive, ds["rules"]).exists():
            gone.append(ds["rules"])
        print(f"  dataset {name}: {len(ds['exports'])} exports + {ds.get('rules') or 'no rule build'}: "
              + ("all on Drive" if not gone else f"NOT on Drive: {', '.join(gone)}"))
        if gone:
            missing.append(f"dataset {name}: {len(gone)} build(s) not on Drive ({', '.join(gone)}). Whoever built them runs: "
                           f"python scripts/build_data.py --publish --dataset {name}")
    found = runs.list_runs(drive)
    by_exp: dict[str, int] = {}
    for r in found:
        by_exp[r["experiment"]] = by_exp.get(r["experiment"], 0) + 1
    n_old = sum(bool(r.get("old_folder")) for r in found)
    print(f"runs on Drive: {len(found)}" + (f" ({', '.join(f'{k}: {v}' for k, v in sorted(by_exp.items()))})" if found else "")
          + (f"; {n_old} of them in the old {runs.OLD_RUNS_FOLDER}/ (read only), new runs go to {runs.runs_folder()}/" if n_old else ""))
    return missing


NOTEBOOK_CELLS = [
    ("markdown", """# Check your setup (run once)

**CS224W project: Rule-Aware Relational Transformers for Repository-Level Issue Localization**

Run all. It needs no GPU. It checks the two things experiment mode needs in Colab: the `GH_TOKEN` secret (a GitHub token that can read this repository: a classic token with the `repo` scope unless you own the repository, saved under the key icon on the left with notebook access on) and the shared `CS224W` folder in your Drive (right-click the shared folder, Organize, Add shortcut, My Drive). Then it prints what it found: the branch and commit, the Drive folders, the builds and the datasets. Anything missing is named at the end, with what to do. On a laptop the same check is `python scripts/check_setup.py`. Steps for people: `notes/pipeline.md`."""),
    ("code", """BRANCH = "main"   # the branch to check
GITHUB_REPO = "Aleewdolphin/cs224w-rule-aware-rt\""""),
    ("code", """import subprocess
import sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive, userdata
    try:
        token = userdata.get("GH_TOKEN")
    except Exception:
        raise RuntimeError("no GH_TOKEN secret: add a GitHub token that can read this repository (classic, `repo` scope) under the key icon on the left, with notebook access on") from None
    REPO_DIR = Path("/content/repo")
    steps = ([["git", "clone", "--quiet", f"https://{token}@github.com/{GITHUB_REPO}.git", str(REPO_DIR)]] if not REPO_DIR.exists() else []) + [
        ["git", "-C", str(REPO_DIR), "fetch", "--quiet", "origin"],
        ["git", "-C", str(REPO_DIR), "checkout", "--quiet", "-B", BRANCH, f"origin/{BRANCH}"]]
    for step in steps:
        if subprocess.run(step, capture_output=True).returncode:
            raise RuntimeError("git could not read the repository. Check BRANCH and that the GH_TOKEN secret can read this repository (a fine-grained token works only for the repository owner; use a classic token with the `repo` scope).")
    print("GH_TOKEN works: cloned", BRANCH)
    drive.mount("/content/drive")
else:
    REPO_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_DIR / "scripts"))
import check_setup

missing = check_setup.check(REPO_DIR, laptop=not IN_COLAB)
print("\\nready" if not missing else "\\nMISSING:\\n" + "\\n".join("  - " + m for m in missing))"""),
]


def write_notebook() -> None:
    import nbformat as nbf
    make = {"markdown": nbf.v4.new_markdown_cell, "code": nbf.v4.new_code_cell}
    nb = nbf.v4.new_notebook(cells=[make[kind](text) for kind, text in NOTEBOOK_CELLS],
                             metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for i, c in enumerate(nb.cells):
        c.id = f"cell-{i:02d}"
    nbf.write(nb, ROOT / "notebooks" / "00_check_setup.ipynb")
    print("written notebooks/00_check_setup.ipynb")


def main() -> None:
    p = argparse.ArgumentParser(description="Check this machine's setup for the experiment pipeline (reads only).")
    p.add_argument("--write-notebook", action="store_true", help="rewrite notebooks/00_check_setup.ipynb and exit")
    args = p.parse_args()
    if args.write_notebook:
        write_notebook()
        return
    missing = check()
    if missing:
        print("\nMISSING:\n" + "\n".join("  - " + m for m in missing))
        sys.exit(1)
    print("\nready")


if __name__ == "__main__":
    main()
