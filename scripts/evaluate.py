"""Evaluate runs from the shared Drive folder: the same numbers as notebooks/05_evaluate.ipynb, in a terminal.

    python scripts/evaluate.py --experiment dev4_rules                  # progress, Recall@1/5/10, paired test
    python scripts/evaluate.py --experiment dev4_rules --write-master   # also record the runs in results/master/
    python scripts/evaluate.py --all                                    # every run on Drive, whatever branch made it
    python scripts/evaluate.py --master                                 # the results record as one table
    python scripts/evaluate.py --compare RUN_A RUN_B                    # paired test between two runs

Branch runs show validation only. Test and unseen repositories appear only when every run's commit is on main.
Runs whose data has different fingerprints are shown in separate tables and are never compared.
All the logic is in rule_aware_rt/evaluation.py; Recall@K is rule_aware_rt/metrics.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402

from rule_aware_rt import evaluation, runs  # noqa: E402
from rule_aware_rt.runs import PipelineError  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate runs from the shared Drive folder (same numbers as notebook 05).",
                                epilog="See notes/pipeline.md, 'Evaluate' and 'Record the results'.")
    p.add_argument("--experiment", metavar="NAME", help="report on this experiment (e.g. dev4_rules, baselines_dev4)")
    p.add_argument("--write-master", action="store_true", help="with --experiment: write results/master/<run_id>.csv")
    p.add_argument("--all", action="store_true", help="list every run on Drive, grouped by the data it was scored on")
    p.add_argument("--master", action="store_true", help="print the results record (results/master/) as one table")
    p.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"), help="paired test of RUN_A against RUN_B")
    p.add_argument("--results-dir", type=Path, help="write or read the record here instead of results/")
    args = p.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 60)
    try:
        if args.master:
            table = evaluation.read_master(ROOT, args.results_dir)
            print(f"{table.run_id.nunique()} runs, {len(table)} rows in the results record")
            if len(table):
                cols = ["run_id", "kind", "dataset", "view", "tier", "split", "n_issues", "r1_micro", "r5_micro", "r10_micro",
                        "r10_macro", "auroc", "code_commit"]
                print(table[cols].to_string(index=False))
        if args.all or args.experiment or args.compare:
            drive = runs.drive_root()
        if args.all:
            table = evaluation.all_runs_table(drive, ROOT)
            print(f"{len(table)} runs on Drive, in {table.table.nunique() if len(table) else 0} table(s). "
                  "Runs in the same table scored the same candidates; runs in different tables are never compared.")
            for number, part in table.groupby("table"):
                print(f"\ntable {number}: fingerprint {part.fingerprint.iloc[0]}, dataset(s) {', '.join(sorted(set(part.dataset)))}")
                print(part.drop(columns=["table", "fingerprint"]).to_string(index=False))
        if args.compare:
            found = {r["run_id"]: evaluation.annotate(r, ROOT) for r in runs.list_runs(drive)}
            missing = [r for r in args.compare if r not in found]
            if missing:
                raise PipelineError(f"no such run on Drive: {', '.join(missing)}")
            a, b = (found[r] for r in args.compare)
            evaluation.comparable(a, b)
            pair = [{**a, "arm": "A"}, {**b, "arm": "B"}]
            print(f"{evaluation.banner(pair)}\nA = {a['run_id']}\nB = {b['run_id']}")
            print(evaluation.paired(pair, "B").round(4).to_string(index=False))
        if args.experiment:
            rep = evaluation.report(args.experiment, drive, ROOT)
            print(rep["text"])
            if args.write_master:
                if not rep["used"]:
                    raise PipelineError(f"experiment {args.experiment} has no finished run to record")
                print(evaluation.write_master(rep["used"], ROOT, args.results_dir)["line"])
        elif args.write_master:
            raise PipelineError("--write-master needs --experiment <name>")
    except PipelineError as e:
        sys.exit(f"\nSTOPPED: {e}")
    if not (args.master or args.all or args.experiment or args.compare):
        p.print_help()


if __name__ == "__main__":
    main()
