"""Evaluate runs from the shared Drive folder: the same numbers as notebooks/05_evaluate.ipynb, in a terminal.

    python scripts/evaluate.py --experiment dev4_rules                  # progress, Recall@1/5/10, paired test
    python scripts/evaluate.py --experiment dev4_rules --write-master   # also record the runs in results/master/
    python scripts/evaluate.py --all                                    # every run on Drive, whatever branch made it
    python scripts/evaluate.py --master                                 # the results record as one table
    python scripts/evaluate.py --compare RUN_A RUN_B                    # paired test between two runs
    python scripts/evaluate.py --ledger                                 # rebuild runs_rounds/results.csv and print
                                                                        #     the sheet lines of runs not yet in the sheet
    python scripts/evaluate.py --mark-recorded RUN_ID                   # after pasting a run's line into the sheet

New runs are in CS224W/runs_rounds/. Runs from the old CS224W/runs/ are still read, and every report names them.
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

from rule_aware_rt import evaluation, ledger, runs  # noqa: E402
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
    p.add_argument("--ledger", action="store_true",
                   help="rebuild runs_rounds/results.csv and print the sheet line of every finished run not yet in the sheet")
    p.add_argument("--paste", nargs="+", metavar="RUN_ID", help="print the sheet line of these runs (writes nothing)")
    p.add_argument("--mark-recorded", nargs="+", metavar="RUN_ID", help="note that these runs' lines are in the sheet")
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
        if args.all or args.experiment or args.compare or args.ledger or args.paste or args.mark_recorded:
            drive = runs.drive_root()
        for rid in args.mark_recorded or []:
            print(ledger.mark_recorded(drive, rid))
        if args.ledger or args.mark_recorded:
            result = ledger.rebuild(drive)
            print(result["line"])
            print(f"written: {result['path']}")
            blocks = ledger.paste_blocks(result["table"]) if args.ledger else []
            if blocks:
                print("\n" + "\n\n".join(blocks))
            elif args.ledger:
                print("no finished run is waiting to go into the sheet")
        if args.paste:   # reads the run folders; results.csv is left as it is
            print("\n\n".join(ledger.paste_blocks(ledger.ledger_table(drive), args.paste)))
        if args.all:
            table = evaluation.all_runs_table(drive, ROOT)
            print(f"{len(table)} runs on Drive, in {table.table.nunique() if len(table) else 0} table(s). "
                  "Runs in the same table scored the same candidates; runs in different tables are never compared.")
            old = int((table.folder == runs.OLD_RUNS_FOLDER).sum()) if len(table) else 0
            if old:
                print(f"NOTE: {old} of them read from the old folder {runs.OLD_RUNS_FOLDER}/ (read-only history; "
                      f"new runs go to {runs.runs_folder()}/); see the folder column.")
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
            if runs.old_folder_line(pair):
                print(runs.old_folder_line(pair))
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
    if not (args.master or args.all or args.experiment or args.compare or args.ledger or args.paste or args.mark_recorded):
        p.print_help()


if __name__ == "__main__":
    main()
