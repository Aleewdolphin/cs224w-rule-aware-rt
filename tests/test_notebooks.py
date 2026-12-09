"""The generated notebooks match their sources, and every code cell of the pipeline notebooks is valid Python."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["00_check_setup", "01_grepo_pipeline", "03_amie_rules", "04_rt_finetune", "05_evaluate"]


def sources(path: Path) -> list[tuple[str, str]]:
    return [(c["cell_type"], "".join(c["source"])) for c in json.loads(path.read_text(encoding="utf-8"))["cells"]]


@pytest.mark.parametrize("script", ["build_03_amie.py", "build_05_evaluate.py"])
def test_generated_notebook_is_current(script):
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--check"], capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stdout + res.stderr


def test_notebook_04_is_current(tmp_path):
    # build_04_finetune.py writes next to itself, so run a copy of it and compare with the committed notebook
    shutil.copytree(ROOT / "scripts", tmp_path / "scripts")
    shutil.copytree(ROOT / "rule_aware_rt", tmp_path / "rule_aware_rt", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "notebooks").mkdir()
    res = subprocess.run([sys.executable, str(tmp_path / "scripts" / "build_04_finetune.py")], capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    assert sources(tmp_path / "notebooks" / "04_rt_finetune.ipynb") == sources(ROOT / "notebooks" / "04_rt_finetune.ipynb"), (
        "notebooks/04_rt_finetune.ipynb is out of date: run `python scripts/build_04_finetune.py`")


def test_notebook_00_is_current():
    spec_path = ROOT / "scripts" / "check_setup.py"
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_setup", spec_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert sources(ROOT / "notebooks" / "00_check_setup.ipynb") == module.NOTEBOOK_CELLS, (
        "notebooks/00_check_setup.ipynb is out of date: run `python scripts/check_setup.py --write-notebook`")


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_every_code_cell_is_valid_python(name):
    transformer = pytest.importorskip("IPython.core.inputtransformer2").TransformerManager()
    for i, (kind, source) in enumerate(sources(ROOT / "notebooks" / f"{name}.ipynb")):
        if kind == "code":
            compile(transformer.transform_cell(source), f"{name}.ipynb cell {i}", "exec")   # raises SyntaxError


def test_old_cells_of_notebook_04_run_only_the_old_way():
    # every cell that reads the old zips or trains the old way sits under the EXPERIMENT guard
    code = [s for kind, s in sources(ROOT / "notebooks" / "04_rt_finetune.ipynb") if kind == "code"]
    for marker in ('ZIP_NAME = {', 'RUN_ID = f"rt-j-{VARIANT}', 'tag = ("" if DATASET == "4repo"'):
        cells = [s for s in code if marker in s]
        assert len(cells) == 1 and cells[0].startswith("if EXPERIMENT is None:\n"), marker
    first = next(s for s in code if s.startswith("EXPERIMENT = "))
    assert first.splitlines()[0].startswith("EXPERIMENT = None"), "the default must stay the old way"


def test_notebook_04_experiment_loop_publishes_checkpoints_on_drive_in_every_run(tmp_path, monkeypatch):
    """Google Drive in Colab refuses hard links, which rt.train uses to publish a checkpoint. The training text swaps
    os.link for a copy; the experiment loop runs that text once per run, so it must put os.link back after each run
    (a second swap on top of the first calls itself forever)."""
    import ast
    import os
    import textwrap

    cell = next(src for kind, src in sources(ROOT / "notebooks" / "04_rt_finetune.ipynb")
                if kind == "code" and src.startswith("if EXPERIMENT is not None:") and "train(" in src)

    # where the pieces sit in the loop: the swap is inside the per-run try, before train(); the try's finally undoes it
    loop = next(n for n in ast.walk(ast.parse(cell)) if isinstance(n, ast.While))
    at = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Try))
    keep, attempt = loop.body[at - 1], loop.body[at]
    assert ast.unparse(keep) == "REAL_LINK = os.link"
    assert [ast.unparse(n) for n in attempt.finalbody] == ["os.link = REAL_LINK"]
    inside = [n.lineno for n in ast.walk(attempt) if isinstance(n, ast.Assign) and ast.unparse(n) == "os.link = _link_or_copy"]
    train_calls = [n.lineno for n in ast.walk(attempt) if isinstance(n, ast.Call) and ast.unparse(n.func) == "train"]
    assert len(inside) == 1 and len(train_calls) == 1 and inside[0] < train_calls[0]

    # the swap's own lines, run twice as the loop does, on a file system that refuses hard links
    lines = cell.splitlines()
    first = next(i for i, line in enumerate(lines) if line.strip() == "import os, shutil")
    last = next(i for i, line in enumerate(lines) if line.strip() == "os.link = _link_or_copy")
    swap = textwrap.dedent("\n".join(lines[first:last + 1]))

    def drive_link(src, dst, **kwargs):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", drive_link)
    (tmp_path / "latest.tmp").write_text("weights")
    scope = {"os": os}
    for run in (1, 2):
        exec(ast.unparse(keep), scope)
        try:
            exec(swap, scope)
            os.link(tmp_path / "latest.tmp", tmp_path / f"latest_{run}.safetensors")   # what rt.train does
        finally:
            exec("\n".join(ast.unparse(n) for n in attempt.finalbody), scope)
        assert (tmp_path / f"latest_{run}.safetensors").read_text() == "weights"
        assert os.link is drive_link


def test_notebook_04_experiment_loop_keeps_training_files_off_drive_unless_asked():
    """A run's training files are about 2 GB and a full Drive fails without an error. By default RT's trainer writes
    to this machine's disk; `resume_on_drive: true` puts it in the run folder. Either way the files go only after
    the run is saved as done, and a kept checkpoint is copied before the run folder is frozen."""
    cell = next(src for kind, src in sources(ROOT / "notebooks" / "04_rt_finetune.ipynb")
                if kind == "code" and src.startswith("if EXPERIMENT is not None:") and "train(" in src)
    assert 'runs.run_dir(DRIVE, RUN_ID) if RESUME_ON_DRIVE else SCRATCH / "rt_ckpts" / RUN_ID' in cell
    space, train = cell.index("runs.drive_space_line(DRIVE"), cell.index("train(")
    keep, save = cell.index("runs.keep_checkpoint(DRIVE, RUN_ID, best_path)"), cell.index("runs.save_run(DRIVE")
    clear = cell.index('runs.clear_checkpoints(DRIVE, RUN_ID, OUT_ROOT, keep=EXP["keep_checkpoint"])')
    assert space < train < keep < save < clear


def experiment_cell() -> str:
    return next(src for kind, src in sources(ROOT / "notebooks" / "04_rt_finetune.ipynb")
                if kind == "code" and src.startswith("if EXPERIMENT is not None:") and "train(" in src)


def test_notebook_04_selects_by_validation_recall_at_10_in_experiment_mode():
    """RT's trainer can only select (and stop early) by AUROC. With select_by: val_r10 it keeps every check and does
    not stop early; after training every check is scored on validation and the best is published as best_clf, which
    is what scoring, keep_checkpoint and clear_checkpoints read. The legacy cell is unchanged."""
    cell = experiment_cell()
    assert "keep_all_ckpts=SELECT_BY == \"val_r10\"" in cell and "early_stop_after_steps=PATIENCE" in cell
    assert 'SELECT_BY = EXP["model"]["select_by"]' in cell
    order = [cell.index(x) for x in ('PATIENCE = None if SELECT_BY == "val_r10"', "train(", "runs.rt_checks(RUN_DIR)",
                                     'runs.publish_selected(RUN_DIR, SELECTION["best_step"])',
                                     'best_path = RUN_DIR / "best_clf.safetensors"',
                                     "runs.keep_checkpoint(DRIVE, RUN_ID, best_path)", "runs.save_run(DRIVE")]
    assert order == sorted(order)
    assert '**{"best_step": BEST_STEP, **SELECTION}' in cell, "the check table and best_at_end go into run.json"
    assert "runs.training_space_gb(TOTAL_STEPS, EVAL_FREQ, SELECT_BY)" in cell
    legacy = next(src for kind, src in sources(ROOT / "notebooks" / "04_rt_finetune.ipynb")
                  if kind == "code" and src.startswith("if EXPERIMENT is None:") and "train(" in src)
    assert "keep_all_ckpts=False" in legacy and "SELECT_BY" not in legacy


def test_notebook_04_selection_block_picks_the_best_check_on_validation(tmp_path):
    """Run the selection lines themselves, with RT, the GPU and the evaluator replaced by stand-ins: three checks,
    the middle one ranks the changed function first on every validation issue, so it must be published."""
    import textwrap
    import types

    import numpy as np
    import pandas as pd

    from rule_aware_rt import evaluation, runs

    lines = experiment_cell().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith("# ---- select"))
    end = next(i for i, line in enumerate(lines) if i > start and line.strip().startswith("# ---- score"))
    block = textwrap.dedent("\n".join(lines[start:end]))

    run_dir = tmp_path / "ckpts"
    run_dir.mkdir()
    for s in (40, 80, 120):
        (run_dir / f"swa_steps={s}.safetensors").write_text(str(s))
    # two validation issues, 12 candidates each; the changed function is 11th by text, so text order misses it at K = 10
    frame = pd.DataFrame([{"candidate_id": 12 * i + j, "repo": "twine", "tier": "familiar", "split": "val",
                           "issue_id": i, "function_id": 100 + j, "label": int(j == 10), "n_gold": 1, "tiebreak": j + 1}
                          for i in (0, 1) for j in range(12)])

    class Net:
        def __init__(self, step):
            self.step = step

        def to(self, *_):
            return self

    def predict(nets, repo, split):
        out = frame[["candidate_id"]].copy()
        for name, net in nets.items():   # step 80 scores the changed function highest; the others score text order
            out[name] = np.where(frame.label == 1, 1.0, 0.5) if net.step == 80 else -frame.tiebreak.astype(float)
        return out

    said = []
    scope = {"SELECT_BY": "val_r10", "RUN_DIR": run_dir, "DATA": tmp_path, "TRAIN_REPOS": ["twine"],
             "TIERS": {"twine": "familiar"},
             "runs": types.SimpleNamespace(**{**vars(runs), "candidate_frame": lambda d, r, t: frame}),
             "evaluation": evaluation, "pd": pd, "predict": predict, "say": said.append,
             "RelationalTransformer": types.SimpleNamespace(
                 from_pretrained=lambda p, device: Net(int(Path(p).read_text()))),
             "torch": types.SimpleNamespace(bfloat16=None, cuda=types.SimpleNamespace(empty_cache=lambda: None))}
    exec(block, scope)
    assert scope["SELECTION"]["best_step"] == 80 and scope["SELECTION"]["best_at_end"] is False
    assert (run_dir / "best_clf.safetensors").read_text() == "80"
    assert [c["val_R@10"] for c in scope["SELECTION"]["val_checks"]] == [0.0, 1.0, 0.0]
    assert any("step 80" in line for line in said)


def test_notebook_04_runs_zero_shot_without_training_or_checkpoints():
    """`train: false`: no training, no checkpoint selection, no training files to keep or delete; RT-J is scored."""
    cell = experiment_cell()
    train_gate = cell.index('if EXP["model"]["train"]:')
    assert train_gate < cell.index("train(") < cell.index('tuned_model, best_path = base_model, None')
    assert 'SELECT_BY = EXP["model"]["select_by"] if EXP["model"]["train"] else None' in cell
    assert 'if EXP["keep_checkpoint"] and EXP["model"]["train"] and not RESUME_ON_DRIVE:' in cell
    assert 'if not STUB and EXP["model"]["train"]:' in cell
