"""Approximate data-flow links between functions (`shared_state`), read from the code text the export already holds.

GREPO's graph has calls, inherits, contains and previous-version edges, and no data-flow edges. This module adds an
approximate one without a new export: for every function VERSION (one row of `functions`), Python's `ast` lists

    self reads / writes      attributes read or written on the method's first argument (`self.x`, `cls.x`)
    module reads / writes    module-level names: written only after a `global X` declaration, read when loaded
                             and not assigned locally

and two function versions are linked writer -> reader when one writes a name the other reads:

    scope "self"    both are methods of the same class version (same `class_id`)
    scope "module"  both are in the same file version (same `file_id`)

One row per (writer, reader, scope), with the names in one text cell (`self.x, self.y` or `global X`): RT reads a
row per edge (notes/rt_relations.md, "each edge is a row"), so one row per pair costs the least context.

Dating. A row's `time` is the later `valid_from` of its two ends, exactly how the export dates `calls` rows (checked
on twine: every `calls.time` equals the later `valid_from` of caller and callee). The ends are versions that exist
together (same class version or same file version, which share one `valid_from`), so a link exists from the commit
that made both versions, never earlier, and RT's time filter hides it from any issue filed before that commit.

Limits (Python is dynamic, so this is an approximation): attributes reached through another name (`obj.x`,
`other.self_like`), `setattr` / `getattr`, properties, inherited attributes (only the same class version is linked),
and module names written at module level (the export has function code only, no file code) are all missed. A method
call `self.f()` is not counted as reading `f`. Nested functions are part of their parent's code, so the parent counts
their accesses too. Code that does not parse is counted and skipped (`build_shared_state` returns the count).

Laptop and clone only: this file is not embedded in the Colab notebooks' package cell (scripts/sync_colab_package.py).
"""

from __future__ import annotations

import ast
import textwrap
import warnings

SHARED_STATE = "shared_state"
SHARED_STATE_TABLE = {"pkey": None, "time_col": "time",
                      "fkeys": {"writer_id": "functions", "reader_id": "functions"}}
SCOPES = ("self", "module")


def _source(code: str) -> str:
    """The export strips the indentation of a function's first line but not of the others: put it back together."""
    lines = str(code).split("\n")
    rest = textwrap.dedent("\n".join(lines[1:]))
    return lines[0].lstrip() + "\n" + textwrap.indent(rest, "    ")


def state_access(code: str) -> dict | None:
    """What one function version reads and writes. None if its code does not parse.

    Returns {"receiver": first argument name or None, "self_reads", "self_writes", "module_reads", "module_writes"}
    (sets of names). `self_*` use the first argument whatever it is called; the caller decides whether the function
    is a method (it has a class_id)."""
    tree = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)   # old code with escapes like '\\w' in plain strings
        for src in (_source(code), textwrap.dedent(str(code))):
            try:
                tree = ast.parse(src)
                break
            except (SyntaxError, ValueError):
                continue
    if tree is None:
        return None
    fn = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if fn is None:
        return None
    args = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    receiver = args[0] if args else None
    params = set(args) | {a.arg for a in fn.args.kwonlyargs} | {a.arg for a in (fn.args.vararg, fn.args.kwarg) if a}
    called = {id(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}
    declared_global = {name for n in ast.walk(fn) if isinstance(n, ast.Global) for name in n.names}
    out = {"receiver": receiver, "self_reads": set(), "self_writes": set(), "module_reads": set(), "module_writes": set()}
    local_stores = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == receiver:
            if isinstance(n.ctx, (ast.Store, ast.Del)):
                out["self_writes"].add(n.attr)
            elif id(n) not in called:
                out["self_reads"].add(n.attr)
        elif isinstance(n, ast.Name):
            if isinstance(n.ctx, (ast.Store, ast.Del)):
                (out["module_writes"] if n.id in declared_global else local_stores).add(n.id)
            else:
                out["module_reads"].add(n.id)
        elif isinstance(n, ast.AugAssign):   # self.x += 1 reads x too
            t = n.target
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == receiver:
                out["self_reads"].add(t.attr)
            elif isinstance(t, ast.Name) and t.id in declared_global:
                out["module_reads"].add(t.id)
    out["module_reads"] -= (local_stores | params) - declared_global
    return out


def build_shared_state(functions) -> tuple["pd.DataFrame", dict]:  # noqa: F821
    """The `shared_state` table for one export's `functions` table, and counts for the record.

    Columns: writer_id, reader_id (Int64, function versions), name (text), scope ("self" / "module"), time.
    Sorted by (time, writer_id, reader_id, scope); no self-links; one row per (writer, reader, scope)."""
    import pandas as pd

    fns = functions[["function_id", "file_id", "class_id", "code", "valid_from"]]
    access, failed = {}, 0
    for fid, code in zip(fns.function_id.to_numpy(), fns.code.to_numpy()):
        a = state_access(code) if isinstance(code, str) and code.strip() else None
        if a is None:
            failed += 1
        else:
            access[int(fid)] = a
    when = dict(zip(fns.function_id.astype("int64"), fns.valid_from))
    rows = []
    for scope, group_col, reads, writes, prefix in (("self", "class_id", "self_reads", "self_writes", "self."),
                                                     ("module", "file_id", "module_reads", "module_writes", "global ")):
        members = fns.dropna(subset=[group_col])
        for _, grp in members.groupby(group_col, sort=True):
            ids = [int(f) for f in grp.function_id if int(f) in access]
            writers: dict[str, list[int]] = {}
            for f in ids:
                for name in access[f][writes]:
                    writers.setdefault(name, []).append(f)
            if not writers:
                continue
            pairs: dict[tuple[int, int], set] = {}
            for r in ids:
                for name in access[r][reads] & writers.keys():
                    for w in writers[name]:
                        if w != r:
                            pairs.setdefault((w, r), set()).add(name)
            for (w, r), names in pairs.items():
                rows.append((w, r, ", ".join(prefix + n for n in sorted(names)), scope, max(when[w], when[r])))
    out = pd.DataFrame(rows, columns=["writer_id", "reader_id", "name", "scope", "time"])
    out = out.sort_values(["time", "writer_id", "reader_id", "scope"], kind="stable").reset_index(drop=True)
    for col in ("writer_id", "reader_id"):
        out[col] = out[col].astype("Int64")
    out["time"] = pd.to_datetime(out["time"]).astype(fns.valid_from.dtype)
    stats = {"functions": len(fns), "unparsed": failed, "links": len(out),
             "links_self": int((out.scope == "self").sum()), "links_module": int((out.scope == "module").sum())}
    return out, stats


def shuffle_shared_state(links, functions, seed: int):
    """The control: the same links, detached from which functions share state.

    Each class version (scope "self") and each file version (scope "module") gets one random permutation of ALL its
    function versions (linked or not), seeded by (seed, scope, group id), and both ends of each of its links are
    relabeled by it. So every link stays inside its class (or file), every function's in- and out-degree sequence
    per group is kept, there are no self-links and no duplicates, and the name, scope and time cells are unchanged;
    only WHICH two functions of the class share state is random. Why within the class and not within the repository
    (the sheet's wording): RT already knows "same class" through class_id, so a control that moved links across
    classes would also add cross-class connections and confound "shares state" with "same class"."""
    import numpy as np
    import pandas as pd

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"the shuffle seed must be a whole number >= 0, not {seed!r}")
    links = links.copy()
    if len(links) == 0:
        return links
    for k, (scope, group_col) in enumerate((("self", "class_id"), ("module", "file_id"))):
        mask = (links.scope == scope).to_numpy()
        if not mask.any():
            continue
        members = functions.dropna(subset=[group_col])[["function_id", group_col]].astype("int64")
        members = members.sort_values([group_col, "function_id"], kind="stable")
        image = {}
        for gid, grp in members.groupby(group_col, sort=True):
            fn = grp.function_id.to_numpy()
            rng = np.random.default_rng([seed, k, int(gid)])
            image.update(zip(fn.tolist(), fn[rng.permutation(len(fn))].tolist()))
        for col in ("writer_id", "reader_id"):
            old = links.loc[mask, col].astype("int64")
            new = old.map(image)
            if new.isna().any():
                raise ValueError(f"shared_state: {int(new.isna().sum())} links have a {col} outside the functions table")
            links.loc[mask, col] = pd.array(new.to_numpy("int64"), dtype="Int64")
    return links
