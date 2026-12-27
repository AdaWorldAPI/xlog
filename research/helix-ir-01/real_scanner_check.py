#!/usr/bin/env python3
"""Run unmodified scripts/map_retirement.py on real xlog-cube sources (HELIX-IR-01)."""
import importlib.util, json, pathlib

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
spec = importlib.util.spec_from_file_location("map_retirement", REPO / "scripts" / "map_retirement.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)

SRC = REPO / "crates" / "xlog-cube" / "src"
rel = lambda name: str((SRC / name).relative_to(REPO))
names_in = ("lib.rs", "count.rs", "continuation.rs")
files = {rel(n): (SRC / n).read_text() for n in names_in}
flagged = mr.uses(files)  # list of (path, line, expanded_stmt, ...) per map_retirement contract

src_lib = files[rel("lib.rs")].splitlines()
alias_line_no = next(i for i, l in enumerate(src_lib, 1) if l.strip() == "type Rows = BTreeSet<Vec<u32>>;")
per_file = {}
for n in names_in:
    p = rel(n)
    rows = [f for f in flagged if f[0] == p]
    per_file[p] = {"flagged_count": len(rows)}

def non_import_rows_mentions(n):
    stmts = mr.statements(files[rel(n)])
    return sum(1 for st in stmts if not mr.is_import(st) and "Rows" in st)

res = {
    "pinned_scanner": str((REPO / "scripts" / "map_retirement.py").relative_to(REPO)),
    "private_alias_line": {"file": rel("lib.rs"), "line": alias_line_no, "text": src_lib[alias_line_no - 1].strip()},
    "per_file_flagged": per_file,
    "non_import_statements_containing_Rows_token": {
        n: non_import_rows_mentions(n) for n in ("count.rs", "continuation.rs")
    },
}
res["assertion_blind_spot_confirmed"] = (
    res["per_file_flagged"][rel("count.rs")]["flagged_count"] == 0
    and res["per_file_flagged"][rel("continuation.rs")]["flagged_count"] == 0
    and res["non_import_statements_containing_Rows_token"]["count.rs"] > 0
)
(HERE / "results_real_scanner.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
assert res["assertion_blind_spot_confirmed"]
