#!/usr/bin/env python3
"""Deliverable 3 static comparison witness (XLOG on xlog-cube vs Python scanner vs compiler).

Reproduces end-to-end on a fresh working copy of `fixtures/adversarial`.
Outputs JSON + Markdown-ready summary into --out directory. Exits non-zero on any failed
contract assertion or expectation violation.
"""

import collections
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
XLOG_ROOT = pathlib.Path(os.environ.get("XLOG_ROOT", str(HERE.parent.parent)))
sys.path.insert(0, str(HERE))

from extract_lsp_facts import extract_facts, write_edb, COLL_NAMES, find_brace_blocks  # noqa: E402
from rules_model import load_edb, evaluate_full, EDB_NAMES  # noqa: E402
import gen_fixture

RA_BIN = os.environ.get("RA_BIN", "/tmp/cargo/bin/rust-analyzer")
TOOLS = "/tmp/rustup/toolchains/stable-x86_64-unknown-linux-gnu/lib/rustlib/x86_64-unknown-linux-gnu/bin"

OUT_HEADS = [
    "is_coll", "binding_coll", "binding_coll_canon", "static_coll_site",
    "mut_static_coll_site", "site_prod_coll", "site_test_coll", "mut_site_prod_coll",
    "reaches", "site_reach_coll", "cannot_prove_clean",
]


def load_mr():
    spec = importlib.util.spec_from_file_location("map_retirement_orig", XLOG_ROOT / "scripts" / "map_retirement.py")
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)
    return mr


def tokens_with_lines(src, mr):
    out, out_lines, at = [], [], 0
    while at < len(src):
        m = mr.TOKEN.match(src, at)
        at = m.end()
        kind = m.lastgroup if m.lastgroup != "hash" else "raw"
        if kind == "block":
            depth = 1
            while depth:
                b = mr.BLOCK.search(src, at)
                if b is None:
                    return out, out_lines
                depth += 1 if b.group() == "/*" else -1
                at = b.end()
        elif kind in ("raw", "str", "char"):
            out.append('""')
            out_lines.append(src.count("\n", 0, m.start()) + 1)
        elif kind != "skip":
            out.append(m.group())
            out_lines.append(src.count("\n", 0, m.start()) + 1)
    return out, out_lines


def statements_with_spans(src, mr):
    ts, ls = tokens_with_lines(src, mr)
    assert ts == list(mr.tokens(src)), "token stream differs from mr.tokens"
    out, spans, cur, clines, square = [], [], [], [], 0
    for t, ln in zip(ts, ls):
        importing = "use" in cur[:5] and "fn" not in cur
        if (t == ";" and not square) or (t in "{}" and not importing):
            if cur:
                out.append(tuple(cur))
                spans.append((min(clines), max(clines)))
            cur, clines, square = [], [], 0
        else:
            square += (t == "[") - (t == "]")
            cur.append(t)
            clines.append(ln)
    if cur:
        out.append(tuple(cur))
        spans.append((min(clines), max(clines)))
    assert tuple(out) == mr.statements(src), "statement list differs from mr.statements"
    return out, spans


def count_py_test_scope_flags(rel_files, per_flags):
    total = 0
    for relp, txt in rel_files.items():
        lines = txt.splitlines()
        blocks = find_brace_blocks(lines, r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]")
        flags, spans = per_flags[relp]
        for idx, _ in flags:
            a, b = spans[idx]
            in_block = any(b0 + 1 <= a <= b1 + 1 for b0, b1 in blocks)  # find_brace_blocks returns 0-based lines
            in_test_file = relp.startswith("tests/") or relp == "src/unit_oracle.rs"
            if in_block or in_test_file:
                total += 1
    return total


def python_scanner_per_statement(files, mr):
    parsed = {p: statements_with_spans(s, mr)[0] for p, s in files.items()}
    spans_map = {p: statements_with_spans(s, mr)[1] for p, s in files.items()}
    local, exported = mr.aliases(parsed)
    per_stmt_flags = {}
    reconstructed = []
    for path, stmts in parsed.items():
        names = {n: (n,) for n in mr.NAMES} | exported.get(mr.crate_of(path), {}) | local[path]
        words = {t for s in stmts for t in s}
        for crate, exp in exported.items():
            if mr.module_of(crate) in words:
                names = exp | names
        flags = []
        for idx, s in enumerate(stmts):
            if not mr.is_import(s):
                hit = tuple(k for t in s for k in names.get(t, ()))
                if hit:
                    exp_t = tuple(k for t in s for k in names.get(t, (t,)))
                    reconstructed.append((path, exp_t, hit))
                    flags.append((idx, hit))
        per_stmt_flags[path] = (flags, spans_map[path])
    official = mr.uses(files)
    assert reconstructed == official, (
        f"per-statement replication diverged from unmodified mr.uses: {len(reconstructed)} vs {len(official)}"
    )
    return per_stmt_flags, len(official)


def run_cube(edb_path, out_path, mode):
    script = HERE / "run_xlog_cube.sh"
    dl = HERE / "xlog_rules.dl"
    r = subprocess.run(["bash", str(script), str(edb_path), str(dl), str(out_path), mode],
                       capture_output=True, text=True, env=dict(os.environ))
    if r.returncode != 0:
        raise RuntimeError(f"cube run failed: {r.stdout}\n{r.stderr[-2000:]}")
    m = {}
    for line in open(out_path):
        parts = line.rstrip("\n").split("\t")
        m.setdefault(parts[0], set()).add(tuple(int(x) for x in parts[1:]))
    return m, r.stdout.strip()


def runtime_coverage(work_copy):
    cov_root = pathlib.Path("/tmp/helix-cov-data")
    if cov_root.exists():
        shutil.rmtree(cov_root)
    cov_root.mkdir(parents=True)
    target = pathlib.Path("/tmp/helix-cov-target")
    env = dict(os.environ,
               RUSTUP_HOME="/tmp/rustup", CARGO_HOME="/tmp/cargo",
               PATH="/tmp/cargo/bin:" + os.environ.get("PATH", ""),
               CARGO_TARGET_DIR=str(target), CARGO_PROFILE_DEV_DEBUG="0",
               CARGO_PROFILE_TEST_DEBUG="0", CARGO_BUILD_JOBS="1",
               RUSTFLAGS="-C instrument-coverage",
               LLVM_PROFILE_FILE=str(cov_root / "%p.profraw"))
    subprocess.run(["cargo", "build", "-q"], cwd=str(work_copy), env=env, check=True,
                   capture_output=True, text=True)
    subprocess.run([str(target / "debug" / "fixture_adv")], cwd=str(work_copy), env=env,
                   check=True, capture_output=True, text=True)
    subprocess.run([f"{TOOLS}/llvm-profdata", "merge", "-sparse",
                    *sorted(str(p) for p in cov_root.glob("*.profraw")),
                    "-o", str(cov_root / "merged.profdata")], check=True, capture_output=True)
    binary = str(target / "debug" / "fixture_adv")
    cov_json = subprocess.run([f"{TOOLS}/llvm-cov", "export", "--format=text",
                               f"--instr-profile={cov_root / 'merged.profdata'}", binary],
                              check=True, capture_output=True, text=True).stdout
    linked_files = {f["filename"] for f in json.loads(cov_json)["data"][0]["files"]}
    line_exec = {}  # (rel_path, line1) -> count or None if unlinked
    for rel in ["src/prod.rs", "src/outer/child.rs", "src/helper_unscoped.rs", "src/unit_oracle.rs"]:
        abs_p = str((work_copy / rel).resolve())
        nlines = len((work_copy / rel).read_text().splitlines())
        if abs_p not in linked_files:
            for l1 in range(1, nlines + 1):
                line_exec[(rel, l1)] = None
            continue
        txt = subprocess.run([f"{TOOLS}/llvm-cov", "show",
                              f"--instr-profile={cov_root / 'merged.profdata'}", binary, abs_p],
                             check=True, capture_output=True, text=True).stdout
        for raw in txt.splitlines():
            m = re.match(r"^\s*(\d+)\|\s*(\d+)\|", raw)
            if m:
                line_exec[(rel, int(m.group(1)))] = int(m.group(2))
    return line_exec, linked_files


def main():
    outdir = (pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results").resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path("/tmp/helix-static-work")
    if work.exists():
        shutil.rmtree(work)
    gen_fixture.ensure()
    shutil.copytree(HERE / "fixtures" / "adversarial", work)

    # Compilation gate: rust-analyzer facts are meaningful only on compiling Rust code.
    env_ck = dict(os.environ, RUSTUP_HOME="/tmp/rustup", CARGO_HOME="/tmp/cargo",
                  PATH="/tmp/cargo/bin:" + os.environ.get("PATH", ""),
                  CARGO_TARGET_DIR="/tmp/fixture-target", CARGO_PROFILE_DEV_DEBUG="0")
    subprocess.run(["cargo", "check", "-q"], cwd=str(work), env=env_ck, check=True,
                   capture_output=True, text=True)
    # Clean LSP extraction (fresh session on pristine fixture).
    lsp_rows, lsp_edb, labels, lsp_stats = extract_facts(work, ra_bin=RA_BIN)
    edb_path = outdir / "edb_full.txt"
    write_edb(edb_path, lsp_rows)

    edb = load_edb(str(edb_path))
    model_rels, model_stats = evaluate_full(edb)
    assert model_rels["binding_coll"] == model_rels["binding_coll_canon"], "alias-derived binding coll != canonical"

    cube_full, msg_full = run_cube(edb_path, outdir / "cube_full.tsv", "full")
    cube_dem, msg_dem = run_cube(edb_path, outdir / "cube_demand.txt", "demand_prod")
    for h in OUT_HEADS:
        assert cube_full.get(h, set()) == model_rels[h], f"cube vs Python model mismatch on {h}"
    assert cube_dem.get("site_prod_coll", set()) == model_rels["site_prod_coll"], "XLOG demand changed answer"

    # Unmodified Python scanner on fixture files (paths relative to work root as mr.crate_of expects).
    rel_files = {}
    for p in sorted(work.rglob("*.rs")):
        if "target" not in p.parts:
            rel_files[str(p.relative_to(work))] = p.read_text()
    per_flags, py_total_flagged_stmts = python_scanner_per_statement(rel_files, load_mr())
    # Map (rel_file, line1) -> set of hit type names flagged by Python statement covering that line.
    py_line_hits = collections.defaultdict(set)
    for relp, (flags, spans) in per_flags.items():
        for idx, hit in flags:
            a, b = spans[idx]
            for ln in range(a, b + 1):
                py_line_hits[(relp, ln)] |= set(hit)

    # Runtime execution coverage (compiled binary production_entry execution only).
    line_exec, linked_files = runtime_coverage(work)

    # Map labelled sites from LSP labels: parse "path:line1:method tag=X owner=..."
    site_prod = {t[0] for t in model_rels["site_prod_coll"]}
    site_test = {t[0] for t in model_rels["site_test_coll"]}
    static_coll = {t[0] for t in model_rels["static_coll_site"]}
    site_item_map = dict(edb["site_item"])
    reaches_items = {t[0] for t in model_rels["reaches"]}

    sites_out = []
    expectation_failures = []
    for sid_str, txt in sorted(labels.items()):
        if not sid_str.startswith("site:"):
            continue
        s_id = int(sid_str.split(":")[1])
        m = re.match(r"^(.*):(\d+):([^ ]+) tag=(\S+) owner=(.*) callee=(.*) btype=(.*)$", txt)
        if not m:
            continue
        abs_path, line1, method, tag, owner, callee, btype = (
            m.group(1), int(m.group(2)), m.group(3), m.group(4), m.group(5), m.group(6), m.group(7))
        rel_path = str(pathlib.Path(abs_path).relative_to(work))
        item_id = site_item_map.get(s_id)
        item_reachable = item_id in reaches_items
        rec = {
            "site_id": s_id, "tag": tag, "file": rel_path, "line": line1, "method": method,
            "xlog_static_coll": s_id in static_coll,
            "xlog_prod_coll": s_id in site_prod,
            "xlog_test_coll": s_id in site_test,
            "xlog_item_reachable": item_reachable,
            "llvm_line_exec_count": line_exec.get((rel_path, line1)),
            "py_scanner_flagged_on_line": bool(py_line_hits.get((rel_path, line1))),
            "py_scanner_types": sorted(py_line_hits.get((rel_path, line1), [])),
            "method_owner": owner,
        }
        sites_out.append(rec)
        if tag.startswith("@S_") and not rec["xlog_prod_coll"]:
            expectation_failures.append(f"{tag} expected prod coll, got {rec}")
        if tag.startswith("@T_") and not (rec["xlog_test_coll"] and not rec["xlog_prod_coll"]):
            expectation_failures.append(f"{tag} expected test coll, got {rec}")
        if tag.startswith("@N_") and rec["xlog_static_coll"]:
            expectation_failures.append(f"{tag} decoy resolved as collection method!")

    # Codegraph-schema capability partial arm (strictly non-fabricated):
    # Populate ONLY function-level resolved call graph (`call_edge`), `root_item`, and `coverage_gap`
    # for families Codegraph lacks. Leave site/type/scope facts EMPTY (no text substitution).
    partial_edb = {name: set() for name in EDB_NAMES}
    partial_edb["call_edge"] = set(edb["call_edge"])
    partial_edb["root_item"] = set(edb["root_item"])
    # Missing semantic families per Codegraph audit (deliverable 5):
    # 1 = alias RHS target, 2 = typed receiver binding type, 3 = resolved method owner type per binding,
    # 4 = target-kind / cfg-test scope rows, 5 = call-site-to-receiver-binding link.
    for gap in (1, 2, 3, 4, 5):
        partial_edb["coverage_gap"].add((gap,))
    partial_path = outdir / "edb_codegraph_partial.txt"
    p_rows = [f"{rel}\t" + "\t".join(str(x) for x in tup)
              for rel in sorted(partial_edb) for tup in sorted(partial_edb[rel])]
    write_edb(partial_path, p_rows)
    partial_model, _ = evaluate_full(partial_edb)
    partial_cube, _ = run_cube(partial_path, outdir / "cube_partial.tsv", "full")
    for h in OUT_HEADS:
        assert partial_cube.get(h, set()) == partial_model[h], f"partial cube/model mismatch on {h}"

    summary = {
        "lsp_stats": lsp_stats,
        "model_stats": model_stats,
        "cube_full_stdout": msg_full,
        "cube_demand_stdout": msg_dem,
        "counts": {
            "xlog_prod_coll_sites": len(site_prod),
            "xlog_test_coll_sites": len(site_test),
            "xlog_static_coll_sites": len(static_coll),
            "xlog_reach_items": len(reaches_items),
            "python_uses_flagged_statements_total": py_total_flagged_stmts,
            "python_flagged_statements_in_test_scope": count_py_test_scope_flags(rel_files, per_flags),
            "partial_arm_reaches_items": len(partial_cube.get("reaches", set())),
            "partial_arm_site_prod_coll_rows": len(partial_cube.get("site_prod_coll", set())),
            "partial_arm_cannot_prove_clean": sorted(partial_cube.get("cannot_prove_clean", [])),
        },
        # Rust runner already panicked on None (explicit Some check); empty Some emits 0 TSV rows.
            "partial_arm_site_prod_coll_is_some_empty": len(partial_cube.get("site_prod_coll", set())) == 0,
        "expectation_failures": expectation_failures,
        "sites": sites_out,
        "runtime_linked_files": sorted(str(f).split("helix-static-work/")[-1] for f in linked_files),
    }
    (outdir / "static_results.json").write_text(json.dumps(summary, indent=2))
    (outdir / "labels.json").write_text(json.dumps(labels, indent=2, sort_keys=True))
    print(json.dumps(summary["counts"], indent=2))
    print("expectation_failures:", expectation_failures)
    for rec in sites_out:
        if rec["tag"] != "-":
            print(f"{rec['tag']:20s} prod={int(rec['xlog_prod_coll'])} test={int(rec['xlog_test_coll'])} "
                  f"reach={int(rec['xlog_item_reachable'])} exec={rec['llvm_line_exec_count']} "
                  f"py={int(rec['py_scanner_flagged_on_line'])} :: {rec['method']}")
    if expectation_failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
