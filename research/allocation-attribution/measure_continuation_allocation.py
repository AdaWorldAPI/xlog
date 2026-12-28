#!/usr/bin/env python3
"""Reproducible allocation attribution measurement for the presence continuation.

Measures public boundaries without touching source, then runs a temporary
phase-instrumented local build to attribute allocation events to exact code
regions, restoring all source files byte-for-byte in a `finally` block. No patch
files are written or committed. Run from a clean `xlog` checkout root:
    python3 research/allocation-attribution/measure_continuation_allocation.py
"""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "crates" / "xlog-cube"
RESULTS = Path(__file__).parent / "results" / "allocation_attribution.json"

TEMP_TEST = Path(__file__).parent / "probe_test_source.txt"  # never used from disk


def apply_source_instrumentation(saved):
    lib_rel = "src/lib.rs"
    con_rel = "src/continuation.rs"
    lib_path = CRATE / lib_rel
    con_path = CRATE / con_rel
    s = saved[lib_path]
    probe = (
        "#[doc(hidden)]\npub mod phase_probe {\n"
        "    use std::cell::Cell;\n"
        "    thread_local! { static P: Cell<usize> = const { Cell::new(0) }; }\n"
        "    pub fn set(v: usize) { P.with(|p| p.set(v)); }\n"
        "    pub fn get() -> usize { P.with(|p| p.get()) }\n}\n"
    )
    assert "\nmod continuation;" in s
    s = s.replace("mod continuation;", probe + "\nmod continuation;", 1)
    s = s.replace("                Ok(heads) => {\n                    ran.extend(",
                  "                Ok(heads) => {\n                    crate::phase_probe::set(20);\n                    ran.extend(", 1)
    s = s.replace("        self.out = produced;",
                  "        crate::phase_probe::set(21);\n        self.out = produced;", 1)
    lib_path.write_text(s)

    t = saved[con_path]
    t = t.replace("        let resolve = |l: Label, _: usize| lookup(outer, l);\n        let mut seeds = put.clone();",
                  "        crate::phase_probe::set(10);\n        let ablate_decode = std::env::var_os(\"XLOG_ABLATE_CONT_DECODE\").is_some();\n"
                  "        let resolve = |l: Label, _: usize| lookup(outer, l);\n        let mut seeds = put.clone();", 1)
    t = t.replace("        fixpoint(store, c, &mut planes, rounds)?;",
                  "        crate::phase_probe::set(11);\n        fixpoint(store, c, &mut planes, rounds)?;\n        crate::phase_probe::set(12);", 1)
    old_eg = "        for (m, p) in planes.iter() {\n            out.put(m, Self::decode(store, &p.full)?);\n        }"
    new_eg = """        {
            crate::phase_probe::set(30);
            let mut cnt = 0u64;
            for (_, p) in planes.iter() { cnt += p.full.pairs(); }
            std::hint::black_box(cnt);
            crate::phase_probe::set(31);
            let mut acc = 0u64;
            for (_, p) in planes.iter() {
                for &w in p.full.rows() { acc += w.count_ones() as u64; }
                for x in 0..p.full.positions().min(32) { for y in 0..p.full.positions().min(32) { acc += p.full.contains(x, y) as u64; } }
            }
            std::hint::black_box(acc);
        }
        if !ablate_decode {
            crate::phase_probe::set(12);
            for (m, p) in planes.iter() {
                out.put(m, Self::decode(store, &p.full)?);
            }
        }"""
    assert old_eg in t
    t = t.replace(old_eg, new_eg, 1)
    t = t.replace("        for (w, recipes) in c.wide.iter() {\n            let rows = out.at(w);",
                  "        crate::phase_probe::set(13);\n        for (w, recipes) in c.wide.iter() {\n            let rows = out.at(w);", 1)
    con_path.write_text(t)


def run_cargo_test(test_name):
    env = dict(os.environ)
    env.update({
        "RUSTUP_HOME": os.environ.get("RUSTUP_HOME", "/tmp/rustup"),
        "CARGO_HOME": os.environ.get("CARGO_HOME", "/tmp/cargo"),
        "CARGO_TARGET_DIR": os.environ.get("CARGO_TARGET_DIR", "/tmp/cube-target"),
        "CARGO_PROFILE_DEV_DEBUG": "0", "CARGO_PROFILE_TEST_DEBUG": "0",
        "CARGO_INCREMENTAL": "0", "CARGO_BUILD_JOBS": "1", "MALLOC_ARENA_MAX": "1",
    })
    env["PATH"] = env["CARGO_HOME"] + "/bin:" + env.get("PATH", "")
    p = subprocess.run(
        ["cargo", "test", "--manifest-path", "Cargo.toml", "--test", test_name,
         "--", "--nocapture", "--test-threads=1"],
        cwd=CRATE, env=env, capture_output=True, text=True, timeout=900,
    )
    if p.returncode != 0:
        raise RuntimeError(f"cargo test {test_name} failed:\n" + p.stdout[-3000:] + p.stderr[-3000:])
    return p.stdout


def parse_prefixed(out, prefix):
    import re
    rows = []
    pat = re.compile(r'"([A-Za-z_0-9]+)":(-?\d+(?:\.\d+)?|true|false)')
    for line in out.splitlines():
        pos = line.find(prefix)
        if pos != -1:
            seg = line[pos:]
            try:
                rows.append(json.loads(seg[seg.index("{"):]))
            except Exception:
                row = {}
                for k, v in pat.findall(seg):
                    row[k] = (v == "true") if v in ("true", "false") else (float(v) if "." in v else int(v))
                rows.append(row)
    return rows


def main():
    probe_rs = Path(__file__).parent / "probe_test.rs.txt"
    # Probe test template is embedded alongside this script as probe_test.rs.txt (data text, never compiled on its own).
    temp_test_path = CRATE / "tests" / "zz_alloc_probe_temp.rs"
    lib_path = CRATE / "src/lib.rs"
    con_path = CRATE / "src/continuation.rs"
    saved = {lib_path: lib_path.read_text(), con_path: con_path.read_text()}
    try:
        temp_test_path.write_text(probe_rs.read_text())
        apply_source_instrumentation(saved)
        phase_out = run_cargo_test("zz_alloc_probe_temp")
    finally:
        for p, content in saved.items():
            p.write_text(content)
        if temp_test_path.exists():
            temp_test_path.unlink()
    assert lib_path.read_text() == saved[lib_path] and con_path.read_text() == saved[con_path]

    pub_out = run_cargo_test("allocation_attribution")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    base = subprocess.check_output(["git", "rev-parse", "origin/main"], cwd=ROOT, text=True).strip()
    summary = {
        "baseline_origin_main": base,
        "measured_head": head,
        "metric_definitions": {
            "fresh_allocs": "count of GlobalAlloc::alloc calls (excludes realloc calls)",
            "reallocs": "count of GlobalAlloc::realloc calls (counted separately)",
            "fresh_alloc_bytes": "sum of layout.size() over alloc calls only (realloc buffer sizes reported separately)",
            "peak_live_delta": "maximum live heap bytes during the window minus live heap bytes at window start, tracked from alloc/dealloc/realloc deltas on the measuring thread",
            "operand_copy_bytes_derived": "CubeStats.operand_words * 8 (forward plus transposed u64 words written into BodyScratch per prepare doc), scratch write traffic rather than heap allocation",
        },
        "phase_index_legend": {
            "0": "other plan prelude/post work outside continuation brackets",
            "10": "continuation seed relations and plane setup before fixpoint",
            "11": "semi-naive fixpoint rounds",
            "12": "egress Self::decode of binary member PairAnswer planes to Vec<Vec<u32>>",
            "20": "post-continuation distinct() outer Vec collect, store.keep, produced lane insertion",
            "21": "self.out assignment and Report construction",
            "30": "count-only consumption on live planes via PairAnswer::pairs() sum",
            "31": "borrowed plane consumption via rows() bit-word scan plus 32x32 contains() probes",
        },
        "phase_instrumented_lines": {
            k: parse_prefixed(phase_out, k + " ")
            for k in ("ATTR_SUM", "ATTR_PHASE", "ATTR_DL", "ATTR_DEMAND", "ATTR_WARM", "ATTR_RUN")
        },
        "public_boundary_lines": parse_prefixed(pub_out, "PUBLIC_ALLOC "),
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"ok": True, "public_rows": len(summary["public_boundary_lines"]),
                      "phase_sum_rows": len(summary["phase_instrumented_lines"]["ATTR_SUM"])}, indent=2))


if __name__ == "__main__":
    main()
