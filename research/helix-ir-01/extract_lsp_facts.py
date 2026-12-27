#!/usr/bin/env python3
"""Compiler-resolved semantic fact extraction for HELIX-IR-01 via rust-analyzer LSP.

Boundary (Register Contract):
- The adapter locates *syntactic candidate positions* only: `.name(` call tokens with an
  identifier receiver, `type X = RHS;` declaration name and RHS head identifier, function
  symbol ranges from LSP documentSymbol, `#[cfg(test)]` / `#[test]` attribute spans, and
  Cargo target kinds from `cargo metadata`.
- Every resolution (alias target, canonical struct type of a receiver, binding declaration
  span, method owner type, `&mut self` signature, callee target) is answered by
  `rust-analyzer` (rustc frontend resolution). The adapter interns resolved coordinate
  spans into sequential u32 IDs once at intake; XLOG receives integers only.

Emits tab-separated EDB facts (relation + u32 columns per line) consumable by both the
Python reference/maintenance model and the `xlog-cube` Rust witness runner.
"""

import argparse
import collections
import json
import os
import pathlib
import re
import subprocess
import time
import urllib.parse

COLL_NAMES = {"BTreeMap": 1, "BTreeSet": 2, "HashMap": 3, "HashSet": 4}
COLL_BY_CODE = {v: k for k, v in COLL_NAMES.items()}
SCOPE_PROD, SCOPE_UNIT_TEST, SCOPE_TEST_TARGET = 0, 1, 2


class LspClient:
    def __init__(self, root, ra_bin="rust-analyzer", timeout=120):
        self.root = pathlib.Path(root).resolve()
        env = dict(os.environ)
        ra_dir = str(pathlib.Path(ra_bin).resolve().parent)
        env["PATH"] = ra_dir + ":" + env.get("PATH", "")
        if "RUSTUP_HOME" not in env and pathlib.Path("/tmp/rustup").exists():
            env["RUSTUP_HOME"] = "/tmp/rustup"
        if "CARGO_HOME" not in env and pathlib.Path("/tmp/cargo").exists():
            env["CARGO_HOME"] = "/tmp/cargo"
        self.p = subprocess.Popen(
            [ra_bin], cwd=str(self.root), env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.seq = 0
        self.initialize()
        self.load_all_rs()

    def _send(self, msg):
        body = json.dumps(msg).encode()
        self.p.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        self.p.stdin.flush()

    def _read(self):
        headers = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("rust-analyzer exited")
            if line in (b"\r\n", b"\n"):
                break
            k, v = line.decode().split(":", 1)
            headers[k.strip().lower()] = v.strip()
        n = int(headers["content-length"])
        return json.loads(self.p.stdout.read(n).decode())

    def _handle_incoming(self, m):
        if "method" in m and "id" in m:
            self._send({"jsonrpc": "2.0", "id": m["id"], "result": None})

    def req(self, method, params):
        self.seq += 1
        mid = self.seq
        self._send({"jsonrpc": "2.0", "id": mid, "method": method, "params": params})
        while True:
            m = self._read()
            if m.get("id") == mid and "method" not in m:
                return m.get("result", m)
            self._handle_incoming(m)

    def notify(self, method, params):
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def initialize(self):
        self.req("initialize", {
            "processId": os.getpid(), "rootUri": self.root.as_uri(),
            "capabilities": {},
            "initializationOptions": {"check": {"enable": False}},
        })
        self.notify("initialized", {})

    def load_all_rs(self):
        for f in sorted(self.root.rglob("*.rs")):
            if "target" not in f.parts:
                self.open_file(f)
        # Allow initial cargo metadata + body indexing to settle.
        time.sleep(1.0)

    def open_file(self, path):
        p = pathlib.Path(path).resolve()
        self.notify("textDocument/didOpen", {
            "textDocument": {"uri": p.as_uri(), "languageId": "rust", "version": 1,
                             "text": p.read_text()}})

    def change_file(self, path, new_text, version):
        p = pathlib.Path(path).resolve()
        self.notify("textDocument/didChange", {
            "textDocument": {"uri": p.as_uri(), "version": version},
            "contentChanges": [{"text": new_text}]})

    def hover(self, uri, line, col):
        r = self.req("textDocument/hover", {
            "textDocument": {"uri": uri}, "position": {"line": line, "character": col}})
        if not r:
            return ""
        c = r.get("contents", "")
        if isinstance(c, dict):
            return c.get("value", "")
        if isinstance(c, list):
            return " ".join(x.get("value", str(x)) if isinstance(x, dict) else str(x) for x in c)
        return str(c)

    @staticmethod
    def _locs(r):
        if not r:
            return []
        if isinstance(r, dict) and "targetUri" in r:
            return [(r["targetUri"], r.get("targetSelectionRange", r.get("targetRange", {})))]
        if isinstance(r, list):
            out = []
            for x in r:
                if isinstance(x, dict) and "targetUri" in x:
                    out.append((x["targetUri"], x.get("targetSelectionRange", x.get("targetRange", {}))))
                elif isinstance(x, dict) and "uri" in x:
                    out.append((x["uri"], x.get("range", {})))
            return out
        if isinstance(r, dict) and "uri" in r:
            return [(r["uri"], r.get("range", {}))]
        return []

    def definition(self, uri, line, col):
        return self._locs(self.req("textDocument/definition", {
            "textDocument": {"uri": uri}, "position": {"line": line, "character": col}}))

    def type_definition(self, uri, line, col):
        return self._locs(self.req("textDocument/typeDefinition", {
            "textDocument": {"uri": uri}, "position": {"line": line, "character": col}}))

    def symbols(self, uri):
        return self.req("textDocument/documentSymbol", {"textDocument": {"uri": uri}}) or []

    def close(self):
        try:
            self.req("shutdown", None)
            self.notify("exit", None)
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def uri_path(uri):
    return urllib.parse.unquote(uri.split("file://", 1)[1])


def flat_symbols(symbols):
    """Normalize DocumentSymbol[] or SymbolInformation[] into flat (name, kind, line0, col0, end_line, end_char)."""
    out = []
    for s in symbols:
        if "range" in s:  # DocumentSymbol
            r = s["range"]
            out.append((s["name"], s["kind"], r["start"]["line"], r["start"]["character"],
                        r["end"]["line"], r["end"]["character"]))
            out.extend(flat_symbols(s.get("children", [])))
        elif "location" in s:
            r = s["location"]["range"]
            out.append((s["name"], s["kind"], r["start"]["line"], r["start"]["character"],
                        r["end"]["line"], r["end"]["character"]))
    return out


def find_brace_blocks(lines, attr_pattern):
    """Return list of [start_line, end_line] inclusive ranges for attributes matching attr_pattern on a block."""
    blocks = []
    text = "\n".join(lines)
    for m in re.finditer(attr_pattern, text):
        # Locate the '{' after the attribute (skipping other attributes / visibility / mod fn keywords up to '{')
        brace = text.find("{", m.end())
        semi = text.find(";", m.end())
        if brace == -1 or (semi != -1 and semi < brace):
            continue
        # Avoid matching across many lines of unrelated code: require brace within 4 lines of attr
        if text[m.end():brace].count("\n") > 4:
            continue
        start_line = text[:m.start()].count("\n")
        depth = 0
        end_pos = None
        for idx in range(brace, len(text)):
            if text[idx] == "{":
                depth += 1
            elif text[idx] == "}":
                depth -= 1
                if depth == 0:
                    end_pos = idx
                    break
        if end_pos is not None:
            end_line = text[:end_pos].count("\n")
            blocks.append((start_line, end_line))
    return blocks


def cargo_target_map(root):
    cargo_bin = "/tmp/cargo/bin/cargo" if pathlib.Path("/tmp/cargo/bin/cargo").exists() else "cargo"
    out = subprocess.run([cargo_bin, "metadata", "--format-version", "1", "--no-deps"],
                         cwd=str(root), capture_output=True, text=True, check=True).stdout
    meta = json.loads(out)
    fmap = {}
    for pkg in meta["packages"]:
        for t in pkg["targets"]:
            src = str(pathlib.Path(t["src_path"]).resolve())
            kind = t["kind"][0] if t["kind"] else "lib"
            fmap[src] = kind
            # Also map sibling module files belonging to a lib/bin package src dir:
    src_root = pathlib.Path(root).resolve() / "src"
    tests_root = pathlib.Path(root).resolve() / "tests"
    return fmap, src_root, tests_root


def extract_facts(root, client=None, ra_bin="rust-analyzer", id_mode="semantic"):
    root = pathlib.Path(root).resolve()
    own_client = client is None
    c = client or LspClient(root, ra_bin=ra_bin)
    stats = {"lsp_calls": 0, "type_edge_mismatches": 0, "sites": 0, "skipped_chained_calls": 0}
    lsp_calls = [0]

    retry_count = [0]

    def wrap(fn, *a):
        lsp_calls[0] += 1
        return fn(*a)

    def retry_non_empty(fn, *a):
        r = wrap(fn, *a)
        tries = 0
        while not r and tries < 12:
            time.sleep(0.2)
            r = wrap(fn, *a)
            tries += 1
        if tries:
            retry_count[0] += tries
        return r

    fmap, src_root, tests_root = cargo_target_map(root)
    files = sorted(p for p in root.rglob("*.rs") if "target" not in p.parts)

    # Preload documentSymbol per file and attribute blocks per file.
    file_symbols = {}
    file_lines = {}
    cfg_test_blocks = {}
    test_attr_ranges = {}
    for p in files:
        s = str(p)
        lines = p.read_text().splitlines()
        file_lines[s] = lines
        syms = flat_symbols(wrap(c.symbols, p.as_uri()))
        file_symbols[s] = [x for x in syms if x[1] == 12]  # Function kind = 12
        blocks = find_brace_blocks(lines, r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]")
        cfg_test_blocks[s] = blocks
        # #[test] function spans: find #[test] then next fn line to end of its brace block
        tblocks = find_brace_blocks(lines, r"#\[\s*test\s*\]")
        test_attr_ranges[s] = tblocks

    def enclosing_fn(path, line0, col0):
        best = None
        for name, kind, sl, sc, el, ec in file_symbols.get(path, []):
            if (sl, sc) <= (line0, col0) <= (el, ec):
                span = (el - sl) * 100000 + (ec - sc)
                if best is None or span < best[0]:
                    best = (span, (path, sl, name))
        return best[1] if best else (path, line0, f"<toplevel@{line0}>")

    # Resolve external module files under #[cfg(test)] mod name; (repeated to fixpoint for nesting).
    test_module_files = set()
    changed = True
    while changed:
        changed = False
        for p in files:
            s = str(p)
            txt = "\n".join(file_lines[s])
            for m in re.finditer(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;", txt):
                mname = m.group(1)
                cands = [p.parent / f"{mname}.rs", p.parent / mname / "mod.rs"]
                # Rust module file layout: for foo.rs declaring `mod bar;`, child is foo/bar.rs (or sibling in same dir).
                for cnd in cands:
                    cs = str(cnd.resolve())
                    if cs in file_lines and (cs not in test_module_files or s in test_module_files):
                        if cs not in test_module_files:
                            test_module_files.add(cs)
                            changed = True
            # Inline `mod tests { ... }` blocks are already handled by cfg_test_blocks on that file.

    def item_scope(path, line0):
        if path in test_module_files:
            return SCOPE_UNIT_TEST
        kind = fmap.get(path)
        if kind is None:
            if str(pathlib.Path(path).resolve()).startswith(str(src_root)):
                kind = "lib"
            elif str(pathlib.Path(path).resolve()).startswith(str(tests_root)):
                kind = "test"
            else:
                kind = "lib"
        if kind == "test":
            return SCOPE_TEST_TARGET
        for b0, b1 in cfg_test_blocks[path]:
            if b0 <= line0 <= b1:
                return SCOPE_UNIT_TEST
        for t0, t1 in test_attr_ranges[path]:
            # test_attr_ranges computed via find_brace_blocks on #[test] — range covers following fn body
            if t0 <= line0 <= t1:
                return SCOPE_UNIT_TEST
        return SCOPE_PROD

    # Cache text lines of arbitrary files (stdlib targets from rust-analyzer).
    def ext_line(path, ln):
        if path not in file_lines:
            try:
                file_lines[path] = pathlib.Path(path).read_text().splitlines()
            except Exception:
                file_lines[path] = []
        ls = file_lines[path]
        return ls[ln] if 0 <= ln < len(ls) else ""

    def type_node_id(path, rng, hint=None):
        ln = rng["start"]["line"]
        lstr = ext_line(path, ln)
        m = re.search(r"\b(?:type|struct|enum)\s+(?:r#)?([A-Za-z_]\w*)", lstr)
        if m:
            ident = m.group(1)
            col = lstr.index(ident, m.start())
        elif hint and hint in lstr:
            ident = hint
            col = lstr.rindex(hint)
        else:
            ident = hint or ""
            col = rng["start"]["character"]
        return (("tnode", path, ln, col) if id_mode == "position" else ("tnode", path, ident)), ident

    interned = {}
    reverse_ids = {}
    labels = {}
    hash_collisions = [0]

    def iid(key):
        # Deterministic content-hash ID of canonical key: identical keys receive
        # identical u32 ids across independent runs and source revisions, independent
        # of interning insertion order. Linear probe only on true hash collision.
        if key not in interned:
            h = 14695981039346656037
            for b in repr(key).encode("utf-8"):
                h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            cand = 10 + (h % 1_000_000_000)
            while cand in reverse_ids and reverse_ids[cand] != key:
                hash_collisions[0] += 1
                cand = 10 + ((cand - 10 + 1) % 1_000_000_000)
            reverse_ids[cand] = key
            interned[key] = cand
            labels[str(cand)] = repr(key)
        return interned[key]

    edb = collections.defaultdict(set)
    seen_calls = collections.Counter()
    type_node_info = {}  # id -> (path, line, col, ident)

    # 1. Alias declarations: `type X = RHS;`
    for p in files:
        s = str(p)
        lines = file_lines[s]
        uri = p.as_uri()
        for li, line in enumerate(lines):
            m = re.search(r"\btype\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", line)
            if not m:
                continue
            aname = m.group(1)
            rhs = m.group(2)
            col_a = line.index(aname, m.start())
            # Canonical local alias node key from declaration position:
            a_key, _ = type_node_id(s, {"start": {"line": li, "character": col_a}}, hint=aname)
            a_id = iid(a_key)
            type_node_info[a_id] = (s, li, col_a, aname)
            # RHS head identifier: last path identifier before first '<'
            eq_pos = m.start(2)
            path_part = rhs.split("<", 1)[0]
            ids = list(re.finditer(r"[A-Za-z_]\w*", path_part))
            if not ids:
                continue
            last_id = ids[-1]
            rhs_hint = last_id.group(0)
            col_r = eq_pos + last_id.start()
            # Follow LSP definition, stepping across `use ... as` rename lines if needed
            targets = retry_non_empty(c.definition, uri, li, col_r)
            hops = 0
            cur_targets = targets
            while cur_targets and hops < 6:
                hops += 1
                turi, trng = cur_targets[0]
                tpath = uri_path(turi)
                tln = trng["start"]["line"]
                tline = ext_line(tpath, tln)
                b_key, b_ident = type_node_id(tpath, trng, hint=rhs_hint)
                if re.search(r"^\s*(?:pub(?:\([^)]*\))?\s+)?use\b", tline) and "type" not in tline[:tline.index("use") + 4]:
                    # Landed on a `use` import line: resolve the original name before `as`
                    lhs_part = tline.split(" as ")[0] if " as " in tline else tline
                    orig = lhs_part.strip().split("::")[-1].strip().rstrip("{").strip()
                    col_o = tline.index(orig) if orig and orig in tline else tln * 0 + max(0, trng["start"]["character"])
                    nxt = wrap(c.definition, turi, tln, col_o)
                    if not nxt:
                        break
                    cur_targets = nxt
                    continue
                break
            else:
                cur_targets = cur_targets if cur_targets else []
            if cur_targets:
                turi, trng = cur_targets[0]
                tpath = uri_path(turi)
                b_key, b_ident = type_node_id(tpath, trng, hint=rhs_hint)
                b_id = iid(b_key)
                type_node_info[b_id] = (tpath, trng["start"]["line"],
                                        trng["start"]["character"], b_ident)
                edb["alias_edge"].add((a_id, b_id))
                # Check cross-path alignment: definition on local alias name should return same node
                self_defs = wrap(c.definition, uri, li, col_a)
                if self_defs:
                    su, sr = self_defs[0]
                    sp = uri_path(su)
                    sk, _ = type_node_id(sp, sr, hint=aname)
                    if sk != a_key:
                        stats["type_edge_mismatches"] += 1

    # Canonical struct declarations observed via typeDefinition: register canonical_coll.
    def register_canonical(key, ident_hint, path_hint, rng_hint):
        ident_line = ext_line(path_hint, rng_hint["start"]["line"])
        m = re.search(r"\bstruct\s+(?:r#)?([A-Za-z_]\w*)", ident_line)
        sname = m.group(1) if m else ident_hint
        t_id = iid(key)
        type_node_info[t_id] = (path_hint, rng_hint["start"]["line"], rng_hint["start"]["character"], sname)
        if sname in COLL_NAMES:
            edb["canonical_coll"].add((t_id, COLL_NAMES[sname]))
        return t_id

    # 2. Method call sites with identifier receivers.
    for p in files:
        s = str(p)
        uri = p.as_uri()
        lines = file_lines[s]
        for li, line in enumerate(lines):
            # Strip comment portion so markers never affect candidate detection.
            code_part = line.split("//", 1)[0]
            for m in re.finditer(r"\.([A-Za-z_]\w*)\s*\(", code_part):
                mname = m.group(1)
                dot_col = m.start()
                # Receiver identifier immediately preceding '.'
                before = code_part[:dot_col]
                rm = re.search(r"([A-Za-z_]\w*)\s*$", before)
                if not rm:
                    stats["skipped_chained_calls"] += 1
                    continue
                rname = rm.group(1)
                rcol = rm.start(1)
                # Skip path-like `Type::method`? Those have `::` not `.`, already excluded.
                encl = enclosing_fn(s, li, m.start(1))
                call_ord = seen_calls[(encl[2], mname, rname)]
                seen_calls[(encl[2], mname, rname)] += 1
                site_key = (("site", s, li, m.start(1)) if id_mode == "position"
                            else ("site", s, encl[2], mname, rname, call_ord))
                s_id = iid(site_key)
                stats["sites"] += 1
                edb["site_id"].add((s_id,))
                # Binding span via LSP definition on receiver identifier
                bdefs = wrap(c.definition, uri, li, rcol)
                if bdefs:
                    bu, br = bdefs[0]
                    bpath = uri_path(bu)
                    b_span = (bpath, br["start"]["line"], br["start"]["character"])
                else:
                    b_span = (s, li, rcol)
                if id_mode == "position":
                    b_key = b_span
                else:
                    bencl = enclosing_fn(b_span[0], b_span[1], b_span[2])
                    # Shadowing index: prior `let <rname>` lines within the enclosing function.
                    sh = 0
                    if b_span[0] in file_lines:
                        for prior_ln in range(max(0, bencl[1]), b_span[1]):
                            if re.search(r"\blet\s+(?:mut\s+)?" + re.escape(rname) + r"\b", file_lines[b_span[0]][prior_ln]):
                                sh += 1
                    b_key = ("bind", b_span[0], bencl[2], rname, sh)
                b_id = iid(b_key)
                edb["call_recv"].add((s_id, b_id))
                edb["var_name_id"].add((iid(("name", rname)),))

                # Canonical receiver struct via LSP typeDefinition on receiver
                tdefs = retry_non_empty(c.type_definition, uri, li, rcol)
                canonical_t_id = None
                canon_ident = ""
                if tdefs:
                    tu, tr = tdefs[0]
                    tp = uri_path(tu)
                    tk, tid_str = type_node_id(tp, tr)
                    canon_ident = ext_line(tp, tr["start"]["line"])
                    canonical_t_id = register_canonical(tk, tid_str or rname, tp, tr)

                # Written declared type node if annotation `var : TypeIdent` exists at binding line;
                # else canonical typeDefinition node (so unannotated bindings still join canonical_coll).
                decl_t_id = canonical_t_id
                if b_span[0] in file_lines or pathlib.Path(b_span[0]).exists():
                    blines = ext_line(b_span[0], b_span[1])
                    # look for ':' after variable name and before '=' or ')' or '{'
                    rest_start = blines.find(rname, max(0, b_span[2] - 1))
                    after = blines[b_span[2] + len(rname):] if b_span[2] < len(blines) else ""
                    cm = re.match(r"^\s*:\s*(?:&\s*(?:mut\s+)?)?(?:[A-Za-z_]\w*::)*([A-Za-z_]\w*)", after)
                    if cm:
                        # Strict anchor: colon must immediately follow the binding identifier.
                        ann_name = cm.group(1)
                        ann_abs = b_span[2] + len(rname) + cm.start(1)
                        ddefs = wrap(c.definition, uri if b_span[0] == s else pathlib.Path(b_span[0]).as_uri(),
                                     b_span[1], ann_abs)
                        if ddefs:
                            du, dr = ddefs[0]
                            dp = uri_path(du)
                            dk, dname = type_node_id(dp, dr, hint=ann_name)
                            decl_t_id = iid(dk)
                            type_node_info[decl_t_id] = (dp, dr["start"]["line"], dr["start"]["character"], dname)
                if decl_t_id is not None:
                    edb["binding_decl_type"].add((b_id, decl_t_id))
                if canonical_t_id is not None:
                    edb["binding_canon_type"].add((b_id, canonical_t_id))

                # Method resolution via LSP hover + definition on method identifier
                mhover = wrap(c.hover, uri, li, m.start(1))
                mtries = 0
                while not mhover and mtries < 12:
                    time.sleep(0.2)
                    mhover = wrap(c.hover, uri, li, m.start(1))
                    mtries += 1
                retry_count[0] += mtries
                hlines = mhover.splitlines()
                owner_path = hlines[0].strip() if hlines else ""
                owner_last = owner_path.split("::")[-1].strip() if owner_path else ""
                m_owner_code = COLL_NAMES.get(owner_last, 0)
                edb["method_owner_kind"].add((s_id, m_owner_code))
                sig = next((l for l in hlines if "fn " in l), "")
                if "(&mut self" in sig or "(&mut " in sig and "self" in sig[:sig.index("self") + 8]:
                    edb["method_mut_self"].add((s_id,))
                mdefs = wrap(c.definition, uri, li, m.start(1))
                callee_owner_str = mname
                if mdefs:
                    mu, mr = mdefs[0]
                    callee_owner_str = f"{uri_path(mu)}:{mr['start']['line']}"
                tagm = re.search(r"@[A-Za-z0-9_]+", line.split("//", 1)[1] if "//" in line else "")
                tag = tagm.group(0) if tagm else "-"
                labels[f"site:{s_id}"] = f"{s}:{li + 1}:{mname} tag={tag} owner={owner_path} callee={callee_owner_str} btype={canon_ident.strip()[:80]}"

                # Enclosing item & scope (`encl` already computed above)
                item_id = iid(("item", encl[0], encl[2]) if id_mode == "semantic" else ("item",) + encl)
                edb["site_item"].add((s_id, item_id))
                scope = item_scope(s, encl[1])
                edb["item_scope"].add((item_id, scope))

    # 3. Call graph between local functions (for potential execution path reachability).
    #    Candidate `name(` tokens not preceded by '.' are free-function calls; resolve via LSP definition
    #    and map target to enclosing function symbol of the target file.
    root_str = str(root)
    for p in files:
        s = str(p)
        uri = p.as_uri()
        lines = file_lines[s]
        for li, line in enumerate(lines):
            code_part = line.split("//", 1)[0]
            for m in re.finditer(r"(?<![.\w])([a-z_]\w*)\s*\(", code_part):
                fname = m.group(1)
                if fname in ("if", "while", "for", "match", "fn", "return", "println", "assert", "assert_eq"):
                    continue
                col = m.start(1)
                # Skip function declaration headers `fn name(`
                if re.search(r"\bfn\s+$", code_part[:col]):
                    continue
                defs = wrap(c.definition, uri, li, col)
                if not defs:
                    continue
                tu, tr = defs[0]
                tpath = uri_path(tu)
                if not tpath.startswith(root_str):
                    continue
                # Find function symbol in target file containing target position
                tline = tr["start"]["line"]
                tgt_fn = None
                for name, kind, sl, sc, el, ec in file_symbols.get(tpath, []):
                    if (sl, sc) <= (tline, tr["start"]["character"]) <= (el, ec) or sl == tline:
                        # Prefer symbol whose name matches and starts nearest target
                        if name == fname or name.endswith("::" + fname):
                            tgt_fn = (tpath, sl, name)
                            break
                        if tgt_fn is None:
                            tgt_fn = (tpath, sl, name)
                if tgt_fn is None:
                    continue
                caller = enclosing_fn(s, li, col)
                c_id = iid(("item", caller[0], caller[2]) if id_mode == "semantic" else ("item",) + caller)
                t_id = iid(("item", tgt_fn[0], tgt_fn[2]) if id_mode == "semantic" else ("item",) + tgt_fn)
                edb["call_edge"].add((c_id, t_id))
                # Register item scope for all participating items (incl. callees without method sites)
                edb["item_scope"].add((c_id, item_scope(s, caller[1])))
                edb["item_scope"].add((t_id, item_scope(tpath, tgt_fn[1])))

    # Root item for static production reachability: run_production in src/prod.rs.
    prod_src = str(root / "src" / "prod.rs")
    root_items = set()
    for name, kind, sl, sc, el, ec in file_symbols.get(prod_src, []):
        if name == "run_production":
            root_items.add(iid(("item", prod_src, name) if id_mode == "semantic" else ("item", prod_src, sl, name)))
    for r_id in root_items:
        edb["root_item"].add((r_id,))

    # Also ensure every item appearing in item_scope / site_item has scope fact (already true).
    stats["lsp_calls"] = lsp_calls[0]
    stats["lsp_retries"] = retry_count[0]
    stats["hash_collisions"] = hash_collisions[0]
    rows = []
    for rel in sorted(edb):
        width = len(next(iter(edb[rel]))) if edb[rel] else 0
        for tup in sorted(edb[rel]):
            rows.append(f"{rel}\t" + "\t".join(str(x) for x in tup))

    if own_client:
        c.close()
    return rows, edb, labels, stats


def write_edb(path, rows):
    pathlib.Path(path).write_text("\n".join(rows) + ("\n" if rows else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--ra-bin", default="rust-analyzer")
    args = ap.parse_args()
    outdir = pathlib.Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows, edb, labels, stats = extract_facts(args.root, ra_bin=args.ra_bin)
    dt = time.perf_counter() - t0
    write_edb(outdir / "edb_full.txt", rows)
    (outdir / "labels.json").write_text(json.dumps(labels, indent=2, sort_keys=True))
    stats["wall_s"] = round(dt, 3)
    (outdir / "extract_stats.json").write_text(json.dumps(stats, indent=2))
    summary = {k: len(v) for k, v in sorted(edb.items())}
    summary.update(stats)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
