#!/usr/bin/env python3
"""Refuse new trees and hash maps in Rust source; count the ones left.

`BTreeMap`, `BTreeSet`, `HashMap` and `HashSet` are deprecated in favour of
addressing by the register contract. What replaces them:

    id -> value                 a value lane beside its key lane, read at one
                                ordinal: identity[i].key : identity[i].value
    id -> value by a rule       a law over the key lane; no value is stored
    set of ids, visited, delta  a presence plane: bit test, OR, AND-NOT
    (id, id) -> count           count planes at x * n + y
    field, column, relation     its position under a checked basis, no string
    name -> id                  resolved once at intake; then only the position

A sorted list searched by key is the same lookup in another container, so new
`binary_search` calls are printed as a warning.

Usage:
    map_retirement.py [BASE_REF]    compare the working tree with the merge base
                                    of HEAD and BASE_REF (default origin/main)
    map_retirement.py --census      print the uses left, per crate
    map_retirement.py --self-test

A use is a mention outside comments, strings and imports. A name that stands for
one of the four types counts as that type: `use .. as X`, and `type X = ..`,
seen in its own file, or in the whole crate and in files that name the crate when
it is exported. Defining or renaming such a name is no new use; using it is.

The comparison works on statements, over the whole repository and not per file,
so code may move. A statement with a use passes when the base has it, or when it
is an edit of one that disappeared: no type the old one did not have, in the same
order, and mostly the same text, in the statement or right around each use. Each
old statement pays for one new one, so the number of uses cannot rise. A new use
that closely resembles one removed in the same change passes as an edit; the
number still does not rise.

Exit 0: no new use. Exit 1: a new use, or the comparison could not be made.
"""

import functools
import io
import re
import subprocess
import sys
import tarfile
from collections import Counter
from difflib import SequenceMatcher

NAMES = frozenset({"BTreeMap", "BTreeSet", "HashMap", "HashSet"})
SAME_STATEMENT = 0.6

TOKEN = re.compile(
    r"""
      (?P<skip>\s+|//[^\n]*)
    | (?P<block>/\*)
    | (?P<raw>(?:b|c)?r(?P<hash>\#*)".*?"(?P=hash))
    | (?P<str>(?:b|c)?"(?:\\.|[^"\\])*")
    | (?P<char>b?'(?:\\(?:u\{[^}]*\}|x..|.)|[^'\\])')
    | (?P<word>(?:r\#)?[A-Za-z_]\w*|'\w+|\d[\w.]*)
    | (?P<op>::|->|=>|.)
    """,
    re.X | re.S,
)
BLOCK = re.compile(r"/\*|\*/")


def tokens(src):
    """Words and operators of `src`; literals become one `""` token."""
    out, at = [], 0
    while at < len(src):
        m = TOKEN.match(src, at)
        at = m.end()
        kind = m.lastgroup if m.lastgroup != "hash" else "raw"
        if kind == "block":
            depth = 1
            while depth:
                b = BLOCK.search(src, at)
                if b is None:
                    return out
                depth += 1 if b.group() == "/*" else -1
                at = b.end()
        elif kind in ("raw", "str", "char"):
            out.append('""')
        elif kind != "skip":
            out.append(m.group())
    return out


@functools.lru_cache(maxsize=None)
def statements(src):
    """Token lists between `;`, `{` and `}`. An import is one statement, and the
    `;` in `[u32; 4]` ends none."""
    out, cur, square = [], [], 0
    for t in tokens(src):
        importing = "use" in cur[:5] and "fn" not in cur
        if (t == ";" and not square) or (t in "{}" and not importing):
            if cur:
                out.append(tuple(cur))
            cur, square = [], 0
        else:
            square += (t == "[") - (t == "]")
            cur.append(t)
    if cur:
        out.append(tuple(cur))
    return tuple(out)


def is_import(s):
    return "use" in s[:5] and "fn" not in s


def crate_of(path):
    head, sep, _ = path.partition("/src/")
    if not sep:
        head = re.split(r"/(?:tests|examples|benches)/", path)[0]
    return head


def is_alias(s):
    return "type" in s[:6] and "=" in s and not is_import(s)


def module_of(crate):
    return crate.rsplit("/", 1)[-1].replace("-", "_")


def aliases(parsed):
    """{name: the listed types in what it stands for}: per file, and exported per
    crate."""
    local = {p: {} for p in parsed}
    exported = {}
    modules = {module_of(crate_of(p)): crate_of(p) for p in parsed}
    named = [(p, s) for p, stmts in parsed.items() for s in stmts if is_import(s) or is_alias(s)]
    changed = True
    while changed:
        changed = False
        for path, s in named:
            crate = crate_of(path)
            known = {n: (n,) for n in NAMES} | exported.get(crate, {}) | local[path]
            foreign = {}
            for m in modules.keys() & set(s):
                if modules[m] != crate:
                    foreign |= exported.get(modules[m], {})
            known = foreign | known
            found = {}
            if is_import(s):
                for at, t in enumerate(s):
                    if s[at + 1 : at + 2] == ("as",):
                        if t in known and s[at + 2] != "_":
                            found[s[at + 2]] = known[t]
                    elif t in foreign and s[at - 1] != "as":
                        found[t] = foreign[t]
            else:
                at = s.index("type") + 1
                stands = [k for t in s[s.index("=") :] for k in known.get(t, ())]
                if stands and at < len(s):
                    found[s[at]] = tuple(stands[:8])
            public = "pub" in s[: s.index("type") if is_alias(s) else 4]
            for into in [local[path]] + ([exported.setdefault(crate, {})] if public else []):
                # Only longer: a name inside a definition may be resolved later.
                new = {
                    n: t
                    for n, t in found.items()
                    if len(t) > len(into.get(n, ())) and n not in NAMES
                }
                into.update(new)
                changed = changed or bool(new)
    return local, exported


def uses(files):
    """[(path, statement, (type used, ...))] for every statement with a use. An
    alias is replaced by the types it stands for, so its name does not matter."""
    parsed = {p: statements(s) for p, s in files.items()}
    local, exported = aliases(parsed)
    out = []
    for path, stmts in parsed.items():
        names = {n: (n,) for n in NAMES} | exported.get(crate_of(path), {}) | local[path]
        words = {t for s in stmts for t in s}
        for crate, exp in exported.items():
            if module_of(crate) in words:
                names = exp | names
        if not names.keys() & words:
            continue
        for s in stmts:
            if not is_import(s):
                hit = tuple(k for t in s for k in names.get(t, ()))
                if hit:
                    out.append((path, tuple(k for t in s for k in names.get(t, (t,))), hit))
    return out


def around(s, hit):
    """The few tokens on each side of every use in the statement."""
    names = set(hit)
    return [s[max(0, i - 4) : i + 5] for i, t in enumerate(s) if t in names]


def alike(old, old_hit, s, hit):
    """How much `s` is an edit of `old`, 0 to 1: 0 when it has a type `old` has
    not, else the match of the statements, or of the places if that is better."""
    # best[n]: the worst place, for the best way to match the uses so far, in
    # order, to some of the first `n` old ones. -1 when there is no way.
    there = list(zip(old_hit, around(old, old_hit)))
    best = [1.0] * (len(there) + 1)
    for t, here in zip(hit, around(s, hit)):
        row = [-1.0]
        for n, (u, w) in enumerate(there):
            fits = min(best[n], ratio(w, here)) if u == t and best[n] >= 0 else -1.0
            row.append(max(row[-1], fits))
        best = row
    return max(ratio(old, s), best[-1]) if best[-1] >= 0 else 0.0


def ratio(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def new_uses(base, head):
    """Uses in `head` that `base` does not have and that edit no removed one."""
    have = Counter((s, hit) for _, s, hit in uses(base))
    added = []
    for path, s, hit in uses(head):
        if have[(s, hit)]:
            have[(s, hit)] -= 1
        elif not is_alias(s):
            added.append((path, s, hit))
    gone = [k for k, n in have.items() for _ in range(n)]
    bad = []
    for path, s, hit in added:
        best, at = 0.0, None
        for i, (old, old_hit) in enumerate(gone):
            r = alike(old, old_hit, s, hit)
            if r > best:
                best, at = r, i
        if at is not None and best >= SAME_STATEMENT:
            gone.pop(at)
        else:
            bad.append((path, s, hit))
    return bad


def searches(files):
    return Counter(
        (p, s)
        for p, src in files.items()
        if "binary_search" in src
        for s in statements(src)
        if any(t.startswith("binary_search") or t == "partition_point" for t in s)
    )


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, check=False)
    if r.returncode:
        sys.exit(f"map_retirement: git {args[0]} failed: {r.stderr.decode().strip()}")
    return r.stdout


def tree_at(rev):
    out = {}
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", rev))) as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(".rs"):
                out[m.name] = tar.extractfile(m).read().decode("utf-8", "replace")
    return out


def working_tree():
    out = {}
    listed = git("ls-files", "-z", "-co", "--exclude-standard", "--", "*.rs")
    for name in listed.decode().split("\0"):
        if name:
            try:
                with open(name, encoding="utf-8", errors="replace") as f:
                    out[name] = f.read()
            except FileNotFoundError:
                pass
    return out


def text(s, limit=150):
    line = re.sub(r" ?(::|[<(.,)>;&?]) ?", r"\1", " ".join(s))
    return line if len(line) <= limit else line[: limit - 1] + "…"


def compare(ref):
    base = git("merge-base", "HEAD", ref).decode().strip()
    old, new = tree_at(base), working_tree()
    before = sum(len(h) for _, _, h in uses(old))
    after = sum(len(h) for _, _, h in uses(new))
    print(f"trees and hash maps: {before} uses at {base[:9]}, {after} now ({after - before:+})")
    for (path, s), n in (searches(new) - searches(old)).items():
        print(f"::warning file={path}::new search by key ({n}x): {text(s)}")
    bad = new_uses(old, new)
    for path, s, hit in bad:
        print(f"::error file={path}::new {'/'.join(sorted(set(hit)))}: {text(s)}")
    if bad:
        print(
            f"\n{len(bad)} new use(s). Address the state by position instead; the "
            "head of this file lists what replaces what."
        )
    return 1 if bad else 0


def census():
    per = Counter()
    for path, _, hit in uses(working_tree()):
        per[crate_of(path)] += len(hit)
    for crate, n in per.most_common():
        print(f"{n:6}  {crate}")
    print(f"{per.total():6}  total, {len(per)} crates")
    return 0


def self_test():
    a, b = "crates/a/src/lib.rs", "crates/a/src/b.rs"
    base = {
        a: "use std::collections::{BTreeMap, HashSet};\n"
        "type Tally = BTreeMap<u32, u64>;\n"
        "fn f(m: &BTreeMap<u32, u8>, n: &HashSet<u8>) -> usize { m.len() }\n"
        "fn g() { let mut seen: HashSet<String> = HashSet::new(); seen.clear(); }\n",
        b: "fn h() {}\n",
        "crates/a/src/s.rs": "fn s() { S { a: HashMap::new(), b: HashMap::new(), "
        "c: HashMap::new(), d: go(9)?.into_iter().collect::<HashSet<Vec<u8>>>(), kept: HashSet::new(), e: HashMap::new() } }",
        "crates/pub/src/lib.rs": "pub type Event = std::collections::BTreeMap<String, i64>;",
        "crates/f/src/lib.rs": "fn f(e: pub::Event) {}",
        "crates/c/src/lib.rs": "struct Event; fn e(x: Event) {}",
    }

    def with_(path, old, new):
        assert old in base[path], old
        return {**base, path: base[path].replace(old, new)}

    fires = {
        "one more, same type": with_(a, "seen.clear();", "let x = BTreeMap::<u8, u8>::new();"),
        "a copy of an old statement": with_(
            a, "seen.clear();", "let mut seen: HashSet<String> = HashSet::new();"
        ),
        "one removed, a different one added": with_(
            a,
            "let mut seen: HashSet<String> = HashSet::new(); seen.clear();",
            "for (k, v) in rows.iter().collect::<BTreeMap<_, _>>() { use_it(k, v); }",
        ),
        "one removed, another of the same types added": with_(
            a,
            "let mut seen: HashSet<String> = HashSet::new(); seen.clear();",
            "walk(root, depth + 1, HashSet::from([1, 2]), |n| other(HashSet::with_capacity(n)));",
        ),
        "a removed set does not pay for a map": with_(
            a, "HashSet<String> = HashSet::new()", "HashMap<String> = HashMap::new()"
        ),
        "one swapped for another beside one kept": with_(
            a, "m: &BTreeMap<u32, u8>, n: &HashSet<u8>", "m: &BTreeMap<u32, u8>, n: &HashMap<u8, u8>"
        ),
        "through `type X = ..`": with_(b, "fn h() {}", "fn h() { let t = Tally::new(); }"),
        "through `use .. as X`": with_(
            b, "fn h() {}", "use std::collections::BTreeMap as M; fn h() { let t = M::new(); }"
        ),
        "a new file": {**base, "crates/d/src/lib.rs": "fn n() -> HashMap<u8, u8> { todo!() }"},
        "in a test": {**base, "crates/a/tests/t.rs": "#[test] fn t() { BTreeSet::from([1]); }"},
        "an exported name in another crate": {
            **base,
            "crates/d/src/lib.rs": "use pub::Event; fn n(e: &Event) {}",
        },
        "an exported name renamed on import": {
            **base,
            "crates/d/src/lib.rs": "use pub::Event as Log; fn n() { let l = Log::new(); }",
        },
        "an exported name, exported again": {
            **base,
            "crates/d/src/lib.rs": "pub use pub::Event;",
            "crates/e/src/lib.rs": "use d::Event as Log; fn n() { let l = Log::new(); }",
        },
        "an alias swapped for another type": with_(
            a, "type Tally = BTreeMap<u32, u64>;\nfn f(m: &BTreeMap<u32, u8>",
            "type Tally = HashMap<u32, u64>;\nfn f(m: &Tally",
        ),
        "a set nested in an alias in use": {
            **base,
            "crates/pub/src/lib.rs": base["crates/pub/src/lib.rs"].replace("i64", "Names")
            + "type Names = HashSet<i64>;",
        },
        "after a lifetime and a char": with_(
            b, "fn h() {}", "fn h<'a>(q: &'a str) { let c = '\"'; let s = HashSet::new(); }"
        ),
    }
    # `Tally` is private to its file, so a file that uses it must export it first.
    fires["through `type X = ..`"][a] = base[a].replace("type Tally", "pub(crate) type Tally")

    silent = {
        "nothing changed": dict(base),
        "a word in a comment or a string": with_(
            b,
            "fn h() {}",
            "// BTreeMap\n/* a /* b */ HashMap::new() */ fn h() { "
            "p(\"HashSet\"); p(r#\"a \" BTreeSet\"#); p(b\"HashMap\"); }",
        ),
        "moved to another file": {
            **base,
            a: base[a].splitlines()[1] + base[a].splitlines()[3],
            b: "fn f(m: &BTreeMap<u32, u8>, n: &HashSet<u8>) -> usize { m.len() }",
        },
        "reformatted": with_(
            a, "let mut seen: HashSet<String> = HashSet::new();",
            "let mut seen: HashSet<String> =\n        HashSet::new();",
        ),
        "removed": with_(a, "let mut seen: HashSet<String> = HashSet::new();", ""),
        "one field kept in a literal that changed": {
            **base,
            "crates/a/src/s.rs": "fn s() { S { a: Lane::default(), "
            "b: rows.iter().map(|(&r, &k)| (r, k)).collect(), c: wide(3).collect(), d: None, "
            "kept: HashSet::new(), e: rest.iter().map(|(&r, &k)| (r, k)).collect() } }",
        },
        "one of two removed from a statement": with_(
            a, "fn f(m: &BTreeMap<u32, u8>, n: &HashSet<u8>)", "fn f(m: &Lane<u8>, n: &HashSet<u8>)"
        ),
        "a parameter added beside one": with_(
            a, "n: &HashSet<u8>)", "n: &HashSet<u8>, k: usize)"
        ),
        "renamed": with_(a, "let mut seen:", "let mut visited:"),
        "an alias renamed": {
            **base,
            a: base[a].replace("BTreeMap, HashSet}", "BTreeMap, HashSet as Seen}")
            .replace("HashSet<", "Seen<").replace("HashSet::", "Seen::"),
        },
        "a name defined for a type in use": with_(
            a, "fn g() { let mut seen: HashSet<String>",
            "type Names = HashSet<String>;\nfn g() { let mut seen: Names",
        ),
        "a name defined for a nested type in use": {
            **base,
            a: base[a].replace("m: &BTreeMap<u32, u8>, n: &HashSet<u8>", "m: &Both")
            + "type Both = BTreeMap<u32, HashSet<u8>>;",
        },
        "only an import": with_(b, "fn h() {}", "use std::collections::{HashMap, VecDeque};"),
        "an array type edited beside one": with_(
            a, "n: &HashSet<u8>)", "n: &HashSet<u8>, k: [u8; 4])"
        ),
        "the same name for something else": with_(
            "crates/c/src/lib.rs", "fn e(x: Event) {}", "fn e(x: Event, y: Event) {}"
        ),
    }
    wrong = [f"stays silent: {n}" for n, h in fires.items() if not new_uses(base, h)]
    wrong += [f"fires: {n}: {new_uses(base, h)}" for n, h in silent.items() if new_uses(base, h)]
    whole = uses({a: "fn a() { let x: BTreeSet<[u32; 4]> = BTreeSet::new(); }"})
    if [hit for *_, hit in whole] != [("BTreeSet", "BTreeSet")]:
        wrong.append(f"splits a statement at an array length: {whole}")
    for w in wrong:
        print(f"self-test FAILED, {w}")
    if not wrong:
        print(f"self-test: {len(fires)} cases fire, {len(silent)} stay silent")
    return 1 if wrong else 0


def main(argv):
    if argv == ["--self-test"]:
        return self_test()
    if argv == ["--census"]:
        return census()
    if len(argv) > 1 or (argv and argv[0].startswith("-")):
        print(__doc__)
        return 1
    return compare(argv[0] if argv else "origin/main")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
