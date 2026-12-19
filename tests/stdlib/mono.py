#!/usr/bin/env python3
"""Prove lib/ modules at a concrete type, until `godel check --lean` models generic definitions.

    python3 tests/stdlib/mono.py [MODULE..] [--godel PATH] [--keep DIR] [--json OUT]

`godel check --lean` states no model for a generic definition yet (leangen L1), and an instance of a
generic `spec` over a generic struct is not emitted (L2). This script writes, for each module in
MONO, a copy of the module at one concrete type (the struct made monomorphic, type parameters
substituted, class binders dropped), runs `godel check --lean` on the copy and reports, per module,
`proved P of C contracts` from its last line. The copy is the library's text, not a second
implementation: only types change. It is evidence for the contracts at that type; the generic proof
is L1's. Exit status: 0 if every copy ran, 1 if one did not check at all.
"""
import argparse, json, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Per module: the struct renamings (generic application -> monomorphic name), the type parameters
# and what they become, the definitions left out (inline helpers that take functions, not modeled
# either way), and declarations to add.
MONO = {
    "lib/idx.gdl": {
        "structs": [("IndexVec", "(t : Data) (a : Data)", "IndexVec t a", "IndexVecU"),
                    ("IdMap", "(t : Data) (b : Data)", "IdMap t b", "IdMapU")],
        "tyvars": {"t": "T", "a": "u64", "b": "u64"},
        "drop": ["IndexVec.read", "IndexVec.fold", "Arena", "instance"],
        "add": "data T := t_tag\n",
    },
    "lib/env.gdl": {
        "structs": [("Env", "(a : Data)", "Env a", "EnvU")],
        "tyvars": {"a": "u64"},
        "drop": ["Env.read"],
        "add": "",
    },
    "lib/fresh.gdl": {
        "structs": [],
        "tyvars": {"t": "T"},
        "drop": ["run_fresh", "effect"],
        "add": "data T := t_tag\n",
    },
}


# Contracts that are proved at the concrete type and must stay proved: the run fails when one of
# these is reported open, or when a module proves fewer than its floor. Raise a floor, never lower
# it, when more is proved (lead, 25 Nov: no proved contract may be lost on main).
MUST = {
    "lib/idx.gdl": (14, ["IndexVecU.new", "IndexVecU.len", "IndexVecU.next_id", "IndexVecU.push", "IndexVecU.get",
                         "IndexVecU.set", "IndexVecU.replace", "IdMapU.new"]),
    "lib/env.gdl": (6, ["EnvU.new", "EnvU.depth", "EnvU.push", "EnvU.bind", "EnvU.get"]),
    "lib/fresh.gdl": (4, ["Gen.new", "Gen.fresh", "Gen.fresh_id", "Gen.count"]),
}
# EnvU.get is back since leangen's e8e5ce8d; EnvU.get_opt (proved before main 67a1667e) is still open.

# Generic modules checked as they are, now that generic definitions have models (generics' L1/L2 on
# main, 25 Nov): a floor on the contracts proved, measured on main 10c66c6e. lib/ordmap.gdl (8 of 78)
# joined when its check fell from 415 s to 36 s.
DIRECT = {"lib/indexmap.gdl": 19, "lib/hashmap.gdl": 21, "lib/scope.gdl": 23,
          "lib/idx.gdl": 17, "lib/env.gdl": 18, "lib/diag.gdl": 9, "lib/deque.gdl": 10,
          "lib/vec.gdl": 8, "lib/text.gdl": 4,
          "tests/stdlib/strinst.gdl": 5, "lib/bitset.gdl": 7, "lib/rawtable.gdl": 7,
          "lib/intern.gdl": 9, "lib/digits.gdl": 3}
# Theorems proved in a module (`N of M theorems proved`): all of lib/slice.gdl's: the Bool count
# theorems, the generic count theorems (lib/http/book.gdl uses them) and the List.index_of lemmas
# the maps' lookup contracts rest on. lib/slots.gdl: the hash table's model and invariant
# (H1 of notes §12), and the math of H2-H4: lookup (`Slots.not_found`), placement
# (`Slots.place_ok`) and backward-shift erase (`Slots.erase_start/skip/move/finish`).
DIRECT_THM = {"lib/slice.gdl": 15, "lib/slots.gdl": 31, "lib/digits.gdl": 11}


def split_decls(text):
    """Top-level declarations: (header line, block text). A block runs to the next line that starts
    in column 0 with a declaration keyword, a doc comment or a section comment."""
    lines = text.split("\n")
    starts = [i for i, l in enumerate(lines)
              if re.match(r"(def|inline def|spec|theorem|struct|data|type|instance|effect|/--|--|/-|module|import)\b", l)]
    starts.append(len(lines))
    out = [("\n".join(lines[:starts[0]]), "")]
    for a, b in zip(starts, starts[1:]):
        out.append(("\n".join(lines[a:b]), lines[a]))
    return out


def decl_name(header):
    m = re.match(r"(?:inline def|def|spec|theorem|struct|data|type)\s+([A-Za-z_][\w.]*)", header)
    if m:
        return m.group(1)
    for kw in ("instance", "effect"):
        if header.startswith(kw):
            return kw
    return None


def mono(path, cfg):
    text = open(os.path.join(ROOT, path)).read()
    base = os.path.splitext(os.path.basename(path))[0]
    keep = []
    pending_doc = []
    for block, header in split_decls(text):
        name = decl_name(header)
        if header.startswith("/--"):
            pending_doc.append(block)
            continue
        if name is not None and any(name == d or name.startswith(d + " ") for d in cfg["drop"]):
            pending_doc = []
            continue
        keep.extend(pending_doc)
        pending_doc = []
        keep.append(block)
    body = "\n".join(keep)
    body = re.sub(r"^module .*$", f"module tests.stdlib.{base}_mono", body, count=1, flags=re.M)
    for name, params, app, mono_name in cfg["structs"]:
        body = body.replace(f"struct {name} {params} where", f"struct {mono_name} where")
        body = body.replace(app, mono_name)
        body = re.sub(rf"\b{re.escape(name)}\.", f"{mono_name}.", body)
    # class binders on the type parameters: the concrete type has the instance
    tv = "|".join(map(re.escape, cfg["tyvars"]))
    body = re.sub(rf"\s*\[(?:\w+ : )?(?:Copy|Eq|Ord|Hash|Clone|Show) (?:{tv})\]", "", body)
    # type parameters, outside comments and strings
    out_lines = []
    in_block_comment = False
    for line in body.split("\n"):
        stripped = line.lstrip()
        if in_block_comment or stripped.startswith("--") or stripped.startswith("/-"):
            if "/-" in stripped:
                in_block_comment = True
            if "-/" in line:
                in_block_comment = False
            out_lines.append(line)
            continue
        for v, ty in cfg["tyvars"].items():
            line = re.sub(rf"(?<![\w.']){re.escape(v)}(?![\w'])", ty, line)
        out_lines.append(line)
    body = "\n".join(out_lines)
    # declarations to add go after the imports
    lines = body.split("\n")
    last_import = max(i for i, l in enumerate(lines) if l.startswith("import "))
    lines.insert(last_import + 1, "\n" + cfg["add"])
    return "\n".join(lines)


# The floors were measured at the merge tier's goal budgets (godel_budget). The full tier's generous ones
# let one module's Lean pass the driver's 12000 MB stop (lib/ordmap.gdl: 0 of 78 in the 18:30 full gate on
# 25 Nov, 12 at the merge tier), so every run here uses the merge tier's, whatever the gate's tier.
FLOOR_ENV = dict(os.environ, CHECK_TIER="merge")
# Modules whose open goals cost wall time while the verified hash table is in progress (notes §12): a
# smaller goal budget, with the lead (25 Nov; hook-stdlib's wall time may grow by 60 s at most). Measured:
# lib/scope.gdl 23 of 56 proved at 20000 and at 5000, 157 s wall -> 31 s. Lifted as the proofs land.
BUDGET = {"lib/scope.gdl": "5000"}


def floor_env(path):
    return dict(FLOOR_ENV, GODEL_LEAN_GOAL_BUDGET=BUDGET[path]) if path in BUDGET else FLOOR_ENV


def emit_key(a):
    """The models of this run, emitted, not proved (`--emit-only`): what the proving depends on
    besides the Lean libraries and the driver's reading of Lean's verdicts."""
    # the copies at one fixed place (their models name their path, in file names and in comments), taken
    # by one key run at a time: the key is the same in every worktree and every run
    import fcntl, shutil
    d = os.path.expanduser("~/godel-scratch/cache/stdlib-mono-key")
    os.makedirs(d, exist_ok=True)
    lock = open(d + ".lock", "a+")
    fcntl.flock(lock, fcntl.LOCK_EX)
    for x in os.listdir(d):
        shutil.rmtree(os.path.join(d, x), ignore_errors=True) if os.path.isdir(os.path.join(d, x)) else os.remove(os.path.join(d, x))
    jobs = []
    for path in MONO:
        base = os.path.splitext(os.path.basename(path))[0]
        src = os.path.join(d, f"{base}_mono.gdl")
        with open(src, "w") as f:
            f.write(mono(path, MONO[path]))
        jobs.append((path, src, FLOOR_ENV))
    for path in list(DIRECT) + list(DIRECT_THM):
        jobs.append((path, path, floor_env(path)))
    def one(k, name, src, env):
        e = dict(env, GODEL_LEAN_DIR=os.path.join(d, "lean%d" % k))
        e.pop("CHECK_OUT", None)
        r = subprocess.run([a.godel, "check", src, "--lean", "--emit-only", "--no-cache"], capture_output=True, text=True, cwd=ROOT, env=e)
        line = [l for l in r.stdout.splitlines() if l.startswith("emitted: ")]
        if r.returncode != 0 or not line:
            return None, f"{name}: not emitted: {(r.stderr or r.stdout).strip()[-200:]}"
        settings = " ".join(f"{v}={e[v]}" for v in ("CHECK_TIER", "GODEL_LEAN_GOAL_BUDGET", "GODEL_LEAN_PER_MODULE") if v in e)
        # the emitted files, hashed here with this run's directory abstracted (a copy's model names the
        # copy's path; another run's copies live elsewhere)
        import hashlib
        h = hashlib.sha256()
        ld = e["GODEL_LEAN_DIR"]
        for root, dirs, files in os.walk(ld):
            dirs[:] = sorted(x for x in dirs if x != ".lake")
            for fn in sorted(files):
                if fn.endswith(".lean"):
                    fp = os.path.join(root, fn)
                    h.update(os.path.relpath(fp, ld).encode() + b"\0" + open(fp, "rb").read() + b"\0")
        return f"{name} {settings} emitted {h.hexdigest()}", None

    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda kj: one(kj[0], *kj[1]), enumerate(jobs)))
    bad = False
    for out, err in res:
        if err:
            bad = True
            print(err, file=sys.stderr)
        else:
            print(out)
    lock.close()
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modules", nargs="*")
    ap.add_argument("--godel", default=os.path.join(ROOT, "compiler", "target", "release", "godel"))
    ap.add_argument("--keep", default=None, help="write the copies here (default: a temporary directory)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--emit-key", action="store_true",
                    help="emit every model this run would prove (the copies, DIRECT, DIRECT_THM), with the settings it "
                         "would use, and print one line per model: `PATH SETTINGS emitted HASH` (hook-stdlib-prove's key)")
    a = ap.parse_args()
    if a.emit_key:
        return emit_key(a)
    mods = a.modules or list(MONO)
    d = a.keep or tempfile.mkdtemp(prefix="stdlib-mono-")
    os.makedirs(d, exist_ok=True)
    results, bad = {}, False
    for path in mods:
        cfg = MONO[path]
        base = os.path.splitext(os.path.basename(path))[0]
        src = os.path.join(d, f"{base}_mono.gdl")
        with open(src, "w") as f:
            f.write(mono(path, cfg))
        r = subprocess.run([a.godel, "check", src, "--lean"], capture_output=True, text=True, cwd=ROOT, env=FLOOR_ENV)
        out = r.stdout + r.stderr
        m = re.search(r"godel check: (\d+) of (\d+) contracts proved, (\d+) open, (?:(\d+) not checked, )?(\d+) errors", out)
        if not m:
            bad = True
            print(f"{path}: the copy at a concrete type did not check ({src}):")
            print("\n".join(out.splitlines()[-15:]))
            results[path] = None
            continue
        proved, stated, opened, notc, errs = (int(x) if x else 0 for x in m.groups())
        opens = re.findall(r"^open \(\d+\): (.*)$", out, flags=re.M)
        results[path] = {"proved": proved, "stated": stated, "open": opened, "not_checked": notc,
                         "errors": errs, "open_names": opens[0] if opens else ""}
        print(f"{path}: at a concrete type: {proved} of {stated} contracts proved, {opened} open, "
              f"{notc} not checked, {errs} errors" + (f"; open: {opens[0]}" if opens else ""))
        if path in MUST:
            floor, names = MUST[path]
            open_set = set(x.strip() for x in (opens[0] if opens else "").split(","))
            lost = [n for n in names if n in open_set]
            if proved < floor or lost:
                bad = True
                print(f"{path}: REGRESSION: {proved} proved, the floor is {floor}"
                      + (f"; must stay proved but open: {', '.join(lost)}" if lost else ""))
    if not a.modules:
        for path, floor in DIRECT.items():
            r = subprocess.run([a.godel, "check", path, "--lean"], capture_output=True, text=True, cwd=ROOT, env=floor_env(path))
            out = r.stdout + r.stderr
            m = re.search(r"godel check: (\d+) of (\d+) contracts proved", out)
            if not m:
                bad = True
                print(f"{path}: did not check:")
                print("\n".join(out.splitlines()[-10:]))
                continue
            proved, stated = int(m.group(1)), int(m.group(2))
            results[path] = {"proved": proved, "stated": stated, "open": stated - proved, "not_checked": 0,
                             "errors": 0, "open_names": ""}
            print(f"{path}: generic: {proved} of {stated} contracts proved")
            if proved < floor:
                bad = True
                print(f"{path}: REGRESSION: {proved} proved, the floor is {floor}")
        for path, floor in DIRECT_THM.items():
            r = subprocess.run([a.godel, "check", path, "--lean"], capture_output=True, text=True, cwd=ROOT, env=FLOOR_ENV)
            m = re.search(r"(\d+) of (\d+) theorems proved", r.stdout + r.stderr)
            got = int(m.group(1)) if m else -1
            print(f"{path}: {got} theorems proved (floor {floor})")
            if got < floor:
                bad = True
                print(f"{path}: REGRESSION: {got} theorems proved, the floor is {floor}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
