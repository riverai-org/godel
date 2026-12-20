#!/usr/bin/env python3
"""Run the stage-0 conformance suite (compiler/STAGE0.md, "Tests").

    tests/run_tests.py GODEL --backend interp|c|a64 [--suite conformance|corpus] [--tier S0.2] [options]
    tests/run_tests.py GODEL --with-lin ...      (also tests/lin/*.lin; needs the stage-0 Lin runner)
    tests/run_tests.py GODEL --differential [--backends interp,c,a64] [options]

GODEL is the path of the `godel` binary (or set $GODEL). Each test is run as

    godel run FILE --backend B [--unchecked] [-- ARGS]      (from the repository root)

with NAME.stdin on standard input, and passes when

  tests/run    standard output is NAME.expected, byte for byte, and the exit
               status is 0 (or the test's `-- exit: N`);
  tests/trap   the exit status is 134, standard error names the class of the
               test's `-- trap:` directive, and what was printed before the
               trap is NAME.expected. Skipped with --unchecked;
  tests/reject the compiler refuses the program: the exit status is neither 0
               nor 134, and standard error has a phrase of the class of the
               test's `-- reject:` directive (suite.REJECT_CLASSES). These
               tests are counted under the key `reject`, not under a tier;
  tests/lin    as tests/run, or as tests/trap if the file has a `-- trap:`
               directive, for a .lin file (no front end involved).

--suite conformance (the default) is tests/run, tests/trap and tests/reject
(Gödel `.gl` sources). --suite corpus is every .gdl under corpus/, with the
conventions of tests/run. The stage-0 `tests/lin/*.lin` tier is only discovered
with --with-lin: `godel run FILE.lin` of v0.1.0 parses the file as Gödel source.

Verdicts other than `pass`:

  fail     ran, wrong output (or a trap of the wrong class)
  error    wrong exit status: usually a compile error; the first line of
           standard error is shown
  limit    the test has a `-- limit: TEXT` directive, a stated limit of stage
           0. A run or trap test that stage 0 refused or trapped with that
           text: a program the spec defines and stage 0 is known not to run.
           A tests/reject program that stage 0 accepted, where TEXT names
           the owner's note that says it does. Counted apart; not a failure
  unsup    the compiler said "not supported in stage 0": the right answer for
           a tier that is not implemented yet, so it is counted apart
  accepted a tests/reject program was compiled and ran: the compiler does
           not enforce the rule. The worst verdict; counted on its own line
  wrongclass  a tests/reject program was refused, but for another reason
  trap     trapped (status 134) where it should not have
  notrap   a tests/trap program ran to the end
  crash    the compiler or the program died on a signal or a Rust panic, or
           the compiler reported an "internal error"
  timeout
  noexp    there is no NAME.expected to compare with

--differential runs every back end and, besides the table of passes, reports
each test on which a back end and the interpreter disagree (standard output
or exit status), whatever NAME.expected says.

Options:
  --tier T          only tests of this tier (S0.1 .. S0.7, or lin, with --with-lin)
  --with-lin        also discover tests/lin/*.lin (textual Lin IR)
  -k TEXT           only tests whose name contains TEXT
  --unchecked       pass --unchecked to godel; trap tests are skipped
  --c-opt           every run on the C back end is of its optimizing mode
                    (`godel run --backend c --opt`): the verdicts must be those
                    of the reference mode
  --c-opt-check     the same with `--opt-check`: each program also checks the
                    optimizing mode's plan of values taken by address as it runs
  --plan-check      every run on the interpreter is under THE PLAN CHECK (`godel
                    run --backend interp --plan-check`; LIN.md 14): every entry of
                    the program's plan is followed and its statement tested. The
                    verdicts must be those without it; a statement that fails is
                    an internal error of that run. The last line says how many
                    names, values built in place and arguments were followed
  --proved-empty    with --backend a64: compile every run and trap test with a
                    list of proved obligations made for its text and for this
                    compiler, with no entry (GODEL_A64_PROVED). It proves
                    nothing, so every verdict must be what it is without it
  --timeout SEC     per test (default 60)
  -j N              tests in parallel (default: 4, or $GODEL_TEST_JOBS)
  -v                show standard error and the first difference of each failure
  --sample N        only N of the selected tests, evenly spaced in each kind's sorted order
                    (deterministic: the same N tests every run; core subset)
  --list            list the selected tests and stop
  --json            end the output with one line of JSON:
                    {"passed": n, "total": m, "by_tier": {"S0.1": [p, t], ..}}
                    (first back end; `unsup` counts as not passed)
  --results FILE    write every result, with output and messages, as JSON
  --markdown        print the table as Markdown (for
  --scoreboard FILE replace the block between `<!-- scoreboard -->` markers in FILE

Exit status: 0 if every selected test passed (and, with --differential,
every back end agreed with the interpreter), 1 otherwise, 2 for usage.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys

# The reject phrases of tests/reject are sentences of the one-line form of the diagnostics; the
# default form (spec ch. 22.5) rewords some of them. The suite reads the one-line form.
os.environ.setdefault("GODEL_DIAG", "lines")
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import suite  # noqa: E402

VERDICTS = ["pass", "fail", "error", "unsup", "limit", "accepted", "wrongclass", "trap", "notrap", "crash",
            "timeout", "noexp", "badtest"]
BACKENDS = ["interp", "c", "a64"]


def first_line(text, limit=160):
    """The first line that says something. A `note:` of the driver (since 22
    November 2026 it notes a `lib` or `std` directory above the file that is
    not the one in use, and tests/lib is one for every test) is passed over
    unless there is nothing else."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines:
        if not line.startswith("note:"):
            return line[:limit]
    return lines[0][:limit] if lines else ""


def first_difference(want, got):
    w, g = want.split(b"\n"), got.split(b"\n")
    for n in range(max(len(w), len(g))):
        a = w[n] if n < len(w) else None
        b = g[n] if n < len(g) else None
        if a != b:
            show = lambda x: "<end of output>" if x is None else repr(x.decode("utf-8", "replace"))[:120]
            return f"line {n + 1}: expected {show(a)}, got {show(b)}"
    return "outputs are equal"


# --proved-empty: every program is compiled with a list of proved obligations
# that is bound to its text and to this compiler and has no entry. Such a
# list proves nothing, so nothing may change. The mechanism is the AArch64
# back end's (GODEL_A64_PROVED); see tests/gate_proved.py.
PROVED = {"dir": None, "compiler": None}
# `--c-opt` / `--c-opt-check`: the option every run on the C back end gets.
C_OPT = {"flag": None}
# `--plan-check`: the file the driver appends what each run followed to.
PLAN_CHECK = {"counts": None}


def sha256_file(path):
    # Read anew for every list: other threads edit the library while a run
    # lasts, and a list with the hash of an earlier text is refused, as it
    # must be.
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def empty_proved_list(godel, t, timeout):
    """Write the list for one test and return its path, or raise RuntimeError."""
    p = subprocess.run([godel, "emit-lin", t.path], cwd=suite.ROOT, capture_output=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"godel emit-lin: status {p.returncode}: {first_line(p.stderr.decode('utf-8', 'replace'))}")
    names = re.findall(r'^file \d+ "([^"]*)"', p.stdout.decode("utf-8", "replace"), re.M)
    lines = ["#! godel-proved 1", f"#! compiler {PROVED['compiler']}"]
    for name in names:
        if name.startswith("<") and name.endswith(">"):
            continue
        lines.append(f"#! source {name} {sha256_file(name if os.path.isabs(name) else os.path.join(suite.ROOT, name))}")
    path = os.path.join(PROVED["dir"], t.name.replace(os.sep, "_") + ".proved")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def run_one(godel, t, backend, unchecked, timeout):
    """Run one test on one back end. Returns a result dictionary."""
    cmd = [godel, "run", t.path, "--backend", backend]
    if unchecked:
        cmd.append("--unchecked")
    if backend == "c" and C_OPT["flag"]:
        cmd.append(C_OPT["flag"])
    if backend == "interp" and PLAN_CHECK["counts"]:
        cmd += ["--plan-check", "--plan-counts", PLAN_CHECK["counts"]]
    if t.args:
        cmd += ["--"] + t.args
    r = {"test": t.name, "path": t.path, "kind": t.kind, "tier": t.tier, "backend": backend,
         "status": None, "stdout": b"", "stderr": "", "note": ""}
    start = time.time()
    env = None
    if PROVED["dir"]:
        try:
            env = dict(env or os.environ, GODEL_A64_PROVED=empty_proved_list(godel, t, timeout))
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            r.update(verdict="error", why=f"no list of proved obligations: {e}", seconds=0)
            return r
    limit_stack = None
    if t.stack:
        # `-- stack: KB`: see tests/suite.py
        env = dict(env or os.environ, GODEL_STACK_KB=str(t.stack))
        if backend == "interp":
            size = t.stack * 1024

            def limit_stack():
                resource.setrlimit(resource.RLIMIT_STACK, (size, size))
    own = bool(t.within) and t.within < timeout
    if own:
        timeout = t.within              # `-- within: SECONDS`: see tests/suite.py
    try:
        p = subprocess.run(cmd, cwd=suite.ROOT, input=t.stdin, capture_output=True, timeout=timeout, env=env,
                           preexec_fn=limit_stack)
    except subprocess.TimeoutExpired:
        r.update(verdict="timeout", seconds=timeout,
                 why=f"no result after {timeout:g} s" + (" (the test's own limit, `-- within:`)" if own else ""))
        return r
    except OSError as e:
        r.update(verdict="crash", why=f"cannot run {godel}: {e}", seconds=0)
        return r
    err = p.stderr.decode("utf-8", "replace")
    r.update(status=p.returncode, stdout=p.stdout, stderr=err, seconds=round(time.time() - start, 3))
    r["verdict"], r["why"] = classify(t, p.returncode, p.stdout, err, r)
    return r


def known_on(t, backend):
    """A test's `-- known:` text as it applies to one back end, or "". `-- known: on a64: TEXT`
    (or `on c, a64: TEXT`) marks the test for those back ends only: a Lin program whose
    operations one back end does not lower yet passes on the others, and must fail there if it
    stops passing."""
    m = re.match(r"on ([a-z0-9, ]+):\s*(.*)", t.known or "")
    if m:
        return m.group(2) if backend in [x.strip() for x in m.group(1).split(",")] else ""
    return t.known or ""


def known_no_end(t, backend, r):
    """A TIMEOUT that a `-- known:` line excuses: only of a test that states its OWN time limit
    (`-- within: SECONDS`) and whose `-- known:` text has the words `does not end`. That is a
    program the compiler is known to run on without end, kept in the suite under a limit its
    author chose so that every run shows exactly which programs do not end and that no new one
    does (the coordinator's condition of 22 November 2026, 17:14 UTC, for the three chains of
    function instances that wait for the step budget of compile-time evaluation). Any other
    timeout fails the run whatever a `-- known:` line says: a known line must not hide a hang
    nobody has looked at, and without `-- within:` each one would cost the runner's whole limit."""
    k = known_on(t, backend)
    return bool(k) and r["verdict"] == "timeout" and bool(t.within) and "does not end" in k


def classify(t, status, out, err, r):
    """The verdict, and for a test with a `-- limit:` directive the verdict
    `limit` when it did not pass and standard error has the stated text."""
    if t.problems:
        # A test whose own header cannot be read is not a test that passed, whatever its program
        # prints: until 22 November 2026 (15:20 UTC) such a test was run on what could be read of
        # it, with a warning on standard error that no gate reads, and could count as passed (a
        # run test without its `-- tier:` line; a reject test of an unknown class passed nowhere,
        # by luck). The coordinator's question of 14:35: which gate counts what it cannot read?
        return "badtest", "the test's header cannot be read: " + "; ".join(t.problems)
    verdict, why = classify_plain(t, status, out, err, r)
    if t.reject:
        # a program stage 0 is known to accept: the directive names the owner's note
        if verdict == "accepted" and t.limit:
            return "limit", f"{why} ({t.limit})"
    elif verdict not in ("pass", "crash", "timeout") and t.limit and t.limit.lower() in err.lower():
        return "limit", why or first_line(err)
    return verdict, why


def classify_plain(t, status, out, err, r):
    if status < 0:
        return "crash", f"signal {-status}"
    if "panicked at" in err or status == 101:
        return "crash", first_line(err[err.find("panicked at"):] if "panicked at" in err else err)
    if "internal error" in err and status not in (0, suite.TRAP_STATUS):
        return "crash", first_line(err[err.find("internal error"):])
    if t.reject:
        if status == 0:
            return "accepted", "compiled and ran to the end"
        if status == suite.TRAP_STATUS:
            return "accepted", "compiled, and trapped at run time: " + first_line(err)
        low = suite.diagnostics(err, t).lower()
        if any(ph.lower() in low for ph in suite.reject_phrases(t.reject)):
            # `FILE:L:C:` or, in the form of spec ch. 22.5, `FILE:L:C-ENDCOL:`
            if t.at and not re.search(re.escape(f"{os.path.basename(t.path)}:{t.at}") + r"(-\d+)?:", err):
                where = re.search(re.escape(os.path.basename(t.path)) + r":(\d+:\d+)(-\d+)?:", err)
                return "wrongclass", (f"refused as `{t.reject}`, but not at {t.at}"
                                      + (f" (at {where.group(1)})" if where else " (no position of this file in the message)"))
            return "pass", ""
        if re.search(r"not supported in stage 0", err, re.I):
            m = re.search(r"[^\n]*not supported in stage 0[^\n]*", err, re.I)
            return "unsup", m.group(0).strip()[:160]
        return "wrongclass", f"refused, but not as `{t.reject}`: {first_line(err)}"
    if re.search(r"not supported in stage 0", err, re.I):
        m = re.search(r"[^\n]*not supported in stage 0[^\n]*", err, re.I)
        return "unsup", m.group(0).strip()[:160]
    if t.trap:
        if status == 0:
            return "notrap", "ran to the end"
        if status != suite.TRAP_STATUS:
            return "error", f"status {status}: {first_line(err)}"
        if not re.search(suite.trap_pattern(t.trap), err, re.I):
            return "fail", f"trap message is not of class `{t.trap}`: {first_line(err)}"
        if t.expected is not None and out != t.expected:
            return "fail", "output before the trap: " + first_difference(t.expected, out)
        if t.trap_line and not re.search(rf"(:|line\s+){t.trap_line}\b", err):
            r["note"] = f"trap message does not name line {t.trap_line}: {first_line(err)}"
        return "pass", ""
    if status == suite.TRAP_STATUS:
        return "trap", first_line(err)
    if status != t.exit:
        return "error", f"status {status}: {first_line(err)}"
    if t.expected is None:
        return "noexp", "no .expected file"
    if out != t.expected:
        return "fail", first_difference(t.expected, out)
    return "pass", ""


def run_all(godel, tests, backends, unchecked, timeout, jobs):
    work = [(t, b) for b in backends for t in tests]
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(run_one, godel, t, b, unchecked, timeout): (t, b) for t, b in work}
        for f in concurrent.futures.as_completed(futs):
            t, b = futs[f]
            results[(t.name, b)] = f.result()
    return results


def tiers_of(tests):
    return sorted({t.tier for t in tests}, key=suite.tier_key)


def table_one(tests, results, backend):
    cols = [v for v in VERDICTS if v == "pass" or any(results[(t.name, backend)]["verdict"] == v for t in tests)]
    rows = [["tier", "tests"] + cols]
    for tier in tiers_of(tests) + ["all"]:
        sel = [t for t in tests if tier == "all" or t.tier == tier]
        rows.append([tier, str(len(sel))] + [
            str(sum(1 for t in sel if results[(t.name, backend)]["verdict"] == v)) for v in cols])
    return rows


def table_many(tests, results, backends, agree):
    head = ["tier"] + backends
    ref = backends[0]
    others = backends[1:] if agree is not None else []
    head += [f"{b} = {ref}" for b in others]
    rows = [head]
    for tier in tiers_of(tests) + ["all"]:
        sel = [t for t in tests if tier == "all" or t.tier == tier]
        row = [tier]
        for b in backends:
            ok = sum(1 for t in sel if results[(t.name, b)]["verdict"] == "pass")
            row.append(f"{ok}/{len(sel)}")
        for b in others:
            cmp = [agree[(t.name, b)] for t in sel if agree[(t.name, b)] is not None]
            row.append(f"{sum(cmp)}/{len(cmp)}")
        rows.append(row)
    return rows


def render(rows, markdown=False):
    if markdown:
        out = ["| " + " | ".join(rows[0]) + " |", "|" + "|".join(["---"] + ["---:"] * (len(rows[0]) - 1)) + "|"]
        out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        return "\n".join(out)
    width = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(c.ljust(width[i]) if i == 0 else c.rjust(width[i]) for i, c in enumerate(r)) for r in rows)


def differential(tests, results, backends):
    """For each test and each back end but the first: do they agree?
    None when the reference did not produce a result to compare with."""
    ref = backends[0]
    agree, lines = {}, []
    for t in tests:
        a = results[(t.name, ref)]
        for b in backends[1:]:
            x = results[(t.name, b)]
            if a["verdict"] in ("unsup", "crash", "timeout") or a["status"] is None:
                agree[(t.name, b)] = None
                continue
            same = a["status"] == x["status"] and a["stdout"] == x["stdout"]
            agree[(t.name, b)] = same
            if not same:
                if a["status"] != x["status"]:
                    what = f"status {x['status']} ({x['verdict']}), {ref} has {a['status']} ({a['verdict']})"
                else:
                    what = "output: " + first_difference(a["stdout"], x["stdout"]).replace("expected", ref + " has")
                lines.append(f"DIFF   {b:6} {t.path}: {what}")
    return agree, lines


def update_scoreboard(path, block, tag="scoreboard"):
    begin, end = f"<!-- {tag} -->", f"<!-- /{tag} -->"
    text = open(path, encoding="utf-8").read() if os.path.exists(path) else f"{begin}\n{end}\n"
    if begin not in text or end not in text:
        text += f"\n{begin}\n{end}\n"
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{head}{begin}\n{block}\n{end}{tail}")
    os.replace(tmp, path)


def sample(tests, n):
    """n of the tests, evenly spaced within each kind, each kind in proportion to its size."""
    kinds = {}
    for t in tests:
        kinds.setdefault(t.kind, []).append(t)
    out = []
    for ts in kinds.values():
        k = max(1, round(n * len(ts) / len(tests)))
        out += [ts[(i * len(ts)) // k] for i in range(min(k, len(ts)))]
    return out


def main(argv):
    ap = argparse.ArgumentParser(usage=__doc__.split("\n\n")[1], add_help=False)
    ap.add_argument("godel", nargs="?", default=os.environ.get("GODEL"))
    ap.add_argument("--backend", choices=BACKENDS)
    ap.add_argument("--backends", default=",".join(BACKENDS))
    ap.add_argument("--differential", action="store_true")
    ap.add_argument("--tier")
    ap.add_argument("-k", dest="match", default="")
    ap.add_argument("--unchecked", action="store_true")
    ap.add_argument("--proved-empty", action="store_true")
    ap.add_argument("--c-opt", action="store_true")
    ap.add_argument("--c-opt-check", action="store_true")
    ap.add_argument("--plan-check", action="store_true")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("-j", dest="jobs", type=int, default=suite.JOBS)
    ap.add_argument("-v", dest="verbose", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--suite", choices=["conformance", "corpus"], default="conformance")
    ap.add_argument("--with-lin", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--results")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--scoreboard")
    ap.add_argument("-h", "--help", action="store_true")
    args = ap.parse_args(argv[1:])
    suite.require_space()
    if args.help:
        print(__doc__)
        return 0

    tests = suite.discover(suite=args.suite, with_lin=args.with_lin)
    if args.tier:
        tier = args.tier if args.tier.startswith(("S", "l", "r")) else "S" + args.tier
        tests = [t for t in tests if t.tier == tier]
    if args.match:
        tests = [t for t in tests if args.match in t.name]
    if args.unchecked:
        tests = [t for t in tests if not t.trap]
    if args.sample and args.sample < len(tests):
        tests = sample(tests, args.sample)
    for t in tests:
        for p in t.problems:
            print(f"warning: {t.path}: {p}", file=sys.stderr)
    # A test that needs what this machine does not have is left out: it is
    # neither run nor counted, and said so on standard error.
    skipped = [t for t in tests if t.missing]
    tests = [t for t in tests if not t.missing]
    if skipped:
        what = sorted({n for t in skipped for n in t.missing})
        print(f"skipped {len(skipped)} tests that need {', '.join(what)}, which this machine does not have",
              file=sys.stderr)
    if args.list:
        for t in tests:
            print(f"{t.tier:5} {t.kind:4} {t.path}")
        for t in skipped:
            print(f"{t.tier:5} skip {t.path}  (needs {', '.join(t.missing)})")
        print(f"{len(tests)} tests")
        return 0
    if not tests and not args.json:
        print("no tests selected", file=sys.stderr)
        return 2
    if args.differential:
        backends = [b for b in args.backends.split(",") if b]
    elif args.backend:
        backends = [args.backend]
    else:
        print("give --backend B or --differential", file=sys.stderr)
        return 2
    if not args.godel:
        print("give the path of the godel binary (or set $GODEL)", file=sys.stderr)
        return 2
    godel = os.path.abspath(args.godel)
    if not os.path.exists(godel):
        print(f"{godel}: no such file", file=sys.stderr)
        return 2

    if args.c_opt or args.c_opt_check:
        C_OPT["flag"] = "--opt-check" if args.c_opt_check else "--opt"
    if args.plan_check:
        if "interp" not in backends:
            print("--plan-check is a run of the interpreter: add --backend interp", file=sys.stderr)
            return 2
        fd, PLAN_CHECK["counts"] = tempfile.mkstemp(prefix="godel-plan-counts-")
        os.close(fd)
    if args.proved_empty:
        if backends != ["a64"]:
            print("--proved-empty is for --backend a64, the back end that reads a list of proved obligations",
                  file=sys.stderr)
            return 2
        # programs that must not compile and Lin programs have no such list
        tests = [t for t in tests if t.kind in ("run", "trap")]
        PROVED["dir"] = suite.scratch_dir("godel-proved-empty-")
        with open(godel, "rb") as f:
            PROVED["compiler"] = hashlib.sha256(f.read()).hexdigest()
    start = time.time()
    try:
        results = run_all(godel, tests, backends, args.unchecked, args.timeout, args.jobs)
    finally:
        if PROVED["dir"]:
            shutil.rmtree(PROVED["dir"], ignore_errors=True)
    mode = ("unchecked" if args.unchecked else "checked") + (", empty proved list" if args.proved_empty else "")

    failed = False
    for b in backends:
        for t in tests:
            r = results[(t.name, b)]
            if r["verdict"] != "pass":
                # a known limit of stage 0 is reported and is not a failure of the run; nor is a
                # test whose `-- known:` line names what it waits for: a repair under way (a reject
                # program accepted today), or the driver install that has its feature (a test that
                # reached the tree before its driver; the coordinator's ruling of 22 November,
                # 13:08 UTC). A crash is never excused, and a timeout only in the one form of
                # `known_no_end` below.
                known_red = bool(known_on(t, b)) and (r["verdict"] not in ("crash", "timeout") or known_no_end(t, b, r))
                failed = failed or (r["verdict"] != "limit" and not known_red)
                print(f"{r['verdict'].upper():7}{b:6} {t.path}: {r['why']}" + (f" [KNOWN RED: {known_on(t, b)}]" if known_red else ""))
                if args.verbose and r["stderr"].strip():
                    for line in r["stderr"].strip().splitlines()[:12]:
                        print(f"         | {line}")
            elif r["note"] and args.verbose:
                print(f"NOTE   {b:6} {t.path}: {r['note']}")
    agree = None
    if args.differential and len(backends) > 1:
        agree, lines = differential(tests, results, backends)
        for line in lines:
            failed = True
            print(line)

    print()
    if len(backends) == 1:
        print(f"back end {backends[0]}, {mode}")
        rows = table_one(tests, results, backends[0])
    else:
        print(f"passed/tests by back end, {mode}" + ("; agreement with " + backends[0] if agree is not None else ""))
        rows = table_many(tests, results, backends, agree)
    print(render(rows, args.markdown))
    notes = sum(1 for r in results.values() if r["note"])
    print(f"\n{len(tests)} tests, {len(backends)} back end(s), {time.time() - start:.1f} s"
          + (f"; {notes} passes with a note (-v)" if notes else ""))
    print(suite.driver_line(godel))
    rej_all = [t for t in tests if t.reject]
    if rej_all:
        for b in backends:
            v = [results[(t.name, b)]["verdict"] for t in rej_all]
            no_end = [t for t in rej_all if known_no_end(t, b, results[(t.name, b)])]
            print(f"reject line, {b}: {v.count('pass')} refused for the stated reason / {v.count('accepted')} accepted /"
                  f" {v.count('wrongclass')} for another reason / {v.count('limit')} stated limit, of {len(v)}"
                  + (f"; {len(no_end)} known not to end" if no_end else ""))
            if no_end:
                print(f"known not to end, {b}: {len(no_end)} must-refuse programs ran into their own limit (`-- within:`) as their"
                      " `-- known:` line says, and do not fail this run: "
                      + ", ".join(f"{t.name} ({t.within:g} s)" for t in no_end) + f" ({known_on(no_end[0], b)})")
        for b in backends:
            red = [t for t in rej_all if known_on(t, b) and results[(t.name, b)]["verdict"] in ("accepted", "wrongclass")]
            green = [t for t in rej_all if known_on(t, b) and results[(t.name, b)]["verdict"] == "pass"]
            if red:
                print(f"known red, {b}: {len(red)} of the accepted are reported and being repaired, and do not fail this run: "
                      + ", ".join(t.name for t in red) + f" ({known_on(red[0], b)})")
            if green:
                print(f"KNOWN RED IS GREEN, {b}: take the `-- known:` line off (in the generator): " + ", ".join(t.name for t in green))

    for b in backends:
        marked = [t for t in tests if known_on(t, b) and not t.reject]
        red = [t for t in marked if results[(t.name, b)]["verdict"] not in ("pass", "crash", "timeout")
               or known_no_end(t, b, results[(t.name, b)])]
        green = [t for t in marked if results[(t.name, b)]["verdict"] == "pass"]
        if red:
            print(f"known red, {b}: {len(red)} run or trap tests wait for what their `-- known:` line names, and do not fail this"
                  " run: " + ", ".join(t.name for t in red[:12]) + (" .." if len(red) > 12 else "") + f" ({known_on(red[0], b)})")
        if green:
            print(f"KNOWN RED IS GREEN, {b}: take the `-- known:` line off (in the generator): " + ", ".join(t.name for t in green))

    if args.scoreboard:
        stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
        block = f"Run of {stamp}, {mode} mode. Passed/total; `x = interp` is agreement with the interpreter.\n\n"
        block += render(table_many(tests, results, backends, agree), markdown=True)
        update_scoreboard(args.scoreboard, block)
        own = [t for t in tests if t.kind != "lin"]
        for t in own:
            t.count_tier = t.feature_tier or t.tier
        rows = [["tier", "tests/run", "tests/trap", "tests/reject"]]
        for tier in sorted({t.count_tier for t in own}, key=suite.tier_key) + ["all"]:
            sel = [t for t in own if tier == "all" or t.count_tier == tier]
            rows.append([tier, str(sum(1 for t in sel if t.kind == "run")), str(sum(1 for t in sel if t.kind == "trap")),
                         str(sum(1 for t in sel if t.kind == "reject"))])
        update_scoreboard(args.scoreboard, render(rows, markdown=True), tag="counts")
        rej = [t for t in tests if t.kind == "reject"]
        if rej:
            cols = ["pass", "accepted", "wrongclass", "limit", "unsup", "crash", "timeout"]
            rows = [["class", "tests"] + [f"{b}: {c}" for b in backends[:1] for c in cols]]
            first = lambda t: t.reject.split("|")[0].strip()
            for cls in sorted({first(t) for t in rej}) + ["all"]:
                sel = [t for t in rej if cls == "all" or first(t) == cls]
                rows.append([cls, str(len(sel))] + [
                    str(sum(1 for t in sel if results[(t.name, backends[0])]["verdict"] == c)) for c in cols])
            update_scoreboard(args.scoreboard, render(rows, markdown=True), tag="reject")
    if args.results:
        dump = []
        for r in results.values():
            d = dict(r)
            d["stdout"] = d["stdout"].decode("utf-8", "replace")
            dump.append(d)
        with open(args.results, "w", encoding="utf-8") as f:
            json.dump(sorted(dump, key=lambda d: (d["backend"], d["path"])), f, indent=1)
    if args.json:
        b = backends[0]
        by_tier = {}
        for tier in tiers_of(tests):
            sel = [t for t in tests if t.tier == tier]
            by_tier[tier] = [sum(1 for t in sel if results[(t.name, b)]["verdict"] == "pass"), len(sel)]
        accepted = sum(1 for t in tests if results[(t.name, b)]["verdict"] == "accepted")
        limits = sum(1 for t in tests if results[(t.name, b)]["verdict"] == "limit")
        # the reject line: refused for the stated reason / accepted / refused
        # for another reason / stated limit
        rej = [results[(t.name, b)]["verdict"] for t in tests if t.reject]
        line = {"refused": rej.count("pass"), "accepted": rej.count("accepted"),
                "wrong_reason": rej.count("wrongclass"), "limit": rej.count("limit"), "total": len(rej)}
        print(json.dumps({"passed": sum(p for p, _ in by_tier.values()), "total": len(tests),
                          "by_tier": by_tier, "accepted": accepted, "limit": limits, "reject_line": line,
                          "backend": b, "suite": args.suite, "mode": mode,
                          "driver": {k: v for k, v in suite.driver_info(godel).items() if k in ("sha256", "tree", "head", "installed")}}))
    if PLAN_CHECK["counts"]:
        # What the plan check followed, over every run of the interpreter
        # (the driver appends one line per run).
        runs = names = built = plan_args = 0
        try:
            with open(PLAN_CHECK["counts"], encoding="utf-8") as f:
                for line in f:
                    m = re.match(r"plan check: (\d+) names, (\d+) built, (\d+) arguments", line)
                    if m:
                        runs += 1
                        names += int(m.group(1))
                        built += int(m.group(2))
                        plan_args += int(m.group(3))
            os.unlink(PLAN_CHECK["counts"])
        except OSError:
            pass
        broken = sum(1 for r in results.values() if "plan check:" in (r.get("stderr") or ""))
        print(f"plan check: {runs} runs of the interpreter followed {names} names, {built} values built in place "
              f"and {plan_args} arguments in place; a statement of the plan failed in {broken}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
