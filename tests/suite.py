"""Test discovery shared by gen_expected.py and run_tests.py. Not part of Godel.

A test is a file plus the directives in the comment lines at its top:

    -- tier: S0.2        required: the tier of compiler/STAGE0.md it belongs to
    -- exit: 3           the status `main` ends with (default 0)
    -- trap: overflow    the program must trap; the message class (see TRAP_CLASSES;
                         any other text must occur in the message as it is)
    -- lib               a module imported by a test; not run on its own
    -- needs: loopback   what the test needs from the machine (see NEEDS); where
                         that is missing the test is skipped, not failed
    -- limit: TEXT       a stated limit of stage 0. On a run or trap test: the
                         spec defines the program and stage 0 is known to
                         refuse or trap it with a message that contains TEXT.
                         On a reject test: stage 0 is known to accept the
                         program, and TEXT names the owner's note that says
                         so. That outcome is the verdict `limit`: not passed,
                         counted apart, and not a failure of the run

Beside NAME.gdl: NAME.expected (exact standard output), NAME.args (one
argument per line) and NAME.stdin (bytes fed to standard input).
"""
from __future__ import annotations

import os
import sys
import re
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "tests")
TIERS = ["S0.1", "S0.2", "S0.3", "S0.4", "S0.5", "S0.6", "S0.7"]

# Message classes of a checked-mode trap, and what the message on standard
# error must contain (case-insensitive) to count as that class.
TRAP_CLASSES = {
    "bounds": r"bounds",
    "overflow": r"overflow",
    "division by zero": r"division by zero|divide by zero|div(ision)?[-_ ]by[-_ ]zero",
    "narrow": r"narrow",
    "shift": r"shift",
    "overlap": r"overlap",
}
TRAP_STATUS = 134

# How many tests run at once. The machine is shared with every other thread
# of the project, so the default is small; $GODEL_TEST_JOBS or -j changes it.
JOBS = max(1, int(os.environ.get("GODEL_TEST_JOBS", "4")))


# Classes of a compile-time error (tests/reject), and phrases one of which
# the diagnostic must contain (case-insensitive) to count as that class. The
# first phrase is the canonical one. A class that is not in the table is
# taken literally. The rule each class stands for is in tests/README.md.
REJECT_CLASSES = {
    "moved": ["moved"],
    "mut-alias": ["rule B2", "overlap", "in the same operation", "passed as `mut`"],
    "borrow": ["rule B4", "borrows from", "looks into", "is borrowed"],
    "view-escapes": ["rule V3", "V3:", "does not outlive", "outlive"],
    "not-assignable": ["not assignable", "declare it with `var`", "must be a `var`", "cannot be assigned",
                       "read-only"],
    "exit-rule": ["exit rule", "at every exit", "must be assigned again", "moved out of"],
    "par": ["rule P1", "rule P2", "both closures", "the other closure"],
    "not-exhaustive": ["not exhaustive"],
    "unreachable": ["can never be taken", "never be reached", "unreachable", "can never match"],
    "dropped-value": ["dropped"],
    "type": ["type mismatch", "mismatch", "different types", "of type", "has type", "elements where",
             "takes at most", "takes no arguments", "is not a function", "not a Bool", "has no field",
             "is missing", "needs an `else`"],
    "literal-range": ["does not fit", "out of range", "not a value of"],
    "widening": ["widening", "does not widen", "widen"],
    "effect-row": ["row", "no handler", "handler"],
    "stage": ["stage rule", "static"],
    "ghost": ["ghost", "erased"],
    "decline": ["cancellable", "decline", "must resume", "does not resume", "without resuming"],
    "handler-state": ["rule H2", "H2", "belongs to the handler", "handler's state", "state of the handler"],
    "capture": ["captur", "rule C2", "owned local"],
    # the formatting library's own refusals of a hole, at the column inside the literal;
    # each phrase is from one of the library's messages
    "format": ["format option", "the options stand in the order", "the width is above", "a precision is a number",
               "a precision has no meaning", "takes fill, alignment", "prints a u8 as the byte itself",
               "the fill is an ASCII character", "has no display form", "has no debug form",
               "a format literal is not a Str", "no bound on its length"],
    # 5.4 B5 (the driver installed 22 November, 13:24 UTC): a function value that writes a variable,
    # or reads one it cannot copy, holds that variable until its last use
    "closure-loan": ["holds it until its last use", "holds a variable it reads and cannot copy",
                     "which writes", "is still to be used"],
    "arg-mode": ["`&`", "is `mut`", "`mut` parameter"],
    "resume": ["`resume`", "resum"],
    "instance": ["instance"],
    "duplicate": ["already declared", "declared twice", "duplicate", "already defined", "more than once"],
    "unknown-name": ["unknown", "not in scope", "undefined", "not imported", "no such"],
    "ambiguous": ["ambiguous", "is declared in"],
}
REJECT_STATUS = 1


def reject_phrases(cls):
    """The phrases that count for a `-- reject:` directive. It names one
    class, or several separated by `|` when the rule can fairly be reported
    in more than one way."""
    out = []
    for c in cls.split("|"):
        c = c.strip()
        out += REJECT_CLASSES.get(c) or [c]
    return out


def diagnostics(stderr, test=None):
    """Standard error without the `note:` lines, which explain a check in
    general terms and name rules that the error is not about, and without
    the name of the test's file, which says what the test is about."""
    text = "\n".join(line for line in stderr.splitlines() if "note:" not in line)
    if test is not None:
        text = text.replace(test.path, "FILE").replace(test.name, "FILE")
    return text


def trap_pattern(cls):
    """What standard error must match for a trap of this class. A class that
    is not in the table is taken literally (tests/lin uses a few more:
    `length mismatch`, `pop from empty vec`, ..)."""
    return TRAP_CLASSES.get(cls) or re.escape(cls)

def _has_loopback():
    """TCP over 127.0.0.1: a listener on a port the system chooses, and a
    connection to it."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as l:
            l.bind(("127.0.0.1", 0))
            l.listen(1)
            with socket.create_connection(("127.0.0.1", l.getsockname()[1]), timeout=5):
                return True
    except OSError:
        return False


# What a `-- needs:` directive may name, and how to find out whether the
# machine has it.
NEEDS = {"loopback": _has_loopback}
_have = {}


def available(need):
    """Whether this machine has `need`. $GODEL_TESTS_WITHOUT (names separated
    by commas) declares needs missing without looking."""
    if need not in _have:
        without = os.environ.get("GODEL_TESTS_WITHOUT", "").replace(",", " ").split()
        _have[need] = need not in without and bool(NEEDS[need]())
    return _have[need]


DIRECTIVE = re.compile(r"^--\s*([a-z]+)\s*(?::\s*(.*?))?\s*$")


@dataclass
class Test:
    name: str
    kind: str  # run | trap | reject | lin
    path: str  # relative to ROOT
    tier: str = ""
    exit: int = 0
    trap: str = ""
    reject: str = ""
    feature_tier: str = ""  # of a reject test: the tier of the feature it is about
    lib: bool = False
    needs: list = field(default_factory=list)
    limit: str = ""
    known: str = ""
    at: str = ""
    stack: int = 0
    within: float = 0
    args: list = field(default_factory=list)
    stdin: bytes = b""
    expected: bytes | None = None
    trap_line: int = 0
    problems: list = field(default_factory=list)

    @property
    def base(self):
        return os.path.join(ROOT, os.path.splitext(self.path)[0])

    @property
    def missing(self):
        """What this test needs and the machine does not have."""
        return [n for n in self.needs if n in NEEDS and not available(n)]


def read_directives(text, comment="--"):
    out = {}
    for line in text.splitlines():
        if not line.startswith(comment):
            break
        m = DIRECTIVE.match("--" + line[len(comment):])
        if m:
            out[m.group(1)] = m.group(2) if m.group(2) is not None else ""
    return out


def directive_comment(text: str) -> str:
    """The line-comment prefix a source file's directives are written with.

    Gödel sources (`.gl`) use `//`; the stage-0 files (`.gdl`, `.lin`) used `--`.
    The prefix is taken from the first line, so a `//` file whose first line is a
    directive is read correctly and a `--` file still is.
    """
    first = text.split("\n", 1)[0]
    return "//" if first.startswith("//") else "--"


def read_header_directives(text: str, comment: str) -> dict:
    """Directives of a Gödel source file's header.

    In a `.gl` file the `// tier:` line comes first, then `module` and `import` lines,
    and the other directives (`// reject:`, `// at:`, `// trap:`, ...) follow them, so the
    scan runs over the header region -- comment lines, blank lines, `module` and `import`
    lines -- and stops at the first line of code.
    """
    out = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("module ") or stripped.startswith("import "):
            continue
        if not line.startswith(comment):
            break
        m = DIRECTIVE.match("--" + line[len(comment):])
        if m:
            out[m.group(1)] = m.group(2) if m.group(2) is not None else ""
    return out


def load(path, kind):
    name = os.path.splitext(os.path.basename(path))[0]
    t = Test(name=name, kind=kind, path=os.path.relpath(path, ROOT))
    text = open(path, encoding="utf-8").read()
    if kind == "lin":
        d = read_directives(text, ";") or read_directives(text, "--") or read_directives(text, "//")
        t.tier = d.get("tier", "lin") or "lin"
    else:
        cm = directive_comment(text)
        d = read_header_directives(text, cm)
        t.tier = d.get("tier", "")
        first = text.split("\n", 1)[0]
        if not re.fullmatch(r"(?:--|//) tier: S0\.[1-7]", first):
            # added after the tiering of the stage-0 suite; run like the corpus's untiered files
            t.tier = "untiered"
    if kind == "reject":
        t.feature_tier, t.tier = t.tier, "reject"
        t.reject = d.get("reject", "")
        if not t.reject:
            t.problems.append("no `-- reject: CLASS` directive")
    t.lib = "lib" in d
    t.limit = d.get("limit", "")
    # `-- known: OWNER, SINCE: TEXT`: the test does not pass today and that is known. On a reject
    # test: the compiler accepts the program, the fault is reported and ruled to be closed (not a
    # limit), and its owner is repairing it. On any test: it reached the tree before the driver
    # install that has its feature, and TEXT names that install. The verdict stays what it is and
    # the lines count it; it does not fail a run, so that a driver can be installed meanwhile.
    # The line comes off in the minute the repair or the feature is installed (the runner says
    # "KNOWN RED IS GREEN" when it passes).
    t.known = d.get("known", "")
    # `-- at: LINE:COL` on a reject test: the refusal must be reported at that position of the
    # test's own file (asked for by thread `fmt` for errors inside a format literal, 22 November;
    # the first step towards pinning a diagnostic's span and not its prose)
    t.at = d.get("at", "").strip()
    t.needs = d.get("needs", "").split()
    for n in t.needs:
        if n not in NEEDS:
            t.problems.append(f"unknown need {n!r} (known: {', '.join(NEEDS)})")
    if "exit" in d:
        try:
            t.exit = int(d["exit"])
        except ValueError:
            t.problems.append(f"bad exit directive {d['exit']!r}")
    # `-- stack: KB`: the PROGRAM runs with a stack of that many kibibytes (asked for by thread
    # `front-tail`, 22 November 2026, for the rule "a self tail call is a loop": its rounds must
    # run in 256 kB). A compiled program is told through GODEL_STACK_KB, which its runtime reads
    # once at start; a limit of the process (RLIMIT_STACK) would not bound it, because both
    # runtimes map a stack of their own and switch to it (thread `a64`, 14:50 UTC). The
    # interpreter runs the program on the process's own stack and gets the limit as well.
    if "stack" in d:
        try:
            t.stack = int(d["stack"])
            if t.stack < 64:
                raise ValueError
        except ValueError:
            t.stack = 0
            t.problems.append(f"bad stack directive {d['stack']!r} (kibibytes, at least 64)")
    # `-- within: SECONDS`: the test's own time limit, where it must be SHORTER than the runner's
    # (60 s a test): a program that must be refused "within N seconds" (the coordinator, 22
    # November 2026, 16:45 UTC: a compiler that unfolded one program of the tour without end was
    # installed; `front` gives compile-time evaluation a step budget, and a must-refuse program
    # that is refused after ten minutes is a failure too). A test that has no result within its
    # limit gets the verdict `timeout`, which is a failure: never skipped, never tried again.
    # The limit is wall time on a loaded machine: state several times what a quiet machine needs.
    if "within" in d:
        try:
            t.within = float(d["within"])
            if not 1 <= t.within <= 3600:
                raise ValueError
        except ValueError:
            t.within = 0
            t.problems.append(f"bad within directive {d['within']!r} (seconds, from 1 to 3600)")
    if kind == "trap" or "trap" in d:
        t.trap = d.get("trap", "")
        if not t.trap:
            t.problems.append("no `-- trap: CLASS` directive")
        t.exit = TRAP_STATUS
        for n, line in enumerate(text.splitlines(), 1):
            if re.search(r"--\s*TRAP\b", line):
                t.trap_line = n
    base = os.path.splitext(path)[0]
    if os.path.exists(base + ".args"):
        t.args = open(base + ".args", encoding="utf-8").read().split("\n")
        if t.args and t.args[-1] == "":
            t.args.pop()
    if os.path.exists(base + ".stdin"):
        t.stdin = open(base + ".stdin", "rb").read()
    if os.path.exists(base + ".expected"):
        t.expected = open(base + ".expected", "rb").read()
    return t


def discover(kinds=("run", "trap", "reject"), include_libs=False, suite="conformance", with_lin=False):
    """The tests of a suite. `conformance` is tests/run, tests/trap and
    tests/reject (Gödel `.gl` sources, or the stage-0 `.gdl` files where a tree
    still has them); `corpus` is every .gdl under corpus/, with the conventions
    of tests/run (a `-- trap:` directive makes it a trap test).

    The `lin` kind (tests/lin/*.lin, textual Lin IR) is only discovered with
    `with_lin=True`: running a `.lin` file needs the stage-0 Lin interpreter, which
    the v0.1.0 `godel` CLI does not have (`godel run FILE.lin` parses it as Gödel
    source, and every one of the 1532 files fails with `error[parse]`)."""
    if with_lin and "lin" not in kinds:
        kinds = tuple(kinds) + ("lin",)
    found = []
    if suite == "corpus":
        for d, dirs, files in sorted(os.walk(os.path.join(ROOT, "corpus"))):
            dirs.sort()
            for f in sorted(files):
                if f.endswith(".gdl"):
                    found.append((os.path.join(d, f), "run"))
    else:
        for kind in kinds:
            d = os.path.join(TESTS, kind)
            ext = ".lin" if kind == "lin" else ".gl"
            if not os.path.isdir(d):
                continue
            names = sorted(os.listdir(d))
            if kind != "lin" and not any(f.endswith(ext) for f in names):
                ext = ".gdl"  # a tree from before the `.gdl` -> `.gl` rename
            for f in names:
                if f.endswith(ext):
                    found.append((os.path.join(d, f), kind))
    tests = []
    for path, kind in found:
        try:
            t = load(path, kind)
        except (OSError, UnicodeDecodeError) as e:
            t = Test(name=os.path.splitext(os.path.basename(path))[0], kind=kind,
                     path=os.path.relpath(path, ROOT), problems=[f"unreadable: {e}"])
        if t.trap and t.kind == "run":
            t.kind = "trap"
        if suite == "corpus":
            t.name = os.path.splitext(t.path)[0]
            if not t.tier:
                t.tier = "untiered"
        if t.lib and not include_libs:
            continue
        tests.append(t)
    return tests


def tier_key(tier):
    order = TIERS + ["reject", "lin"]
    return (order.index(tier) if tier in order else len(order), tier)


# ---------------------------------------------------------------------------
# Disk space and scratch directories
# ---------------------------------------------------------------------------
# On 22 November 2026 at 10:08 UTC the root disk, which holds /tmp, was full, and
# a gate reported a refused driver and failed proofs that were nothing but "No
# space left on device". Since then (the coordinator's decision): everything a
# run writes goes under SCRATCH, on the large disk; a run looks at the free
# space first and stops, saying so, when it is short; and a directory made for
# one run is removed when the run ends, also when it is killed.

SCRATCH = os.environ.get("GODEL_SCRATCH", "/tmp/godel-scratch/tests")
MIN_FREE_MB = int(os.environ.get("GODEL_MIN_FREE_MB", "3000"))


def require_space():
    """Stop with "disk full: N MB free on PATH" (exit status 3) when `/`, which
    holds /tmp and the installed binaries, or the scratch disk has less than
    MIN_FREE_MB free. A full disk must never be reported as a failed test."""
    import shutil
    try:
        os.makedirs(SCRATCH, exist_ok=True)
    except OSError as e:
        print(f"disk full: cannot make {SCRATCH}: {e}")
        sys.exit(3)
    for path in ("/", SCRATCH):
        free = shutil.disk_usage(path).free // (1024 * 1024)
        if free < MIN_FREE_MB:
            print(f"disk full: {free} MB free on {path}")
            sys.exit(3)


def scratch_dir(prefix):
    """A directory for one run, under SCRATCH, removed when the process ends:
    normally, by an exception, or by SIGTERM, SIGHUP or SIGINT."""
    import atexit
    import shutil
    import signal
    import tempfile
    os.makedirs(SCRATCH, exist_ok=True)
    d = tempfile.mkdtemp(prefix=prefix, dir=SCRATCH)
    atexit.register(shutil.rmtree, d, True)

    def leave(signum, frame):
        sys.exit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, leave)
        except (ValueError, OSError):
            pass        # not the main thread: the caller's `finally` and atexit still run
    return d


# ---------------------------------------------------------------------------
# Which driver, built from which tree
# ---------------------------------------------------------------------------
# A number must name its sources (the first advisor's point 4, 22 November
# 2026). tools/install_driver.sh records, for every driver it installs, the git
# tree of the working tree it built from (`git write-tree` on a temporary
# index: no commit, no ref, the real index and the files untouched), in
# /tmp/godel-installed/godel.stamp and, by the binary's hash, in
# /tmp/godel-installed/stamps/. Every gate prints `driver_line(GODEL)`.

def driver_info(godel):
    """{"sha256", "tree", "head", "installed", "sources"} of a driver; `tree`
    and the rest are None when it is not one tools/install_driver.sh installed."""
    import hashlib
    info = {"path": godel, "sha256": None, "tree": None, "head": None, "installed": None, "sources": None}
    try:
        h = hashlib.sha256()
        with open(godel, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        info["sha256"] = h.hexdigest()
    except OSError:
        return info
    dest = "/tmp/godel-installed"
    for stamp in (os.path.join(dest, "stamps", info["sha256"][:16] + ".stamp"), os.path.join(dest, "godel.stamp")):
        try:
            lines = open(stamp, encoding="utf-8", errors="replace").read().splitlines()
        except OSError:
            continue
        fields = dict(l.split(": ", 1) for l in lines if ": " in l and not l.startswith(" "))
        if fields.get("sha256") != info["sha256"]:
            continue
        info["installed"] = fields.get("installed")
        info["sources"] = (fields.get("sources") or "").split(" ")[0] or None
        tree = (fields.get("tree") or "").split(" ")[0]
        info["tree"] = tree if len(tree) == 40 and all(c in "0123456789abcdef" for c in tree) else None
        head = (fields.get("head") or "").split(" ")[0]
        info["head"] = head or None
        break
    return info


def driver_line(godel):
    """One line for a gate's output: the driver's hash and the tree it was built from."""
    i = driver_info(godel)
    if not i["sha256"]:
        return f"driver: {godel}: cannot be read"
    if i["installed"]:
        return (f"driver: sha256 {i['sha256'][:16]}, tree {i['tree'] or 'not recorded (installed before the stamp had it)'},"
                f" installed {i['installed']}")
    return f"driver: sha256 {i['sha256'][:16]}, not installed by tools/install_driver.sh, so no tree is on record ({godel})"


def generator_line():
    """One line for a gate's output: the obligation generator in use (GODEL_VC,
    or the installed one) and the tree it was built from, from the installer's
    log (thread `vcgen`: `HASH16 TIME (gated) tree SHA head SHA`, since 22
    November 2026, 11:00 UTC)."""
    import hashlib
    path = os.environ.get("GODEL_VC") or "/tmp/godel-vc-installed/godel-vc"
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()[:16]
    except OSError:
        return f"generator: {path}: cannot be read"
    tree = when = None
    try:
        for line in open("/tmp/godel-vc-installed/log", encoding="utf-8", errors="replace"):
            parts = line.split()
            if parts and parts[0] == digest:
                when = parts[1] if len(parts) > 1 else None
                tree = parts[parts.index("tree") + 1] if "tree" in parts[:-1] else None
    except OSError:
        pass
    if when:
        return f"generator: godel-vc {digest}, tree {tree or 'not recorded (installed before the log had it)'}, installed {when}"
    return f"generator: godel-vc {digest}, not in the installer's log, so no tree is on record ({path})"
