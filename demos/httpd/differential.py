#!/usr/bin/env python3
"""The specification against a parser nobody here wrote (row T18 of notes/target.md).

    uv run --with h11==0.16.0 python demos/httpd/differential.py [--seed N] [--cases N] [--examples K]
                                                                  [--items LIST] [--json FILE] [--gate] [-v]

`Http.Spec`, in its Python transcription (tools/http_model/model.py), and `h11` (the HTTP/1.1 parser of the
Python ecosystem, written against RFC 7230) each read the same bytes: requests built from a grammar of valid
and nearly valid parts, then mutated (a byte changed, inserted, removed; a line doubled, dropped, ended by a
bare LF; the input cut short). For each input both answer one of

    ACCEPT       the bytes begin with a request: how many bytes it has, method, target, version, the body
                 with its transfer coding removed, whether the connection is to be closed after it;
    REJECT       they do not, and no continuation does: with the test that failed;
    INCOMPLETE   not yet.

Every input on which the two differ is a DISAGREEMENT and gets a key: (what the model said, what h11 said,
which parts of two ACCEPTs differ). When one side waits and the other has decided, the waiting side is given
the bytes it may be waiting for (the end of a line, of the head, of the body) and the key is of what it says
then: `ACCEPT+` and `REJECT+` are verdicts reached that way. Each key must match one line of `RULES`, which
puts it in a class and says why:

    SPEC     the specification is wrong, or lacks something the RFC requires: fixed by the named item of
             notes/http-proto.md. Allowed only while the model does not have that item (`model.ITEMS`).
    CHOICE   a stated choice: the specification refuses on purpose what the RFC lets a server refuse.
    H11      h11 is lenient, or wrong, where the specification follows the RFC.
    TIMING   both refuse; one of them before the other has seen the end of the line or of the head.

A key no rule matches is UNEXPLAINED, and with `--gate` the exit status is 1 when there is one (0 otherwise;
2 when h11 cannot be imported). The run is a function of `--seed` and `--cases` (defaults 1, 20000: about
3 s). The record goes to demos/httpd/results/differential.json.

What this is not: a test of the server (demos/httpd/client.py tests the server against the same model), or a
proof that the specification is HTTP. It is the only place where the specification meets a reading of the
RFC that its authors did not write. One limit: a refusal is keyed by the first test that failed, so a second
difference behind it is seen only on another input, where it occurs alone.
"""
import fnmatch
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "http_model"))
import model  # noqa: E402

try:
    import h11
except ImportError:                                   # run ourselves again where h11 is
    if os.environ.get("DIFFERENTIAL_REEXEC") or not any(os.access(os.path.join(d, "uv"), os.X_OK) for d in os.environ.get("PATH", "").split(":")):
        print("h11 is not installed: uv run --with h11==0.16.0 python demos/httpd/differential.py")
        sys.exit(2)
    os.environ["DIFFERENTIAL_REEXEC"] = "1"
    os.execvp("uv", ["uv", "run", "--quiet", "--with", "h11==0.16.0", "python", os.path.abspath(__file__)] + sys.argv[1:])

ACCEPT, REJECT, INCOMPLETE = "ACCEPT", "REJECT", "INCOMPLETE"
IN_GATE = False       # true once tests/gate_httpd.py runs this script with --gate


# ------------------------------------------------------------------------------------------- the two readers
def read_h11(raw):
    if not raw:
        return {"verdict": INCOMPLETE}                # to h11 an empty block is the end of the stream
    c = h11.Connection(h11.SERVER, max_incomplete_event_size=1 << 20)
    c.receive_data(raw)
    try:
        req = c.next_event()
        if not isinstance(req, h11.Request):
            return {"verdict": INCOMPLETE}
        body = b""
        while True:
            e = c.next_event()
            if isinstance(e, h11.Data):
                body += bytes(e.data)
            elif isinstance(e, h11.EndOfMessage):
                break
            else:
                return {"verdict": INCOMPLETE}
        rest = c.trailing_data[0]
        return {"verdict": ACCEPT, "used": len(raw) - len(rest), "method": bytes(req.method), "target": bytes(req.target),
                "version": bytes(req.http_version), "body": body, "close": not c._cstate.keep_alive}
        # (`their_state` is MUST_CLOSE for a request that closes, except with an Upgrade header, where it is
        # MIGHT_SWITCH_PROTOCOL whatever Connection says: the flag behind it is asked directly.)
    except h11.RemoteProtocolError as x:
        why = str(x.args[0])
        for cut in (": bytearray(", ": b'", " (expected", " (received"):
            if cut in why:
                why = why[:why.index(cut)]
        return {"verdict": REJECT, "why": why, "hint": x.error_status_hint}


def read_model(raw):
    return model.read(raw)


def key_of(r):
    return r["verdict"] + (" " + r["why"] if r["verdict"] == REJECT else "")


# What a reader that waits may be waiting for: the end of a line, of the head, of a chunked body, of a body with
# a length (up to 64 bytes: the generator's bodies are shorter).
SUFFIXES = [b"\r\n", b"\r\n\r\n", b"\n\r\n", b"0\r\n\r\n", b"\r\n0\r\n\r\n", b"\r\n\r\n0\r\n\r\n", b" HTTP/1.1\r\nHost: h\r\n\r\n",
            b"\r\nHost: h\r\n\r\n", b": h\r\n\r\n"] + [b"x" * k for k in (1, 2, 3, 5, 8, 13, 21, 34, 64)]


def settle(reader, raw):
    """What `reader`, which waits on `raw`, says when given what it may be waiting for: ACCEPT if one of SUFFIXES
    makes a request of it, else its first refusal, else INCOMPLETE."""
    first = None
    for s in SUFFIXES:
        r = reader(raw + s)
        if r["verdict"] == ACCEPT:
            return r
        if r["verdict"] == REJECT and first is None:
            first = r
    return first or {"verdict": INCOMPLETE}


FIELDS = ["used", "method", "target", "version", "body", "close"]


def compare(raw):
    """The disagreements on `raw`: a list of keys (model, h11, part), empty when the two agree. Two ACCEPTs that
    differ in several parts give one key per part."""
    m = read_model(raw)
    h = read_h11(raw)
    if m["verdict"] == ACCEPT and h["verdict"] == ACCEPT:
        return [(ACCEPT, ACCEPT, f) for f in FIELDS if m[f] != h[f]]
    if m["verdict"] == h["verdict"]:
        return []
    mk, hk = key_of(m), key_of(h)
    if m["verdict"] == INCOMPLETE:
        m2 = settle(read_model, raw)
        if m2["verdict"] != INCOMPLETE:
            mk = key_of(m2).replace(m2["verdict"], m2["verdict"] + "+", 1)
    elif h["verdict"] == INCOMPLETE:
        h2 = settle(read_h11, raw)
        if h2["verdict"] != INCOMPLETE:
            hk = key_of(h2).replace(h2["verdict"], h2["verdict"] + "+", 1)
    return [(mk, hk, "")]


# ------------------------------------------------------------------------------------------- the inputs
from gen import inputs  # noqa: E402  (tools/http_model/gen.py: a grammar of valid and nearly valid parts, then mutations)


# ------------------------------------------------------------------------------------------- the rules
# rule(class, id, the model's key, h11's key, the part, the reason, item): the first line that matches a key
# decides. A pattern is an fnmatch pattern or a tuple of them; `+` after a verdict (reached after more bytes)
# is ignored by the match. `item` is the item of notes/http-proto.md that removes a SPEC line.
RULES = []
YES = ("ACCEPT*", "INCOMPLETE")     # h11 takes it, or waits for a body longer than the bytes it was given


def rule(cls, rid, mk, hk, part, text, item=None, when=None):
    RULES.append({"class": cls, "id": rid, "model": mk, "h11": hk, "part": part, "text": text, "item": item, "when": when})


def matches(pat, key):
    return any(fnmatch.fnmatchcase(key, p) for p in ((pat,) if isinstance(pat, str) else pat))


def trailer_of(raw):
    """The trailer section of the chunked request the model reads at the front of `raw` (with every item), or
    nothing."""
    saved = set(model.ITEMS)
    model.set_items("all")
    try:
        bs = raw
        L = model.the_request(bs)
        for s in SUFFIXES:
            if L is not None:
                break
            bs = raw + s
            L = model.the_request(bs)
        if L is None or not L.chunked:
            return b""
        bs = bs[L.lead:]
        i = L.h_end + 2
        while model.size(bs, i) > 0:
            i = model.chunk_cr(bs, i) + 4 + model.size(bs, i)
        return bs[model.chunk_cr(bs, i) + 2:L.total - 2]
    finally:
        model.ITEMS.clear()
        model.ITEMS.update(saved)


def plain(k):
    """A key without the `+` of a verdict reached after more bytes."""
    v = k.split(" ", 1)[0]
    return k.replace("+", "", 1) if v.endswith("+") else k


def explain(key, raw=b""):
    mk, hk, part = plain(key[0]), plain(key[1]), key[2]
    for r in RULES:
        if matches(r["model"], mk) and matches(r["h11"], hk) and matches(r["part"], part) and (r["when"] is None or r["when"](raw)):
            if r["class"] == "SPEC" and r["item"] in model.ITEMS:
                continue                              # the item is in: this difference must be gone
            return r
    return None


rule("TIMING", "both refuse", "REJECT*", "REJECT*", "",
     "both refuse the bytes; the model at the first test that fails, h11 when it has the whole line, head or chunk")
# -- what the specification lacks (each line goes when its item is installed)
rule("SPEC", "host missing", ("ACCEPT", "INCOMPLETE"), "REJECT Missing mandatory Host: header", "",
     "RFC 9112 3.2: a 1.1 request without Host MUST be answered 400", "host")
rule("SPEC", "host twice", ("ACCEPT", "INCOMPLETE"), "REJECT Found multiple Host: headers", "",
     "RFC 9112 3.2: more than one Host line MUST be answered 400", "host")
rule("SPEC", "connection list", "ACCEPT", "ACCEPT", "close",
     "RFC 9110 7.6.1: Connection is a list; `close` as a member of it closes (`keep-alive, close`)", "connection")
rule("SPEC", "chunk extension", "REJECT chunk-size-end/ext", YES, "",
     "RFC 9112 7.1.1: a recipient MUST ignore unrecognized chunk extensions", "chunk-ext")
rule("SPEC", "trailer section", "REJECT last-chunk-end/vis", YES, "",
     "RFC 9112 7.1.2: trailer fields after the last chunk are part of the grammar", "chunk-ext")
rule("SPEC", "body not decoded", "ACCEPT", "ACCEPT", "body",
     "RFC 9112 7.1: the content of a chunked message is the chunk data; the model hands over the framing", "decoder")
# -- stated choices: refused on purpose where the RFC lets a server refuse
rule("CHOICE", "bare LF", ("REJECT */LF", "REJECT */CR+CR"), YES, "",
     "RFC 9112 2.2: a recipient MAY take a bare LF for a line end. Refused: two parsers that differ on it differ on where a message ends")
rule("CHOICE", "obsolete fold", ("REJECT name-empty/SP", "REJECT name-empty/HT", "REJECT trailer-name-empty/SP", "REJECT trailer-name-empty/HT"), YES, "",
     "RFC 9112 5.2: a server MUST reject a folded header line or replace the fold by spaces. Refused")
rule("CHOICE", "control byte in a value", ("REJECT value-end/DEL", "REJECT value-end/CTL", "REJECT trailer-value-end/DEL", "REJECT trailer-value-end/CTL"), YES, "",
     "RFC 9110 5.5: CTL bytes in a field value are invalid; a recipient MAY retain them. Refused")
rule("CHOICE", "both framings", "REJECT cl-and-te", YES, "",
     "RFC 9112 6.1, 6.3: Content-Length with Transfer-Encoding MAY be rejected and ought to be handled as an error. Refused: h11 lets Transfer-Encoding win")
rule("CHOICE", "length as a list", "REJECT cl-form/list", YES, "",
     "RFC 9110 8.6: `Content-Length: 3, 3` MAY be rejected or read as 3. Refused")
rule("CHOICE", "length above the cap", "REJECT cl-big", YES, "",
     "a Content-Length above 999,999,999 is refused (the request must fit the receive buffer); h11 takes 20 digits")
rule("CHOICE", "minor version above 1", "REJECT minor", YES, "",
     "RFC 9110 2.5: HTTP/1.2 to 1.9 SHOULD be processed as 1.1. Refused: no such version exists, and the request line is the proved text of milestone M1")
# -- h11 is lenient or wrong
rule("H11", "version not checked", "REJECT version", YES, "",
     "h11 takes any HTTP/d.d (0.9, 2.0, 3.0) as it takes 1.1; RFC 9110 15.6.6 gives 505 for a major version not supported")
rule("H11", "space after a chunk size", ("REJECT chunk-size-end/SP", "REJECT chunk-size-end/HT"), YES, "",
     "RFC 9112 7.1: whitespace after a chunk size is not in the grammar (BWS is allowed only before `;`); h11's source says it is lenient here")
rule("H11", "trailer fields validated", ("ACCEPT", "INCOMPLETE"),
     ("REJECT Only Transfer-Encoding: chunked is supported", "REJECT multiple Transfer-Encoding headers", "REJECT bad Content-Length",
      "REJECT conflicting Content-Length headers"), "",
     "h11 applies its rules for Transfer-Encoding and Content-Length to trailer fields; the specification reads a trailer section and drops it"
     " (RFC 9110 6.5.1: a recipient need not interpret a trailer field it does not merge)",
     when=lambda raw: any(n in trailer_of(raw).lower() for n in (b"transfer-encoding", b"content-length")))
rule("H11", "lengths compared as text", ("ACCEPT", "INCOMPLETE"), "REJECT conflicting Content-Length headers", "",
     "RFC 9110 8.6 speaks of the same decimal value: `0` and `000` are one length. h11 compares the digits as text and refuses")
# -- with the items in: what the designed specification refuses and h11 takes, and the reverse
rule("H11", "Host value not checked", "REJECT host-value", YES, "",
     "RFC 9112 3.2: a Host line with an invalid value MUST be answered 400 (here: bytes outside `uri-host [\":\" port]`); h11 does not look at the value")
rule("H11", "chunked in HTTP/1.0", "REJECT te-http10", YES, "",
     "RFC 9112 6.1: Transfer-Encoding in a 1.0 message MUST be treated as faulty framing; h11 reads the chunks")
rule("H11", "target of no form", ("REJECT target-form", "REJECT target-form/asterisk"), YES, "",
     "RFC 9112 3.2: a target is origin-form, absolute-form, `*` (with OPTIONS only) or authority-form (with CONNECT only); h11 takes any visible bytes")
rule("H11", "byte outside the path grammar", ("REJECT target-byte/*", "REJECT target-fragment", "REJECT target-pct/malformed"), YES, "",
     "RFC 3986 3.3, 2.1 and RFC 9112 3.2: a path is `pchar` and `/`, `%` is followed by two hex digits, and a target has no fragment; h11 takes any visible bytes")
rule("H11", "authority empty or with userinfo", ("REJECT target-authority/empty", "REJECT target-authority/userinfo", "REJECT target-authority/byte"), YES, "",
     "RFC 9110 4.2.1: an http URI with an empty host MUST be rejected; 4.2.4: userinfo SHOULD be treated as an error; h11 does not read the target")
rule("H11", "control byte in a chunk extension", ("REJECT chunk-size-end/DEL", "REJECT chunk-size-end/CTL", "REJECT chunk-size-end/NUL", "REJECT chunk-size-end/CR+*"), YES, "",
     "RFC 9112 7.1.1: a chunk extension is tokens and quoted strings, which hold no control byte; h11 takes any byte but LF")
rule("H11", "empty line before the request", ("ACCEPT", "INCOMPLETE"), "REJECT no request line received", "",
     "RFC 9112 2.2: a server SHOULD ignore at least one empty line before the request line; h11 refuses it")
rule("H11", "whitespace before a chunk extension", ("ACCEPT", "INCOMPLETE"), "REJECT illegal chunk header", "",
     "RFC 9112 7.1.1 with RFC 9110 5.6.3: bad whitespace before the `;` of a chunk extension MUST be parsed; h11 refuses `3 ;x`",
     when=lambda raw: __import__("re").search(rb"[0-9A-Fa-f][ \t]+;", raw) is not None)
rule("CHOICE", "CONNECT not served", "REJECT connect", YES, "",
     "RFC 9110 9.3.6: an origin server need not implement CONNECT. Refused with 501 and the connection closed, whatever the target")
rule("CHOICE", "scheme other than http", "REJECT target-scheme", YES, "",
     "an absolute-form target of a scheme other than http or https is refused: this is an origin server, not a proxy")
rule("CHOICE", "absolute-form without a path", "REJECT target-authority/no-path", YES, "",
     "`GET http://h HTTP/1.1` (RFC 3986 allows an empty path) is refused: the path handed to a handler begins with `/` and is a range of the buffer")
rule("CHOICE", "dot segment or reserved escape", ("REJECT target-dot", "REJECT target-pct/reserved"), YES, "",
     "a path with a `.` or `..` segment, or with `%2e`, `%2f`, `%5c`, `%00`, is refused instead of normalized (RFC 3986 6.2.2), so that a handler may use the path as received")
rule("CHOICE", "chunk above the cap", "REJECT chunk-big", YES, "",
     "a chunk size above 2^28 - 1 is refused (413); h11 takes 20 hex digits")


# ------------------------------------------------------------------------------------------- the run
def main():
    a = sys.argv[1:]
    if "-h" in a or "--help" in a:
        print(__doc__)
        return

    def opt(name, default):
        return a[a.index(name) + 1] if name in a else default

    seed = int(opt("--seed", "1"))
    n = int(opt("--cases", "20000"))
    k = int(opt("--examples", "1"))
    if "--items" in a:
        model.set_items(opt("--items", ""))
    t0 = time.time()
    cases = inputs(seed, n)
    verdicts = {}
    rows = {}
    agree = 0
    differ = 0
    unexplained_cases = set()
    for raw in cases:
        keys = compare(raw)
        mv = read_model(raw)["verdict"]
        verdicts[mv] = verdicts.get(mv, 0) + 1
        if not keys:
            agree += 1
            continue
        differ += 1
        for key in keys:
            r = explain(key, raw)
            rid = (r["class"], r["id"]) if r else ("UNEXPLAINED", " | ".join(key))
            row = rows.setdefault(rid, {"class": rid[0], "id": rid[1], "count": 0, "keys": {}, "examples": [],
                                        "text": r["text"] if r else "", "item": r["item"] if r else None})
            if rid[0] == "UNEXPLAINED":
                unexplained_cases.add(raw)
            row["count"] += 1
            row["keys"][" | ".join(key)] = row["keys"].get(" | ".join(key), 0) + 1
            if len(row["examples"]) < max(k, 3):
                row["examples"].append(repr(raw))
    took = time.time() - t0
    order = {"UNEXPLAINED": 0, "SPEC": 1, "CHOICE": 2, "H11": 3, "TIMING": 4}
    table = sorted(rows.values(), key=lambda r: (order[r["class"]], -r["count"]))
    by = {}
    for r in table:
        by[r["class"]] = by.get(r["class"], 0) + r["count"]
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    print(f"differential: the specification (tools/http_model, items: {','.join(sorted(model.ITEMS)) or 'none'}) against h11 {h11.__version__}   {stamp}")
    print(f"{n} inputs, seed {seed}, {took:.1f} s; the model: " + ", ".join(f"{v} {verdicts.get(v, 0)}" for v in (ACCEPT, REJECT, INCOMPLETE)))
    print(f"agree {agree}; differ {differ}, by cause (two ACCEPTs may differ in two parts): "
          + ", ".join(f"{c} {by.get(c, 0)}" for c in ("SPEC", "CHOICE", "H11", "TIMING", "UNEXPLAINED")))
    for r in table:
        print(f"{r['class']:11} {r['count']:5}  {r['id']:26} {r['text'][:220]}")
        if "-v" in a or r["class"] == "UNEXPLAINED":
            for kk, c in sorted(r["keys"].items(), key=lambda kv: -kv[1])[:12]:
                print(f"{'':19}{c:5}  {kk[:200]}")
        for e in r["examples"][:k]:
            print(f"{'':19}e.g.  {e[:220]}")
    # Row T18 of notes/target.md reads `cases`, `disagreements`, `spec`, `unclassified`, `items`, `in_gate`.
    doc = {"updated": stamp, "seed": seed, "cases": n, "seconds": round(took, 1), "h11": h11.__version__, "items": sorted(model.ITEMS),
           "model": verdicts, "agree": agree, "disagreements": differ, "spec": by.get("SPEC", 0), "choice": by.get("CHOICE", 0),
           "h11 lenient or wrong": by.get("H11", 0), "timing": by.get("TIMING", 0), "unclassified": by.get("UNEXPLAINED", 0),
           "by class": by, "in_gate": IN_GATE, "rows": table,
           "command": "uv run --with h11==0.16.0 python demos/httpd/differential.py --gate"}
    official = os.path.join(HERE, "results", "differential.json")
    path = opt("--json", official if set(model.ITEMS) == set(model.INSTALLED) and "--seed" not in a and "--cases" not in a else "")
    if path:                                          # the record of the row is of the installed items, default seed and size
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(doc, f, indent=1)
        os.replace(path + ".tmp", path)
        print(f"record: {os.path.relpath(path, ROOT)}")
    else:
        print("no record written (not the installed items with the default seed and size; --json FILE writes one)")
    if "--dump" in a:                                 # the inputs no rule explains, one repr per line, for a closer look
        dump_path = opt("--dump", "")
        os.makedirs(os.path.dirname(os.path.abspath(dump_path)), exist_ok=True)
        with open(dump_path, "w") as f:
            for raw in sorted(unexplained_cases):
                f.write(repr(raw) + "\n")
    if "--gate" in a and by.get("UNEXPLAINED", 0):
        sys.exit(1)


if __name__ == "__main__":
    main()
