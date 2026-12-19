#!/usr/bin/env python3
"""One case per item of notes/httpd-production.md that a client can decide.

    python3 demos/httpd/probe.py [--godel EXE | --exe SERVER] [--out DIR] [--json FILE] [-v]

Each case names the item of the checklist it is the evidence for, sends bytes to the server (the a64 build
with every run-time check, in `serve` mode unless the case says otherwise), and compares what comes back with
what the checklist asks for: the status of the first response, whether the connection is closed or kept, and
for some a property of the body or of the time taken. It prints one line per case:

    ITEM  meets | NOT   the case                          asked: ..   seen: ..

and a count per section. "NOT" is not a failure of this script: the checklist says what the server does not
do yet, and this is how that is known and how it will be known when it changes. Exit status 0 when every case
ran (whatever it found), 2 when the server could not be built or started, 3 when it died during the run
(a trap: its position is printed).

The protocol items that the specification decides are tested in depth by demos/httpd/client.py against a
model; this script has one request for each of them and is the only test of the items the model does not
have (time, limits, the connection limit, a peer that does not read, signals).

What is asked of a protocol case is what the DESIGNED specification says (notes/http-proto.md): before the
cases run, each case that names the parser's verdict (`model=`: 200 for a request, or the status of the
refusal) is checked against tools/http_model/model.py with every item switched on, and a case that disagrees
with the model stops the script with status 4. So a case cannot ask for something the specification does
not say.
"""
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "http_model"))
import model  # noqa: E402
SCRATCH = os.environ.get("HTTPD_SCRATCH") or os.path.join(tempfile.gettempdir(), "httpd-scratch")
H = b"Host: h\r\n"
OPEN = "<kept open>"
# The cases about time (C2) start a server of their own with short limits: the default limit for a request head is
# 10 s and this probe waits 3 s, so against the default server those rows said NOT of something the server does
# (the coordinator, 23 November 2026, 09:30 UTC; thread http-loop's run of 09:26). The arguments after `serve PORT`
# are MAX (0: the default) and then the limits in the order of `Http.Limits`: head_ms, body_ms, idle_ms.
TIMED_LIMITS = (0, 1000, 1500, 2500)
EXE = {"path": ""}  # the server's executable, set by `main` before the cases run


class Server:
    def __init__(self, exe, mode="serve", limits=()):
        self.exe = exe
        self.proc = subprocess.Popen([exe, mode, "0"] + [str(x) for x in limits], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        line = self.proc.stdout.readline().decode()
        m = re.match(r"listening on 127\.0\.0\.1:(\d+)", line)
        if not m:
            raise SystemExit(f"the server did not say where it listens: {line!r}")
        self.port = int(m.group(1))

    def alive(self):
        return self.proc.poll() is None

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.wait()
        return self.proc.returncode, self.proc.stderr.read().decode(errors="replace")


def talk(port, data, wait=0.4, shut=True, pieces=None):
    """Send, optionally close the sending side, read until the peer closes or `wait` seconds pass without a
    byte. Returns (bytes, how it ended): "closed", OPEN, or the name of the error."""
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    out = b""
    end = "closed"
    try:
        for part in (pieces or [data]):
            s.sendall(part)
        if shut:
            s.shutdown(socket.SHUT_WR)
    except OSError as e:
        end = "send failed (" + type(e).__name__ + ")"     # the server stopped reading: what it sent may still be there
    try:
        s.settimeout(wait)
        while True:
            d = s.recv(65536)
            if not d:
                break
            out += d
    except socket.timeout:
        end = OPEN
    except OSError as e:
        end = ("reset" if isinstance(e, ConnectionResetError) else type(e).__name__) + (" after a failed send" if end != "closed" else "")
    s.close()
    return out, end


def status(resp):
    m = re.match(rb"HTTP/1\.1 (\d{3}) ", resp)
    return int(m.group(1)) if m else None


def body(resp):
    return resp.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in resp else b""


def seen(resp, end):
    st = status(resp)
    return (str(st) if st is not None else ("nothing" if not resp else repr(resp[:20]))) + ", " + end


MODEL = []      # (item, what, the bytes, what the designed specification says of them: 200, or the status of the refusal)


# Each case: (item, what, asked (text), function(port) -> (meets: bool, seen: text)).
def simple(item, what, data, asked, want, model=None, **kw):
    def run(port):
        resp, end = talk(port, data, **kw)
        return want(resp, end), seen(resp, end)
    if model is not None:
        MODEL.append((item, what, data, model))
    return (item, what, asked, run)


def check_model():
    """The cases against the designed specification. Returns (cases checked, the ones that disagree)."""
    saved = set(model.ITEMS)
    model.set_items("all")
    wrong = []
    for item, what, data, want in MODEL:
        r = model.read(data)
        got = 200 if r["verdict"] == "ACCEPT" else r.get("status") if r["verdict"] == "REJECT" else "incomplete"
        if got != want:
            wrong.append(f"{item} {what}: the case asks {want}, the model says {got}" + (f" ({r.get('why')})" if r["verdict"] == "REJECT" else ""))
    model.ITEMS.clear()
    model.ITEMS.update(saved)
    return len(MODEL), wrong


def st_is(*codes):
    return lambda resp, end: status(resp) in codes


def st_closed(*codes):
    return lambda resp, end: status(resp) in codes and end == "closed"


def cases():
    c = []
    G = b"GET / HTTP/1.1\r\n"
    c.append(simple("B1", "a plain GET", G + H + b"\r\n", "200", st_is(200), model=200))
    c.append(simple("B1", "tabs in the request line", b"GET\t/\tHTTP/1.1\r\n" + H + b"\r\n", "400, closed", st_closed(400), model=400))
    c.append(simple("B1", "a method in lower case is another method", b"get / HTTP/1.1\r\n" + H + b"\r\n", "405 or 501", st_is(405, 501), model=200))
    c.append(simple("B2", "absolute-form target", b"GET http://h/ HTTP/1.1\r\n" + H + b"\r\n", "200 (served as /)", st_is(200), model=200))
    c.append(simple("B2", "OPTIONS *", b"OPTIONS * HTTP/1.1\r\n" + H + b"\r\n", "200 or 204", st_is(200, 204), model=200))
    c.append(simple("B2", "* with another method than OPTIONS", b"GET * HTTP/1.1\r\n" + H + b"\r\n", "400, closed", st_closed(400), model=400))
    c.append(simple("B2", "CONNECT is not served", b"CONNECT h:80 HTTP/1.1\r\nHost: h:80\r\n\r\n", "501, closed", st_closed(501), model=501))
    c.append(simple("B2", "absolute-form with userinfo", b"GET http://u@h/ HTTP/1.1\r\n" + H + b"\r\n", "400, closed", st_closed(400), model=400))
    c.append(simple("B2", "a fragment in the target", b"GET /a#f HTTP/1.1\r\n" + H + b"\r\n", "400, closed", st_closed(400), model=400))
    c.append(simple("B3", "a path that climbs out with ..", b"GET /a/../../etc/passwd HTTP/1.1\r\n" + H + b"\r\n",
                    "400, never the file", lambda r, e: status(r) == 400 and b"root:" not in r, model=400))
    c.append(simple("B3", "an encoded dot segment", b"GET /%2e%2e/etc/passwd HTTP/1.1\r\n" + H + b"\r\n", "400, closed", st_closed(400), model=400))
    c.append(simple("B3", "an empty segment is not a dot segment", b"GET /a//b HTTP/1.1\r\n" + H + b"\r\n", "404 (reaches the handler)", st_is(404), model=200))
    c.append(simple("B4", "HTTP/1.0", b"GET / HTTP/1.0\r\n\r\n", "200, closed", st_closed(200), model=200))
    c.append(simple("B4", "HTTP/2.0 on the request line", b"GET / HTTP/2.0\r\n" + H + b"\r\n", "505", st_is(505), model=505))
    c.append(simple("B5", "HTTP/1.1 without Host", b"GET / HTTP/1.1\r\n\r\n", "400", st_is(400), model=400))
    c.append(simple("B5", "two Host lines", G + H + H + b"\r\n", "400", st_is(400), model=400))
    c.append(simple("B5", "a Host of two words", G + b"Host: a b\r\n\r\n", "400, closed", st_closed(400), model=400))
    c.append(simple("B6", "a space before the colon", b"GET / HTTP/1.1\r\nHost : h\r\n\r\n", "400, closed", st_closed(400), model=400))
    c.append(simple("B6", "a folded header line", G + H + b"X: a\r\n b\r\n\r\n", "400, closed", st_closed(400), model=400))
    c.append(simple("B6", "bare LF as line end", b"GET / HTTP/1.1\nHost: h\n\n", "400, closed", st_closed(400), model=400))
    c.append(simple("B6", "NUL in a header value", G + H + b"X: a\x00b\r\n\r\n", "400, closed", st_closed(400), model=400))
    P = b"POST /echo HTTP/1.1\r\n" + H
    c.append(simple("B7", "two equal Content-Length lines", P + b"Content-Length: 3\r\nContent-Length: 3\r\n\r\nabc", "200", st_is(200), model=200))
    c.append(simple("B7", "two different Content-Length lines", P + b"Content-Length: 3\r\nContent-Length: 4\r\n\r\nabcd", "400, closed", st_closed(400),
                    model=400))
    c.append(simple("B7", "Content-Length: +3", P + b"Content-Length: +3\r\n\r\nabc", "400, closed", st_closed(400), model=400))
    c.append(simple("B8", "Content-Length with Transfer-Encoding", P + b"Content-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
                    "400, closed", st_closed(400), model=400))
    c.append(simple("B8", "a coding the server does not have", P + b"Transfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n", "501", st_is(501), model=501))
    c.append(simple("B8", "chunked is not the final coding", P + b"Transfer-Encoding: gzip\r\n\r\n", "400, closed", st_closed(400), model=400))
    c.append(simple("B8", "chunked in an HTTP/1.0 request", b"POST /echo HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n",
                    "400, closed", st_closed(400), model=400))
    T = P + b"Transfer-Encoding: chunked\r\n\r\n"
    c.append(simple("B9", "a chunked body is handed over decoded", T + b"3\r\nabc\r\n0\r\n\r\n",
                    "200 with body abc", lambda r, e: status(r) == 200 and body(r) == b"abc", model=200))
    c.append(simple("B9", "a chunk extension is ignored", T + b"3;x=y\r\nabc\r\n0\r\n\r\n", "200", st_is(200), model=200))
    c.append(simple("B9", "whitespace before a chunk extension", T + b"3 ;x=\"y z\"\r\nabc\r\n0\r\n\r\n", "200", st_is(200), model=200))
    c.append(simple("B9", "a bare LF inside a chunk extension", T + b"3;x\nabc\r\n0\r\n\r\n", "400, closed", st_closed(400), model=400))
    c.append(simple("B9", "a trailer field is read and dropped", T + b"3\r\nabc\r\n0\r\nX: y\r\n\r\n", "200", st_is(200), model=200))
    c.append(simple("B9", "a chunk size above the limit of one chunk", T + b"10000000\r\n", "413, closed", st_closed(413), model=413))
    c.append(simple("B9", "a chunk size with 6,000 leading zeros", T + b"0" * 6000 + b"3\r\nabc\r\n0\r\n\r\n", "413, closed", st_closed(413)))
    c.append(simple("B9", "a chunk extension of 6,000 bytes", T + b"3;x=" + b"y" * 6000 + b"\r\nabc\r\n0\r\n\r\n", "413, closed", st_closed(413)))
    c.append(simple("B9", "a trailer section of 6,000 bytes", T + b"3\r\nabc\r\n0\r\nX: " + b"y" * 6000 + b"\r\n\r\n", "413, closed", st_closed(413)))
    c.append(simple("B9", "a chunked body of 6,000 bytes in chunks of ten", T + b"a\r\n0123456789\r\n" * 600 + b"0\r\n\r\n", "413, closed",
                    st_closed(413)))
    two = b"GET / HTTP/1.1\r\n" + H + b"\r\nGET /static HTTP/1.1\r\n" + H + b"\r\n"
    c.append(simple("B10", "the bytes after a request are the next request", P + b"Content-Length: 3\r\n\r\nabc" + two,
                    "three responses", lambda r, e: len(re.findall(rb"HTTP/1\.1 200 ", r)) == 3))
    c.append(simple("B11", "Connection: close", b"GET / HTTP/1.1\r\n" + H + b"Connection: close\r\n\r\n", "200, closed, and says so",
                    lambda r, e: status(r) == 200 and e == "closed" and b"Connection: close" in r, shut=False))
    c.append(simple("B11", "close as a member of a list", G + H + b"Connection: keep-alive, close\r\n\r\n", "200, closed",
                    st_closed(200), shut=False, model=200))
    c.append(simple("B11", "close as the first member", G + H + b"Connection: close , x\r\n\r\n", "200, closed", st_closed(200), shut=False, model=200))
    c.append(simple("B11", "a member that only begins with close", G + H + b"Connection: closed\r\n\r\n", "200, kept open",
                    lambda r, e: status(r) == 200 and e == OPEN, shut=False, model=200))
    c.append(simple("B11", "HTTP/1.1 stays open by default", b"GET / HTTP/1.1\r\n" + H + b"\r\n", "200, kept open",
                    lambda r, e: status(r) == 200 and e == OPEN, shut=False))
    c.append(simple("B12", "100 pipelined requests in one write", (b"GET / HTTP/1.1\r\n" + H + b"\r\n") * 100, "100 responses",
                    lambda r, e: len(re.findall(rb"HTTP/1\.1 200 ", r)) == 100))
    c.append(simple("B13", "HEAD", b"HEAD / HTTP/1.1\r\n" + H + b"\r\n", "200, Content-Length of the GET, no body",
                    lambda r, e: status(r) == 200 and body(r) == b"" and b"Content-Length: 17" in r))
    c.append(simple("B14", "Expect: 100-continue, body withheld", P + b"Content-Length: 3\r\nExpect: 100-continue\r\n\r\n", "100 Continue",
                    lambda r, e: r.startswith(b"HTTP/1.1 100"), shut=False, wait=0.6))
    c.append(simple("B15", "the response has a Date", b"GET / HTTP/1.1\r\n" + H + b"\r\n", "a Date header", lambda r, e: b"\r\nDate: " in r))
    c.append(simple("B16", "a body larger than the limit", P + b"Content-Length: 5000\r\n\r\n" + b"b" * 5000, "413, closed", st_closed(413)))
    c.append(simple("B16", "a Content-Length of ten digits", P + b"Content-Length: 1000000000\r\n\r\n", "413, closed", st_closed(413), model=413))
    c.append(simple("B16", "a request line larger than the buffer", b"GET /" + b"a" * 9000 + b" HTTP/1.1\r\n" + H + b"\r\n", "414", st_is(414)))
    c.append(simple("B16", "a head larger than the limit", b"GET / HTTP/1.1\r\n" + H + b"X: " + b"a" * 5000 + b"\r\n\r\n", "431",
                    st_is(431)))
    c.append(simple("B16", "the error answer reaches a client that is still sending 70 kB",
                    b"GET / HTTP/1.1\r\n" + H + b"X: " + b"a" * 70000 + b"\r\n\r\n", "431, then closed without a reset", st_closed(431)))
    c.append(simple("A5", "a response body larger than the send buffer", P + b"Content-Length: 4020\r\n\r\n" + b"b" * 4020,
                    "200 with the 4020 bytes", lambda r, e: status(r) == 200 and len(body(r)) == 4020))
    c.append(simple("B17", "an empty line before the request", b"\r\n" + G + H + b"\r\n", "200", st_is(200), model=200))
    c.append(simple("B17", "two empty lines before the request", b"\r\n\r\n" + G + H + b"\r\n", "400, closed", st_closed(400), model=400))
    c.append(simple("D1", "a request sent one byte at a time", b"", "200", st_is(200),
                    pieces=[bytes([b]) for b in b"GET / HTTP/1.1\r\n" + H + b"\r\n"]))

    def deadline(what, first):
        def run(_port):
            head_s = TIMED_LIMITS[1] / 1000.0
            said = f"head_ms {TIMED_LIMITS[1]}"
            own = Server(EXE["path"], limits=TIMED_LIMITS)
            try:
                s = socket.create_connection(("127.0.0.1", own.port), timeout=5)
                if first:
                    s.sendall(first)
                s.settimeout(3.0)
                t = time.time()
                try:
                    d = s.recv(4096)
                    took = time.time() - t
                    s.close()
                    saw = f"{'closed' if not d else str(status(d))} after {took:.2f} s ({said})"
                    # At the limit, not before it: a server that closed at once would not have waited for the head.
                    return 0.8 * head_s <= took <= head_s + 1.0, saw
                except socket.timeout:
                    s.close()
                    return False, f"still open after 3 s ({said})"
            finally:
                own.stop()
        return ("C2", what, "closed (or 408) at its limit", run)
    c.append(deadline("half a request, then silence", b"GET / HTTP/1.1\r\nHost"))
    c.append(deadline("a connection that sends nothing", b""))

    def slots(port):
        idle = [socket.create_connection(("127.0.0.1", port), timeout=5) for _ in range(64)]
        time.sleep(0.2)
        t = time.time()
        resp, end = talk(port, b"GET / HTTP/1.1\r\n" + H + b"\r\n", wait=3.0)
        took = time.time() - t
        for s in idle:
            s.close()
        time.sleep(0.2)
        return status(resp) in (200, 503), f"{seen(resp, end)} after {took:.1f} s"
    c.append(("C3", "a 65th client while 64 connections sit idle", "an answer (200, or 503) within 3 s", slots))

    def silent_reader(port):
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        s.connect(("127.0.0.1", port))
        s.settimeout(1.0)
        n = 0
        try:
            for _ in range(6000):
                s.sendall(b"GET /static HTTP/1.1\r\n" + H + b"\r\n")
                n += 1
        except OSError:
            pass
        t = time.time()
        resp, end = talk(port, b"GET / HTTP/1.1\r\n" + H + b"\r\n", wait=3.0)
        took = time.time() - t
        s.close()
        time.sleep(0.3)
        return status(resp) == 200, f"{seen(resp, end)} after {took:.1f} s ({n} requests sent by the silent one)"
    c.append(("C4", "another client while one peer sends requests and reads nothing", "200 within 3 s", silent_reader))

    def after_reset(port):
        s = socket.create_connection(("127.0.0.1", port), timeout=5)
        s.sendall(b"GET /static HTTP/1.1\r\n" + H + b"\r\n")
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
        s.close()                                     # a reset, with the response unread
        time.sleep(0.1)
        resp, end = talk(port, b"GET / HTTP/1.1\r\n" + H + b"\r\n")
        return status(resp) == 200, seen(resp, end)
    c.append(("D6", "a healthy request after another connection was reset", "200", after_reset))
    return c


def sigterm_case(exe):
    """D8, on a server of its own: a request half sent, then SIGTERM, then the rest of the request."""
    srv = Server(exe)
    s = socket.create_connection(("127.0.0.1", srv.port), timeout=5)
    s.sendall(b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 10\r\n\r\nabc")
    time.sleep(0.1)
    srv.proc.send_signal(signal.SIGTERM)
    time.sleep(0.1)
    got = b""
    try:
        s.sendall(b"defghij")
        s.settimeout(2.0)
        got = s.recv(4096)
    except OSError:
        pass
    s.close()
    try:
        code = srv.proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        srv.proc.kill()
        code = "did not end in 5 s"
    return status(got) == 200 and code == 0, f"the client reads {seen(got, 'closed') if got else 'nothing'}; the process ends with status {code}"


def main():
    a = sys.argv[1:]
    if "-h" in a or "--help" in a:
        print(__doc__)
        return

    def opt(name, default):
        return a[a.index(name) + 1] if name in a else default

    the_cases = cases()
    checked, wrong = check_model()
    if wrong:
        print("cases that ask for something the designed specification (tools/http_model, every item) does not say:\n  " + "\n  ".join(wrong))
        sys.exit(4)
    if "--model" in a:
        print(f"{checked} cases name the parser's verdict; the designed specification gives each of them")
        return
    out = opt("--out", os.path.join(SCRATCH, "probe"))
    os.makedirs(out, exist_ok=True)
    exe = opt("--exe", "")
    godel = opt("--godel", os.environ.get("GODEL_BIN") or os.path.join(ROOT, "bin/godel"))
    if not exe:
        exe = os.path.join(out, "httpd_every_check")
        r = subprocess.run([godel, "build", os.path.join(ROOT, "demos/httpd/httpd.gl"), "-o", exe],
                           cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0 or not os.path.exists(exe):
            print("the server did not build:\n" + r.stdout[-800:])
            sys.exit(2)
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    print(f"probe of the items of notes/httpd-production.md   {stamp}")
    print(f"{checked} of the cases name the parser's verdict; the designed specification (tools/http_model, every item) gives each of them")
    print(f"server {exe}" + ("" if opt("--exe", "") else f" (driver {godel}, a64, every check)"))
    EXE["path"] = exe
    srv = Server(exe)
    rows = []
    for item, what, asked, run in the_cases:
        if not srv.alive():
            break
        try:
            ok, saw = run(srv.port)
        except OSError as e:
            ok, saw = False, "the probe could not connect or send: " + type(e).__name__
        rows.append({"item": item, "case": what, "asked": asked, "seen": saw, "meets": bool(ok)})
    code, err = srv.stop()
    trap = re.search(r"trap: (.*)", err)
    ok, saw = sigterm_case(exe)
    rows.append({"item": "D8", "case": "SIGTERM with a request in flight", "asked": "the request is answered, then status 0", "seen": saw,
                 "meets": bool(ok)})
    for r in rows:
        print(f"{r['item']:4} {'meets' if r['meets'] else 'NOT  '}  {r['case']:62} asked: {r['asked']:34} seen: {r['seen']}")
    by = {}
    for r in rows:
        k = by.setdefault(r["item"][0], [0, 0])
        k[1] += 1
        k[0] += r["meets"]
    names = {"A": "interface", "B": "protocol", "C": "limits and time", "D": "system interface"}
    print("; ".join(f"{names.get(k, k)} {v[0]} of {v[1]}" for k, v in sorted(by.items())) + f"; all {sum(r['meets'] for r in rows)} of {len(rows)}")
    if trap:
        print("THE SERVER TRAPPED: " + trap.group(1))
    doc = {"updated": stamp, "server": exe, "cases": len(rows), "meeting": sum(r["meets"] for r in rows), "by section": by, "rows": rows,
           "checked against the model": checked,
           "trap": trap.group(1) if trap else None, "command": "python3 demos/httpd/probe.py"}
    path = opt("--json", os.path.join(HERE, "results", "probe.json"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(path + ".tmp", path)
    print(f"record: {os.path.relpath(path, ROOT)}")
    sys.exit(3 if trap else 0)


if __name__ == "__main__":
    main()
