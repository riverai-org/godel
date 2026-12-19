#!/usr/bin/env python3
"""Test a running demos/httpd server from outside, over real TCP.

    python3 demos/httpd/client.py EXE [--mode serve|seq] [--cases N] [--seed S] [--json OUT]

EXE is the server executable (`godel build demos/httpd/httpd.gl -o EXE`).
The script starts it on a port the system chooses, talks to it, and checks
three things.

1. Every connection sees exactly the bytes the library's reference says.
   The expected output of a byte stream is computed here by the Python text
   the Godel text of lib/http is compared with, step by step, by its own
   tests: the transition table of the connection (tools/http_loop_model/
   conn.py: `received`, `took`, the fill), which asks the transcription of
   the specification (tools/http_model/model.py) what a request is and the
   writer's rule (tools/http_loop_model/writer2.py) what a head is; with
   the routes of `Site.app`, written out again below, and the sizes of
   `main`. The reference connection is given the stream as a peer gives it
   that sends everything, closes its side and reads to the end.
   The `Date` line is the one thing the reference cannot know: the wire is
   computed with two filler dates, the positions where the two differ are
   the date's, and there the server's bytes must be the IMF-fixdate of a
   second in which the connection was open.
2. The process never traps. A checked build ends with status 134 and a
   line `trap: FILE:LINE:COL: MESSAGE` on standard error when an index, a
   range, or an exact arithmetic operation is out of bounds.
3. At the end the server is still running, stops on SIGTERM with status 0,
   and says `failed: none`.

The cases: the five known answers of the old example (now refused: no
`Host`) and the same with `Host`, every route with every method the site
knows and some it does not (HEAD, 204, 404, 405 with `Allow`, 501, the
handler's value that breaks a rule, the two assets), the request line at
its boundaries (each of its bytes replaced in turn), a few thousand
generated requests of which most are malformed, truncated or oversized,
pipelined ones, the same bytes cut into pieces at random, many connections
at once with their pieces interleaved, and two kinds of peer that are hard
on the sending side: one that reads the responses to many pipelined
requests a few bytes at a time through the smallest receive buffer, and one
that resets the connection without reading (after each of those a fresh
connection must be answered as specified).

More connections at once than the server has slots (64) is a state with
three allowed outcomes for each connection, and the client counts them:
the specified bytes; the library's 503 (one of the 4 slots that only
refuse took it); or a prefix of the specified bytes that ends where a
response ends (the connection was idle and gave way to a newer one). With
64 or fewer at once only the first is allowed.

The access records arrive on the server's standard error, which a thread
here reads, so that the pipe never fills and a trap's line is not lost.
"""
import email.utils
import importlib.util
import json
import os
import random
import re
import select
import socket
import struct
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "http_loop_model"))
sys.path.insert(0, os.path.join(ROOT, "tools", "http_model"))
import model  # noqa: E402
import writer2 as W2  # noqa: E402


def _load(name, path):
    """tools/http_model and tools/http_loop_model each have a `conn.py`: the loop's is loaded by its path."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


LC = _load("http_loop_conn", os.path.join(ROOT, "tools", "http_loop_model", "conn.py"))

R = 4096          # bytes of request buffer per connection (`main` of httpd.gl)
W = 4608          # bytes of response buffer per connection (the default of `Http.serve`)
B = 1024          # the handler's buffer
POOL = 64         # connections at once in `serve` mode
SPARE = 4         # slots that only refuse
EXPECT = True     # the connection answers `Expect: 100-continue` with `100 Continue`, once, when a head comes without its body


def page():
    with open(os.path.join(HERE, "site.gl")) as f:
        src = f.read()
    m = re.search(r'def Site\.page : Slice u8 :=\s*"((?:[^"\\]|\\.)*)"\.as_bytes', src)
    return m.group(1).encode().decode("unicode_escape").encode("latin-1")


PAGE = page()
assert len(PAGE) == 1024
BIG = 262144
ASSETS = bytes((i * 7 + i // 251) % 251 for i in range(BIG)) + b"a small asset, sent from the send buffer\n" * 15
assert len(ASSETS) == 262759

CT = b"Content-Type: text/plain\r\n"
GET, POST = 1 | 2, 4          # `Http.get` also takes HEAD (bits of `Http.method_bit`)
SITE = {                      # `Site.app` of site.gl: path -> (the methods of the route, the handler's value)
    b"/": (GET, lambda v: (200, CT, b"hello from godel\n", False)),
    b"/static": (GET, lambda v: (200, CT, PAGE, False)),
    b"/close": (GET, lambda v: (200, CT, b"bye\n", True)),
    b"/big": (GET, lambda v: (200, b"Content-Type: application/octet-stream\r\n", ("asset", 0, BIG), False)),
    b"/logo": (GET, lambda v: (200, CT, ("asset", BIG, 600), False)),
    b"/none": (GET, lambda v: (204, b"", None, False)),
    b"/bad": (GET, lambda v: (200, b"X-Bad: a\rb\r\n", b"never sent\n", False)),
    b"/echo": (POST, lambda v: (200, CT, v["body"], False)),
}


def site(v):
    """A chain of routes ending in `Http.not_found`: status 0 says that no route took the request, with the
    methods the path has (the library then answers 404, 405 with `Allow`, or 501)."""
    route = SITE.get(v["path"])
    if route is None:
        return 0, b"", ("asset", 0, 0), False
    if route[0] & W2.METHOD_BIT[v["kind"]]:
        return route[1](v)
    return 0, b"", ("asset", route[0], 0), False


# What the reference connection did, for the report and for the prefixes a connection that gave way may show:
# every response it wrote, as (status, bytes of the wire when the response is complete).
_one_v2, _answer = LC.one_v2, LC.answer


def _one_marked(c, v, n, env, t=0):
    r = _one_v2(c, v, n, env, t)
    env.marks.append((r[0], env.base + len(c.tx) + c.asset_len))
    return r


def _answer_marked(c, status, t, why, env):
    _answer(c, status, t, why, env)
    env.marks.append((status, env.base + len(c.tx)))


LC.one_v2, LC.answer = _one_marked, _answer_marked


def wire(stream, date):
    """What one connection of the library writes to a peer that sends `stream`, closes its side and reads to
    the end: (bytes, [(status, end of that response in the bytes)])."""
    env = LC.Env(site, LC.Limits(), r=R, w=W, b=B, assets=ASSETS, expect=EXPECT, v2=True, date=date)
    env.marks, env.base = [], 0
    c = LC.Conn(R)
    t = 1000
    LC.open_(c, t, 1)
    out, pos, eof = b"", 0, False
    for _ in range(200000):
        if c.phase == LC.SEND:
            offered = LC.out(c, env)
            out += offered
            env.base = len(out)
            act = LC.took(c, len(offered), t, env)
        elif c.phase == LC.LINGER:
            act = LC.received(c, 0, t, env)
        elif pos < len(stream):
            data = stream[pos:pos + (R - c.rlen)]
            pos += len(data)
            c.cells[c.rlen:c.rlen + len(data)] = data
            act = LC.received(c, len(data), t, env)
        elif not eof:
            eof = True
            act = LC.received(c, 0, t, env)
        else:
            break
        if act == LC.END:
            break
    else:
        raise AssertionError("the reference connection made no progress")
    return out, env.marks


FILL_A, FILL_B = b"\x01" * 29, b"\x02" * 29


def expected(stream):
    """(the wire with a filler date, the positions of its date bytes as a list of starts, the responses as
    (status, end))."""
    a, marks = wire(stream, FILL_A)
    b, _ = wire(stream, FILL_B)
    assert len(a) == len(b)
    dates, i = [], 0
    while i < len(a):
        if a[i] != b[i]:
            assert a[i:i + 29] == FILL_A and b[i:i + 29] == FILL_B, "a date is 29 bytes"
            dates.append(i)
            i += 29
        else:
            i += 1
    return a, dates, marks


REFUSED_503 = W2.head(503, b"", 0, True, FILL_A)
REFUSED_DATE = REFUSED_503.index(FILL_A)


def same(got, want, dates, t0, t1):
    """`got` is `want` with, at each date position, the date of a second between t0 - 1 and t1 + 1 (clock readings
    of this process around the connection)."""
    if len(got) != len(want):
        return False
    ok = {email.utils.formatdate(x, usegmt=True).encode() for x in range(int(t0) - 1, int(t1) + 2)}
    last = 0
    for d in dates:
        if got[last:d] != want[last:d] or got[d:d + 29] not in ok:
            return False
        last = d + 29
    return got[last:] == want[last:]


def judge(got, stream, t0, t1, crowded):
    """One of "exact", "refused", "gave way", "wrong"; and the statuses the reference expected."""
    want, dates, marks = expected(stream)
    kinds = [str(st) for st, _ in marks] or (["truncated"] if stream else [])
    if same(got, want, dates, t0, t1):
        return "exact", kinds, want
    if crowded:
        if same(got, REFUSED_503, [REFUSED_DATE], t0, t1):
            return "refused", kinds, want
        ends = {0} | {e for _, e in marks}
        if len(got) in ends and len(got) < len(want) and same(got, want[:len(got)], [d for d in dates if d < len(got)], t0, t1):
            return "gave way", kinds, want
    return "wrong", kinds, want


# ----------------------------------------------------------------- the cases

rng = random.Random(0)


def gen_routed():
    """A well-formed request to one of the routes (now and then without `Host`, which is then refused)."""
    kind = rng.choice(["root", "static", "echo", "echo-chunked", "close", "404", "405", "old", "head", "none", "query",
                       "logo", "501", "bad"])
    hs = []
    for _ in range(rng.randint(0, 2)):
        hs.append(model.rtok() + b":" + model.rows() + model.rvalue())
    if rng.random() < 0.95:
        hs.append(model.rcase(b"Host") + b": " + rng.choice([b"h", b"localhost:8080", b"example.org"]))
    body = b""
    if kind == "root":
        line = b"GET / HTTP/1.1"
    elif kind == "static":
        line = b"GET /static HTTP/1.1"
    elif kind == "close":
        line = b"GET /close HTTP/1.1"
    elif kind == "404":
        line = rng.choice([b"GET /nope HTTP/1.1", b"POST /nope HTTP/1.1", b"GET /static/ HTTP/1.1"])
    elif kind == "405":
        line = rng.choice([b"PUT / HTTP/1.1", b"DELETE /static HTTP/1.1", b"GET /echo HTTP/1.1", b"POST / HTTP/1.1"])
    elif kind == "old":
        line = b"GET / HTTP/1.0"
    elif kind == "head":
        line = rng.choice([b"HEAD / HTTP/1.1", b"HEAD /static HTTP/1.1", b"HEAD /logo HTTP/1.1", b"HEAD /nope HTTP/1.1"])
    elif kind == "none":
        line = b"GET /none HTTP/1.1"
    elif kind == "query":
        line = rng.choice([b"GET /?a=1 HTTP/1.1", b"GET /static?x HTTP/1.1"])
    elif kind == "logo":
        line = b"GET /logo HTTP/1.1"
    elif kind == "501":
        line = rng.choice([b"BREW / HTTP/1.1", b"get / HTTP/1.1"])
    elif kind == "bad":
        line = b"GET /bad HTTP/1.1"
    else:
        line = b"POST /echo HTTP/1.1"
        body = bytes(rng.randrange(256) for _ in range(rng.choice([0, 1, 5, 40, 300])))
        if kind == "echo":
            hs.append(model.rcase(b"Content-Length") + b": " + str(len(body)).encode())
        else:
            hs.append(model.rcase(b"Transfer-Encoding") + b": chunked")
            enc = b""
            i = 0
            while i < len(body):
                k = rng.randint(1, len(body) - i)
                enc += ("%x" % k).encode() + b"\r\n" + body[i:i + k] + b"\r\n"
                i += k
            body = enc + b"0\r\n\r\n"
    if rng.random() < 0.1:
        hs.append(b"Connection: close")
    rng.shuffle(hs)
    return line + b"\r\n" + b"".join(h + b"\r\n" for h in hs) + b"\r\n" + body


def gen_stream():
    """One connection's bytes, and what kind of case it is."""
    r = rng.random()
    if r < 0.30:
        # pipelined, well formed
        return b"".join(gen_routed() for _ in range(rng.randint(1, 6))), "pipelined"
    if r < 0.60:
        # generated by the model's generator: half of its modes are framing errors
        return b"".join(model.mutate(model.gen_request()) if rng.random() < 0.5 else model.gen_request()
                        for _ in range(rng.randint(1, 4))), "malformed"
    if r < 0.80:
        # a routed request, damaged at one place
        parts = [gen_routed() for _ in range(rng.randint(1, 3))]
        i = rng.randrange(len(parts))
        parts[i] = model.mutate(model.mutate(parts[i]))
        return b"".join(parts), "malformed"
    if r < 0.93:
        # cut off anywhere
        s = b"".join(gen_routed() for _ in range(rng.randint(1, 3)))
        return s[:rng.randrange(len(s) + 1)], "truncated"
    if r < 0.96:
        # a head that never ends, longer than the buffer
        return rng.choice([b"GET /" + b"a" * rng.randint(R - 10, R + 600) + b" HTTP/1.1\r\nHost: h\r\n\r\n",
                           b"GET /" + b"a" * rng.randint(2040, 2060) + b" HTTP/1.1\r\nHost: h\r\n\r\n",
                           b"GET / HTTP/1.1\r\nHost: h\r\nX: " + b"a" * rng.randint(R - 40, R + 600) + b"\r\n\r\n"]), "oversized"
    if r < 0.98:
        # a body the response buffer cannot echo
        n = rng.randint(W - 260, W - 20)
        return b"POST /echo HTTP/1.1\r\nHost: h\r\nContent-Length: " + str(n).encode() + b"\r\n\r\n" + b"x" * n, "oversized"
    # binary noise
    return bytes(rng.randrange(256) for _ in range(rng.randint(1, 200))), "malformed"


def hosted(req):
    """`req` with a `Host` line after each request line that is followed by another line."""
    return req.replace(b" HTTP/1.1\r\n", b" HTTP/1.1\r\nHost: h\r\n").replace(b" HTTP/1.0\r\n", b" HTTP/1.0\r\nHost: h\r\n")


KNOWN = [  # the inputs of the old example's `Test.*` theorems: without `Host` (refused since 22 November 2026)
    b"GET / HTTP/1.1\r\n\r\n",
    b"GET /a HTTP/1.1\r\n\r\nPOST /b HTTP/1.1\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi",
    b"PUT /c HTTP/1.1\r\ntransfer-encoding: Chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n",
    b"POST / HTTP/1.1\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\nGET /x HTTP/1.1\r\n\r\n",
    b"GET / HTTP/1.0\r\n\r\nGET / HTTP/1.1\r\n\r\n",
]
KNOWN = KNOWN + [hosted(k) for k in KNOWN]
ROUTES = [hosted(r) for r in [
    b"GET / HTTP/1.1\r\n\r\n",
    b"GET /static HTTP/1.1\r\n\r\n",
    b"GET /close HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\n\r\n",
    b"POST /echo HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello",
    b"POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
    b"GET /nope HTTP/1.1\r\n\r\n",
    b"DELETE / HTTP/1.1\r\n\r\n",
    b"POST /echo HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabcd",
    b"GET / HTTP/1.1\r\n\r\n" * 40,
    b"",
    # the library's own answers and the rest of the site
    b"HEAD / HTTP/1.1\r\n\r\nHEAD /static HTTP/1.1\r\n\r\nHEAD /big HTTP/1.1\r\n\r\nHEAD /nope HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\n\r\n",
    b"GET /none HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\n\r\n",
    b"POST / HTTP/1.1\r\nContent-Length: 0\r\n\r\nGET /echo HTTP/1.1\r\n\r\nPUT /logo HTTP/1.1\r\nContent-Length: 0\r\n\r\n",
    b"BREW / HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\n\r\n",
    b"GET /bad HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\n\r\n",
    b"GET /logo HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\n\r\n",
    b"GET /big HTTP/1.1\r\n\r\nGET /logo HTTP/1.1\r\n\r\n",
    b"GET /big HTTP/1.1\r\n\r\n" * 3 + b"GET /close HTTP/1.1\r\n\r\n",
    b"GET /?q=1 HTTP/1.1\r\n\r\nGET /static?x=%20 HTTP/1.1\r\n\r\n",
    b"GET / HTTP/1.0\r\n\r\n",
    b"GET / HTTP/1.1\r\nConnection: close\r\n\r\nGET / HTTP/1.1\r\n\r\n",
]] + [
    b"GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n",
    b"GET / HTTP/1.1\r\nHost: a b\r\n\r\n",
    b"GET / HTTP/1.0\r\n\r\n",
]


# ------------------------------------------------------------------ talking

def cut(stream, pieces):
    if pieces <= 1 or len(stream) < 2:
        return [stream] if stream else []
    at = sorted(rng.sample(range(1, len(stream)), min(pieces - 1, len(stream) - 1)))
    return [stream[a:b] for a, b in zip([0] + at, at + [len(stream)])]


class Peer:
    """One connection: sends its pieces, then closes its side and reads to the end."""

    def __init__(self, port, stream, pieces):
        self.stream = stream
        self.pieces = cut(stream, pieces)
        self.got = b""
        self.t0 = time.time()
        self.t1 = self.t0
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=20)
        self.done_sending = False

    def step(self):
        """Send the next piece. False when there is none left."""
        if self.pieces:
            piece = self.pieces.pop(0)
            try:
                self.sock.sendall(piece)
            except OSError:
                # the server has answered and closed: what it wrote is still readable
                self.pieces = []
        if not self.pieces and not self.done_sending:
            self.done_sending = True
            try:
                self.sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        return bool(self.pieces)

    def finish(self):
        while True:
            try:
                b = self.sock.recv(65536)
            except ConnectionResetError:
                break
            if not b:
                break
            self.got += b
        self.sock.close()
        self.t1 = time.time()
        return self.got


def talk(port, stream, pieces=1, pause=0.0):
    p = Peer(port, stream, pieces)
    while p.step():
        if pause:
            time.sleep(pause)
    return p.finish()


def slow_reader(port, stream, chunk, wait):
    """Send `stream` as fast as the server takes it; read the answer `chunk` bytes at a time through a
    receive buffer of the smallest size, beginning `wait` seconds after the first byte is sent. With
    enough pipelined requests the answers fill the buffers in between and the server's `send` waits."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1)       # the system rounds it up to its minimum
    s.settimeout(10)
    s.connect(("127.0.0.1", port))
    s.setblocking(False)
    sent, got, shut = 0, b"", False
    start = time.time()
    deadline = start + 60
    while time.time() < deadline:
        reading = time.time() - start >= wait
        r, w, _ = select.select([s] if reading else [], [s] if sent < len(stream) else [], [], 0.05)
        if w:
            try:
                sent += s.send(stream[sent:sent + 65536])
            except BlockingIOError:
                pass
            except OSError:
                sent = len(stream)      # the server closed: what it wrote is still readable
        if sent >= len(stream) and not shut:
            shut = True
            try:
                s.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        if r:
            try:
                b = s.recv(chunk)
            except BlockingIOError:
                continue
            except ConnectionResetError:
                break
            if not b:
                break
            got += b
    s.close()
    return got


def reset_without_reading(port, stream, read):
    """Send `stream`, read at most `read` bytes of the answer, and reset the connection (no FIN): the
    server's next `send` on it fails."""
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    try:
        s.sendall(stream)
        if read:
            s.recv(read)
    except OSError:
        pass
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    s.close()


PIPE_STATIC = b"GET /static HTTP/1.1\r\nHost: h\r\n\r\n"
PIPE_ECHO = b"POST /echo HTTP/1.1\r\nHost: h\r\nContent-Length: 300\r\n\r\n" + bytes(range(256)) + b"x" * 44


def slow_cases():
    """(stream, bytes per read, seconds before the first read)."""
    out = []
    for n, chunk, wait in ((400, 1, 0.3), (400, 7, 0.3), (300, 100, 0.2), (200, 4096, 0.2), (600, 1000, 0.5), (1, 1, 0.0)):
        out.append((PIPE_STATIC * n, chunk, wait))
    out.append((PIPE_ECHO * 300, 13, 0.3))
    out.append(((PIPE_STATIC + PIPE_ECHO) * 150 + b"GET /close HTTP/1.1\r\nHost: h\r\n\r\n" + PIPE_STATIC, 50, 0.3))
    return out


def reset_cases():
    """(stream, bytes to read before the reset)."""
    out = []
    for n in (1, 2, 8, 50, 400):
        for read in (0, 1, 2000):
            out.append((PIPE_STATIC * n, read))
    out.append((PIPE_ECHO * 200, 0))
    out.append((PIPE_ECHO[:100], 0))                 # a request that never ends, then a reset
    out.append((b"", 0))                             # nothing at all, then a reset
    return out


class Server:
    def __init__(self, exe, mode):
        self.proc = subprocess.Popen([exe, mode, "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.err = bytearray()
        self.reader = threading.Thread(target=self._drain, daemon=True)
        self.reader.start()
        line = self.proc.stdout.readline().decode()
        m = re.match(r"listening on 127\.0\.0\.1:(\d+)", line)
        if not m:
            time.sleep(0.2)
            raise SystemExit(f"the server did not say where it listens: {line!r} {bytes(self.err)!r}")
        self.port = int(m.group(1))

    def _drain(self):
        while True:
            b = self.proc.stderr.read1(65536)
            if not b:
                return
            self.err += b

    def status(self):
        return self.proc.poll()

    def stop(self):
        """(status before the stop, status after it, standard output after the first line, standard error).
        Status before None: it was still running, as it must be, and was asked to stop here (SIGTERM)."""
        before = self.proc.poll()
        if before is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        out = self.proc.stdout.read().decode(errors="replace")
        self.reader.join(timeout=5)
        return before, self.proc.returncode, out, bytes(self.err).decode(errors="replace")


def boundary_cases():
    """The request line at its boundaries: every byte of it replaced in turn by its two neighbours and by a few
    bytes that end tokens, and the empty method and the empty target. Added on 2026-11-22: three edits of
    `request_line` (an empty method accepted; any byte accepted for the dot of `1.`; one of the letters of `HTTP`)
    were caught by proof obligations and by none of the generated cases (demos/httpd/m1.sh, part 2)."""
    base = b"GET /a HTTP/1.1\r\nHost: x\r\n\r\n"
    out = [b" / HTTP/1.1\r\n\r\n", b"GET  HTTP/1.1\r\n\r\n", b"GET / HTTP/1x1\r\n\r\n", b"GET / HTTP/1.1\r\r\n\r\n",
           b"GET / HTTP/1.1\n\r\n", b"GET / HTTP/1.2\r\n\r\n", b"GET / HTTQ/1.1\r\n\r\n", b"GET /  HTTP/1.1\r\n\r\n"]
    for pos in range(len(b"GET /a HTTP/1.1\r\n")):
        for v in ((base[pos] - 1) % 256, (base[pos] + 1) % 256, 0, 255, 32, 13, 10):
            if v != base[pos]:
                b = bytearray(base)
                b[pos] = v
                out.append(bytes(b))
    return out


def clamp_cases():
    """The hand-written requests of thread `gdrun` (tools/gdrun/httpd/extra_cases.py), over real sockets: the
    clamps of the two number scanners (a Content-Length of nine digits or more, a chunk size of seven hex digits
    or more), every way a header line or a chunk can end, requests and responses of exactly the size of a buffer.
    Its mutation run found that no generated request reached those constants. Absent file: no cases."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "gdrun", "httpd", "extra_cases.py")
    if not os.path.exists(path):
        return []
    import importlib.util
    spec = importlib.util.spec_from_file_location("gdrun_extra_cases", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return [bytes(c) for c in m.CASES]


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    exe = args[0]

    def opt(name, default):
        return args[args.index(name) + 1] if name in args else default

    mode = opt("--mode", "serve")
    n_cases = int(opt("--cases", "3000"))
    seed = int(opt("--seed", "1"))
    global rng
    rng = random.Random(seed)
    model.rng = random.Random(seed + 1)

    if "--selftest-constants" in args:
        # what `httpd_check selftest` must compute: the batch of `httpd_check bench` through the reference
        # connection at the second of RFC 9110's example date
        with open(os.path.join(HERE, "httpd_check.gl")) as f:
            src = f.read()
        m = re.search(r'def Bench\.batch : Slice u8 :=\s*"((?:[^"\\]|\\.)*)"\.as_bytes', src)
        batch = m.group(1).encode().decode("unicode_escape").encode("latin-1")
        out, marks = wire(batch, W2.date_of(784111777))
        h = 14695981039346656037
        for x in out:
            h = ((h ^ x) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        print(f"Selftest.bytes {len(out)}  Selftest.sum {h}  statuses {[st for st, _ in marks]}")
        return

    srv = Server(exe, mode)
    total = passed = 0
    by_kind = {}
    steps = {}
    outcomes = {"exact": 0, "refused": 0, "gave way": 0, "wrong": 0}
    failures = []
    trap = None

    def record(kind, stream, got, how, t0, t1, crowded=False):
        nonlocal total, passed
        verdict, kinds, want = judge(got, stream, t0, t1, crowded)
        for kd in kinds:
            steps[kd] = steps.get(kd, 0) + 1
        outcomes[verdict] += 1
        total += 1
        k = by_kind.setdefault(kind, [0, 0])
        k[1] += 1
        if verdict != "wrong":
            passed += 1
            k[0] += 1
        elif len(failures) < 20:
            d = next((i for i in range(min(len(got), len(want))) if got[i] != want[i] and want[i] != 1), min(len(got), len(want)))
            failures.append({"kind": kind, "how": how, "sent": repr(stream[:300]), "bytes got": len(got),
                             "bytes wanted": len(want), "first difference at": d,
                             "got": repr(got[max(0, d - 60):d + 120]), "want": repr(want[max(0, d - 60):d + 120])})

    def one(kind, stream, how, f, *a, **kw):
        t0 = time.time()
        got = f(*a, **kw)
        record(kind, stream, got, how, t0, time.time())

    def alive():
        return srv.status() is None

    try:
        # 1. the known answers of the old example, and every route
        for s in KNOWN:
            one("known", s, "whole", talk, srv.port, s)
            one("known", s, "byte by byte", talk, srv.port, s, pieces=len(s), pause=0.0005)
        for s in ROUTES:
            one("route", s, "whole", talk, srv.port, s)
            if len(s) < 400:
                one("route", s, "byte by byte", talk, srv.port, s, pieces=len(s), pause=0.0002)
        for s in boundary_cases():
            if not alive():
                break
            one("boundary", s, "whole", talk, srv.port, s)
        for s in clamp_cases():
            if not alive():
                break
            one("clamps", s, "whole", talk, srv.port, s)
        # 1b. peers that are hard on the sending side
        for s, chunk, wait in slow_cases():
            if not alive():
                break
            one("peer/slow reader", s, f"{chunk} bytes at a time", slow_reader, srv.port, s, chunk, wait)
        for s, read in reset_cases():
            if not alive():
                break
            reset_without_reading(srv.port, s, read)
            one("peer/after a reset", ROUTES[0], f"after a reset following {len(s)} bytes", talk, srv.port, ROUTES[0])
        # 2. generated connections, one at a time
        for i in range(n_cases):
            if not alive():
                break
            s, kind = gen_stream()
            how = rng.choice(["whole", "whole", "pieces", "slow"])
            if how == "whole":
                one(kind, s, how, talk, srv.port, s)
            elif how == "pieces":
                one(kind, s, how, talk, srv.port, s, pieces=rng.randint(2, 6))
            else:
                one(kind, s, how, talk, srv.port, s, pieces=rng.randint(2, 4), pause=0.001)
        # 3. many connections at once, their pieces interleaved
        if mode == "serve":
            for width in (2, 8, POOL, POOL + 36):
                if not alive():
                    break
                for _ in range(3):
                    cases = [gen_stream() for _ in range(width)]
                    peers = [Peer(srv.port, s, rng.randint(1, 5)) for s, _ in cases]
                    busy = list(peers)
                    while busy:
                        p = rng.choice(busy)
                        if not p.step():
                            busy.remove(p)
                    for p, (s, kind) in zip(peers, cases):
                        got = p.finish()
                        record(("crowded/" if width > POOL else "concurrent/") + kind, s, got, f"{width} at once",
                               p.t0, p.t1, crowded=width > POOL)
    except (OSError, socket.timeout) as e:
        failures.append({"kind": "harness", "how": repr(e)})
    before, status, out, err = srv.stop()
    m = re.search(r"trap: (.*)", err)
    if m or before == 134 or status == 134:
        trap = m.group(1) if m else "status 134"
    counters = {}
    for line in out.splitlines():
        for part in re.split(r"[;,] ", line):
            mm = re.match(r"(?:responses )?(.*?): (\S+)", part)
            if mm:
                counters[mm.group(1)] = mm.group(2)
    malformed = [0, 0]
    for kind, (p, t) in by_kind.items():
        if kind.split("/")[-1] in ("malformed", "truncated", "oversized"):
            malformed[0] += p
            malformed[1] += t
    stopped_well = before is None and status == 0 and counters.get("failed") == "none"
    result = {
        "exe": exe, "mode": mode, "seed": seed,
        "connections": total, "matching the specification": passed,
        "outcomes": outcomes,
        "malformed, truncated or oversized": malformed,
        "by kind": by_kind,
        "what the specification asks for, per step": dict(sorted(steps.items())),
        "server status before the stop": "running" if before is None else before,
        "server status after SIGTERM": status,
        "the server's counters": counters,
        "access records read": err.count("\n"),
        "trap": trap,
        "failures": failures,
    }
    if "--json" in args:
        jpath = opt("--json", "")
        os.makedirs(os.path.dirname(os.path.abspath(jpath)), exist_ok=True)
        with open(jpath, "w") as f:
            json.dump(result, f, indent=1)
    print(f"{mode}: {passed}/{total} connections saw the specified bytes; "
          f"malformed/truncated/oversized {malformed[0]}/{malformed[1]}; "
          f"server {'still running' if before is None else 'ended with status ' + str(before)}"
          f"{', stopped with status ' + str(status) if before is None else ''}; "
          f"trap: {trap}")
    print(f"  outcomes: exact {outcomes['exact']}, refused with 503 while crowded {outcomes['refused']}, "
          f"gave way while crowded {outcomes['gave way']}, wrong {outcomes['wrong']}")
    for k in sorted(by_kind):
        print(f"  {k:24} {by_kind[k][0]}/{by_kind[k][1]}")
    print("  expected steps: " + ", ".join(f"{k}: {v}" for k, v in sorted(steps.items())))
    print("  the server says: " + ", ".join(f"{k}: {counters[k]}" for k in ("connections accepted", "requests", "2xx", "4xx", "5xx", "refused with 503", "gave way", "access records", "failed") if k in counters))
    for f in failures[:5]:
        print("  FAIL", f)
    ok = passed == total and trap is None and stopped_well
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
