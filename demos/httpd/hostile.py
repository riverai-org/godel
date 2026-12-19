#!/usr/bin/env python3
"""Slow, silent, too many, and stopped: the cases of notes/httpd-production.md sections C (limits and time),
D (the system interface) and E that demos/httpd/probe.py does not have.

    python3 demos/httpd/hostile.py [--exe SERVER] [--only ITEM,..] [--json FILE] [--limit NAME=VALUE ..] [--v2] [-j N]

`-j N`: N cases at once, each in a process of its own with its own server (default 1). The lines are printed in
the order of the cases all the same.

Each case names the item of the checklist it is evidence for, does something a hostile or unlucky client does
to a server started for it, and compares what happens with what notes/http-loop.md says must happen: which
status, whether the connection is closed and how, and within which time. One line per case:

    ITEM  meets | NOT   the case      asked: ..   seen: ..

The server is started as `SERVER serve 0 0 LIMITS..` (default: the reference loop,
tools/http_loop_model/httpd_model) with the limits below both in its environment as HTTP_LOOP_<NAME> (the
reference reads these) and as twelve arguments in the order head_ms body_ms idle_ms write_ms min_rate linger_ms
shutdown_ms requests quiet_ms drain_ms target head (tools/http_loop_model/loop_demo.gl reads these). They are
small so that every deadline is seen in a few seconds; `--limit NAME=VALUE` changes one:

    head_ms 1000   body_ms 1500   idle_ms 2500   write_ms 1000   min_rate 100000   linger_ms 500
    shutdown_ms 2000   requests 50   quiet_ms 400   drain_ms 0   n 64   spare 4   r 4096   w 4608

`--v2`: the server has the writer, the routes and the access records to come (notes/http-loop.md section 10): the
reference is started with HTTP_LOOP_V2=1, and eleven more cases are run (items A2, A5, A6, B13, B15, G1, G2, G3). They
ask for the site of tools/http_loop_model/httpd_model: `/` `/static` `/close` `/big` `/logo` `/none` `/bad` for
GET and HEAD, `/echo` for POST. The server's standard error is kept in a file (the access records are read
there); in one case it is a pipe that nobody reads: the server writes its records itself, to the descriptor
it was given, without ever waiting (`Http.Config.log`; until 23 November 2026 a program handed `Http.serve` a
function for them, and `--sink blocking` ran a server whose function waited).

Exit status 0 when every case ran (whatever it found), 2 when the server could not be started, 3 when a server
died during a case that does not ask it to.
"""
import json
import os
import re
import resource
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from email.utils import parsedate_to_datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import probe  # noqa: E402  (talk, status, body, seen: the same reading of a response as the probe's)

MODEL = os.path.join(ROOT, "tools", "http_loop_model", "httpd_model")
LIMITS = dict(head_ms=1000, body_ms=1500, idle_ms=2500, write_ms=1000, min_rate=100000, linger_ms=500, shutdown_ms=2000,
              requests=50, quiet_ms=400, drain_ms=0, target=2048, head=256, n=64, spare=4, r=4096, w=4608)
# the limits as arguments, in this order, after `serve 0 0` (tools/http_loop_model/loop_demo.gl reads them)
ARGS = ("head_ms", "body_ms", "idle_ms", "write_ms", "min_rate", "linger_ms", "shutdown_ms", "requests", "quiet_ms", "drain_ms",
        "target", "head")
SLACK = 0.9          # seconds a deadline may be late: one tick of the timer and a machine that is busy
H = probe.H
GET = b"GET / HTTP/1.1\r\n" + H + b"\r\n"
STATIC = b"GET /static HTTP/1.1\r\n" + H + b"\r\n"
DIED = []


def tick(lim):
    least = min(lim[k] for k in ("head_ms", "body_ms", "idle_ms", "write_ms", "linger_ms", "shutdown_ms", "quiet_ms"))
    return max(1, min(1000, least // 4)) / 1000.0


V2 = [False]         # --v2


class Server:
    def __init__(self, exe, lim, extra=None, nofile=None, err_pipe=False, tail=()):
        env = dict(os.environ)
        for k, v in lim.items():
            env["HTTP_LOOP_" + k.upper()] = str(v)
        env["HTTP_LOOP_V2"] = "1" if V2[0] else "0"
        env.update(extra or {})
        # Standard error in a file: a server that writes access records must not stand still behind a pipe that
        # this harness does not read. `err_pipe`: a pipe on purpose, never read (the case of a log reader that stops).
        self.err_file = None if err_pipe else tempfile.TemporaryFile()

        def pre():
            if nofile:
                resource.setrlimit(resource.RLIMIT_NOFILE, (nofile, nofile))
        argv = [exe, "serve", "0", "0"] + [str(lim[k]) for k in ARGS] + [str(x) for x in tail]
        self.proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=self.err_file or subprocess.PIPE, env=env,
                                     preexec_fn=pre)
        self.pid = self.proc.pid
        line = self.proc.stdout.readline().decode()
        m = re.match(r"listening on 127\.0\.0\.1:(\d+)", line)
        self.port = int(m.group(1)) if m else None
        self.first = line

    def connect(self, rcvbuf=None, timeout=5.0):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if rcvbuf:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
        s.settimeout(timeout)
        s.connect(("127.0.0.1", self.port))
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s

    def descriptors(self):
        try:
            return len(os.listdir("/proc/%d/fd" % self.pid))
        except OSError:
            return -1

    def alive(self):
        return self.proc.poll() is None

    def stop(self, sig=signal.SIGTERM, wait=8.0):
        """Ask it to stop; (status or None if it had to be killed, seconds it took, what it printed)."""
        t = time.time()
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
        try:
            code = self.proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            code = None
        took = time.time() - t
        out = self.proc.stdout.read().decode(errors="replace")
        self.proc.stdout.close()
        if self.err_file is None:
            self.proc.stderr.close()
            self.err = b""
        else:
            self.err_file.seek(0)
            self.err = self.err_file.read()            # what it wrote to standard error: the access records
            self.err_file.close()
        return code, took, out


def read_response(s, buf=b""):
    """One response with a Content-Length: (status, head, body, rest). Raises OSError or EOFError."""
    while b"\r\n\r\n" not in buf:
        d = s.recv(65536)
        if not d:
            raise EOFError("closed before a response head")
        buf += d
    head, rest = buf.split(b"\r\n\r\n", 1)
    n = int(re.search(rb"Content-Length: (\d+)", head).group(1))
    while len(rest) < n:
        d = s.recv(65536)
        if not d:
            raise EOFError("closed inside a body")
        rest += d
    return int(head[9:12]), head, rest[:n], rest[n:]


def ask(s, request=GET):
    s.sendall(request)
    return read_response(s)


def wait_end(s, patience):
    """Read until the server ends the connection: (bytes, 'closed' | 'reset' | 'open', seconds)."""
    t = time.time()
    got = b""
    s.settimeout(0.05)
    while time.time() - t < patience:
        try:
            d = s.recv(65536)
            if not d:
                return got, "closed", time.time() - t
            got += d
        except socket.timeout:
            continue
        except OSError:
            return got, "reset", time.time() - t
    return got, "open", time.time() - t


def reset(s):
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    s.close()


def within(took, lo, hi):
    return lo - 0.15 <= took <= hi


# ---------------------------------------------------------------------------
# The cases. Each: (item, what, asked, function(exe, lim) -> (meets, seen)).
# ---------------------------------------------------------------------------

def on_server(fn, **changed):
    """A case that needs one server with the limits of the run, some of them changed for the case."""
    def run(exe, lim):
        lim = dict(lim, **changed)
        srv = Server(exe, lim)
        if srv.port is None:
            srv.stop()
            return False, "the server did not start: %r" % srv.first
        try:
            probe.talk(srv.port, GET)                  # one exchange first: the server has opened what it opens
            ok, saw = fn(srv, lim)
            if not srv.alive():
                DIED.append(fn.__name__)
                saw += "; THE SERVER DIED"
                ok = False
            return ok, saw
        finally:
            srv.stop()
    return run


def c1_target(srv, lim):
    resp, end = probe.talk(srv.port, b"GET /" + b"a" * 3000 + b" HTTP/1.1\r\n" + H + b"\r\n")
    return probe.status(resp) == 414 and end == "closed", probe.seen(resp, end)


def c1_target_fills(srv, lim):
    resp, end = probe.talk(srv.port, b"GET /" + b"a" * 5000 + b" HTTP/1.1\r\n" + H + b"\r\n")
    return probe.status(resp) == 414 and end == "closed", probe.seen(resp, end)


def c1_length_announced(srv, lim):
    s = srv.connect()
    t = time.time()
    s.sendall(b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 999999\r\n\r\n")
    got, end, took = wait_end(s, 3.0)
    s.close()
    return probe.status(got) == 413 and time.time() - t < 0.8, "%s after %.2f s" % (probe.seen(got, end), took)


def c2_body(srv, lim):
    s = srv.connect()
    s.sendall(b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 10\r\n\r\nabc")
    got, end, took = wait_end(s, lim["body_ms"] / 1000 + 3)
    s.close()
    ok = probe.status(got) == 408 and end == "closed" and within(took, lim["body_ms"] / 1000, lim["body_ms"] / 1000 + lim["linger_ms"] / 1000 + SLACK)
    return ok, "%s after %.2f s" % (probe.seen(got, end), took)


def c2_head_absolute(srv, lim):
    """One byte every quarter of head_ms: the deadline does not move."""
    s = srv.connect()
    t = time.time()
    req = b"GET / HTTP/1.1\r\nHost: h\r\nX: " + b"y" * 40
    got, end = b"", "open"
    s.settimeout(lim["head_ms"] / 4000.0)
    i = 0
    while time.time() - t < lim["head_ms"] / 1000 + 3:
        try:
            s.sendall(req[i % len(req):i % len(req) + 1])
            i += 1
        except OSError:
            end = "send failed"
            break
        try:
            d = s.recv(4096)
            if not d:
                end = "closed"
                break
            got += d
            if b"\r\n\r\n" in got:
                first = time.time() - t
        except socket.timeout:
            pass
        except OSError:
            end = "reset"
            break
    took = time.time() - t
    s.close()
    ok = probe.status(got) == 408 and took <= lim["head_ms"] / 1000 + lim["linger_ms"] / 1000 + SLACK
    return ok, "%s after %.2f s, %d bytes sent one at a time" % (probe.seen(got, end), took, i)


def c2_idle(srv, lim):
    s = srv.connect()
    st = ask(s)[0]
    got, end, took = wait_end(s, lim["idle_ms"] / 1000 + 3)
    s.close()
    ok = st == 200 and got == b"" and end == "closed" and within(took, lim["idle_ms"] / 1000, lim["idle_ms"] / 1000 + SLACK)
    return ok, "200, then %s with %d bytes after %.2f s" % (end, len(got), took)


def c2_write_rate(srv, lim):
    """A reader that takes a byte now and then: its slot is given back when a window of `write_ms` has not earned its
    quota (notes/http-loop.md 11), though it reads: `write_ms` and two ticks after the system stops taking bytes."""
    base = srv.descriptors()
    s = srv.connect(rcvbuf=4096)
    s.settimeout(0.2)
    sent = 0
    try:
        for _ in range(3000):
            sent += s.send(STATIC * 16)
    except OSError:
        pass
    t = time.time()
    bound = lim["write_ms"] / 1000 + 2 * tick(lim) + SLACK
    released = None
    got = 0
    while time.time() - t < bound + 3:
        try:
            got += len(s.recv(1))                      # a pulse: one byte every 100 ms
        except OSError:
            pass
        if srv.descriptors() <= base:
            released = time.time() - t
            break
        time.sleep(0.1)
    s.close()
    return released is not None and released <= bound, ("the slot is free after %.2f s" % released if released is not None
                                                        else "the slot is still taken after %.1f s" % (bound + 3)) + \
        " (bound %.2f s; the reader took %d bytes, one every 100 ms)" % (bound, got)


# The honest client of `c2_slow_readers`, a process of its own (so that nothing the flooding process does can make
# it late): `GET /` every 10 ms on a kept-alive connection until its standard input ends; then one line of JSON.
HONEST = r"""
import json, select, socket, sys, time
port = int(sys.argv[1])
REQ = b"GET / HTTP/1.1\r\nHost: h\r\n\r\n"
def connect():
    s = socket.create_connection(("127.0.0.1", port), timeout=10.0)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return s
def exchange(s, buf):
    s.sendall(REQ)
    while True:
        i = buf.find(b"\r\n\r\n")
        if i >= 0:
            head = buf[:i]
            n = 0
            for ln in head.split(b"\r\n")[1:]:
                if ln.lower().startswith(b"content-length:"):
                    n = int(ln.split(b":")[1])
            if len(buf) >= i + 4 + n:
                return head, buf[i + 4 + n:]
        d = s.recv(65536)
        if not d:
            raise EOFError
        buf += d
asked = answered = lost = other = reconnects = 0
worst = 0.0
worst_at = 0.0
s, buf = connect(), b""
t0 = time.time()
said = False
while not select.select([sys.stdin], [], [], 0)[0]:
    t = time.time()
    asked += 1
    try:
        head, buf = exchange(s, buf)
        answered += 1
        if not head.startswith(b"HTTP/1.1 200"):
            other += 1
        if b"connection: close" in head.lower():
            s.close()
            s, buf = connect(), b""
            reconnects += 1
    except (OSError, EOFError):
        lost += 1
        try:
            s.close()
            s, buf = connect(), b""
            reconnects += 1
        except OSError:
            pass
    w = time.time() - t
    if w > worst:
        worst, worst_at = w, t - t0
    if not said:
        print("ready", flush=True)
        said = True
    time.sleep(0.01)
print(json.dumps(dict(asked=asked, answered=answered, lost=lost, other=other, reconnects=reconnects,
                      worst_ms=round(worst * 1000, 1), worst_at=round(worst_at, 2))), flush=True)
"""


def c2_slow_readers(exe, lim):
    """`bench`'s eighth scenario, the one the write-progress rule was made for (notes/http-loop.md 11). 63 clients
    with a receive buffer of 4,096 bytes each ask sixteen times for `/big` (262,144 bytes), read nothing for 300 ms,
    then take one byte every 0.9 * write_ms: under a limit on the WHOLE response each held its slot for
    write_ms + 262,144 / min_rate (263 s with this case's rate of 1,000 bytes a second). Beside them an honest
    client, in a process of its own, asks every 10 ms on a kept-alive connection. Asked: every one of the 63 slots
    is back `write_ms` and two ticks after the flood; the honest client's worst wait, a newcomer's 503 during the
    flood, and the server's own `late:` are each under one second; a newcomer afterwards is served."""
    lim = dict(lim, min_rate=1000, requests=1000000, idle_ms=60000)
    srv = Server(exe, lim)
    if srv.port is None:
        srv.stop()
        return False, "the server did not start: %r" % srv.first
    honest = None
    readers = []
    try:
        probe.talk(srv.port, GET)
        honest = subprocess.Popen([sys.executable, "-c", HONEST, str(srv.port)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        if honest.stdout.readline().strip() != b"ready":
            return False, "the honest client did not get its first answer"
        base = srv.descriptors()                                # the server's own, and the honest client's socket
        ask_big = (b"GET /big HTTP/1.1\r\n" + H + b"\r\n") * 16
        for _ in range(63):
            s = srv.connect(rcvbuf=4096)
            s.sendall(ask_big)
            s.setblocking(False)
            readers.append(s)
        t0 = time.time()
        taken = 0
        while time.time() - t0 < 0.2:                           # the server accepts sixteen a round
            taken = max(taken, srv.descriptors() - base)
            time.sleep(0.01)
        # a newcomer while every slot is taken by a response in flight: 503 from a spare slot, at once
        t = time.time()
        try:
            n = srv.connect(timeout=5.0)
            st503, _h, _b, _r = ask(n)
            n.close()
        except (OSError, EOFError):
            st503 = None
        took503 = time.time() - t
        bound = lim["write_ms"] / 1000 + 2 * tick(lim) + SLACK
        first = released = None
        sips = got = 0
        next_sip = t0 + 0.3
        while time.time() - t0 < bound + 4:
            now = time.time()
            if now >= next_sip:
                next_sip = now + 0.9 * lim["write_ms"] / 1000
                sips += 1
                for s in readers:
                    try:
                        got += len(s.recv(1))
                    except OSError:
                        pass
            d = srv.descriptors() - base
            if first is None and d < taken:
                first = time.time() - t0
            if d <= 0:
                released = time.time() - t0
                break
            time.sleep(0.02)
        left = srv.descriptors() - base
        # a newcomer afterwards: served
        try:
            n = srv.connect(timeout=5.0)
            st200, _h, _b, _r = ask(n)
            n.close()
        except (OSError, EOFError):
            st200 = None
        time.sleep(0.3)
        honest.stdin.close()
        try:
            rep = json.loads(honest.stdout.readline().decode() or "{}")
        except ValueError:
            rep = {}
        honest.wait(timeout=5)
        honest = None
        died = not srv.alive()
    finally:
        if honest is not None:
            honest.kill()
            honest.wait()
        for s in readers:
            s.close()
        code, _t, out = srv.stop()
    if died:
        DIED.append("c2_slow_readers")
    late = stat_line(out, r"late: (\d+) ms")
    missed = []
    if taken != 63:
        missed.append("only %d of 63 readers got a slot" % taken)
    if released is None or released > bound:
        missed.append("SLOTS: %d of 63 still taken after %.1f s" % (left, bound + 4) if released is None
                      else "SLOTS back after %.2f s" % released)
    if not rep or rep.get("lost") or rep.get("other") or rep.get("worst_ms", 1e9) >= 1000:
        missed.append("THE HONEST CLIENT")
    if st503 != 503 or took503 >= 1.0:
        missed.append("THE NEWCOMER'S 503")
    if late is None or late[0] >= 1000:
        missed.append("THE SERVER'S `late:`")
    if st200 != 200:
        missed.append("the newcomer afterwards got %s" % st200)
    if code != 0 or died:
        missed.append("status %s%s" % (code, ", THE SERVER DIED" if died else ""))
    saw = "63 slots back after %s (first %s; bound %.2f s; the readers took %d bytes in %d sips); honest client: %s asked, " \
          "worst wait %s ms (at %s s), %s lost; newcomer's %s after %.1f ms; then %s; late: %s ms" % (
              "%.2f s" % released if released is not None else "NEVER", "%.2f s" % first if first is not None else "-",
              bound, got, sips, rep.get("asked", "?"), rep.get("worst_ms", "?"), rep.get("worst_at", "?"),
              (rep.get("lost", 0) + rep.get("other", 0)) if rep else "?", st503, took503 * 1000, st200,
              late[0] if late else "NOT SAID")
    if missed:
        saw = "MISSED: " + ", ".join(missed) + ". " + saw
    return not missed, saw


def c3_half_requests(srv, lim):
    """A crowd of unfinished requests: a new client is told at once, and is served when the crowd's time is up."""
    crowd = []
    for _ in range(lim["n"]):
        s = srv.connect()
        s.sendall(b"GET / HTTP/1.1\r\nHost: h\r\n")
        crowd.append(s)
    time.sleep(0.15)
    t = time.time()
    resp, end = probe.talk(srv.port, GET, wait=1.0)
    first = probe.seen(resp, end) + " after %.2f s" % (time.time() - t)
    ok1 = probe.status(resp) == 503 and end == "closed" and b"Connection: close" in resp
    time.sleep(max(0, lim["head_ms"] / 1000 + SLACK - (time.time() - t)))
    resp2, end2 = probe.talk(srv.port, GET, wait=1.0)
    told = sum(1 for s in crowd if probe.status(wait_end(s, 0.3)[0]) == 408)
    for s in crowd:
        s.close()
    return ok1 and probe.status(resp2) == 200 and told == lim["n"], \
        "at once: %s; after head_ms: %s; %d of %d unfinished requests answered 408" % (first, probe.seen(resp2, end2), told, lim["n"])


def c3_idle_gives_way(srv, lim):
    """Every slot holds a kept-alive connection that has been idle for quiet_ms: a new client is served."""
    held = []
    for _ in range(lim["n"]):
        s = srv.connect()
        ask(s)
        held.append(s)
    time.sleep(lim["quiet_ms"] / 1000 + 0.3)
    t = time.time()
    resp, end = probe.talk(srv.port, GET, wait=1.0)
    took = time.time() - t
    closed = sum(1 for s in held if wait_end(s, 0.05)[1] == "closed")
    for s in held:
        s.close()
    return probe.status(resp) == 200 and closed == 1, "%s after %.2f s; %d of the %d idle connections was closed for it" % (
        probe.seen(resp, end), took, closed, lim["n"])


def c3_active_stays(srv, lim):
    """A client that asks every 10 ms is not the one that gives way while 63 unfinished requests keep their slots."""
    active = srv.connect()
    ask(active)
    crowd = []
    for _ in range(lim["n"] - 1):
        s = srv.connect()
        s.sendall(b"GET / HTTP/1.1\r\nHost: h\r\n")
        crowd.append(s)
    lost, asked, refused = 0, 0, 0
    t = time.time()
    while time.time() - t < min(0.7, lim["head_ms"] / 1000 - 0.2):
        try:
            asked += 1
            if ask(active)[0] != 200:
                lost += 1
        except (OSError, EOFError):
            lost += 1
            break
        r, _e = probe.talk(srv.port, GET, wait=0.3)    # a newcomer, each round
        refused += probe.status(r) == 503
        time.sleep(0.01)
    for s in crowd:
        s.close()
    active.close()
    return lost == 0 and refused > 0, "the active client: %d of %d requests answered; %d newcomers told 503 meanwhile" % (asked - lost, asked, refused)


def c5_beyond_spare(srv, lim):
    """More clients than slots and spare slots, none of which reads or closes: all are answered, the last from the backlog."""
    held = []
    for _ in range(lim["n"]):
        s = srv.connect()
        s.sendall(b"GET / HTTP/1.1\r\nHost: h\r\n")           # in flight: none gives way
        held.append(s)
    time.sleep(0.1)
    extra = []
    for _ in range(lim["spare"] + 8):
        s = srv.connect()
        s.sendall(GET)
        extra.append(s)
    t = time.time()
    got = 0
    deadline = lim["linger_ms"] / 1000 * 4 + lim["head_ms"] / 1000 + SLACK + 2
    pending = list(extra)
    while pending and time.time() - t < deadline:
        for s in list(pending):
            s.settimeout(0.05)
            try:
                d = s.recv(4096)
                if d:
                    got += probe.status(d) in (200, 503)
                    pending.remove(s)
            except socket.timeout:
                pass
            except OSError:
                pending.remove(s)
    took = time.time() - t
    for s in held + extra:
        s.close()
    return got == len(extra), "%d of %d clients beyond the slots answered (503 or 200), the last after %.2f s" % (got, len(extra), took)


def c6_too_few_descriptors(exe, lim):
    srv = Server(exe, lim, nofile=lim["n"] // 2)
    t = time.time()
    try:
        code = srv.proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        code = None
    out = (srv.first + srv.proc.stdout.read().decode(errors="replace")) if code is not None else ""
    srv.stop()
    said = "listening on" in out
    return code not in (None, 0) and not said, ("it ends with status %s after %.2f s" % (code, time.time() - t) if code is not None
                                                 else "it runs on, with fewer descriptors than slots") + \
        (" and says: " + out.strip().splitlines()[-1][:60] if out.strip() else "") + ("; BUT IT SAID THAT IT LISTENS FIRST" if said else "")


def c7_requests(srv, lim):
    s = srv.connect()
    n, last_says = 0, False
    try:
        for _ in range(lim["requests"] + 5):
            st, head, _b, _r = ask(s)
            n += 1
            last_says = b"Connection: close" in head
            if last_says:
                break
    except (OSError, EOFError):
        pass
    got, end, _t = wait_end(s, 1.0)
    s.close()
    return n == lim["requests"] and last_says and end == "closed", "%d responses, the last %s `Connection: close`, then %s" % (
        n, "says" if last_says else "does not say", end)


def b14_continue_then_body(srv, lim):
    s = srv.connect()
    s.sendall(b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 5\r\nExpect: 100-continue\r\n\r\n")
    s.settimeout(1.0)
    try:
        first = s.recv(4096)
        s.sendall(b"hello")
        st, _h, body, _r = read_response(s)
    except (OSError, EOFError) as e:
        s.close()
        return False, "no final response (%s)" % type(e).__name__
    s.close()
    return first == b"HTTP/1.1 100 Continue\r\n\r\n" and st == 200 and body == b"hello", "%r, then %d with %r" % (first[:21], st, body)


CHUNKED = b"POST /echo HTTP/1.1\r\n" + H + b"Transfer-Encoding: chunked\r\n\r\n"


def chunked_too_much(rest):
    """A chunked body that no buffer of the server holds, or whose size line the parser refuses: 413, then the
    connection closed (not reset: the server reads and drops what is still coming, as after every refusal).
    Nothing of a chunked body has a limit of its own but the size of one chunk; the receive buffer bounds the
    rest, and the head is complete, so the answer is 413 and not 431."""
    def case(srv, lim):
        s = srv.connect()
        try:
            s.sendall(CHUNKED + rest)
        except OSError:
            pass                      # the server has answered and closed while the rest was being sent
        got, end, took = wait_end(s, 3.0)
        s.close()
        return probe.status(got) == 413 and end == "closed", "%s after %.2f s" % (probe.seen(got, end), took)
    return case


def b16_no_reset(srv, lim):
    """An error answer to a client that is in the middle of sending 300 kB and reads only afterwards."""
    s = srv.connect()
    end = "closed"
    try:
        s.sendall(b"GET / HTTP/1.1\r\n" + H + b"X: " + b"a" * 300000 + b"\r\n\r\n")
    except OSError as e:
        end = "send failed (%s)" % type(e).__name__
    got, how, took = wait_end(s, 3.0)
    s.close()
    return probe.status(got) == 431 and end == "closed" and how == "closed", "%s, the send %s, then %s" % (
        probe.status(got), "went through" if end == "closed" else end, how)


def d2_pieces(srv, lim):
    """Responses taken through a 4 kB window, 1,000 bytes at a time with pauses, are the bytes of an eager reader."""
    n = 40
    fast = srv.connect()
    fast.sendall(STATIC * n)
    want = b""
    try:
        buf = b""
        for _ in range(n):                                # n whole responses, whatever a head is made of
            _st, head, body, buf = read_response(fast, buf)
            want += head + b"\r\n\r\n" + body
    except (OSError, EOFError):
        pass
    fast.close()
    slow = srv.connect(rcvbuf=4096)
    slow.sendall(STATIC * n)
    got = b""
    t = time.time()
    try:
        while len(got) < len(want) and time.time() - t < 10:
            d = slow.recv(1000)
            if not d:
                break
            got += d
            time.sleep(0.002)
    except OSError:
        pass
    slow.close()
    # the two were answered at different moments: a `Date` line may differ by its second, and by nothing else
    undated = lambda x: re.sub(rb"(?m)^Date: [^\r\n]*\r$", b"Date:\r", x)  # noqa: E731
    same = undated(got) == undated(want)
    return want.count(b"HTTP/1.1 200") == n and same, "%d bytes by an eager reader, %d by a slow one, %s" % (
        len(want), len(got), "equal" if same else "DIFFERENT")


def d3_signals(srv, lim):
    """SIGSTOP and SIGCONT 200 times while a client asks: every system call that is interrupted is survived."""
    s = srv.connect()
    stop = []

    def storm():
        for _ in range(200):
            os.kill(srv.pid, signal.SIGSTOP)
            os.kill(srv.pid, signal.SIGCONT)
            time.sleep(0.002)
        stop.append(1)
    th = threading.Thread(target=storm)
    th.start()
    n = bad = 0
    while not stop:
        try:
            n += 1
            bad += ask(s)[0] != 200
        except (OSError, EOFError):
            bad += 1
            break
    th.join()
    s.close()
    return bad == 0 and n > 20, "%d of %d requests answered during the storm" % (n - bad, n)


def d7_no_leak(srv, lim):
    """300 connections that end in every way there is: the descriptors afterwards are those before."""
    base = srv.descriptors()
    ways = 0
    for i in range(50):
        probe.talk(srv.port, GET)                                            # the peer closes
        probe.talk(srv.port, b"GET /close HTTP/1.1\r\n" + H + b"\r\n")        # the server closes
        probe.talk(srv.port, b"nonsense\r\n\r\n")                             # an error answer
        a = srv.connect()
        a.sendall(b"GET / HTTP/1.1\r\nHo")
        reset(a)                                                              # a reset inside a request
        b = srv.connect()
        b.sendall(STATIC * 64)
        reset(b)                                                              # a reset with responses unread
        c = srv.connect()
        c.close()                                                             # nothing at all
        ways += 6
    time.sleep(lim["linger_ms"] / 1000 + 0.5)
    after = srv.descriptors()
    resp, end = probe.talk(srv.port, GET)
    return after == base and probe.status(resp) == 200, "descriptors %d before, %d after %d connections; then %s" % (base, after, ways, probe.seen(resp, end))


def d8_stop(exe, lim):
    """SIGTERM with one connection idle, one in the middle of a request, and a client that comes afterwards."""
    srv = Server(exe, lim)
    if srv.port is None:
        srv.stop()
        return False, "the server did not start"
    idle = srv.connect()
    ask(idle)
    busy = srv.connect()
    busy.sendall(b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 10\r\n\r\nabc")
    time.sleep(0.1)
    srv.proc.send_signal(signal.SIGTERM)
    time.sleep(0.15)
    _g, idle_end, _t = wait_end(idle, 0.3)
    try:
        late = socket.create_connection(("127.0.0.1", srv.port), timeout=1)
        late.close()
        late_end = "accepted"
    except OSError as e:
        late_end = "refused" if isinstance(e, ConnectionRefusedError) else type(e).__name__
    busy.sendall(b"defghij")
    try:
        st, head, body, _r = read_response(busy)
    except (OSError, EOFError):
        st, head, body = None, b"", b""
    code, took, out = srv.stop(wait=lim["shutdown_ms"] / 1000 + 3)
    ok = (idle_end == "closed" and late_end == "refused" and st == 200 and b"Connection: close" in head and code == 0
          and took < lim["shutdown_ms"] / 1000)
    return ok, "idle: %s; a new client: %s; the request in flight: %s%s; status %s after %.2f s" % (
        idle_end, late_end, st, " with Connection: close" if b"Connection: close" in head else "", code, took)


def d8_grace(exe, lim):
    """SIGTERM with a request that never ends: the process leaves at shutdown_ms all the same, with status 0."""
    srv = Server(exe, dict(lim, head_ms=60000, body_ms=60000))
    if srv.port is None:
        srv.stop()
        return False, "the server did not start"
    s = srv.connect()
    s.sendall(b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 10\r\n\r\nabc")
    time.sleep(0.1)
    code, took, _out = srv.stop(wait=lim["shutdown_ms"] / 1000 + 3)
    s.close()
    return code == 0 and within(took, lim["shutdown_ms"] / 1000, lim["shutdown_ms"] / 1000 + SLACK), "status %s after %.2f s" % (code, took)


def d8_sigint_twice(exe, lim):
    srv = Server(exe, lim)
    if srv.port is None:
        srv.stop()
        return False, "the server did not start"
    s = srv.connect()
    s.sendall(b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 10\r\n\r\nabc")
    time.sleep(0.1)
    srv.proc.send_signal(signal.SIGINT)
    time.sleep(0.05)
    srv.proc.send_signal(signal.SIGTERM)                                      # a second signal does not kill it
    time.sleep(0.05)
    s.sendall(b"defghij")
    try:
        st = read_response(s)[0]
    except (OSError, EOFError):
        st = None
    code, took, _out = srv.stop(wait=5)
    return st == 200 and code == 0, "the request in flight: %s; status %s" % (st, code)


def paced_stop(exe, lim, drain):
    """16 clients that each ask every 2 ms and read `Connection: close`; SIGTERM in the middle. A request counts as
    lost when it was written whole and no response came."""
    srv = Server(exe, dict(lim, requests=1000000000, drain_ms=drain))
    if srv.port is None:
        srv.stop()
        return None
    res = {"sent": 0, "answered": 0, "lost": 0, "told": 0}
    lock = threading.Lock()
    halt = []

    def client():
        try:
            s = srv.connect()
        except OSError:
            return
        while not halt:
            try:
                s.sendall(GET)
            except OSError:
                break                                   # not written: nothing was lost
            with lock:
                res["sent"] += 1
            try:
                st, head, _b, _r = read_response(s)
            except (OSError, EOFError):
                with lock:
                    res["lost"] += 1
                break
            with lock:
                res["answered"] += 1
            if b"Connection: close" in head:
                with lock:
                    res["told"] += 1
                break
            time.sleep(0.002)
        s.close()
    ths = [threading.Thread(target=client) for _ in range(16)]
    for th in ths:
        th.start()
    time.sleep(1.0)
    code, took, _out = srv.stop(wait=lim["shutdown_ms"] / 1000 + 3)
    halt.append(1)
    for th in ths:
        th.join(timeout=3)
    res["code"], res["took"] = code, took
    return res


def d8_paced(drain):
    def run(exe, lim):
        res = paced_stop(exe, lim, drain)
        if res is None:
            return False, "the server did not start"
        ok = res["code"] == 0 and (res["lost"] == 0 if drain else True)
        return ok, "%d requests sent, %d answered, %d lost; %d clients were told `Connection: close`; status %s after %.2f s" % (
            res["sent"], res["answered"], res["lost"], res["told"], res["code"], res["took"])
    return run


def fair_flood(srv, lim):
    """One client pipelines 20,000 requests and reads them; another asks every 5 ms meanwhile."""
    flood = srv.connect()
    done = []
    _st, head, body, _rest = ask(flood)
    one = len(head) + 4 + len(body)                       # the bytes of one response of this server

    def run():
        answered = 0
        try:
            flood.settimeout(10)
            block = GET * 100
            for _ in range(200):
                flood.sendall(block)
                got = 0
                while got < 100 * one:
                    d = flood.recv(1 << 20)
                    if not d:
                        raise OSError("closed")
                    got += len(d)
                answered += got // one
        except OSError:
            pass
        done.append(answered)
    th = threading.Thread(target=run)
    other = srv.connect()
    ask(other)
    th.start()
    worst, n = 0.0, 0
    while not done:
        t = time.time()
        try:
            ask(other)
        except (OSError, EOFError):
            worst = 99.0
            break
        worst = max(worst, time.time() - t)
        n += 1
        time.sleep(0.005)
    th.join()
    other.close()
    flood.close()
    return worst < 0.25 and n > 0 and done[0] == 20000, "the other client: %d requests, the slowest %.0f ms, while %s of 20000 pipelined requests were answered" % (
        n, worst * 1000, done[0] if done else "?")


# ---------------------------------------------------------------------------
# The cases of the switch (--v2): the writer, the routes, the check of a handler's value, the access records
# ---------------------------------------------------------------------------

BIG = 262144
BLOCK = bytes((i * 7 + i // 251) % 251 for i in range(BIG)) + b"a small asset, sent from the send buffer\n" * 15


def head_of(resp):
    return resp.split(b"\r\n\r\n", 1)[0]


def line_of(resp, name):
    m = re.search(rb"(?im)^" + name + rb": *([^\r\n]*)\r$", head_of(resp) + b"\r")
    return m.group(1) if m else None


def v2_head(srv, lim):
    s = srv.connect()
    s.sendall(b"HEAD /static HTTP/1.1\r\n" + H + b"\r\n" + GET)
    got, end, _ = wait_end(s, 0.6)
    s.close()
    first, _, rest = got.partition(b"\r\n\r\n")
    ok = (first.startswith(b"HTTP/1.1 200") and line_of(first + b"\r\n\r\n", b"Content-Length") == b"1024"
          and rest.startswith(b"HTTP/1.1 200") and rest.endswith(b"hello from godel\n") and end == "open")
    return ok, "HEAD: %s, Content-Length %s, then %d bytes: the next response %s" % (
        first[9:12].decode(), (line_of(first + b"\r\n\r\n", b"Content-Length") or b"none").decode(), len(rest),
        "follows at once" if rest.startswith(b"HTTP/1.1 200") else "does NOT follow (a body was sent, or nothing)")


def v2_routes(srv, lim):
    a, _ = probe.talk(srv.port, b"POST / HTTP/1.1\r\n" + H + b"Content-Length: 0\r\n\r\n")
    b, _ = probe.talk(srv.port, b"GET /nope HTTP/1.1\r\n" + H + b"\r\n")
    c, _ = probe.talk(srv.port, b"BREW / HTTP/1.1\r\n" + H + b"\r\n")
    d, _ = probe.talk(srv.port, b"GET /echo HTTP/1.1\r\n" + H + b"\r\n")
    allow = lambda r: sorted(x.strip() for x in (line_of(r, b"Allow") or b"").split(b",") if x.strip())  # noqa: E731
    ok = (probe.status(a) == 405 and allow(a) == [b"GET", b"HEAD"] and probe.status(b) == 404 and probe.status(c) == 501
          and probe.status(d) == 405 and allow(d) == [b"POST"])
    return ok, "POST /: %s, Allow %s; unknown path: %s; method BREW: %s; GET /echo: %s, Allow %s" % (
        probe.status(a), b", ".join(allow(a)).decode() or "none", probe.status(b), probe.status(c), probe.status(d),
        b", ".join(allow(d)).decode() or "none")


def v2_star(srv, lim):
    """`OPTIONS *`: the server itself is asked (RFC 9110, 9.3.7). The library answers 200 with no body, whatever
    the program's routes are, and the connection goes on."""
    s = srv.connect()
    s.sendall(b"OPTIONS * HTTP/1.1\r\n" + H + b"\r\n" + GET)
    got, end, _ = wait_end(s, 0.6)
    s.close()
    first, _, rest = got.partition(b"\r\n\r\n")
    length = line_of(first + b"\r\n\r\n", b"Content-Length")
    ok = (first.startswith(b"HTTP/1.1 200") and length == b"0" and line_of(first + b"\r\n\r\n", b"Allow") is None
          and rest.startswith(b"HTTP/1.1 200") and rest.endswith(b"hello from godel\n") and end == "open")
    return ok, "OPTIONS *: %s, Content-Length %s; the next response %s" % (
        first[9:12].decode(), (length or b"none").decode(),
        "follows at once" if rest.startswith(b"HTTP/1.1 200") else "does NOT follow")


def v2_chunked(srv, lim):
    """B9: what the application is given of a chunked request is its content, not its framing (RFC 9112, 7.1).
    `/echo` answers the data of the chunks, joined; a chunk extension and a trailer field are read and dropped;
    the request behind it on the connection is answered."""
    s = srv.connect()
    s.sendall(b"POST /echo HTTP/1.1\r\n" + H + b"Transfer-Encoding: chunked\r\n\r\n"
              + b"2;x=1\r\nab\r\n4\r\ncdef\r\n0\r\nT: v\r\n\r\n" + GET)
    got, end, _ = wait_end(s, 0.6)
    s.close()
    first, _, rest = got.partition(b"\r\n\r\n")
    length = line_of(first + b"\r\n\r\n", b"Content-Length")
    ok = (first.startswith(b"HTTP/1.1 200") and length == b"6" and rest.startswith(b"abcdefHTTP/1.1 200")
          and rest.endswith(b"hello from godel\n") and end == "open")
    return ok, "chunks `ab` and `cdef` to /echo: %s, Content-Length %s, body %r; the next response %s" % (
        first[9:12].decode(), (length or b"none").decode(), rest[:6].decode("latin1"),
        "follows at once" if rest[6:].startswith(b"HTTP/1.1 200") else "does NOT follow")


def v2_date(srv, lim):
    a, _ = probe.talk(srv.port, GET)
    now = time.time()
    d = line_of(a, b"Date")
    try:
        off = abs(parsedate_to_datetime(d.decode()).timestamp() - now)
    except (TypeError, ValueError, AttributeError):
        off = None
    ok = a.startswith(b"HTTP/1.1 200 OK\r\n") and d is not None and len(d) == 29 and off is not None and off <= 3
    return ok, "status line %r; Date %s (%s s from this clock)" % (
        a.split(b"\r\n", 1)[0].decode(), (d or b"none").decode(), "?" if off is None else "%.0f" % off)


def v2_no_content(srv, lim):
    s = srv.connect()
    s.sendall(b"GET /none HTTP/1.1\r\n" + H + b"\r\n" + GET)
    got, end, _ = wait_end(s, 0.6)
    s.close()
    first, _, rest = got.partition(b"\r\n\r\n")
    ok = (first.startswith(b"HTTP/1.1 204") and line_of(first + b"\r\n\r\n", b"Content-Length") is None
          and rest.startswith(b"HTTP/1.1 200"))
    return ok, "%s, Content-Length %s, the next response %s" % (
        first[9:12].decode(), (line_of(first + b"\r\n\r\n", b"Content-Length") or b"absent").decode(),
        "follows at once" if rest.startswith(b"HTTP/1.1 200") else "does NOT follow")


def v2_refused_value(srv, lim):
    s = srv.connect()
    s.sendall(b"GET /bad HTTP/1.1\r\n" + H + b"\r\n" + GET)
    got, end, _ = wait_end(s, lim["linger_ms"] / 1000.0 + SLACK)
    s.close()
    after, _ = probe.talk(srv.port, GET)
    ok = (probe.status(got) == 500 and line_of(got, b"Connection") == b"close" and b"never sent" not in got
          and b"X-Bad" not in got and got.count(b"HTTP/1.1 ") == 1 and end == "closed" and probe.status(after) == 200)
    return ok, "%s, Connection %s, %s; nothing of the handler's value sent: %s; a new connection: %s" % (
        probe.status(got), (line_of(got, b"Connection") or b"absent").decode(), end,
        b"never sent" not in got and b"X-Bad" not in got, probe.status(after))


def v2_assets(srv, lim):
    s = srv.connect(timeout=10.0)
    s.sendall(b"GET /logo HTTP/1.1\r\n" + H + b"\r\n")
    st1, _h1, small, rest = read_response(s)
    s.sendall(b"GET /big HTTP/1.1\r\n" + H + b"\r\n" + GET)
    st2, _h2, big, rest = read_response(s, rest)
    st3, _h3, hello, rest = read_response(s, rest)
    s.close()
    ok = (st1 == 200 and small == BLOCK[BIG:BIG + 600] and st2 == 200 and big == BLOCK[:BIG] and st3 == 200
          and hello == b"hello from godel\n")
    return ok, "600 bytes of the block: %s; 262,144 bytes of it: %s; the request behind it: %s" % (
        "equal" if small == BLOCK[BIG:BIG + 600] else "NOT equal (%d bytes)" % len(small),
        "equal" if big == BLOCK[:BIG] else "NOT equal (%d bytes)" % len(big), st3)


def records_of(err):
    out = []
    for ln in err.split(b"\n"):
        f = ln.split(b" ")
        if len(f) == 7 and re.match(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", f[0]) and f[1].isdigit() and f[4].isdigit():
            out.append((int(f[1]), f[2], f[3], int(f[4]), int(f[5]), int(f[6])))
    return out


def stat_line(out, pattern):
    m = re.search(pattern, out)
    return [int(x) for x in m.groups()] if m else None


def v2_account(exe, lim):
    """Row T21: the client's own account of what it was answered, the server's counters, and its access records."""
    srv = Server(exe, dict(lim, requests=1000000, idle_ms=60000))
    if srv.port is None:
        srv.stop()
        return False, "the server did not start: %r" % srv.first
    mine = {}                                               # status -> responses this client read
    sent = []                                               # (method, target) of every request that was one
    def note(resp, reqs):
        for part in re.findall(rb"(?m)^HTTP/1\.1 (\d\d\d)", resp):
            mine[int(part)] = mine.get(int(part), 0) + 1
        sent.extend(reqs)
    for _ in range(3):
        r, _ = probe.talk(srv.port, GET)
        note(r, [(b"GET", b"/")])
    r, _ = probe.talk(srv.port, b"GET /find?q=two+words HTTP/1.1\r\n" + H + b"\r\n")
    note(r, [(b"GET", b"/find?q=two+words")])
    r, _ = probe.talk(srv.port, b"POST / HTTP/1.1\r\n" + H + b"Content-Length: 0\r\n\r\n")
    note(r, [(b"POST", b"/")])
    r, _ = probe.talk(srv.port, b"HEAD /static HTTP/1.1\r\n" + H + b"\r\n")
    note(r, [(b"HEAD", b"/static")])
    r, _ = probe.talk(srv.port, b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 5\r\n\r\nhello")
    note(r, [(b"POST", b"/echo")])
    r, _ = probe.talk(srv.port, b"this is no request\r\n\r\n")
    note(r, [])                                             # the library's own answer: a record with - -
    r, _ = probe.talk(srv.port, b"GET /bad HTTP/1.1\r\n" + H + b"\r\n")
    note(r, [(b"GET", b"/bad")])
    s = srv.connect()
    s.sendall(STATIC * 40)                                  # one connection, forty requests in one write
    buf = b""
    for _ in range(40):
        st, _h, _b, buf = read_response(s, buf)
        mine[st] = mine.get(st, 0) + 1
    sent.extend([(b"GET", b"/static")] * 40)
    s.close()
    time.sleep(0.2)
    code, _took, out = srv.stop()
    recs = records_of(srv.err)
    total = sum(mine.values())
    by_class = [sum(n for st, n in mine.items() if st // 100 == k) for k in (2, 3, 4, 5)]
    counters = stat_line(out, r"requests: (\d+); responses 2xx: (\d+), 3xx: (\d+), 4xx: (\d+), 5xx: (\d+)")
    by_status = {}
    for r in recs:
        by_status[r[3]] = by_status.get(r[3], 0) + 1
    words = sorted((r[1], r[2]) for r in recs if r[1] != b"-")
    ok = (code == 0 and counters is not None and counters[0] == len(sent) and counters[1:] == by_class
          and len(recs) == total and by_status == mine and words == sorted(sent)
          and sum(1 for r in recs if r[1] == b"-" and r[2] == b"-") == total - len(sent))
    return ok, "this client: %d requests, %d responses (%s); the server's counters: %s; its records: %d (%s), %d with `- -`; methods and targets %s" % (
        len(sent), total, ", ".join("%d: %d" % kv for kv in sorted(mine.items())),
        "requests %d, by class %s" % (counters[0], counters[1:]) if counters else "NOT PRINTED",
        len(recs), ", ".join("%d: %d" % kv for kv in sorted(by_status.items())),
        sum(1 for r in recs if r[1] == b"-"), "equal" if words == sorted(sent) else "NOT equal")


def v2_log_reader_stops(exe, lim):
    """Standard error is a pipe that nobody reads: the requests are answered all the same, and the records that
    had no room are counted."""
    srv = Server(exe, dict(lim, requests=1000000, idle_ms=60000), err_pipe=True)
    if srv.port is None:
        srv.stop()
        return False, "the server did not start: %r" % srv.first
    s = srv.connect(timeout=10.0)
    n, buf, t = 0, b"", time.time()
    try:
        for _ in range(120):                                # 6,000 requests: 246 kB of records, a pipe holds 64 kB
            s.sendall(GET * 50)
            for _ in range(50):
                _st, _h, _b, buf = read_response(s, buf)
                n += 1
    except (OSError, EOFError):
        pass
    took = time.time() - t
    s.close()
    alive = srv.alive()
    code, _t, out = srv.stop()
    made = stat_line(out, r"access records: (\d+), dropped: (\d+)")
    ok = n == 6000 and alive and code == 0 and made is not None and made[0] == 6000 and made[1] > 0
    return ok, "%d of 6000 requests answered in %.1f s; status %s; the server says: %s" % (
        n, took, code, "records %d, dropped %d" % tuple(made) if made else "NOTHING about records")


def v2_stop_writes_the_log(exe, lim):
    srv = Server(exe, dict(lim, requests=1000000, idle_ms=60000))
    if srv.port is None:
        srv.stop()
        return False, "the server did not start: %r" % srv.first
    s = srv.connect()
    st, _h, _b, _r = ask(s, b"GET /last-words HTTP/1.1\r\n" + H + b"\r\n")
    code, took, _out = srv.stop()                           # at once: the record is younger than a second
    s.close()
    recs = records_of(srv.err)
    ok = code == 0 and any(r[2] == b"/last-words" for r in recs)
    return ok, "status %s after %.2f s; the record of the last request is %s (%d records)" % (
        code, took, "written" if any(r[2] == b"/last-words" for r in recs) else "NOT written", len(recs))


def v2_record_in_time(srv, lim):
    """A server with nothing to do: the record of a request is written within two seconds."""
    r, _ = probe.talk(srv.port, b"GET /quiet HTTP/1.1\r\n" + H + b"\r\n")
    t = time.time()
    seen = None
    while time.time() - t < 3.0 and seen is None:
        srv.err_file.seek(0)
        if b" /quiet " in srv.err_file.read():
            seen = time.time() - t
        time.sleep(0.05)
    return seen is not None and seen <= 2.2, "the record is in the file %s" % (
        "after %.2f s" % seen if seen is not None else "NOT within 3 s")


def v2_late(exe, lim):
    """The process is stopped for 1.5 s (SIGSTOP), then goes on: the server's own measure of how long it was kept
    from its sockets says so, and the requests around the stop are answered."""
    srv = Server(exe, dict(lim, requests=1000000, idle_ms=60000))
    if srv.port is None:
        srv.stop()
        return False, "the server did not start: %r" % srv.first
    s = srv.connect(timeout=10.0)
    st1, _h, _b, _r = ask(s)
    os.kill(srv.proc.pid, signal.SIGSTOP)
    time.sleep(1.5)
    s.sendall(GET)                                          # asked while the server cannot run
    os.kill(srv.proc.pid, signal.SIGCONT)
    try:
        st2, _h, _b, _r = read_response(s)
    except (OSError, EOFError):
        st2 = None
    s.close()
    code, _t, out = srv.stop()
    late = stat_line(out, r"late: (\d+) ms")
    ok = st1 == 200 and st2 == 200 and code == 0 and late is not None and 1000 <= late[0] <= 6000
    return ok, "before the stop %s, the request sent during it %s; status %s; the server says: %s" % (
        st1, st2, code, "late %d ms" % late[0] if late else "NOTHING about its lateness")


# ---------------------------------------------------------------------------------------------------------------
# P4a: streamed bodies (`Http.stream`; the demo's `/stream` route, demos/httpd/site.gl). Byte i of every streamed
# body is the letter a + i % 26.

def letters(n):
    return bytes(97 + i % 26 for i in range(n))


def dechunk(b):
    """The data of a chunked body at the front of `b`, read strictly: sizes in lowercase hex without leading zeros,
    no extension, no trailer. (data, the rest after the last chunk) or (None, why)."""
    data, i = b"", 0
    while True:
        j = b.find(b"\r\n", i)
        if j < 0:
            return None, "a size line that does not end"
        size = b[i:j]
        if not re.fullmatch(rb"0|[1-9a-f][0-9a-f]*", size):
            return None, "a size line %r" % size[:20]
        n = int(size, 16)
        if n == 0:
            if b[j + 2:j + 4] != b"\r\n":
                return None, "no empty line after the last chunk"
            return data, b[j + 4:]
        data += b[j + 2:j + 2 + n]
        if b[j + 2 + n:j + 4 + n] != b"\r\n":
            return None, "a chunk of %d bytes without its CR LF" % n
        i = j + 4 + n


def p4_chunked(srv, lim):
    """GET /stream, a GET behind it: chunked coding of 10,000 bytes in pieces, then the next response."""
    s = srv.connect(rcvbuf=4096)
    s.sendall(b"GET /stream HTTP/1.1\r\n" + H + b"\r\n" + GET)
    got, end, _ = wait_end(s, 1.0)
    s.close()
    head, _, rest = got.partition(b"\r\n\r\n")
    te, cl = line_of(head + b"\r\n\r\n", b"Transfer-Encoding"), line_of(head + b"\r\n\r\n", b"Content-Length")
    data, after = dechunk(rest)
    ok = (head.startswith(b"HTTP/1.1 200") and te == b"chunked" and cl is None and data == letters(10000)
          and after.startswith(b"HTTP/1.1 200") and after.endswith(b"hello from godel\n") and end == "open")
    return ok, "%s, Transfer-Encoding %s, Content-Length %s; body %s; the next response %s; connection %s" % (
        head[9:12].decode(), te, cl, "%d bytes as made" % len(data) if data == letters(10000) else
        ("NOT as made (%d bytes)" % len(data) if data is not None else "NOT chunked right: " + after),
        "follows" if data is not None and after.startswith(b"HTTP/1.1 200") else "does NOT follow", end)


def p4_known(srv, lim):
    """GET /stream?known through a small window: Content-Length 100,000 and the bytes, then the next response."""
    s = srv.connect(rcvbuf=4096)
    s.sendall(b"GET /stream?known HTTP/1.1\r\n" + H + b"\r\n" + GET)
    got, end, _ = wait_end(s, 2.0)
    s.close()
    head, _, rest = got.partition(b"\r\n\r\n")
    cl = line_of(head + b"\r\n\r\n", b"Content-Length")
    ok = (head.startswith(b"HTTP/1.1 200") and cl == b"100000" and rest[:100000] == letters(100000)
          and rest[100000:].startswith(b"HTTP/1.1 200") and end == "open")
    return ok, "%s, Content-Length %s, %d bytes after the head, %s; the next response %s" % (
        head[9:12].decode(), cl, len(rest), "the body as made" if rest[:100000] == letters(100000) else "the body NOT as made",
        "follows" if rest[100000:].startswith(b"HTTP/1.1 200") else "does NOT follow")


def p4_until_close(version, extra):
    def case(srv, lim):
        s = srv.connect()
        s.sendall(b"GET /stream HTTP/1." + version + b"\r\n" + H + extra + b"\r\n")
        got, end, _ = wait_end(s, 1.0)
        s.close()
        head, _, rest = got.partition(b"\r\n\r\n")
        h = head + b"\r\n\r\n"
        te, cl, conn = line_of(h, b"Transfer-Encoding"), line_of(h, b"Content-Length"), line_of(h, b"Connection")
        ok = head.startswith(b"HTTP/1.1 200") and te is None and cl is None and conn == b"close" and rest == letters(10000) and end == "closed"
        return ok, "%s, Transfer-Encoding %s, Content-Length %s, Connection %s; %d bytes %s; %s" % (
            head[9:12].decode(), te, cl, conn, len(rest), "as made" if rest == letters(10000) else "NOT as made", end)
    return case


def p4_head(srv, lim):
    """HEAD /stream, a GET behind it: the head says chunked, no body follows, the GET is answered."""
    s = srv.connect()
    s.sendall(b"HEAD /stream HTTP/1.1\r\n" + H + b"\r\n" + GET)
    got, end, _ = wait_end(s, 0.6)
    s.close()
    head, _, rest = got.partition(b"\r\n\r\n")
    te = line_of(head + b"\r\n\r\n", b"Transfer-Encoding")
    ok = head.startswith(b"HTTP/1.1 200") and te == b"chunked" and rest.startswith(b"HTTP/1.1 200") and end == "open"
    return ok, "%s, Transfer-Encoding %s; then %r" % (head[9:12].decode(), te, rest[:15])


def p4_short(srv, lim):
    """GET /stream?short: 5,000 announced, 3,000 made: those, then the connection ends."""
    s = srv.connect()
    s.sendall(b"GET /stream?short HTTP/1.1\r\n" + H + b"\r\n" + GET)
    got, end, _ = wait_end(s, 1.0)
    s.close()
    head, _, rest = got.partition(b"\r\n\r\n")
    cl = line_of(head + b"\r\n\r\n", b"Content-Length")
    ok = head.startswith(b"HTTP/1.1 200") and cl == b"5000" and rest == letters(3000) and end == "closed"
    return ok, "%s, Content-Length %s, %d bytes, %s" % (head[9:12].decode(), cl, len(rest), end)


def p4_empty(srv, lim):
    """GET /stream?empty, a GET behind it: the last chunk alone, then the next response."""
    s = srv.connect()
    s.sendall(b"GET /stream?empty HTTP/1.1\r\n" + H + b"\r\n" + GET)
    got, end, _ = wait_end(s, 0.6)
    s.close()
    head, _, rest = got.partition(b"\r\n\r\n")
    ok = head.startswith(b"HTTP/1.1 200") and rest.startswith(b"0\r\n\r\nHTTP/1.1 200") and end == "open"
    return ok, "%s; body %r" % (head[9:12].decode(), rest[:20])


# ---------------------------------------------------------------------------------------------------------------
# P2 (24 Nov): a slow reader of the largest echo; an empty line between pipelined requests; memory under load.

def p2_slow_echo(srv, lim):
    """A5 with a reader that takes 512 bytes every 40 ms through a 1 kB window: the echo of a 4,000-byte body
    (larger than the room beside its head in a 4 kB buffer), a request pipelined behind it; meanwhile another
    client is answered at once."""
    body = bytes(48 + i % 75 for i in range(4000))
    s = srv.connect(rcvbuf=1024)
    s.sendall(b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 4000\r\n\r\n" + body + GET)
    other = srv.connect()
    t = time.time()
    st2, _h, _b, _r = ask(other)
    late = time.time() - t
    other.close()
    got = b""
    s.settimeout(0.5)
    t = time.time()
    while time.time() - t < 3.0:
        try:
            d = s.recv(512)
        except socket.timeout:
            break
        if not d:
            break
        got += d
        if got.endswith(b"hello from godel\n"):
            break
        time.sleep(0.04)
    s.close()
    head, _, rest = got.partition(b"\r\n\r\n")
    ok = head.startswith(b"HTTP/1.1 200") and rest[:4000] == body and rest[4000:].startswith(b"HTTP/1.1 200") and st2 == 200 and late < 0.25
    return ok, "%s; %d bytes of body %s; the next %s; the other client %s in %.0f ms" % (
        head[9:12].decode(), min(len(rest), 4000), "equal" if rest[:4000] == body else "NOT equal",
        "answered" if rest[4000:].startswith(b"HTTP/1.1 200") else "NOT answered", st2, late * 1000)


def p2_empty_line_between(srv, lim):
    """B17 inside a connection: a CR LF after a POST's body and after a GET, before the next request each time."""
    s = srv.connect()
    s.sendall(b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 3\r\n\r\nabc\r\n" + GET + b"\r\n"
              + b"GET /static HTTP/1.1\r\n" + H + b"\r\n")
    got, end, _ = wait_end(s, 0.6)
    s.close()
    n = len(re.findall(rb"HTTP/1\.1 200 ", got))
    return n == 3 and end == "open", "%d responses 200, connection %s" % (n, end)


def vm(pid):
    out = {}
    for line in open("/proc/%d/status" % pid):
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM", "VmData"):
            out[k] = int(v.split()[0])
    return out


def p2_memory_flat(srv, lim):
    """E1, E2: the resident size and the data segment after a warm-up, and after 6,000 more requests of every
    kind (pages, echoes, assets, streams, errors) on 16 connections at once: no growth beyond 16 kB resident (the
    kernel's own pages), the data segment the same (no allocation after start)."""
    reqs = [GET, b"GET /static HTTP/1.1\r\n" + H + b"\r\n", b"GET /logo HTTP/1.1\r\n" + H + b"\r\n",
            b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 3000\r\n\r\n" + b"e" * 3000,
            b"GET /stream HTTP/1.1\r\n" + H + b"\r\n", b"GET /nope HTTP/1.1\r\n" + H + b"\r\n"]

    def client(count):
        s = srv.connect(timeout=10.0)
        for i in range(count):
            s.sendall(reqs[i % len(reqs)])
            want = b"0\r\n\r\n" if b"/stream" in reqs[i % len(reqs)] else None
            if want:
                buf = b""
                while not buf.endswith(want):
                    d = s.recv(65536)
                    if not d:
                        return
                    buf += d
            else:
                read_response(s)
        s.close()
    threads = [threading.Thread(target=client, args=(60,)) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    before = vm(srv.pid)
    threads = [threading.Thread(target=client, args=(375,)) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    after = vm(srv.pid)
    ok = after["VmRSS"] - before["VmRSS"] <= 16 and after["VmData"] == before["VmData"] and srv.alive()
    return ok, "resident %d -> %d kB (most %d), data %d -> %d kB, after 6,000 requests" % (
        before["VmRSS"], after["VmRSS"], after["VmHWM"], before["VmData"], after["VmData"])


def p5_stats(exe, lim):
    """G2: with `stats_ms` 300 (the demo's argument 15) the counters come as `stats` lines among the access
    records while the server runs: after 5 requests on one open connection they say so (open 1, requests 5,
    2xx 4, 4xx 1); after the client closes, open 0 and one connection ended by the peer."""
    srv = Server(exe, dict(lim, idle_ms=60000), tail=(300,))
    if srv.port is None:
        srv.stop()
        return False, "the server did not start: %r" % srv.first

    def last_stats():
        srv.err_file.seek(0)
        lines = [x for x in srv.err_file.read().split(b"\n") if x.startswith(b"stats ")]
        return dict(kv.split(b"=") for kv in lines[-1].split()[1:]) if lines else {}, len(lines)
    s = srv.connect()
    for r in (GET, GET, b"GET /static HTTP/1.1\r\n" + H + b"\r\n", b"GET /nope HTTP/1.1\r\n" + H + b"\r\n",
              b"POST /echo HTTP/1.1\r\n" + H + b"Content-Length: 2\r\n\r\nhi"):
        ask(s, r)
    time.sleep(1.3)
    a, n1 = last_stats()
    s.close()
    time.sleep(1.3)
    b, n2 = last_stats()
    code, _t, out = srv.stop()
    want_a = {b"open": b"1", b"requests": b"5", b"2xx": b"4", b"4xx": b"1"}
    want_b = {b"open": b"0", b"by_peer": b"1", b"requests": b"5"}
    ok = all(a.get(k) == v for k, v in want_a.items()) and all(b.get(k) == v for k, v in want_b.items()) and code == 0
    show = lambda d, ks: " ".join("%s=%s" % (k.decode(), d.get(k, b"?").decode()) for k in ks)
    return ok, "%d lines; while open: %s; after the close: %s; status %s" % (
        n2, show(a, want_a), show(b, list(want_b) + [b"accepted"]), code)


def cases_v2():
    c = []
    c.append(("B13", "HEAD, and a request behind it", "the head of the GET, its length, no body", on_server(v2_head)))
    c.append(("A2", "a method the path does not offer; an unknown path; BREW", "405 with Allow; 404; 501", on_server(v2_routes)))
    c.append(("A2", "`OPTIONS *`, and a request behind it", "200 by the library, no body; the next answered", on_server(v2_star)))
    c.append(("B9", "a chunked body to `/echo`, and a request behind it", "200 with the chunks' data; the next answered", on_server(v2_chunked)))
    c.append(("B15", "the status line and `Date`", "a phrase; this second's date", on_server(v2_date)))
    c.append(("B15", "204, and a request behind it", "no Content-Length, no body", on_server(v2_no_content)))
    c.append(("A6", "a handler's value with CR in a header line", "500 in its place, closed", on_server(v2_refused_value)))
    c.append(("A5", "bodies that are assets: 600 bytes, 262,144 bytes", "the bytes of the block, in order", on_server(v2_assets)))
    c.append(("G2", "the client's account, the counters, the records", "equal: 48 requests, 49 responses", v2_account))
    c.append(("G1", "the reader of the access records stops", "6,000 requests answered; drops counted", v2_log_reader_stops))
    c.append(("G1", "a stop right after a request", "its record is written before the server ends", v2_stop_writes_the_log))
    c.append(("G1", "a request to a server with nothing else to do", "its record within two seconds", on_server(v2_record_in_time)))
    c.append(("G3", "the process is stopped for 1.5 s", "`late:` between 1,000 and 6,000 ms; both requests answered", v2_late))
    c.append(("P4", "a streamed body of unknown length, a request behind it", "chunked, 10,000 bytes; the next answered",
              on_server(p4_chunked)))
    c.append(("P4", "a streamed body of 100,000 bytes through a 4 kB window", "Content-Length; the bytes; the next answered",
              on_server(p4_known)))
    c.append(("P4", "a streamed body of unknown length to HTTP/1.0", "no framing line, Connection: close, the bytes",
              on_server(p4_until_close(b"0", b""))))
    c.append(("P4", "the same to HTTP/1.1 with Connection: close", "no framing line, the bytes until the close",
              on_server(p4_until_close(b"1", b"Connection: close\r\n"))))
    c.append(("P4", "HEAD of a streamed body, a request behind it", "the head says chunked; no body; the next answered",
              on_server(p4_head)))
    c.append(("P4", "a stream that ends before its length", "the 3,000 bytes made, then closed", on_server(p4_short)))
    c.append(("P4", "an empty stream of unknown length", "the last chunk alone; the next answered", on_server(p4_empty)))
    c.append(("A5", "a 4,000-byte echo read 512 bytes at a time; another client", "the bytes, the next answered; the other < 250 ms",
              on_server(p2_slow_echo)))
    c.append(("B17", "an empty line after a body and after a request, before the next", "3 responses, open",
              on_server(p2_empty_line_between)))
    c.append(("E1", "6,000 requests of every kind on 16 connections", "resident + <= 16 kB, data segment the same",
              on_server(p2_memory_flat, requests=1000000)))
    c.append(("G2", "the counters while the server runs (`stats_ms` 300)", "`stats` lines: open, requests, classes, ends",
              p5_stats))
    return c


def cases():
    c = []
    c.append(("C1", "a target longer than `limits.target`", "414, closed", on_server(c1_target)))
    c.append(("C1", "a target that fills the buffer with no line end", "414, closed", on_server(c1_target_fills)))
    c.append(("C1", "a length the buffer cannot hold, announced and not sent", "413 at once", on_server(c1_length_announced)))
    c.append(("C2", "a head complete, a body that stops", "408 at body_ms, closed", on_server(c2_body)))
    c.append(("C2", "a head sent one byte at a time, each in time", "408 at head_ms all the same", on_server(c2_head_absolute)))
    c.append(("C2", "a kept-alive connection that says nothing more", "closed at idle_ms, no 408", on_server(c2_idle)))
    c.append(("C2", "a reader with a pulse: one byte every 100 ms", "its slot is free at write_ms and two ticks", on_server(c2_write_rate)))
    c.append(("C2", "63 slow readers of a 262,144-byte asset; an honest client", "slots back at write_ms; waits, 503, late < 1 s", c2_slow_readers))
    c.append(("C3", "every slot holds an unfinished request", "503 at once; 200 after head_ms; all told 408", on_server(c3_half_requests)))
    c.append(("C3", "every slot holds a connection idle for quiet_ms", "200 at once: one gives way", on_server(c3_idle_gives_way, idle_ms=60000)))
    c.append(("C3", "a client that asks every 10 ms, 63 unfinished requests", "it loses nothing; newcomers 503", on_server(c3_active_stays, requests=1000000)))
    c.append(("C5", "more clients than slots and spare slots", "all answered, the last from the backlog", on_server(c5_beyond_spare)))
    c.append(("C6", "fewer descriptors than slots", "a status that is not 0, before it says it listens", c6_too_few_descriptors))
    c.append(("C7", "one connection asks for ever", "closed after `requests`, and says so", on_server(c7_requests)))
    c.append(("B14", "Expect: 100-continue, then the body", "100, then 200 with the body", on_server(b14_continue_then_body)))
    c.append(("B9", "chunked: a chunk size above the limit of one chunk", "413, closed",
              on_server(chunked_too_much(b"10000000\r\n"))))
    c.append(("B9", "chunked: a chunk size with 6,000 leading zeros", "413, closed",
              on_server(chunked_too_much(b"0" * 6000 + b"3\r\nabc\r\n0\r\n\r\n"))))
    c.append(("B9", "chunked: a chunk extension of 6,000 bytes", "413, closed",
              on_server(chunked_too_much(b"3;x=" + b"y" * 6000 + b"\r\nabc\r\n0\r\n\r\n"))))
    c.append(("B9", "chunked: a trailer section of 6,000 bytes", "413, closed",
              on_server(chunked_too_much(b"3\r\nabc\r\n0\r\nX: " + b"y" * 6000 + b"\r\n\r\n"))))
    c.append(("B9", "chunked: a body of 6,000 bytes in chunks of ten", "413, closed",
              on_server(chunked_too_much(b"a\r\n0123456789\r\n" * 600 + b"0\r\n\r\n"))))
    c.append(("B16", "an error answer while 300 kB are still coming", "431, then closed, no reset", on_server(b16_no_reset)))
    c.append(("D2", "40 responses taken in pieces through a 4 kB window", "the bytes of an eager reader", on_server(d2_pieces)))
    c.append(("D3", "200 interrupting signals while a client asks", "every request answered", on_server(d3_signals, requests=1000000)))
    c.append(("D7", "300 connections ended in six ways", "no descriptor more than before", on_server(d7_no_leak)))
    c.append(("D8", "SIGTERM: one idle, one in flight, one late", "closed; answered with close; refused; status 0", d8_stop))
    c.append(("D8", "SIGTERM with a request that never ends", "status 0 at shutdown_ms", d8_grace))
    c.append(("D8", "SIGINT, then SIGTERM", "the request in flight answered; status 0", d8_sigint_twice))
    c.append(("D8", "SIGTERM under 16 clients that read `Connection: close`", "status 0 (requests lost: reported)", d8_paced(0)))
    c.append(("D8", "the same with drain_ms 300", "status 0 and no request lost", d8_paced(300)))
    c.append(("F1", "20,000 pipelined requests on one connection", "another client is answered within 250 ms", on_server(fair_flood, requests=1000000)))
    return c


def run_case(i, exe, lim, only):
    """Case `i` of the table: its row (None when `--only` leaves it out), and the servers that died in it."""
    item, what, asked, run = all_cases()[i]
    if only and item not in only:
        return None, []
    del DIED[:]
    t = time.time()
    try:
        ok, saw = run(exe, lim)
    except (OSError, EOFError) as e:
        ok, saw = False, "the case could not connect, send or read: %s" % type(e).__name__
    return ({"item": item, "case": what, "asked": asked, "seen": saw, "meets": bool(ok),
             "seconds": round(time.time() - t, 2)}, list(DIED))


def all_cases():
    return cases() + (cases_v2() if V2[0] else [])


def main():
    a = sys.argv[1:]
    if "-h" in a or "--help" in a:
        print(__doc__)
        return

    def opt(name, default):
        return a[a.index(name) + 1] if name in a else default

    exe = os.path.abspath(opt("--exe", MODEL))
    lim = dict(LIMITS)
    for i, x in enumerate(a):
        if x == "--limit":
            k, v = a[i + 1].split("=")
            lim[k] = int(v)
    only = set(opt("--only", "").split(",")) - {""}
    V2[0] = "--v1" not in a
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    print("hostile clients, limits and the system interface (notes/httpd-production.md C, D)   %s" % stamp)
    print("server %s" % os.path.relpath(exe, ROOT))
    probe_srv = Server(exe, lim)
    if probe_srv.port is None:
        print("the server did not say where it listens: %r" % probe_srv.first)
        probe_srv.stop()
        sys.exit(2)
    probe_srv.stop()
    rows = []
    jobs = int(opt("-j", "1"))
    n = len(all_cases())
    if jobs > 1:
        import multiprocessing
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            done = pool.starmap(run_case, [(i, exe, lim, only) for i in range(n)], chunksize=1)
    else:
        done = (run_case(i, exe, lim, only) for i in range(n))
    for row, died in done:
        if row is None:
            continue
        DIED.extend(d for d in died if d not in DIED)
        rows.append(row)
        r = rows[-1]
        print("%-4s %s  %-56s asked: %-46s seen: %s" % (r["item"], "meets" if r["meets"] else "NOT  ", r["case"], r["asked"], r["seen"]), flush=True)
    by = {}
    for r in rows:
        k = by.setdefault(r["item"][0], [0, 0])
        k[1] += 1
        k[0] += r["meets"]
    names = {"A": "what a program writes", "B": "protocol", "C": "limits and time", "D": "system interface", "F": "fairness",
             "G": "operations"}
    print("; ".join("%s %d of %d" % (names.get(k, k), v[0], v[1]) for k, v in sorted(by.items()))
          + "; all %d of %d" % (sum(r["meets"] for r in rows), len(rows)))
    if DIED:
        print("THE SERVER DIED in: " + ", ".join(DIED))
    path = opt("--json", "")
    if path:
        doc = {"updated": stamp, "server": exe, "limits": lim, "cases": len(rows), "meeting": sum(r["meets"] for r in rows),
               "rows": rows, "died": DIED, "command": "python3 demos/httpd/hostile.py"}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(doc, f, indent=1)
        os.replace(path + ".tmp", path)
    sys.exit(3 if DIED else 0)


if __name__ == "__main__":
    main()
