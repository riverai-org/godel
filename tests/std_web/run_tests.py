#!/usr/bin/env python3
"""End-to-end test suite for `std.web`, `std.html`, and `.get!` / `.add_route!` / `html!` macros.

Tests:
  1. Hygiene & Formal Verification (`0 ! Div`, `0` axioms, `0` sorry, `fmt --check`,
     `lint --strict`, `reorganize_godelc_stages.py --check`, `godel prove --no-cache
     --strict-slow --slow-vc-ms 500`).
  2. Typed macro routing (`.add_route!`, `.get!`, `.post!`, `.put!`, `.delete!`),
     automatic `FromParam` type inference, `400` on invalid/overflowing params,
     `405` + `Allow` header, `404`, `Context` query/header/body, `Response` helpers,
     and `Router.handle_raw`.
  3. Negative compile-time rejection tests (wrong handler arity, missing `FromParam`,
     malformed route paths, duplicate `:param`, invalid HTTP method, mismatched/unclosed
     `html!` tags).
  4. Adversarial XSS test suite (`<script>alert(1)</script>`, attribute breakout,
     `JaVaScRiPt:`, `&#10;javascript:`, `vbscript:`, `data:text/html`, nested `Html`
     composition without double-escaping, void elements, `Html.trusted_raw`).
  5. Live loopback TCP HTTP/1.1 server smoke test (`Router.serve_listener`).

Usage:
  GODEL=/path/to/godel_with_web python3 tests/std_web/run_tests.py
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin/godel"))).resolve()

OWNED_GL_FILES = [
    "std/html.gl",
    "std/web.gl",
    "godelc/front/parse_web_html.gl",
    "godelc/front/parse_expr.gl",
]

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
DIV_DECL_RE = re.compile(r"^\s*(?:fn|def|inline\s+fn)\b[^\n]*!.*\bDiv\b", re.MULTILINE)
AXIOM_RE = re.compile(r"^\s*axiom\b", re.MULTILINE)
SORRY_RE = re.compile(r"^\s*sorry\b", re.MULTILINE)


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run(cmd: list[str], cwd: Path = ROOT, timeout: float = 120.0) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout)
    dt_ms = (time.monotonic() - t0) * 1000.0
    return p.returncode, strip_ansi(p.stdout), strip_ansi(p.stderr), dt_ms


def must(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_hygiene_and_prove() -> None:
    print("[1/5] Checking hygiene, stage layout, fmt, lint, and 100% formal verification...")
    rc, out, err, _ = run([sys.executable, "scripts/reorganize_godelc_stages.py", "--check"])
    must(rc == 0, f"reorganize_godelc_stages.py --check failed:\n{out}\n{err}")

    for rel in OWNED_GL_FILES:
        src = (ROOT / rel).read_text(encoding="utf-8")
        must(not DIV_DECL_RE.search(src), f"{rel} contains `! Div`")
        must(not AXIOM_RE.search(src), f"{rel} contains `axiom`")
        must(not SORRY_RE.search(src), f"{rel} contains `sorry`")
        rc, out, err, _ = run([str(GODEL), "fmt", "--check", rel])
        must(rc == 0, f"fmt --check failed on {rel}:\n{out}\n{err}")
        rc, out, err, _ = run([str(GODEL), "lint", "--strict", rel])
        must(rc == 0, f"lint --strict failed on {rel}:\n{out}\n{err}")

    rc, out, err, dt = run(
        [
            str(GODEL),
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            *OWNED_GL_FILES,
        ]
    )
    must(rc == 0, f"godel prove failed (rc={rc}):\n{out}\n{err}")
    print(f"  [ok] 4/4 modules 100% verified, 0 slow, 0 lint, 0 ! Div ({dt:.0f} ms)")


def test_typed_routing_and_dispatch(tmp: Path) -> None:
    print("[2/5] Testing typed route extraction (`.get!`, `.add_route!`, `.post!`, `.put!`, `.delete!`), 400/404/405...")
    prog = tmp / "web_routing_test.gl"
    prog.write_text(
        r"""module web_routing_test
import std.io
import std.slice
import std.text
import std.bytes
import std.utf8
import std.html
import std.web

fn get_user(ctx: Context, id: u64) -> Response ! Alloc {
  let page_opt: u64? = ctx.query_as("page")
  let page: u64 = match page_opt {
    Some(p) => p
    None => 0
  }
  var out = Vec.from_slice("user:".as_bytes)
  out = Text.push_dec(out, id)
  out.push(b':')
  out = Text.push_dec(out, page)
  Response.text_bytes(out[..])
}

fn post_item(ctx: Context, org: Utf8Str, item_id: u64) -> Response ! Alloc {
  var out = Vec.from_slice("org=".as_bytes)
  Vec.extend_from_slice(&out, org.as_bytes)
  Vec.extend_from_slice(&out, ",item=".as_bytes)
  out = Text.push_dec(out, item_id)
  match ctx.header("x-token") {
    Some(tok) => {
      Vec.extend_from_slice(&out, ",tok=".as_bytes)
      Vec.extend_from_slice(&out, tok)
    }
    None => ()
  }
  Response.text_bytes(out[..])
}

fn create_user(ctx: Context) -> Response ! Alloc {
  match ctx.body_utf8 {
    Some(b) => Response.status_bytes(201, "text/plain; charset=utf-8", b.as_bytes)
    None => Response.bad_request("invalid utf-8")
  }
}

fn put_flag(ctx: Context, enabled: bool) -> Response ! Alloc {
  if enabled { Response.text("flag:true") } else { Response.text("flag:false") }
}

fn del_delta(ctx: Context, delta: i64) -> Response ! Alloc {
  var out = Vec.from_slice("delta:".as_bytes)
  out = Text.push_int(out, delta)
  Response.text_bytes(out[..])
}

fn get_blob(ctx: Context, own name: Vec<u8>) -> Response ! Alloc {
  Response.text_owned(name)
}

fn get_search(ctx: Context) -> Response ! Alloc {
  let Some(q) = ctx.query_decoded("q") else {
    return Response.bad_request("bad query")
  }
  Response.text_owned(q)
}

fn get_small_ints(ctx: Context, a: i8, b: i16) -> Response ! Alloc {
  let page: Html = html! { <span data-a={a} data-b={b}>{a}":"{b}</span> }
  Response.html(page)
}

fn get_marker(ctx: Context) -> Response ! Alloc = Response.text("from-get").with_header("X-Handler", "get")

fn head_marker(ctx: Context) -> Response ! Alloc = Response.text("from-head-custom").with_header("X-Handler", "head")

fn get_param_marker(ctx: Context, id: u64) -> Response ! Alloc {
  var out = Vec.from_slice("get-".as_bytes)
  out = Text.push_dec(out, id)
  Response.text_bytes(out[..]).with_header("X-Handler", "get-param")
}

fn head_param_marker(ctx: Context, id: u64) -> Response ! Alloc {
  var out = Vec.from_slice("head-".as_bytes)
  out = Text.push_dec(out, id)
  Response.text_bytes(out[..]).with_header("X-Handler", "head-param")
}

fn has_header_str(r: Response, name: str, val: str) -> bool {
  match r.header(name) {
    Some(v) => Bytes.eq_str(v, val)
    None => false
  }
}

fn is_port_ok(r: Result<u16, str>, expected: u16) -> bool {
  match r {
    Ok(p) => p == expected
    Err(_) => false
  }
}

fn is_port_err(r: Result<u16, str>) -> bool {
  match r {
    Ok(_) => false
    Err(_) => true
  }
}

fn is_serve_err(r: Result<u64, str>) -> bool {
  match r {
    Ok(_) => false
    Err(_) => true
  }
}

fn eq_body(r: Response, s: str) -> bool = Bytes.eq_str(r.body[..], s)

fn contains_bytes(hay: Slice<u8>, needle: Slice<u8>) -> bool {
  if needle.len == 0 {
    return true
  }
  if needle.len > hay.len {
    return false
  }
  var i: usize = 0
  while i + needle.len <= hay.len
      invariant hi: i <= hay.len
      decreases hay.len - i {
    if Bytes.eq(hay[i..i + needle.len], needle) {
      return true
    }
    i += 1
  }
  false
}

fn count_bytes_occ(hay: Slice<u8>, needle: Slice<u8>) -> usize {
  if needle.len == 0 or needle.len > hay.len {
    return 0
  }
  var count: usize = 0
  var i: usize = 0
  while i + needle.len <= hay.len
      invariant hi: i <= hay.len
      decreases hay.len - i {
    if Bytes.eq(hay[i..i + needle.len], needle) {
      count += 1
    }
    i += 1
  }
  count
}

fn main() ! {IO, Alloc} {
  let app = Web.router()
    .get!("/users/:id", get_user)
    .add_route!("POST", "/orgs/:org/items/:item_id", post_item)
    .post!("/users", create_user)
    .put!("/flags/:enabled", put_flag)
    .delete!("/delta/:delta", del_delta)
    .get!("/ping/:n", (_ctx, n: u64) => Response.text_bytes(Text.push_dec(Vec.new(), n + 1)[..]))
    .get!("/blobs/:name", get_blob)
    .get!("/search", get_search)
    .get!("/small/:a/:b", get_small_ints)
    .get!("/esc/\u{3A}id", get_user)
    .get!("/esc2/\x3Aid", get_user)
    .get!("/head-after", get_marker)
    .head!("/head-after", head_marker)
    .head!("/head-before", head_marker)
    .get!("/head-before", get_marker)
    .head!("/phead/:id", head_param_marker)
    .get!("/phead/:uid", get_param_marker)
    .get!("/phead/static", get_marker)

  assert(app.route_count == 18)

  // Valid u64 param + typed query_as
  let r1 = app.handle("GET", "/users/42?page=7")
  assert(r1.status == 200)
  assert(eq_body(r1, "user:42:7"))

  // Max u64 boundary
  let r_max = app.handle("GET", "/users/18446744073709551615")
  assert(r_max.status == 200)
  assert(eq_body(r_max, "user:18446744073709551615:0"))

  // Non-numeric -> 400 Bad Request
  let r_abc = app.handle("GET", "/users/abc")
  assert(r_abc.status == 400)

  // Overflow (> u64.max) -> 400 Bad Request
  let r_ovf1 = app.handle("GET", "/users/99999999999999999999999")
  assert(r_ovf1.status == 400)
  let r_ovf2 = app.handle("GET", "/users/18446744073709551616")
  assert(r_ovf2.status == 400)

  // Wrong method on existing path -> 405 Method Not Allowed with Allow header
  let r_405 = app.handle("DELETE", "/users/42")
  assert(r_405.status == 405)
  let allow_ok = match r_405.header("Allow") {
    Some(al) => Bytes.eq_str(al, "GET, HEAD")
    None => false
  }
  assert(allow_ok)

  // Unknown path -> 404 Not Found
  let r_404 = app.handle("GET", "/nope")
  assert(r_404.status == 404)

  // Multi-param .add_route! with Utf8Str + u64 + case-insensitive header
  let r_org = app.handle_request("POST", "/orgs/acme/items/99", "X-Token: secret123\r\n".as_bytes, "".as_bytes)
  assert(r_org.status == 200)
  assert(eq_body(r_org, "org=acme,item=99,tok=secret123"))
  let r_org_bad = app.handle("POST", "/orgs/acme/items/notanint")
  assert(r_org_bad.status == 400)

  // 0-param POST with body
  let r_create = app.handle_request("POST", "/users", "".as_bytes, "alice".as_bytes)
  assert(r_create.status == 201)
  assert(eq_body(r_create, "alice"))

  // bool & strict signed i64/i16/i8 extraction (rejects +1, -0, -00)
  let r_flag = app.handle("PUT", "/flags/true")
  assert(r_flag.status == 200 and eq_body(r_flag, "flag:true"))
  let r_flag_bad = app.handle("PUT", "/flags/maybe")
  assert(r_flag_bad.status == 400)
  let r_neg = app.handle("DELETE", "/delta/-12345")
  assert(r_neg.status == 200 and eq_body(r_neg, "delta:-12345"))
  let r_zero = app.handle("DELETE", "/delta/0")
  assert(r_zero.status == 200 and eq_body(r_zero, "delta:0"))
  assert(app.handle("DELETE", "/delta/+1").status == 400)
  assert(app.handle("DELETE", "/delta/-0").status == 400)
  assert(app.handle("DELETE", "/delta/-00").status == 400)

  // i8 / i16 FromParam + ToHtml + ToHtmlAttr instances
  let r_sm = app.handle("GET", "/small/-128/32767")
  assert(r_sm.status == 200 and eq_body(r_sm, "<span data-a=\"-128\" data-b=\"32767\">-128:32767</span>"))
  assert(app.handle("GET", "/small/128/0").status == 400)
  assert(app.handle("GET", "/small/-129/0").status == 400)
  assert(app.handle("GET", "/small/0/32768").status == 400)
  assert(app.handle("GET", "/small/+1/0").status == 400)
  assert(app.handle("GET", "/small/-0/0").status == 400)

  // Percent-decoding in FromParam<Utf8Str>, FromParam<Vec<u8>>, and Context.query_decoded
  let r_pct_utf8 = app.handle_request("POST", "/orgs/hello%20world/items/7", "".as_bytes, "".as_bytes)
  assert(r_pct_utf8.status == 200 and eq_body(r_pct_utf8, "org=hello world,item=7"))
  let r_pct_bad_utf8 = app.handle_request("POST", "/orgs/bad%FF/items/7", "".as_bytes, "".as_bytes)
  assert(r_pct_bad_utf8.status == 400)
  let r_pct_vec = app.handle("GET", "/blobs/a%20b%2520c")
  assert(r_pct_vec.status == 200 and eq_body(r_pct_vec, "a b%20c"))
  let r_qdec = app.handle("GET", "/search?q=hello%20world%21")
  assert(r_qdec.status == 200 and eq_body(r_qdec, "hello world!"))
  let r_qbad = app.handle("GET", "/search?q=bad%ZZ")
  assert(r_qbad.status == 400)

  // Path traversal & encoded delimiter guards in Router.handle (matching Http.parse)
  assert(app.handle("GET", "/users/../admin").status == 400)
  assert(app.handle("GET", "/users/..").status == 400)
  assert(app.handle("GET", "/users/./42").status == 400)
  assert(app.handle("GET", "/blobs/a%2fb").status == 400)
  assert(app.handle("GET", "/blobs/a%2Fb").status == 400)
  assert(app.handle("GET", "/blobs/a%2eb").status == 400)
  assert(app.handle("GET", "/blobs/a%5cb").status == 400)
  assert(app.handle("GET", "/blobs/a%00b").status == 400)
  assert(app.handle("GET", "/blobs/a%ZZb").status == 400)

  // Inline lambda handler
  let r_ping = app.handle("GET", "/ping/41")
  assert(r_ping.status == 200 and eq_body(r_ping, "42"))

  // Raw HTTP/1.1 wire dispatch (`Router.handle_raw`), including chunked body decoding
  let raw_req = "GET /users/77?page=3 HTTP/1.1\r\nHost: localhost\r\n\r\n".as_bytes
  let r_raw = app.handle_raw(raw_req)
  assert(r_raw.status == 200 and eq_body(r_raw, "user:77:3"))
  let chunked_req = "POST /users HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nHello\r\n6\r\n World\r\n0\r\n\r\n".as_bytes
  let r_chunked = app.handle_raw(chunked_req)
  assert(r_chunked.status == 201 and eq_body(r_chunked, "Hello World"))

  // RFC 9110 HEAD: accurate Content-Length, zero wire body bytes
  let r_head = app.handle("HEAD", "/users/42")
  assert(r_head.status == 200 and r_head.head_only)
  let head_wire = r_head.to_http1_bytes
  assert(contains_bytes(head_wire[..], "Content-Length: 9\r\n".as_bytes))
  assert(not contains_bytes(head_wire[..], "user:42:0".as_bytes))
  assert(Bytes.eq_str(head_wire[head_wire.len - 4..head_wire.len], "\r\n\r\n"))

  // CRLF validation in status_bytes, tchar + reserved framing guards in with_header
  let r_crlf_ct = Response.status_bytes(200, "text/plain\r\nX-Injected: evil", "ok".as_bytes)
  let crlf_wire = r_crlf_ct.to_http1_bytes
  assert(not contains_bytes(crlf_wire[..], "X-Injected".as_bytes))
  assert(contains_bytes(crlf_wire[..], "Content-Type: text/plain; charset=utf-8\r\n".as_bytes))

  let r_hdrs = Response.text("hi")
    .with_header("X-Valid-Hdr", "v1")
    .with_header("Bad Name", "nope")
    .with_header("X-Colon:Bad", "nope")
    .with_header("Content-Length", "999")
    .with_header("Transfer-Encoding", "chunked")
    .with_header("Connection", "keep-alive")
    .with_header("Content-Type", "text/csv")
  let hdr_wire = r_hdrs.to_http1_bytes
  assert(contains_bytes(hdr_wire[..], "X-Valid-Hdr: v1\r\n".as_bytes))
  assert(not contains_bytes(hdr_wire[..], "Bad Name".as_bytes))
  assert(not contains_bytes(hdr_wire[..], "X-Colon:Bad".as_bytes))
  assert(not contains_bytes(hdr_wire[..], "999".as_bytes))
  assert(not contains_bytes(hdr_wire[..], "Transfer-Encoding".as_bytes))
  assert(not contains_bytes(hdr_wire[..], "keep-alive".as_bytes))
  assert(contains_bytes(hdr_wire[..], "Content-Type: text/csv\r\n".as_bytes))
  assert(count_bytes_occ(hdr_wire[..], "Content-Type:".as_bytes) == 1)
  assert(count_bytes_occ(hdr_wire[..], "Content-Length:".as_bytes) == 1)
  assert(count_bytes_occ(hdr_wire[..], "Connection:".as_bytes) == 1)

  // Redirect & CRLF injection protection
  let r_redir = Response.redirect("/login")
  assert(r_redir.status == 302)
  let loc_ok = match r_redir.header("location") {
    Some(l) => Bytes.eq_str(l, "/login")
    None => false
  }
  assert(loc_ok)
  let r_evil = Response.redirect("/bad\r\nSet-Cookie: pwn=1")
  let evil_neutralized = match r_evil.header("location") {
    Some(l) => Bytes.eq_str(l, "/")
    None => false
  }
  assert(evil_neutralized)

  // Escaped route parameter markers (\u{3A} / \x3A == ':') match runtime RadixRouter identically
  let r_esc_u = app.handle("GET", "/esc/42?page=5")
  assert(r_esc_u.status == 200 and eq_body(r_esc_u, "user:42:5"))
  assert(app.handle("GET", "/esc/notanint").status == 400)
  let r_esc_x = app.handle("GET", "/esc2/99")
  assert(r_esc_x.status == 200 and eq_body(r_esc_x, "user:99:0"))

  // Explicit .head! handler preserved regardless of .get! / .head! registration order
  let r_ha_get = app.handle("GET", "/head-after")
  assert(r_ha_get.status == 200 and eq_body(r_ha_get, "from-get") and has_header_str(r_ha_get, "X-Handler", "get"))
  let r_ha_head = app.handle("HEAD", "/head-after")
  assert(r_ha_head.status == 200 and r_ha_head.head_only and has_header_str(r_ha_head, "X-Handler", "head"))
  let r_ha_wire = r_ha_head.to_http1_bytes
  assert(contains_bytes(r_ha_wire[..], "Content-Length: 16\r\n".as_bytes))
  assert(Bytes.eq_str(r_ha_wire[r_ha_wire.len - 4..r_ha_wire.len], "\r\n\r\n"))

  let r_hb_get = app.handle("GET", "/head-before")
  assert(r_hb_get.status == 200 and eq_body(r_hb_get, "from-get") and has_header_str(r_hb_get, "X-Handler", "get"))
  let r_hb_head = app.handle("HEAD", "/head-before")
  assert(r_hb_head.status == 200 and r_hb_head.head_only and has_header_str(r_hb_head, "X-Handler", "head"))
  let r_hb_wire = r_hb_head.to_http1_bytes
  assert(contains_bytes(r_hb_wire[..], "Content-Length: 16\r\n".as_bytes))
  assert(Bytes.eq_str(r_hb_wire[r_hb_wire.len - 4..r_hb_wire.len], "\r\n\r\n"))
  let r_hb_405 = app.handle("DELETE", "/head-before")
  assert(r_hb_405.status == 405 and has_header_str(r_hb_405, "Allow", "GET, HEAD"))

  // Parameterized explicit .head! preserved even when .get! uses different param name, without shadowing static sibling
  let r_ph_head = app.handle("HEAD", "/phead/42")
  assert(r_ph_head.status == 200 and r_ph_head.head_only and has_header_str(r_ph_head, "X-Handler", "head-param"))
  let r_ph_get = app.handle("GET", "/phead/42")
  assert(r_ph_get.status == 200 and eq_body(r_ph_get, "get-42") and has_header_str(r_ph_get, "X-Handler", "get-param"))
  let r_ph_static_head = app.handle("HEAD", "/phead/static")
  assert(r_ph_static_head.status == 200 and r_ph_static_head.head_only and has_header_str(r_ph_static_head, "X-Handler", "get"))

  // Loopback bind address validation (Web.parse_port & Router.serve reject non-loopback hosts)
  assert(is_port_ok(Web.parse_port("127.0.0.1:8080"), 8080))
  assert(is_port_ok(Web.parse_port("localhost:8080"), 8080))
  assert(is_port_ok(Web.parse_port("LOCALHOST:0"), 0))
  assert(is_port_err(Web.parse_port("0.0.0.0:8080")))
  assert(is_port_err(Web.parse_port(":8080")))
  assert(is_port_err(Web.parse_port("192.168.1.1:8080")))
  assert(is_port_err(Web.parse_port("127.0.0.1:65536")))
  assert(is_port_err(Web.parse_port("127.0.0.1")))
  assert(is_serve_err(app.serve("0.0.0.0:8080")))
  assert(is_serve_err(app.serve(":8080")))
  assert(is_serve_err(app.serve("192.168.1.1:8080")))

  // parse_u64_strict round-trip
  assert(parse_u64_roundtrip_check(0) == Some(0))
  assert(parse_u64_roundtrip_check(42) == Some(42))
  assert(parse_u64_roundtrip_check(18446744073709551615) == Some(18446744073709551615))

  println("ROUTING_OK")
}
""",
        encoding="utf-8",
    )
    rc, out, err, dt = run([str(GODEL), "run", "--color=never", str(prog)])
    must(rc == 0 and "ROUTING_OK" in out, f"web_routing_test failed (rc={rc}):\n{out}\n{err}")
    print(f"  [ok] Typed routing, 400/404/405, Context, Response, handle_raw passed ({dt:.0f} ms)")


def test_negative_compile_errors(tmp: Path) -> None:
    print("[3/5] Testing negative compile-time rejections (arity, FromParam, malformed routes, mismatched HTML tags)...")
    cases: list[tuple[str, str, list[str]]] = [
        (
            "wrong_arity_too_few",
            """module neg_arity_few
import std.web
fn h(ctx: Context) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("/users/:id", h)
}
""",
            ["error"],
        ),
        (
            "wrong_arity_too_many",
            """module neg_arity_many
import std.web
fn h(ctx: Context, a: u64, b: u64) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("/users/:id", h)
}
""",
            ["error"],
        ),
        (
            "non_from_param_type",
            """module neg_no_fromparam
import std.web
struct Custom { x: u64 }
fn h(ctx: Context, c: Custom) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("/users/:c", h)
}
""",
            ["FromParam", "Custom"],
        ),
        (
            "missing_leading_slash",
            """module neg_no_slash
import std.web
fn h(ctx: Context, id: u64) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("users/:id", h)
}
""",
            ["must start with '/'"],
        ),
        (
            "empty_double_slash_segment",
            """module neg_double_slash
import std.web
fn h(ctx: Context, id: u64) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("/users//posts/:id", h)
}
""",
            ["empty '//'"],
        ),
        (
            "duplicate_param_name",
            """module neg_dup_param
import std.web
fn h(ctx: Context, a: u64, b: u64) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("/users/:id/:id", h)
}
""",
            ["duplicate parameter ':id'"],
        ),
        (
            "invalid_param_ident",
            """module neg_bad_param_ident
import std.web
fn h(ctx: Context, id: u64) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("/users/:123", h)
}
""",
            ["valid identifier after ':'"],
        ),
        (
            "invalid_http_method",
            """module neg_bad_method
import std.web
fn h(ctx: Context) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().add_route!("BOGUS", "/x", h)
}
""",
            ["invalid HTTP method"],
        ),
        (
            "non_literal_http_method",
            """module neg_non_lit_method
import std.web
fn h(ctx: Context) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let m = "GET"
  let _app = Web.router().add_route!(m, "/x", h)
}
""",
            ["must be a string literal"],
        ),
        (
            "forbidden_script_tag",
            """module neg_html_script
import std.html
fn main() ! Alloc {
  let _p: Html = html! { <script>"alert(1)"</script> }
}
""",
            ["forbidden HTML element", "Html.trusted_raw"],
        ),
        (
            "forbidden_script_tag_upper",
            """module neg_html_script_upper
import std.html
fn main() ! Alloc {
  let _p: Html = html! { <SCRIPT>"alert(1)"</SCRIPT> }
}
""",
            ["forbidden HTML element", "Html.trusted_raw"],
        ),
        (
            "forbidden_style_tag",
            """module neg_html_style
import std.html
fn main() ! Alloc {
  let _p: Html = html! { <style>"body{color:red}"</style> }
}
""",
            ["forbidden HTML element", "Html.trusted_raw"],
        ),
        (
            "forbidden_srcdoc_attr",
            """module neg_html_srcdoc
import std.html
fn main() ! Alloc {
  let _p: Html = html! { <iframe srcdoc="<script>alert(1)</script>"/> }
}
""",
            ["srcdoc", "Html.trusted_raw"],
        ),
        (
            "forbidden_onclick_attr",
            """module neg_html_onclick
import std.html
fn main() ! Alloc {
  let _p: Html = html! { <button onclick="alert(1)">"go"</button> }
}
""",
            ["forbidden inline event attribute", "Html.trusted_raw"],
        ),
        (
            "forbidden_onerror_attr_ci",
            """module neg_html_onerror_ci
import std.html
fn main() ! Alloc {
  let _p: Html = html! { <img src="/x.png" OnErRoR="alert(1)"/> }
}
""",
            ["forbidden inline event attribute", "Html.trusted_raw"],
        ),
        (
            "mismatched_html_tag",
            """module neg_html_mismatch
import std.html
fn main() ! Alloc {
  let _p: Html = html! { <div></span> }
}
""",
            ["mismatched closing HTML tag '</span>', expected '</div>'"],
        ),
        (
            "nested_mismatched_html_tag",
            """module neg_html_nested_mismatch
import std.html
fn main() ! Alloc {
  let _p: Html = html! { <div><span></div> }
}
""",
            ["mismatched closing HTML tag '</div>', expected '</span>'"],
        ),
        (
            "unclosed_html_tag",
            """module neg_html_unclosed
import std.html
fn main() ! Alloc {
  let _p: Html = html! { <div><span>"hi"</span> }
}
""",
            ["unclosed HTML tag '<div>'"],
        ),
        (
            "escaped_colon_arity_mismatch_u",
            """module neg_esc_u_arity
import std.web
fn h(ctx: Context) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("/users/\\u{3A}id", h)
}
""",
            ["error"],
        ),
        (
            "escaped_colon_arity_mismatch_x",
            """module neg_esc_x_arity
import std.web
fn h(ctx: Context) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("/users/\\x3Aid", h)
}
""",
            ["error"],
        ),
        (
            "invalid_route_unicode_surrogate",
            """module neg_route_bad_u_surrogate
import std.web
fn h(ctx: Context) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("/users/\\u{D800}", h)
}
""",
            ["bad escape \\u{...}"],
        ),
        (
            "invalid_route_unicode_overflow",
            """module neg_route_bad_u_ovf
import std.web
fn h(ctx: Context) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("/users/\\u{110000}", h)
}
""",
            ["bad escape \\u{...}"],
        ),
        (
            "invalid_route_hex_escape",
            """module neg_route_bad_x
import std.web
fn h(ctx: Context) -> Response ! Alloc = Response.text("ok")
fn main() ! Alloc {
  let _app = Web.router().get!("/users/\\xZZ", h)
}
""",
            ["bad escape"],
        ),
        (
            "invalid_html_attr_unicode_surrogate",
            """module neg_html_bad_u
import std.html
fn main() ! Alloc {
  let _p: Html = html! { <div title="bad\\u{D800}"/> }
}
""",
            ["bad escape \\u{...}"],
        ),
        (
            "invalid_html_attr_hex_escape",
            """module neg_html_bad_x
import std.html
fn main() ! Alloc {
  let _p: Html = html! { <div title="bad\\xZZ"/> }
}
""",
            ["bad escape"],
        ),
    ]

    for name, src, needles in cases:
        f = tmp / f"{name}.gl"
        f.write_text(src, encoding="utf-8")
        rc, out, err, _ = run([str(GODEL), "check", "--no-cache", "--color=never", str(f)])
        combined = out + "\n" + err
        must(rc != 0, f"negative case '{name}' unexpectedly compiled cleanly!\n{combined}")
        for needle in needles:
            must(
                needle in combined,
                f"negative case '{name}' failed without expected diagnostic '{needle}':\n{combined}",
            )
    print(f"  [ok] {len(cases)}/{len(cases)} negative compile-time cases cleanly rejected")


def test_adversarial_xss_html(tmp: Path) -> None:
    print("[4/5] Testing adversarial XSS defense, URL scheme guard, void tags, and nested `Html` composition...")
    prog = tmp / "html_xss_test.gl"
    prog.write_text(
        r'''module html_xss_test
import std.io
import std.slice
import std.text
import std.bytes
import std.html

fn eq_html(h: Html, expected: str) -> bool = Bytes.eq_str(h.as_bytes, expected)

// Finding 5: parser non-interference for `html ! Alloc` and `Mod.get ! Alloc`
spec fn mk_ty(html: Type) -> Type = (x: u64) -> html ! Alloc

struct FakeMod: Data {
  get: Type
}

spec fn mk_mod_ty(m: FakeMod) -> Type = (x: u64) -> m.get ! Alloc

fn main() ! {IO, Alloc} {
  let id: u64 = 42
  let evil_script = "<script>alert(1)</script>"
  let evil_attr = "\" onmouseover=\"alert(1)"
  let evil_quote = "O'Reilly & Sons"
  let js_mixed = "JaVaScRiPt:alert(1)"
  let js_entity = "&#10;javascript:alert(1)"
  let js_hex_entity = "&#x09;JaVaScRiPt:alert(1)"
  let js_ws = "  \t\n javascript:alert(1)"
  let vbs = "VbScRiPt:msgbox(1)"
  let data_html = "data:text/html,<script>alert(1)</script>"
  let safe_url = "https://example.com/u?a=1&b=2"

  // 1. Standard card with safe URL + escaped script tag + escaped attribute breakout
  let card: Html = html! {
    <div class="card" data-id={id} title={evil_attr}>
      <h1>{evil_script}</h1>
      <p>{evil_quote}</p>
      <a href={safe_url}>"View Profile"</a>
    </div>
  }
  assert(eq_html(
    card,
    "<div class=\"card\" data-id=\"42\" title=\"&quot; onmouseover=&quot;alert(1)\"><h1>&lt;script&gt;alert(1)&lt;/script&gt;</h1><p>O&#x27;Reilly &amp; Sons</p><a href=\"https://example.com/u?a=1&amp;b=2\">View Profile</a></div>"
  ))

  // 2. URL scheme allowlist XSS guard on href/src/action/data/xlink:href/poster/cite/ping
  let js_long_zeros_dec = "&#0000000000000000106;avascript:alert(1)"
  let js_long_zeros_hex = "&#x000000000000000009;javascript:alert(1)"
  let data_xml = "data:text/xml,<svg onload=alert(1)>"
  let data_js = "data:text/javascript,alert(1)"
  let file_url = "file:///etc/passwd"
  let bad_links: Html = html! {
    <div>
      <a href={js_mixed}>"a"</a>
      <a href={js_entity}>"b"</a>
      <a href={js_hex_entity}>"c"</a>
      <img src={js_ws}/>
      <form action={vbs}><input type="text" disabled/></form>
      <a href={data_html}>"d"</a>
      <a href="javascript:alert(9)">"e"</a>
      <a href={js_long_zeros_dec}>"f"</a>
      <a href={js_long_zeros_hex}>"g"</a>
      <a href={data_xml}>"h"</a>
      <a href={data_js}>"i"</a>
      <a href={file_url}>"j"</a>
      <object data={js_mixed}/>
      <use xlink:href={js_mixed}/>
      <video poster={js_mixed}/>
      <blockquote cite={js_mixed}/>
      <a href="/ok" ping={js_mixed}>"k"</a>
    </div>
  }
  assert(eq_html(
    bad_links,
    "<div><a href=\"about:blank\">a</a><a href=\"about:blank\">b</a><a href=\"about:blank\">c</a><img src=\"about:blank\"/><form action=\"about:blank\"><input type=\"text\" disabled/></form><a href=\"about:blank\">d</a><a href=\"about:blank\">e</a><a href=\"about:blank\">f</a><a href=\"about:blank\">g</a><a href=\"about:blank\">h</a><a href=\"about:blank\">i</a><a href=\"about:blank\">j</a><object data=\"about:blank\"></object><use xlink:href=\"about:blank\"></use><video poster=\"about:blank\"></video><blockquote cite=\"about:blank\"></blockquote><a href=\"/ok\" ping=\"about:blank\">k</a></div>"
  ))

  // 2b. Non-void self-closing `<tag .../>` emits `<tag ...></tag>`, void tags stay `<tag .../>`
  let self_closed: Html = html! { <div class="a"/><span/><br/> }
  assert(eq_html(self_closed, "<div class=\"a\"></div><span></span><br/>"))

  // 2b2. Literal attribute escapes `\xHH` and `\u{...}` decode identically to compiler `unescape` and HTML-escape
  let esc_attr: Html = html! { <div title="a\x3cb\u{3e}\u{2603}\x22c"/> }
  assert(eq_html(esc_attr, "<div title=\"a&lt;b&gt;\u{2603}&quot;c\"></div>"))

  // 2c. Hygiene: outer `__html` local never aliases macro-generated builder
  let __html = "outer"
  let hyg: Html = html! { <p>{__html}</p> }
  assert(eq_html(hyg, "<p>outer</p>"))
  let nested_hyg: Html = html! { <div>{html! { <span>{__html}</span> }}</div> }
  assert(eq_html(nested_hyg, "<div><span>outer</span></div>"))

  // 3. Nested Html composition without double-escaping + explicit Html.trusted_raw + void tags
  let badge: Html = html! { <span class="badge">"Pro"</span> }
  let raw: Html = Html.trusted_raw("<b>bold</b>")
  let page: Html = html! {
    <section>
      {badge}
      <br/>
      <hr/>
      <meta charset="utf-8"/>
      {raw}
    </section>
  }
  assert(eq_html(
    page,
    "<section><span class=\"badge\">Pro</span><br/><hr/><meta charset=\"utf-8\"/><b>bold</b></section>"
  ))

  // 4. Direct verified `html_escape` check: zero raw '<', '>', '"', '\''
  let esc = html_escape("<img src=\"x\" onerror='alert(1)'>".as_bytes)
  for i in 0..esc.len {
    assert(esc[i] != 60 and esc[i] != 62 and esc[i] != 34 and esc[i] != 39)
  }

  // 5. Direct `is_safe_url_attr` checks (strict allowlist + arbitrary leading zeros + &sol;/&bsol;)
  assert(not is_safe_url_attr("javascript:alert(1)".as_bytes))
  assert(not is_safe_url_attr("JaVaScRiPt:alert(1)".as_bytes))
  assert(not is_safe_url_attr("&#10;javascript:alert(1)".as_bytes))
  assert(not is_safe_url_attr("&#0000000000000000106;avascript:alert(1)".as_bytes))
  assert(not is_safe_url_attr("&#x000000000000000009;javascript:alert(1)".as_bytes))
  assert(not is_safe_url_attr("javascript&colon;alert(1)".as_bytes))
  assert(not is_safe_url_attr("vbscript:1".as_bytes))
  assert(not is_safe_url_attr("data:text/html,hi".as_bytes))
  assert(not is_safe_url_attr("data:text/xml,<svg/>".as_bytes))
  assert(not is_safe_url_attr("data:text/javascript,1".as_bytes))
  assert(not is_safe_url_attr("file:///etc/passwd".as_bytes))
  assert(not is_safe_url_attr("foo&bsol;bar:baz".as_bytes))
  assert(is_safe_url_attr("http://godel.dev/docs".as_bytes))
  assert(is_safe_url_attr("https://godel.dev/docs".as_bytes))
  assert(is_safe_url_attr("mailto:dev@godel.dev".as_bytes))
  assert(is_safe_url_attr("tel:+15551234".as_bytes))
  assert(is_safe_url_attr("/users/42".as_bytes))
  assert(is_safe_url_attr("users/42?a=b:c".as_bytes))
  assert(is_safe_url_attr("foo&sol;bar:baz".as_bytes))
  assert(is_safe_url_attr("#section:1".as_bytes))

  // 6. Non-interference: plain `html` identifier & normal `.get` method remain unaffected
  let html: u64 = 123
  assert(html == 123)

  println("XSS_OK")
}
''',
        encoding="utf-8",
    )
    rc, out, err, dt = run([str(GODEL), "run", "--color=never", str(prog)])
    must(rc == 0 and "XSS_OK" in out, f"html_xss_test failed (rc={rc}):\n{out}\n{err}")
    print(f"  [ok] Adversarial XSS, URL scheme guard, void tags, and nested Html passed ({dt:.0f} ms)")


def http_roundtrip(port: int, raw_request: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(raw_request)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)


def test_live_tcp_smoke(tmp: Path) -> None:
    print("[5/5] Testing live loopback TCP HTTP/1.1 server (`Router.serve_listener`)...")
    srv_src = tmp / "web_tcp_server.gl"
    srv_bin = tmp / "web_tcp_server"
    srv_src.write_text(
        """module web_tcp_server
import std.io
import std.slice
import std.text
import std.html
import std.web

fn get_user(ctx: Context, id: u64) -> Response ! Alloc {
  let page: Html = html! {
    <div data-id={id}>
      <h1>{id}</h1>
      <a href="javascript:alert(1)">"safe"</a>
    </div>
  }
  Response.html(page)
}

fn get_echo(ctx: Context) -> Response ! Alloc {
  let msg = match ctx.query("msg") {
    Some(m) => m
    None => "empty".as_bytes
  }
  let page: Html = html! { <p>{msg}</p> }
  Response.html(page)
}

fn main() ! {IO, Alloc} {
  let app = Web.router()
    .get!("/users/:id", get_user)
    .get!("/echo", get_echo)

  let listener = tcp_listen(0)
  if listener < 0 {
    exit(1)
  }
  let port = tcp_port(listener)
  println(f"PORT={port}")
  let served = app.serve_listener(listener, 5, 5000)
  tcp_close(listener)
  if served != 5 {
    exit(2)
  }
}
""",
        encoding="utf-8",
    )

    rc, out, err, _ = run([str(GODEL), "build", "--no-cache", str(srv_src), "-o", str(srv_bin)])
    must(rc == 0 and srv_bin.exists(), f"failed to build TCP smoke server:\n{out}\n{err}")

    proc = subprocess.Popen(
        [str(srv_bin)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        port_line = proc.stdout.readline().strip()
        must(port_line.startswith("PORT="), f"unexpected server startup line: {port_line!r}")
        port = int(port_line.split("=", 1)[1])

        # 1. Valid GET /users/42 -> 200 HTML with sanitized href
        r1 = http_roundtrip(port, b"GET /users/42 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").decode("utf-8")
        must("HTTP/1.1 200 OK" in r1, f"bad r1 status: {r1!r}")
        must("Content-Type: text/html; charset=utf-8" in r1, f"bad r1 ct: {r1!r}")
        must('<div data-id="42"><h1>42</h1><a href="about:blank">safe</a></div>' in r1, f"bad r1 body: {r1!r}")

        # 2. Invalid GET /users/abc -> 400 Bad Request
        r2 = http_roundtrip(port, b"GET /users/abc HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").decode("utf-8")
        must("HTTP/1.1 400 Bad Request" in r2, f"bad r2: {r2!r}")

        # 3. Wrong method DELETE /users/42 -> 405 Method Not Allowed + Allow: GET, HEAD
        r3 = http_roundtrip(port, b"DELETE /users/42 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").decode("utf-8")
        must("HTTP/1.1 405 Method Not Allowed" in r3, f"bad r3: {r3!r}")
        must("Allow: GET, HEAD" in r3, f"missing Allow header in r3: {r3!r}")

        # 4. XSS payload in query param -> escaped in HTML body
        r4 = http_roundtrip(port, b"GET /echo?msg=<b>hi</b> HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").decode("utf-8")
        must("HTTP/1.1 200 OK" in r4, f"bad r4: {r4!r}")
        must("<p>&lt;b&gt;hi&lt;/b&gt;</p>" in r4, f"bad r4 escaped body: {r4!r}")

        # 5. RFC 9110 HEAD /users/42 -> 200 OK with accurate Content-Length and ZERO wire body
        r5 = http_roundtrip(port, b"HEAD /users/42 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").decode("utf-8")
        must("HTTP/1.1 200 OK" in r5, f"bad r5 status: {r5!r}")
        expected_body = '<div data-id="42"><h1>42</h1><a href="about:blank">safe</a></div>'
        must(f"Content-Length: {len(expected_body)}\r\n" in r5, f"bad r5 content-length: {r5!r}")
        head_sep = r5.find("\r\n\r\n")
        must(head_sep != -1 and r5[head_sep + 4 :] == "", f"HEAD response must have empty wire body: {r5!r}")

        rc_srv = proc.wait(timeout=10.0)
        stderr_srv = proc.stderr.read() if proc.stderr else ""
        must(rc_srv == 0, f"TCP server exited with {rc_srv}: {stderr_srv}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
    print(f"  [ok] Live loopback TCP HTTP/1.1 smoke test (5/5 requests: 200, 400, 405+Allow, XSS-escaped HTML, HEAD empty-body) passed")


def main() -> int:
    print(f"Running std.web + std.html test suite with GODEL={GODEL}")
    test_hygiene_and_prove()
    with tempfile.TemporaryDirectory(prefix="std_web_test_") as td:
        tmp = Path(td)
        test_typed_routing_and_dispatch(tmp)
        test_negative_compile_errors(tmp)
        test_adversarial_xss_html(tmp)
        test_live_tcp_smoke(tmp)
    print("\nALL std.web + std.html TESTS PASSED (5/5)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
