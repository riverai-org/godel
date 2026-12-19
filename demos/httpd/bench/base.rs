//! The Rust baseline for demos/httpd: the same server written the same way,
//! on `std::net`, no crate.
//!
//!   base serve PORT [MAX]     one thread, poll(2), at most 64 connections
//!   base seq PORT [MAX]       one thread, blocking, one connection at a time
//!
//! Same routes, same framing rules, same buffer sizes, same output byte for
//! byte: `python3 demos/httpd/client.py EXE` passes on it as it does on the
//! Godel server. The parser is demos/httpd/core.gl transcribed function by
//! function. Safe Rust, except the one declaration of `poll`, which
//! `std::net` does not have; every index is checked, as in a checked Godel
//! build, unless the compiler removes the check.
//!
//! No allocation per request: the connections are one array, made once.
//!
//!   rustc -C opt-level=3 -C panic=abort -o base base.rs

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;

const R: usize = 4096;
const W: usize = 4096;
const N: usize = 64;

struct Conn {
    rx: [u8; R],
    rx_len: usize,
    tx: [u8; W],
    tx_len: usize,
}

struct Tables {
    tchar: [bool; 256],
    vchar: [bool; 256],
    fchar: [bool; 256],
    ows: [bool; 256],
    digit: [bool; 256],
    hex: [bool; 256],
}

fn tables() -> Tables {
    let mut t = Tables {
        tchar: [false; 256],
        vchar: [false; 256],
        fchar: [false; 256],
        ows: [false; 256],
        digit: [false; 256],
        hex: [false; 256],
    };
    for c in 0..256usize {
        t.tchar[c] = c == 33
            || (35..=39).contains(&c)
            || c == 42
            || c == 43
            || c == 45
            || c == 46
            || (48..=57).contains(&c)
            || (65..=90).contains(&c)
            || (94..=122).contains(&c)
            || c == 124
            || c == 126;
        t.vchar[c] = (33..=126).contains(&c);
        t.fchar[c] = c == 9 || (32..=126).contains(&c) || c >= 128;
        t.ows[c] = c == 9 || c == 32;
        t.digit[c] = (48..=57).contains(&c);
        t.hex[c] = (48..=57).contains(&c) || (65..=70).contains(&c) || (97..=102).contains(&c);
    }
    t
}

fn scan(cls: &[bool; 256], buf: &[u8], lo: usize) -> usize {
    let mut k = lo;
    while k < buf.len() && cls[buf[k] as usize] {
        k += 1;
    }
    k
}

fn dec_clamped(buf: &[u8], a: usize, b: usize) -> u32 {
    let mut x: u32 = 0;
    for j in a..b {
        x = if x > 99999999 { 1000000000 } else { x * 10 + (buf[j] - 48) as u32 };
    }
    x
}

fn hex_clamped(buf: &[u8], a: usize, b: usize) -> u32 {
    let mut x: u32 = 0;
    for j in a..b {
        let c = buf[j];
        x = if x > 16777215 {
            268435456
        } else {
            x * 16 + (if c <= 57 { c - 48 } else if c <= 70 { c - 55 } else { c - 87 }) as u32
        };
    }
    x
}

enum Outcome<T> {
    Found(T),
    More,
    Bad,
}
use Outcome::*;

#[derive(Clone, Copy)]
struct Acc {
    has_len: bool,
    len: u32,
    chunked: bool,
    close: bool,
}

struct Req {
    m_end: usize,
    t_end: usize,
    minor: u8,
    h_end: usize,
    close: bool,
    total: usize,
}

fn request_line(t: &Tables, buf: &[u8]) -> Outcome<(usize, usize, u8)> {
    let m = scan(&t.tchar, buf, 0);
    if m == buf.len() {
        return More;
    }
    if m == 0 || buf[m] != 32 {
        return Bad;
    }
    let e = scan(&t.vchar, buf, m + 1);
    if e == buf.len() {
        return More;
    }
    if e == m + 1 || buf[e] != 32 {
        return Bad;
    }
    if buf.len() - e < 11 {
        return More;
    }
    if &buf[e + 1..e + 8] != b"HTTP/1." {
        return Bad;
    }
    if buf[e + 8] != 48 && buf[e + 8] != 49 {
        return Bad;
    }
    if buf[e + 9] != 13 || buf[e + 10] != 10 {
        return Bad;
    }
    Found((m, e, buf[e + 8] - 48))
}

fn eq_ci(s: &[u8], word: &[u8]) -> bool {
    s.len() == word.len() && s.iter().zip(word).all(|(a, b)| a.to_ascii_lowercase() == *b)
}

fn headers(t: &Tables, buf: &[u8], start: usize) -> Outcome<(usize, Acc)> {
    let mut pos = start;
    let mut st = Acc { has_len: false, len: 0, chunked: false, close: false };
    while pos < buf.len() {
        let p = pos;
        if buf[p] == 13 {
            if buf.len() - p < 2 {
                return More;
            }
            if buf[p + 1] != 10 {
                return Bad;
            }
            return Found((p, st));
        }
        let c = scan(&t.tchar, buf, p);
        if c == buf.len() {
            return More;
        }
        if c == p || buf[c] != 58 {
            return Bad;
        }
        let v = scan(&t.fchar, buf, c + 1);
        if buf.len() - v < 2 {
            return More;
        }
        if buf[v] != 13 || buf[v + 1] != 10 {
            return Bad;
        }
        let name = &buf[p..c];
        if eq_ci(name, b"content-length") {
            let a = scan(&t.ows, buf, c + 1);
            let b = scan(&t.digit, buf, a);
            let e = scan(&t.ows, buf, b);
            if !(a < b && e == v) {
                return Bad;
            }
            let n = dec_clamped(buf, a, b);
            if n > 999999999 || (st.has_len && st.len != n) {
                return Bad;
            }
            st.has_len = true;
            st.len = n;
        } else if eq_ci(name, b"transfer-encoding") {
            let a = scan(&t.ows, buf, c + 1);
            let b = scan(&t.tchar, buf, a);
            let e = scan(&t.ows, buf, b);
            if !(a < b && e == v && eq_ci(&buf[a..b], b"chunked")) || st.chunked {
                return Bad;
            }
            st.chunked = true;
        } else if eq_ci(name, b"connection") {
            let a = scan(&t.ows, buf, c + 1);
            let b = scan(&t.tchar, buf, a);
            let e = scan(&t.ows, buf, b);
            if a < b && e == v && eq_ci(&buf[a..b], b"close") {
                st.close = true;
            }
        }
        pos = v + 2;
    }
    More
}

fn chunks_end(t: &Tables, buf: &[u8], start: usize) -> Outcome<usize> {
    let mut pos = start;
    while pos < buf.len() {
        let p = pos;
        let hx = scan(&t.hex, buf, p);
        if hx == buf.len() {
            return More;
        }
        if hx == p {
            return Bad;
        }
        let n = hex_clamped(buf, p, hx);
        if n > 268435455 {
            return Bad;
        }
        let n = n as usize;
        if buf.len() - hx < 2 {
            return More;
        }
        if buf[hx] != 13 || buf[hx + 1] != 10 {
            return Bad;
        }
        if buf.len() - (hx + 2) < n + 2 {
            return More;
        }
        if buf[hx + 2 + n] != 13 || buf[hx + 3 + n] != 10 {
            return Bad;
        }
        if n == 0 {
            return Found(hx + 4);
        }
        pos = hx + 4 + n;
    }
    More
}

fn locate(t: &Tables, buf: &[u8]) -> Outcome<Req> {
    let (m, e, v) = match request_line(t, buf) {
        Found(x) => x,
        More => return More,
        Bad => return Bad,
    };
    let (h, acc) = match headers(t, buf, e + 11) {
        Found(x) => x,
        More => return More,
        Bad => return Bad,
    };
    if acc.has_len && acc.chunked {
        return Bad;
    }
    let total = if acc.chunked {
        match chunks_end(t, buf, h + 2) {
            Found(x) => x,
            More => return More,
            Bad => return Bad,
        }
    } else if acc.has_len {
        if buf.len() - (h + 2) < acc.len as usize {
            return More;
        }
        h + 2 + acc.len as usize
    } else {
        h + 2
    };
    Found(Req { m_end: m, t_end: e, minor: v, h_end: h, close: acc.close, total })
}

fn put(tx: &mut [u8; W], len: &mut usize, bytes: &[u8]) {
    tx[*len..*len + bytes.len()].copy_from_slice(bytes);
    *len += bytes.len();
}

fn put_decimal(tx: &mut [u8; W], len: &mut usize, mut x: usize) {
    let mut digits = [b'0'; 20];
    let mut k = 20;
    if x == 0 {
        k = 19;
    }
    while x > 0 {
        k -= 1;
        digits[k] = b'0' + (x % 10) as u8;
        x /= 10;
    }
    put(tx, len, &digits[k..]);
}

fn write_response(tx: &mut [u8; W], len: &mut usize, status: usize, body: &[u8], close: bool) {
    put(tx, len, b"HTTP/1.1 ");
    put_decimal(tx, len, status);
    put(tx, len, b" \r\nContent-Length: ");
    put_decimal(tx, len, body.len());
    put(tx, len, if close { b"\r\nConnection: close\r\n\r\n" } else { b"\r\n\r\n" });
    put(tx, len, body);
}

/// The routes: status, body, close.
fn app<'a>(page: &'a [u8], buf: &'a [u8], r: &Req) -> (usize, &'a [u8], bool) {
    let method = &buf[..r.m_end];
    let target = &buf[r.m_end + 1..r.t_end];
    if method == b"GET" {
        if target == b"/" {
            (200, b"hello from godel\n", false)
        } else if target == b"/static" {
            (200, page, false)
        } else if target == b"/close" {
            (200, b"bye\n", true)
        } else {
            (404, b"not found\n", false)
        }
    } else if method == b"POST" {
        if target == b"/echo" {
            (200, &buf[r.h_end + 2..r.total], false)
        } else {
            (404, b"not found\n", false)
        }
    } else {
        (405, b"method not allowed\n", false)
    }
}

#[derive(PartialEq)]
enum Step {
    WantRead,
    Respond,
    RespondClose,
}

/// `poll` of the example: the response to the request at the front of `rx`, if a whole one is there.
fn step(t: &Tables, page: &[u8], c: &mut Conn) -> Step {
    c.tx_len = 0;
    match locate(t, &c.rx[..c.rx_len]) {
        Found(r) => {
            let res;
            {
                let (status, body, close) = app(page, &c.rx[..c.rx_len], &r);
                if body.len() + 96 <= W {
                    let keep = r.minor == 1 && !r.close && !close;
                    write_response(&mut c.tx, &mut c.tx_len, status, body, !keep);
                    res = if keep { Step::Respond } else { Step::RespondClose };
                } else {
                    write_response(&mut c.tx, &mut c.tx_len, 500, b"", true);
                    res = Step::RespondClose;
                }
            }
            c.rx.copy_within(r.total..c.rx_len, 0);
            c.rx_len -= r.total;
            res
        }
        Bad => {
            write_response(&mut c.tx, &mut c.tx_len, 400, b"", true);
            Step::RespondClose
        }
        More => {
            if c.rx_len == R {
                write_response(&mut c.tx, &mut c.tx_len, 431, b"", true);
                Step::RespondClose
            } else {
                Step::WantRead
            }
        }
    }
}

fn send_all(s: &mut TcpStream, bytes: &[u8]) -> bool {
    s.write_all(bytes).is_ok()
}

/// Read once into the unused part of `rx`. False: the peer closed, or an error.
fn recv_some(s: &mut TcpStream, c: &mut Conn) -> bool {
    loop {
        match s.read(&mut c.rx[c.rx_len..]) {
            Ok(0) => return false,
            Ok(k) => {
                c.rx_len += k;
                return true;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
}

/// One turn: read once, answer every complete request. False: the connection is over.
fn turn(t: &Tables, page: &[u8], s: &mut TcpStream, c: &mut Conn) -> bool {
    if !recv_some(s, c) {
        return false;
    }
    loop {
        let k = step(t, page, c);
        if k == Step::WantRead {
            return true;
        }
        if !send_all(s, &c.tx[..c.tx_len]) || k == Step::RespondClose {
            return false;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

unsafe extern "C" {
    fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
}

const POLLIN: i16 = 1;

fn serve(t: &Tables, page: &[u8], listener: &TcpListener, max: u64) -> u64 {
    let mut conns: Vec<Conn> = (0..N).map(|_| Conn { rx: [0; R], rx_len: 0, tx: [0; W], tx_len: 0 }).collect();
    let mut socks: Vec<Option<TcpStream>> = (0..N).map(|_| None).collect();
    let mut set = [PollFd { fd: -1, events: POLLIN, revents: 0 }; N + 1];
    let mut live = 0usize;
    let mut ended = 0u64;
    loop {
        for i in 0..N {
            set[i] = PollFd { fd: socks[i].as_ref().map_or(-1, |s| s.as_raw_fd()), events: POLLIN, revents: 0 };
        }
        set[N] = PollFd { fd: if live < N { listener.as_raw_fd() } else { -1 }, events: POLLIN, revents: 0 };
        let k = unsafe { poll(set.as_mut_ptr(), (N + 1) as u64, -1) };
        if k < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }
        for i in 0..N {
            if set[i].revents != 0 {
                let over = match socks[i].as_mut() {
                    Some(s) => !turn(t, page, s, &mut conns[i]),
                    None => false,
                };
                if over {
                    socks[i] = None;
                    live -= 1;
                    ended += 1;
                }
            }
        }
        if set[N].revents != 0 && live < N {
            if let Ok((s, _)) = listener.accept() {
                let _ = s.set_nodelay(true);
                let i = socks.iter().position(|x| x.is_none()).unwrap();
                socks[i] = Some(s);
                conns[i].rx_len = 0;
                conns[i].tx_len = 0;
                live += 1;
            }
        }
        if max > 0 && ended >= max {
            break;
        }
    }
    ended
}

fn serve_seq(t: &Tables, page: &[u8], listener: &TcpListener, max: u64) -> u64 {
    let mut c = Box::new(Conn { rx: [0; R], rx_len: 0, tx: [0; W], tx_len: 0 });
    let mut ended = 0u64;
    loop {
        let Ok((mut s, _)) = listener.accept() else { break };
        let _ = s.set_nodelay(true);
        c.rx_len = 0;
        loop {
            let k = step(t, page, &mut c);
            if k == Step::WantRead {
                if !recv_some(&mut s, &mut c) {
                    break;
                }
            } else if !send_all(&mut s, &c.tx[..c.tx_len]) || k == Step::RespondClose {
                break;
            }
        }
        drop(s);
        ended += 1;
        if max > 0 && ended >= max {
            break;
        }
    }
    ended
}

/// `httpd bench` of the Godel server: the same batch, parsed and answered in memory.
fn bench(t: &Tables, page: &[u8], rounds: u64) -> u64 {
    let batch: &[u8] = b"GET / HTTP/1.1\r\nHost: localhost:8080\r\nUser-Agent: load/1.0\r\nAccept: */*\r\n\r\nGET /static HTTP/1.1\r\nHost: localhost:8080\r\nUser-Agent: load/1.0\r\nAccept: */*\r\n\r\nGET / HTTP/1.1\r\nHost: localhost:8080\r\n\r\nPOST /echo HTTP/1.1\r\nHost: localhost:8080\r\nContent-Type: text/plain\r\nContent-Length: 32\r\n\r\n0123456789abcdef0123456789abcdefGET /nope HTTP/1.1\r\nHost: localhost:8080\r\nAccept-Encoding: gzip, deflate\r\nAccept-Language: en\r\n\r\nGET /static HTTP/1.1\r\nHost: localhost:8080\r\n\r\nGET / HTTP/1.1\r\nHost: localhost:8080\r\nUser-Agent: load/1.0\r\nAccept: */*\r\nCookie: a=1; b=2\r\n\r\nPUT /x HTTP/1.1\r\nHost: localhost:8080\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n0\r\n\r\n";
    let mut c = Box::new(Conn { rx: [0; R], rx_len: 0, tx: [0; W], tx_len: 0 });
    let mut total = 0u64;
    for _ in 0..rounds {
        c.rx[c.rx_len..c.rx_len + batch.len()].copy_from_slice(batch);
        c.rx_len += batch.len();
        while step(t, page, &mut c) != Step::WantRead {
            total += c.tx_len as u64;
        }
    }
    total
}

fn make_page() -> [u8; 1024] {
    let mut page = [b'.'; 1024];
    for i in 0..16 {
        let line = format!("{:02} static bytes served from memory by the Godel HTTP demo", i);
        page[64 * i..64 * i + line.len()].copy_from_slice(line.as_bytes());
        page[64 * i + 63] = b'\n';
    }
    page
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "bench" {
        let t = tables();
        let page = make_page();
        println!("bench: response bytes {}", bench(&t, &page, args[2].parse().unwrap_or(0)));
        return;
    }
    if args.len() < 3 || (args[1] != "serve" && args[1] != "seq") {
        eprintln!("usage: base serve PORT [MAX] | base seq PORT [MAX]");
        std::process::exit(2);
    }
    let port: u16 = args[2].parse().unwrap_or(0);
    let max: u64 = if args.len() > 3 { args[3].parse().unwrap_or(0) } else { 0 };
    let t = tables();
    let mut page = [b'.'; 1024];
    for i in 0..16 {
        let line = format!("{:02} static bytes served from memory by the Godel HTTP demo", i);
        page[64 * i..64 * i + line.len()].copy_from_slice(line.as_bytes());
        page[64 * i + 63] = b'\n';
    }
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(_) => {
            eprintln!("base: cannot listen on that port");
            std::process::exit(4);
        }
    };
    println!("listening on 127.0.0.1:{}", listener.local_addr().unwrap().port());
    let ended = if args[1] == "seq" { serve_seq(&t, &page, &listener, max) } else { serve(&t, &page, &listener, max) };
    println!("connections ended: {}", ended);
}
