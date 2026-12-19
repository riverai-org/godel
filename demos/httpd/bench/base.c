/* The C baseline for demos/httpd: the same server written the same way.
 *
 *   base serve PORT [MAX]     one thread, poll(2), at most 64 connections
 *   base seq PORT [MAX]       one thread, blocking, one connection at a time
 *
 * Same routes, same framing rules, same buffer sizes, same output byte for
 * byte: `python3 demos/httpd/client.py EXE` passes on it as it does on the
 * Godel server. The parser is demos/httpd/core.gl transcribed function by
 * function (`scan`, `request_line`, `headers`, `chunks_end`, `body_end`,
 * `locate`, `poll`), with C's habits where they differ: tables are static
 * data, a connection is read into its own buffer without a copy in
 * between, and nothing checks an index.
 *
 * No allocation: the connections are one static array.
 *
 *   cc -O2 -fno-stack-protector -fno-stack-clash-protection -U_FORTIFY_SOURCE -o base base.c
 */
#define _GNU_SOURCE
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define R 4096
#define W 4096
#define N 64

typedef struct {
    uint8_t rx[R];
    size_t rx_len;
    uint8_t tx[W];
    size_t tx_len;
} conn;

static uint8_t tchar_tab[256], vchar_tab[256], fchar_tab[256], ows_tab[256], digit_tab[256], hex_tab[256];

static void tables(void) {
    for (int c = 0; c < 256; c++) {
        tchar_tab[c] = c == 33 || (35 <= c && c <= 39) || c == 42 || c == 43 || c == 45 || c == 46
            || (48 <= c && c <= 57) || (65 <= c && c <= 90) || (94 <= c && c <= 122) || c == 124 || c == 126;
        vchar_tab[c] = 33 <= c && c <= 126;
        fchar_tab[c] = c == 9 || (32 <= c && c <= 126) || 128 <= c;
        ows_tab[c] = c == 9 || c == 32;
        digit_tab[c] = 48 <= c && c <= 57;
        hex_tab[c] = (48 <= c && c <= 57) || (65 <= c && c <= 70) || (97 <= c && c <= 102);
    }
}

static size_t scan(const uint8_t *cls, const uint8_t *buf, size_t len, size_t lo) {
    size_t k = lo;
    while (k < len && cls[buf[k]]) k++;
    return k;
}

static uint32_t dec_clamped(const uint8_t *buf, size_t a, size_t b) {
    uint32_t x = 0;
    for (size_t j = a; j < b; j++) x = x > 99999999 ? 1000000000 : x * 10 + (uint32_t)(buf[j] - 48);
    return x;
}

static uint32_t hex_clamped(const uint8_t *buf, size_t a, size_t b) {
    uint32_t x = 0;
    for (size_t j = a; j < b; j++) {
        uint8_t c = buf[j];
        x = x > 16777215 ? 268435456 : x * 16 + (uint32_t)(c <= 57 ? c - 48 : c <= 70 ? c - 55 : c - 87);
    }
    return x;
}

enum { FOUND, MORE, BAD };

typedef struct {
    int has_len, chunked, close;
    uint32_t len;
} acc;

typedef struct {
    size_t m_end, t_end, h_end, total;
    uint8_t minor;
    int chunked, close;
} req;

static int request_line(const uint8_t *buf, size_t len, size_t *pm, size_t *pt, uint8_t *pv) {
    size_t m = scan(tchar_tab, buf, len, 0);
    if (m == len) return MORE;
    if (m == 0) return BAD;
    if (buf[m] != 32) return BAD;
    size_t t = scan(vchar_tab, buf, len, m + 1);
    if (t == len) return MORE;
    if (t == m + 1) return BAD;
    if (buf[t] != 32) return BAD;
    if (len - t < 11) return MORE;
    if (memcmp(buf + t + 1, "HTTP/1.", 7) != 0) return BAD;
    if (buf[t + 8] != 48 && buf[t + 8] != 49) return BAD;
    if (buf[t + 9] != 13 || buf[t + 10] != 10) return BAD;
    *pm = m;
    *pt = t;
    *pv = (uint8_t)(buf[t + 8] - 48);
    return FOUND;
}

static int eq_ci(const uint8_t *s, size_t n, const char *word) {
    if (strlen(word) != n) return 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t c = s[i];
        if (65 <= c && c <= 90) c = (uint8_t)(c + 32);
        if (c != (uint8_t)word[i]) return 0;
    }
    return 1;
}

static int headers(const uint8_t *buf, size_t len, size_t start, size_t *ph, acc *pacc) {
    size_t pos = start;
    acc st = {0, 0, 0, 0};
    while (pos < len) {
        size_t p = pos;
        if (buf[p] == 13) {
            if (len - p < 2) return MORE;
            if (buf[p + 1] != 10) return BAD;
            *ph = p;
            *pacc = st;
            return FOUND;
        }
        size_t c = scan(tchar_tab, buf, len, p);
        if (c == len) return MORE;
        if (c == p) return BAD;
        if (buf[c] != 58) return BAD;
        size_t v = scan(fchar_tab, buf, len, c + 1);
        if (len - v < 2) return MORE;
        if (buf[v] != 13 || buf[v + 1] != 10) return BAD;
        if (eq_ci(buf + p, c - p, "content-length")) {
            size_t a = scan(ows_tab, buf, len, c + 1);
            size_t b = scan(digit_tab, buf, len, a);
            size_t e = scan(ows_tab, buf, len, b);
            if (!(a < b && e == v)) return BAD;
            uint32_t n = dec_clamped(buf, a, b);
            if (n > 999999999) return BAD;
            if (st.has_len && st.len != n) return BAD;
            st.has_len = 1;
            st.len = n;
        } else if (eq_ci(buf + p, c - p, "transfer-encoding")) {
            size_t a = scan(ows_tab, buf, len, c + 1);
            size_t b = scan(tchar_tab, buf, len, a);
            size_t e = scan(ows_tab, buf, len, b);
            if (!(a < b && e == v && eq_ci(buf + a, b - a, "chunked"))) return BAD;
            if (st.chunked) return BAD;
            st.chunked = 1;
        } else if (eq_ci(buf + p, c - p, "connection")) {
            size_t a = scan(ows_tab, buf, len, c + 1);
            size_t b = scan(tchar_tab, buf, len, a);
            size_t e = scan(ows_tab, buf, len, b);
            if (a < b && e == v && eq_ci(buf + a, b - a, "close")) st.close = 1;
        }
        pos = v + 2;
    }
    return MORE;
}

static int chunks_end(const uint8_t *buf, size_t len, size_t start, size_t *pe) {
    size_t pos = start;
    while (pos < len) {
        size_t p = pos;
        size_t hx = scan(hex_tab, buf, len, p);
        if (hx == len) return MORE;
        if (hx == p) return BAD;
        uint32_t n = hex_clamped(buf, p, hx);
        if (n > 268435455) return BAD;
        if (len - hx < 2) return MORE;
        if (buf[hx] != 13 || buf[hx + 1] != 10) return BAD;
        if (len - (hx + 2) < (size_t)n + 2) return MORE;
        if (buf[hx + 2 + n] != 13 || buf[hx + 3 + n] != 10) return BAD;
        if (n == 0) {
            *pe = hx + 4;
            return FOUND;
        }
        pos = hx + 4 + n;
    }
    return MORE;
}

static int locate(const uint8_t *buf, size_t len, req *r) {
    size_t m, t, h, tot;
    uint8_t v;
    acc a;
    int k = request_line(buf, len, &m, &t, &v);
    if (k != FOUND) return k;
    k = headers(buf, len, t + 11, &h, &a);
    if (k != FOUND) return k;
    if (a.has_len && a.chunked) return BAD;
    if (a.chunked) {
        k = chunks_end(buf, len, h + 2, &tot);
        if (k != FOUND) return k;
    } else if (a.has_len) {
        if (len - (h + 2) < (size_t)a.len) return MORE;
        tot = h + 2 + a.len;
    } else {
        tot = h + 2;
    }
    r->m_end = m;
    r->t_end = t;
    r->minor = v;
    r->h_end = h;
    r->chunked = a.chunked;
    r->close = a.close;
    r->total = tot;
    return FOUND;
}

static void put(conn *c, const void *p, size_t n) {
    memcpy(c->tx + c->tx_len, p, n);
    c->tx_len += n;
}

static void put_decimal(conn *c, size_t x) {
    char digits[20];
    size_t k = 20;
    if (x == 0) digits[--k] = '0';
    while (x > 0) {
        digits[--k] = (char)('0' + x % 10);
        x /= 10;
    }
    put(c, digits + k, 20 - k);
}

static void write_response(conn *c, unsigned status, const uint8_t *body, size_t body_len, int close) {
    put(c, "HTTP/1.1 ", 9);
    put_decimal(c, status);
    put(c, " \r\nContent-Length: ", 19);
    put_decimal(c, body_len);
    if (close) put(c, "\r\nConnection: close\r\n\r\n", 23);
    else put(c, "\r\n\r\n", 4);
    put(c, body, body_len);
}

static uint8_t page[1024];

static int is(const uint8_t *s, size_t n, const char *lit) { return strlen(lit) == n && memcmp(s, lit, n) == 0; }

/* The routes: status, body, close. */
static unsigned app(const uint8_t *buf, const req *r, const uint8_t **body, size_t *body_len, int *close) {
    const uint8_t *method = buf, *target = buf + r->m_end + 1;
    size_t ml = r->m_end, tl = r->t_end - (r->m_end + 1);
    *close = 0;
#define ANSWER(st, lit) do { *body = (const uint8_t *)(lit); *body_len = sizeof(lit) - 1; return st; } while (0)
    if (is(method, ml, "GET")) {
        if (is(target, tl, "/")) ANSWER(200, "hello from godel\n");
        if (is(target, tl, "/static")) {
            *body = page;
            *body_len = sizeof page;
            return 200;
        }
        if (is(target, tl, "/close")) {
            *close = 1;
            ANSWER(200, "bye\n");
        }
        ANSWER(404, "not found\n");
    }
    if (is(method, ml, "POST")) {
        if (is(target, tl, "/echo")) {
            *body = buf + r->h_end + 2;
            *body_len = r->total - (r->h_end + 2);
            return 200;
        }
        ANSWER(404, "not found\n");
    }
    ANSWER(405, "method not allowed\n");
}

enum { WANT_READ, RESPOND, RESPOND_CLOSE };

/* `poll` of the example: the response to the request at the front of rx, if a whole one is there. */
static int step(conn *c) {
    req r;
    c->tx_len = 0;
    int k = locate(c->rx, c->rx_len, &r);
    if (k == FOUND) {
        const uint8_t *body;
        size_t body_len;
        int close;
        unsigned status = app(c->rx, &r, &body, &body_len, &close);
        int res;
        if (body_len + 96 <= W) {
            int keep = r.minor == 1 && !r.close && !close;
            write_response(c, status, body, body_len, !keep);
            res = keep ? RESPOND : RESPOND_CLOSE;
        } else {
            write_response(c, 500, (const uint8_t *)"", 0, 1);
            res = RESPOND_CLOSE;
        }
        memmove(c->rx, c->rx + r.total, c->rx_len - r.total);
        c->rx_len -= r.total;
        return res;
    }
    if (k == BAD) {
        write_response(c, 400, (const uint8_t *)"", 0, 1);
        return RESPOND_CLOSE;
    }
    if (c->rx_len == R) {
        write_response(c, 431, (const uint8_t *)"", 0, 1);
        return RESPOND_CLOSE;
    }
    return WANT_READ;
}

static int send_all(int fd, const uint8_t *p, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t k = send(fd, p + off, n - off, MSG_NOSIGNAL);
        if (k <= 0) {
            if (k < 0 && errno == EINTR) continue;
            return 0;
        }
        off += (size_t)k;
    }
    return 1;
}

static ssize_t recv_some(int fd, conn *c) {
    for (;;) {
        ssize_t k = recv(fd, c->rx + c->rx_len, R - c->rx_len, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k > 0) c->rx_len += (size_t)k;
        return k;
    }
}

/* One turn: read once, answer every complete request. 0: the connection is over. */
static int turn(int fd, conn *c) {
    if (recv_some(fd, c) <= 0) return 0;
    for (;;) {
        int k = step(c);
        if (k == WANT_READ) return 1;
        if (!send_all(fd, c->tx, c->tx_len) || k == RESPOND_CLOSE) return 0;
    }
}

static conn conns[N];
static int socks[N];

static unsigned long long serve(int listener, unsigned long long max) {
    struct pollfd set[N + 1];
    unsigned long long ended = 0;
    int live = 0;
    for (int i = 0; i < N; i++) socks[i] = -1;
    for (;;) {
        for (int i = 0; i < N; i++) {
            set[i].fd = socks[i];
            set[i].events = POLLIN;
            set[i].revents = 0;
        }
        set[N].fd = live < N ? listener : -1;
        set[N].events = POLLIN;
        set[N].revents = 0;
        if (poll(set, N + 1, -1) < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (int i = 0; i < N; i++) {
            if (set[i].revents && socks[i] >= 0 && !turn(socks[i], &conns[i])) {
                close(socks[i]);
                socks[i] = -1;
                live--;
                ended++;
            }
        }
        if (set[N].revents && live < N) {
            int s = accept(listener, 0, 0);
            if (s >= 0) {
                int one = 1, i = 0;
                setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
                while (socks[i] >= 0) i++;
                socks[i] = s;
                conns[i].rx_len = 0;
                conns[i].tx_len = 0;
                live++;
            }
        }
        if (max > 0 && ended >= max) break;
    }
    return ended;
}

static unsigned long long serve_seq(int listener, unsigned long long max) {
    unsigned long long ended = 0;
    conn *c = &conns[0];
    for (;;) {
        int s = accept(listener, 0, 0);
        if (s < 0) break;
        int one = 1;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        c->rx_len = 0;
        for (;;) {
            int k = step(c);
            if (k == WANT_READ) {
                if (recv_some(s, c) <= 0) break;
            } else if (!send_all(s, c->tx, c->tx_len) || k == RESPOND_CLOSE) {
                break;
            }
        }
        close(s);
        ended++;
        if (max > 0 && ended >= max) break;
    }
    return ended;
}

static void make_page(void) {
    for (int i = 0; i < 16; i++) {
        char line[80];
        int n = snprintf(line, sizeof line, "%02d static bytes served from memory by the Godel HTTP demo", i);
        memset(page + 64 * i, '.', 63);
        memcpy(page + 64 * i, line, (size_t)n);
        page[64 * i + 63] = '\n';
    }
}

/* `httpd bench` of the Godel server: the same batch, parsed and answered in memory. */
static unsigned long long bench(unsigned long long rounds) {
    static const char batch[] = "GET / HTTP/1.1\r\nHost: localhost:8080\r\nUser-Agent: load/1.0\r\nAccept: */*\r\n\r\nGET /static HTTP/1.1\r\nHost: localhost:8080\r\nUser-Agent: load/1.0\r\nAccept: */*\r\n\r\nGET / HTTP/1.1\r\nHost: localhost:8080\r\n\r\nPOST /echo HTTP/1.1\r\nHost: localhost:8080\r\nContent-Type: text/plain\r\nContent-Length: 32\r\n\r\n0123456789abcdef0123456789abcdefGET /nope HTTP/1.1\r\nHost: localhost:8080\r\nAccept-Encoding: gzip, deflate\r\nAccept-Language: en\r\n\r\nGET /static HTTP/1.1\r\nHost: localhost:8080\r\n\r\nGET / HTTP/1.1\r\nHost: localhost:8080\r\nUser-Agent: load/1.0\r\nAccept: */*\r\nCookie: a=1; b=2\r\n\r\nPUT /x HTTP/1.1\r\nHost: localhost:8080\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n0\r\n\r\n";
    conn *c = &conns[0];
    unsigned long long total = 0;
    c->rx_len = 0;
    for (; rounds > 0; rounds--) {
        memcpy(c->rx + c->rx_len, batch, sizeof batch - 1);
        c->rx_len += sizeof batch - 1;
        while (step(c) != WANT_READ) total += c->tx_len;
    }
    return total;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "bench") == 0) {
        tables();
        make_page();
        printf("bench: response bytes %llu\n", bench(strtoull(argv[2], 0, 10)));
        return 0;
    }
    if (argc < 3 || (strcmp(argv[1], "serve") != 0 && strcmp(argv[1], "seq") != 0)) {
        fprintf(stderr, "usage: base serve PORT [MAX] | base seq PORT [MAX]\n");
        return 2;
    }
    tables();
    make_page();
    unsigned long long max = argc > 3 ? strtoull(argv[3], 0, 10) : 0;
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    struct sockaddr_in a;
    socklen_t alen = sizeof a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)atoi(argv[2]));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (bind(listener, (struct sockaddr *)&a, sizeof a) != 0 || listen(listener, 128) != 0) {
        fprintf(stderr, "base: cannot listen on that port\n");
        return 4;
    }
    getsockname(listener, (struct sockaddr *)&a, &alen);
    printf("listening on 127.0.0.1:%d\n", ntohs(a.sin_port));
    fflush(stdout);
    unsigned long long ended = strcmp(argv[1], "seq") == 0 ? serve_seq(listener, max) : serve(listener, max);
    close(listener);
    printf("connections ended: %llu\n", ended);
    return 0;
}
