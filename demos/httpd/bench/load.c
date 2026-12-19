/* A load generator for demos/httpd and its baselines.
 *
 *   load PORT CONNS SECONDS PATH [DEPTH]
 *
 * CONNS threads, one keep-alive connection each to 127.0.0.1:PORT. A thread
 * writes DEPTH copies of `GET PATH HTTP/1.1\r\nHost: x\r\n\r\n` in one write (DEPTH > 1
 * is pipelining), reads until it has DEPTH whole responses, and repeats for
 * SECONDS. The time of a round is from before the write to after the last
 * byte. Every response must be byte for byte the first one a thread saw;
 * anything else, or a closed connection, ends the run with status 1.
 *
 * Prints one line of JSON: requests, seconds, requests per second, and the
 * 50th, 90th, 99th percentile and maximum of the round time in microseconds.
 *
 *   cc -O2 -pthread -o load load.c
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define MAX_RESP 65536
#define MAX_SAMPLES (1 << 22)

static int port, depth;
static double seconds;
static const char *path;

typedef struct {
    pthread_t thread;
    uint64_t rounds;
    uint32_t *samples; /* microseconds, the first MAX_SAMPLES rounds */
    uint64_t n_samples;
    int failed;
} worker;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int read_all(int fd, char *p, size_t n) {
    while (n > 0) {
        ssize_t k = read(fd, p, n);
        if (k <= 0) return -1;
        p += k;
        n -= (size_t)k;
    }
    return 0;
}

/* Read one response whose length is not known yet: head, then Content-Length bytes. */
static long first_response(int fd, char *buf) {
    size_t n = 0;
    for (;;) {
        if (n == MAX_RESP) return -1;
        ssize_t k = read(fd, buf + n, 1);
        if (k <= 0) return -1;
        n += 1;
        if (n >= 4 && memcmp(buf + n - 4, "\r\n\r\n", 4) == 0) break;
    }
    buf[n] = 0;
    const char *cl = strstr(buf, "Content-Length: ");
    if (!cl) return -1;
    long body = strtol(cl + 16, 0, 10);
    if (body < 0 || n + (size_t)body > MAX_RESP) return -1;
    if (read_all(fd, buf + n, (size_t)body) != 0) return -1;
    return (long)n + body;
}

static void *run(void *arg) {
    worker *w = arg;
    w->failed = 1;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    if (connect(fd, (struct sockaddr *)&a, sizeof a) != 0) return 0;
    char req[512];
    int req_len = snprintf(req, sizeof req, "GET %s HTTP/1.1\r\nHost: x\r\n\r\n", path);
    char *batch = malloc((size_t)req_len * (size_t)depth);
    for (int i = 0; i < depth; i++) memcpy(batch + i * req_len, req, (size_t)req_len);
    static __thread char first[MAX_RESP + 1];
    if (write(fd, req, (size_t)req_len) != req_len) return 0;
    long len = first_response(fd, first);
    if (len < 0) return 0;
    char *got = malloc((size_t)len * (size_t)depth);
    double end = now() + seconds;
    for (;;) {
        double t0 = now();
        if (t0 >= end) break;
        size_t out = (size_t)req_len * (size_t)depth, done = 0;
        while (done < out) {
            ssize_t k = write(fd, batch + done, out - done);
            if (k <= 0) return 0;
            done += (size_t)k;
        }
        if (read_all(fd, got, (size_t)len * (size_t)depth) != 0) return 0;
        double t1 = now();
        for (int i = 0; i < depth; i++)
            if (memcmp(got + (size_t)i * (size_t)len, first, (size_t)len) != 0) return 0;
        if (w->n_samples < MAX_SAMPLES) w->samples[w->n_samples++] = (uint32_t)((t1 - t0) * 1e6);
        w->rounds += 1;
    }
    close(fd);
    w->failed = 0;
    return 0;
}

static int by_value(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: load PORT CONNS SECONDS PATH [DEPTH]\n");
        return 2;
    }
    port = atoi(argv[1]);
    int conns = atoi(argv[2]);
    seconds = atof(argv[3]);
    path = argv[4];
    depth = argc > 5 ? atoi(argv[5]) : 1;
    worker *ws = calloc((size_t)conns, sizeof *ws);
    double t0 = now();
    for (int i = 0; i < conns; i++) {
        ws[i].samples = malloc(sizeof(uint32_t) * MAX_SAMPLES);
        pthread_create(&ws[i].thread, 0, run, &ws[i]);
    }
    uint64_t rounds = 0, n = 0;
    int failed = 0;
    for (int i = 0; i < conns; i++) {
        pthread_join(ws[i].thread, 0);
        rounds += ws[i].rounds;
        n += ws[i].n_samples;
        failed += ws[i].failed;
    }
    double dt = now() - t0;
    uint32_t *all = malloc(sizeof(uint32_t) * (n + 1));
    uint64_t at = 0;
    for (int i = 0; i < conns; i++) {
        memcpy(all + at, ws[i].samples, sizeof(uint32_t) * ws[i].n_samples);
        at += ws[i].n_samples;
    }
    qsort(all, n, sizeof(uint32_t), by_value);
    uint64_t reqs = rounds * (uint64_t)depth;
    printf("{\"path\": \"%s\", \"conns\": %d, \"depth\": %d, \"requests\": %llu, \"seconds\": %.3f, "
           "\"requests_per_second\": %.0f, \"round_us\": {\"p50\": %u, \"p90\": %u, \"p99\": %u, \"max\": %u}, "
           "\"failed_connections\": %d}\n",
           path, conns, depth, (unsigned long long)reqs, dt, reqs / dt,
           n ? all[n / 2] : 0, n ? all[n * 9 / 10] : 0, n ? all[n * 99 / 100] : 0, n ? all[n - 1] : 0, failed);
    return failed ? 1 : 0;
}
