#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static int cmp(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

static void backward(const int64_t *restrict r, const int64_t *restrict q,
                     uint64_t *restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        size_t base = 0;
        for (size_t len = n; len; len /= 2) {
            size_t mid = base + (len + 1) / 2;
            base = r[mid - 1] <= q[i] ? mid : base;
        }
        out[i] = base - 1;
    }
}

static void radix(const int64_t *restrict q, uint32_t *restrict h, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = (uint32_t)q[i] ^ ((uint64_t)q[i] >> 32) * 0x9e3779b9u;
        x = (x ^ (x >> 16)) * 0x7feb352du;
        x = (x ^ (x >> 15)) * 0x846ca68bu;
        h[i] = x ^ (x >> 16);
    }
}

int main(void) {
    FILE *f = fopen("input.bin", "rb");
    if (!f || fseek(f, 0, SEEK_END)) return 1;
    long bytes = ftell(f);
    if (bytes <= 0 || bytes % 8) return 1;
    rewind(f);
    size_t n = bytes / 8;
    int64_t *q = malloc(bytes), *r = malloc(bytes);
    uint64_t *out = malloc(bytes);
    uint32_t *h = malloc(n * sizeof *h);
    if (!q || !r || !out || !h || fread(q, 8, n, f) != n) return 1;
    fclose(f);
    memcpy(r, q, bytes);
    qsort(r, n, 8, cmp);
    for (int op = 0; op < 2; ++op) {
        for (int j = -1; j < 11; ++j) {
            uint64_t start = now();
            for (int repeat = 0; repeat < 64; ++repeat) {
                if (op) radix(q, h, n);
                else backward(r, q, out, n);
                __asm__ volatile ("" ::: "memory");
            }
            uint64_t elapsed = now() - start;
            if (j >= 0) printf("%llu\n", (unsigned long long)elapsed);
        }
    }
    f = fopen("c.bin", "wb");
    if (!f || fwrite(out, 8, n, f) != n || fwrite(h, 4, n, f) != n) return 1;
    return fclose(f) != 0;
}
