#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t now(void) {
  struct timespec t;
  if (clock_gettime(CLOCK_MONOTONIC, &t))
    abort();
  return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static void *load(const char *path, size_t *count) {
  FILE *f = fopen(path, "rb");
  if (!f || fseek(f, 0, SEEK_END))
    abort();
  long bytes = ftell(f);
  if (bytes <= 0 || bytes % 8)
    abort();
  *count = bytes / 8;
  rewind(f);
  void *p = malloc(bytes);
  if (!p || fread(p, 8, *count, f) != *count)
    abort();
  fclose(f);
  return p;
}

static inline uint32_t mix(uint32_t h, int64_t k) {
  uint32_t x =
      ((h << 7) | (h >> 25)) ^ (uint32_t)k ^ ((uint64_t)k >> 32) * 0x9e3779b9u;
  x = (x ^ (x >> 16)) * 0x7feb352du;
  x = (x ^ (x >> 15)) * 0x846ca68bu;
  return x ^ (x >> 16);
}

static void radix(const int64_t *restrict g, const int64_t *restrict q,
                  uint32_t *restrict h, size_t n) {
  for (size_t i = 0; i < n; ++i)
    h[i] = mix(mix(0, g[i]), q[i]);
}

static void search(const int64_t *restrict q, const int64_t *restrict r,
                   int64_t *restrict out, size_t n, size_t m, int mode,
                   uint64_t tol) {
  size_t j = 0;
  for (size_t i = 0; i < n; ++i) {
    int64_t t = q[i];
    if (mode == 1) {
      while (j < m && r[j] < t)
        ++j;
      out[i] = j < m && (uint64_t)r[j] - t <= tol ? (int64_t)j : -1;
    } else {
      while (j < m && r[j] <= t)
        ++j;
      uint64_t gap = j ? (uint64_t)t - r[j - 1] : UINT64_MAX;
      if (mode == 2 && j < m && (!j || (uint64_t)r[j] - t < gap))
        out[i] = (uint64_t)r[j] - t <= tol ? (int64_t)j : -1;
      else
        out[i] = gap <= tol ? (int64_t)j - 1 : -1;
    }
  }
}

static void rolling(const int64_t *restrict q, const double *restrict x,
                    double *restrict out, size_t n, uint64_t width) {
  size_t l = 0, r = 0;
  double sum = 0;
  for (size_t i = 0; i < n; ++i) {
    while (r < n && q[r] <= q[i])
      sum += x[r++];
    while (l < i && (uint64_t)q[i] - q[l] > width)
      sum -= x[l++];
    out[i] = sum - x[i];
  }
}

typedef struct {
  int op, calls;
  size_t start, end, a, b;
  int64_t *q, *g, *r, *sizes, *pos;
  double *x, *sums;
  uint32_t *hash;
} Job;

static void *worker(void *arg) {
  Job *job = arg;
  for (int pass = 0; pass < job->calls; ++pass) {
    size_t a = job->a, b = job->b;
    for (size_t i = job->start; i < job->end; i += 2) {
      size_t rows = job->sizes[i], events = job->sizes[i + 1];
      if (job->op == 4)
        radix(job->g + a, job->q + a, job->hash + a, rows);
      else if (job->op == 3)
        rolling(job->q + a, job->x + a, job->sums + a, rows, 30);
      else
        search(job->q + a, job->r + b, job->pos + a, rows, events, job->op, 5);
      a += rows;
      b += events;
    }
    __asm__ volatile("" ::: "memory");
  }
  return NULL;
}

int main(void) {
  size_t n, m, k, len;
  int64_t *q = load("day.bin", &n), *g = load("industry.bin", &len);
  if (len != n)
    abort();
  double *x = load("ret.bin", &len);
  int64_t *r = load("events.bin", &m), *sizes = load("sizes.bin", &k);
  if (len != n || k % 2)
    abort();
  int64_t *pos = malloc(8 * n);
  double *sums = malloc(8 * n);
  uint32_t *hash = malloc(4 * n);
  if (!pos || !sums || !hash)
    abort();
  const char *files[] = {"clang-backward", "clang-forward", "clang-nearest",
                         "clang-rolling", "clang-radix"};
  for (int op = 0; op < 5; ++op) {
    for (int j = -1; j < 9; ++j) {
      uint64_t start = now();
      {
        Job jobs[4];
        pthread_t threads[3];
        size_t chunk = 2 * ((k / 2 + 3) / 4), a = 0, b = 0, count = 0;
        for (size_t start = 0; start < k; start += chunk) {
          size_t end = start + chunk < k ? start + chunk : k;
          Job *job = &jobs[count];
          *job = (Job){op, j < 0 ? 1 : 10, start, end, a,    b,   q, g,
                       r,  sizes,          pos,   x,   sums, hash};
          for (size_t i = start; i < end; i += 2) {
            if ((size_t)sizes[i] > n - a || (size_t)sizes[i + 1] > m - b)
              abort();
            a += sizes[i];
            b += sizes[i + 1];
          }
          if (end == k)
            worker(job);
          else if (pthread_create(&threads[count++], NULL, worker, job))
            abort();
        }
        for (size_t i = 0; i < count; ++i)
          if (pthread_join(threads[i], NULL))
            abort();
        __asm__ volatile("" ::: "memory");
      }
      uint64_t elapsed = now() - start;
      if (j >= 0)
        printf("%llu\n", (unsigned long long)elapsed);
    }
    FILE *f = fopen(files[op], "wb");
    if (!f)
      abort();
    for (size_t i = 0; i < n; ++i) {
      double v = op == 4 ? (double)hash[i] : op == 3 ? sums[i] : (double)pos[i];
      if (fwrite(&v, 8, 1, f) != 1)
        abort();
    }
    if (fclose(f))
      abort();
  }
  return 0;
}
