// ghz.c N_THREADS SECONDS: each thread pinned to CPU i, i < 10: one per physical core (CPU n and n + 10 are one core's two threads) runs a chain of dependent adds, one a cycle,
// and reports its rate in GHz: the core's clock as it runs.
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double secs;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void* run(void* a) {
    long cpu = (long) a;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    double t0 = now(), t; unsigned long x = 0, n = 0;
    do {
        for (int i = 0; i < 1000000; ++i) __asm__ volatile("add $1, %0" : "+r"(x));
        n += 1000000; t = now();
    } while (t - t0 < secs);
    double *r = malloc(sizeof *r); *r = n / (t - t0) / 1e9; return r;
}
int main(int argc, char** argv) {
    int n = atoi(argv[1]); secs = atof(argv[2]);
    pthread_t th[64];
    for (long i = 0; i < n; ++i) pthread_create(&th[i], 0, run, (void*) (i % 10));
    double sum = 0, lo = 99, hi = 0;
    for (int i = 0; i < n; ++i) { double* r; pthread_join(th[i], (void**) &r); sum += *r; if (*r < lo) lo = *r; if (*r > hi) hi = *r; }
    printf("%d threads: %.2f GHz a thread (min %.2f, max %.2f)\n", n, sum / n, lo, hi);
    return 0;
}
