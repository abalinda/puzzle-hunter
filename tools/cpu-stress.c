// cpu-stress: N threads of 64-bit multiply-accumulate chains (a stand-in for CPU EC workers).
// Build: clang -O2 tools/cpu-stress.c -o target/tools/cpu-stress
// Usage: cpu-stress <threads> <seconds>    prints total M mul-acc/s
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double secs; static volatile int stop; static volatile uint64_t sink[64];
static void *work(void *arg) {
    uint64_t a = (uintptr_t)arg | 1, b = 0x9e3779b97f4a7c15ull, c = 0, d = 7, n = 0;
    while (!stop) {
        for (int i = 0; i < 4096; i++) {
            unsigned __int128 p = (unsigned __int128)a * b + c; a = (uint64_t)p ^ d; c = (uint64_t)(p >> 64);
            unsigned __int128 q = (unsigned __int128)d * b + a; d = (uint64_t)q; b += (uint64_t)(q >> 64) | 1;
        }
        n += 4096 * 2;
        sink[((uintptr_t)arg) & 63] = a ^ b ^ c ^ d;
    }
    return (void *)(uintptr_t)n;
}
int main(int argc, char **argv) {
    int nt = argc > 1 ? atoi(argv[1]) : 4; secs = argc > 2 ? atof(argv[2]) : 10;
    pthread_t th[64]; struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < nt; i++) pthread_create(&th[i], 0, work, (void *)(uintptr_t)(i + 1));
    struct timespec s = { (time_t)secs, (long)((secs - (time_t)secs) * 1e9) }; nanosleep(&s, 0); stop = 1;
    uint64_t tot = 0; for (int i = 0; i < nt; i++) { void *r; pthread_join(th[i], &r); tot += (uintptr_t)r; }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("[cpu-stress %d threads] %.0f M mul-acc/s total, %.0f M/s per thread\n", nt, tot / dt / 1e6, tot / dt / 1e6 / nt);
    return 0;
}
