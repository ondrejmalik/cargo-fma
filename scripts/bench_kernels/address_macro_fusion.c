#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N_ITEMS 4096
#define INNER_STEPS 192
#define TIMED_SAMPLES 7

static uint64_t src_arr[N_ITEMS];
static uint64_t dst_arr[N_ITEMS];
static volatile uint64_t g_sink_u;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_data(void) {
    uint64_t s = 0x0f0e0d0c0b0a0908ULL;
    for (int i = 0; i < N_ITEMS; ++i) {
        src_arr[i] = splitmix64(&s) & 0x000FFFFFFFFFFFFFULL;
        dst_arr[i] = 0;
    }
}

static uint64_t fnv1a_bytes(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

/* Explicit Zen 2 addressing, imul 3/5/9, cmp r,0;jcc, separated cmp+jcc
 * macro-fusion opportunities, and redundant test after and/sub/xor. */
__declspec(noinline)
static uint64_t addr_macro_step(uint64_t x, uint64_t y) {
    uint64_t out;
    __asm__ volatile (
        /* mov + shl + add -> lea */
        "movq %1, %%rax\n\t"
        "shlq $2, %%rax\n\t"
        "addq %2, %%rax\n\t"
        /* imul 3, 5, 9 -> lea */
        "imulq $3, %1, %%rcx\n\t"
        "imulq $5, %2, %%rdx\n\t"
        "imulq $9, %%rax, %%r8\n\t"
        /* redundant test after and/sub/xor */
        "andq $0x7ffff, %%rcx\n\t"
        "testq %%rcx, %%rcx\n\t"
        "je 1f\n\t"
        "addq %%rcx, %%r8\n\t"
        "1:\n\t"
        "subq %%rcx, %%rdx\n\t"
        "testq %%rdx, %%rdx\n\t"
        "je 2f\n\t"
        "xorq %%rdx, %%r8\n\t"
        "2:\n\t"
        /* cmp r, 0; jcc -> test r, r; jcc */
        "cmpq $0, %%r8\n\t"
        "je 3f\n\t"
        "addq $17, %%r8\n\t"
        "3:\n\t"
        /* separated cmp + independent insn + jcc (macro-fusion barrier) */
        "cmpq $1024, %%rcx\n\t"
        "movq %%r8, %%r9\n\t"
        "jb 4f\n\t"
        "addq %%r9, %%rax\n\t"
        "4:\n\t"
        "xorq %%rax, %%r8\n\t"
        "testq %%r8, %%r8\n\t"
        "jns 5f\n\t"
        "incq %%r8\n\t"
        "5:\n\t"
        "movq %%r8, %0\n\t"
        : "=r"(out)
        : "r"(x), "r"(y)
        : "rax", "rcx", "rdx", "r8", "r9", "cc"
    );
    return out;
}

__declspec(noinline)
static uint64_t addr_macro_loop(void) {
    uint64_t acc = 1;
    for (int step = 0; step < INNER_STEPS; ++step) {
        for (int i = 0; i < N_ITEMS; ++i) {
            uint64_t v = src_arr[i];
            uint64_t r = addr_macro_step(v, acc + (uint64_t)i);
            dst_arr[i] = r;
            acc ^= r;
        }
    }
    return acc;
}

int main(void) {
    SetProcessAffinityMask(GetCurrentProcess(), 1ULL << 2);

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);

    init_data();
    g_sink_u = addr_macro_loop();

    double samples[TIMED_SAMPLES];
    uint64_t final_checksum = 0;

    for (int s = 0; s < TIMED_SAMPLES; ++s) {
        init_data();
        QueryPerformanceCounter(&t0);
        uint64_t res = addr_macro_loop();
        QueryPerformanceCounter(&t1);
        g_sink_u = res;
        samples[s] = (double)(t1.QuadPart - t0.QuadPart) * 1e9 / (double)freq.QuadPart;
        if (s == TIMED_SAMPLES - 1) {
            final_checksum = fnv1a_bytes(dst_arr, sizeof(dst_arr));
            final_checksum ^= res;
        }
    }

    qsort(samples, TIMED_SAMPLES, sizeof(double), cmp_double);
    double med = samples[TIMED_SAMPLES / 2];

    printf("{\"value\": %.3f, \"unit\": \"ns\", \"checksum\": \"0x%016llx\"}\n",
           med, (unsigned long long)final_checksum);
    fflush(stdout);
    return 0;
}
