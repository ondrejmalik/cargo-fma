#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N_STREAMS 8
#define STREAM_LEN 1024
#define INNER_STEPS 5120
#define TIMED_SAMPLES 7

static __declspec(align(32)) float arena[N_STREAMS][STREAM_LEN];
static __declspec(align(32)) float out_arena[N_STREAMS][STREAM_LEN];
static float *stream_ptrs[N_STREAMS];
static float *out_ptrs[N_STREAMS];
static volatile float g_sink_f;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_data(void) {
    uint64_t s = 0xdeadbeef12345678ULL;
    for (int k = 0; k < N_STREAMS; ++k) {
        /* Permuted stream pointers mirror pointer-table indirection in sub_025af9f0 */
        int mapped = (k * 3 + 1) % N_STREAMS;
        stream_ptrs[k] = arena[mapped];
        out_ptrs[k] = out_arena[mapped];
        for (int i = 0; i < STREAM_LEN; ++i) {
            arena[k][i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0005f;
            out_arena[k][i] = 0.0f;
        }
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

/* Modeled after game_scarlett_master.exe sub_025af9f0: multi-pointer array
 * load/vaddps/store loop that is AGU0/1/2 + load-latency bound on Zen 2. */
__declspec(noinline)
static float agu_sched_kernel(void) {
    __m256 acc = _mm256_setzero_ps();

    for (int step = 0; step < INNER_STEPS; ++step) {
        float *p0 = stream_ptrs[0];
        float *p1 = stream_ptrs[1];
        float *p2 = stream_ptrs[2];
        float *p3 = stream_ptrs[3];
        float *p4 = stream_ptrs[4];
        float *p5 = stream_ptrs[5];
        float *p6 = stream_ptrs[6];
        float *p7 = stream_ptrs[7];

        float *o0 = out_ptrs[0];
        float *o1 = out_ptrs[1];
        float *o2 = out_ptrs[2];
        float *o3 = out_ptrs[3];

        for (int i = 0; i < STREAM_LEN; i += 8) {
            __m256 a0 = _mm256_load_ps(&p0[i]);
            __m256 a1 = _mm256_load_ps(&p1[i]);
            __m256 s01 = _mm256_add_ps(a0, a1);
            _mm256_store_ps(&o0[i], s01);

            __m256 a2 = _mm256_load_ps(&p2[i]);
            __m256 a3 = _mm256_load_ps(&p3[i]);
            __m256 s23 = _mm256_add_ps(a2, a3);
            _mm256_store_ps(&o1[i], s23);

            __m256 a4 = _mm256_load_ps(&p4[i]);
            __m256 a5 = _mm256_load_ps(&p5[i]);
            __m256 s45 = _mm256_add_ps(a4, a5);
            _mm256_store_ps(&o2[i], s45);

            __m256 a6 = _mm256_load_ps(&p6[i]);
            __m256 a7 = _mm256_load_ps(&p7[i]);
            __m256 s67 = _mm256_add_ps(a6, a7);
            _mm256_store_ps(&o3[i], s67);

            __m256 sum0 = _mm256_add_ps(s01, s23);
            __m256 sum1 = _mm256_add_ps(s45, s67);
            acc = _mm256_add_ps(acc, _mm256_add_ps(sum0, sum1));
        }
    }

    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}

int main(void) {
    SetProcessAffinityMask(GetCurrentProcess(), 1ULL << 2);

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);

    init_data();
    g_sink_f = agu_sched_kernel();

    double samples[TIMED_SAMPLES];
    uint64_t final_checksum = 0;

    for (int s = 0; s < TIMED_SAMPLES; ++s) {
        init_data();
        QueryPerformanceCounter(&t0);
        float res = agu_sched_kernel();
        QueryPerformanceCounter(&t1);
        g_sink_f = res;
        samples[s] = (double)(t1.QuadPart - t0.QuadPart) * 1e9 / (double)freq.QuadPart;
        if (s == TIMED_SAMPLES - 1) {
            final_checksum = fnv1a_bytes(out_arena, sizeof(out_arena));
        }
    }

    qsort(samples, TIMED_SAMPLES, sizeof(double), cmp_double);
    double med = samples[TIMED_SAMPLES / 2];

    printf("{\"value\": %.3f, \"unit\": \"ns\", \"checksum\": \"0x%016llx\"}\n",
           med, (unsigned long long)final_checksum);
    fflush(stdout);
    return 0;
}
