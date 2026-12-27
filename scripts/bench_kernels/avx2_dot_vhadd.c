#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N_LIGHTS 4096
#define INNER_STEPS 1024
#define TIMED_SAMPLES 7

static __declspec(align(32)) float lx[N_LIGHTS], ly[N_LIGHTS], lz[N_LIGHTS], lw[N_LIGHTS];
static __declspec(align(32)) float nx[N_LIGHTS], ny[N_LIGHTS], nz[N_LIGHTS], nw[N_LIGHTS];
static __declspec(align(32)) float out_dot[N_LIGHTS];
static __declspec(align(32)) float out_vec[N_LIGHTS];
static volatile float g_sink_f;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_data(void) {
    uint64_t s = 0xfeedfacecafebeefULL;
    for (int i = 0; i < N_LIGHTS; ++i) {
        lx[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0001f;
        ly[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0001f;
        lz[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0001f;
        lw[i] = 1.0f;
        nx[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0001f;
        ny[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0001f;
        nz[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0001f;
        nw[i] = 0.5f;
        out_dot[i] = 0.0f;
        out_vec[i] = 0.0f;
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

/* AVX2 dot-product and lighting reductions heavy in Zen 2 microcoded vhaddps/haddps. */
__declspec(noinline)
static float avx2_vhadd_lighting(void) {
    __m256 acc = _mm256_setzero_ps();
    __m128 acc4 = _mm_setzero_ps();

    for (int step = 0; step < INNER_STEPS; ++step) {
        for (int i = 0; i < N_LIGHTS; i += 8) {
            __m256 a0 = _mm256_load_ps(&lx[i]);
            __m256 a1 = _mm256_load_ps(&ly[i]);
            __m256 a2 = _mm256_load_ps(&lz[i]);
            __m256 a3 = _mm256_load_ps(&lw[i]);

            __m256 b0 = _mm256_load_ps(&nx[i]);
            __m256 b1 = _mm256_load_ps(&ny[i]);
            __m256 b2 = _mm256_load_ps(&nz[i]);
            __m256 b3 = _mm256_load_ps(&nw[i]);

            __m256 p0 = _mm256_mul_ps(a0, b0);
            __m256 p1 = _mm256_mul_ps(a1, b1);
            __m256 p2 = _mm256_mul_ps(a2, b2);
            __m256 p3 = _mm256_mul_ps(a3, b3);

            /* Microcoded vhaddps horizontal reductions */
            __m256 h01 = _mm256_hadd_ps(p0, p1);
            __m256 h23 = _mm256_hadd_ps(p2, p3);
            __m256 hsum = _mm256_hadd_ps(h01, h23);

            __m256 self_h = _mm256_hadd_ps(p0, p0);
            self_h = _mm256_hadd_ps(self_h, self_h);

            __m256 mixed = _mm256_add_ps(hsum, self_h);
            _mm256_store_ps(&out_dot[i], mixed);
            acc = _mm256_add_ps(acc, mixed);

            /* 128-bit vhaddps reduction path */
            __m128 lo = _mm256_castps256_ps128(p0);
            __m128 hi = _mm256_extractf128_ps(p1, 1);
            __m128 h4 = _mm_hadd_ps(lo, hi);
            h4 = _mm_hadd_ps(h4, h4);
            _mm_store_ps(&out_vec[i], h4);
            acc4 = _mm_add_ps(acc4, h4);
        }
    }

    float tmp8[8], tmp4[4];
    _mm256_storeu_ps(tmp8, acc);
    _mm_storeu_ps(tmp4, acc4);
    float s = 0.0f;
    for (int k = 0; k < 8; ++k) s += tmp8[k];
    for (int k = 0; k < 4; ++k) s += tmp4[k];
    return s;
}

int main(void) {
    SetProcessAffinityMask(GetCurrentProcess(), 1ULL << 2);

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);

    init_data();
    g_sink_f = avx2_vhadd_lighting();

    double samples[TIMED_SAMPLES];
    uint64_t final_checksum = 0;

    for (int s = 0; s < TIMED_SAMPLES; ++s) {
        init_data();
        QueryPerformanceCounter(&t0);
        float res = avx2_vhadd_lighting();
        QueryPerformanceCounter(&t1);
        g_sink_f = res;
        samples[s] = (double)(t1.QuadPart - t0.QuadPart) * 1e9 / (double)freq.QuadPart;
        if (s == TIMED_SAMPLES - 1) {
            final_checksum = fnv1a_bytes(out_dot, sizeof(out_dot));
            final_checksum ^= fnv1a_bytes(out_vec, sizeof(out_vec));
        }
    }

    qsort(samples, TIMED_SAMPLES, sizeof(double), cmp_double);
    double med = samples[TIMED_SAMPLES / 2];

    printf("{\"value\": %.3f, \"unit\": \"ns\", \"checksum\": \"0x%016llx\"}\n",
           med, (unsigned long long)final_checksum);
    fflush(stdout);
    return 0;
}
