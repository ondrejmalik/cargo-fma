#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N_ELEMS 4096
#define INNER_STEPS 3072
#define TIMED_SAMPLES 7

static __declspec(align(32)) float a_buf[N_ELEMS];
static __declspec(align(32)) float b_buf[N_ELEMS];
static __declspec(align(32)) float c_buf[N_ELEMS];
static __declspec(align(32)) float d_buf[N_ELEMS];
static __declspec(align(32)) float out_buf[N_ELEMS];
static volatile float g_sink_f;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_data(void) {
    uint64_t s = 0xabcdef0123456789ULL;
    for (int i = 0; i < N_ELEMS; ++i) {
        a_buf[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0001f;
        b_buf[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0001f;
        c_buf[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0001f;
        d_buf[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0001f;
        out_buf[i] = 0.0f;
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

/* Compiled with -O2 -mavx2 -mno-fma -ffp-contract=off to emit vmulps+vaddps pairs
 * for testing --mode contract FMA contraction. */
__declspec(noinline)
static float avx2_unfused_muladd(void) {
    __m256 acc0 = _mm256_set1_ps(0.125f);
    __m256 acc1 = _mm256_set1_ps(-0.25f);
    __m256 acc2 = _mm256_set1_ps(0.5f);
    __m256 acc3 = _mm256_set1_ps(0.75f);
    __m256 k0 = _mm256_set1_ps(1.0001f);
    __m256 k1 = _mm256_set1_ps(0.9999f);

    for (int step = 0; step < INNER_STEPS; ++step) {
        for (int i = 0; i < N_ELEMS; i += 32) {
            __m256 a0 = _mm256_load_ps(&a_buf[i]);
            __m256 b0 = _mm256_load_ps(&b_buf[i]);
            __m256 c0 = _mm256_load_ps(&c_buf[i]);
            __m256 d0 = _mm256_load_ps(&d_buf[i]);

            __m256 a1 = _mm256_load_ps(&a_buf[i + 8]);
            __m256 b1 = _mm256_load_ps(&b_buf[i + 8]);
            __m256 c1 = _mm256_load_ps(&c_buf[i + 8]);
            __m256 d1 = _mm256_load_ps(&d_buf[i + 8]);

            __m256 a2 = _mm256_load_ps(&a_buf[i + 16]);
            __m256 b2 = _mm256_load_ps(&b_buf[i + 16]);
            __m256 c2 = _mm256_load_ps(&c_buf[i + 16]);
            __m256 d2 = _mm256_load_ps(&d_buf[i + 16]);

            __m256 a3 = _mm256_load_ps(&a_buf[i + 24]);
            __m256 b3 = _mm256_load_ps(&b_buf[i + 24]);
            __m256 c3 = _mm256_load_ps(&c_buf[i + 24]);
            __m256 d3 = _mm256_load_ps(&d_buf[i + 24]);

            __m256 p0 = _mm256_mul_ps(a0, b0);
            acc0 = _mm256_add_ps(p0, acc0);
            __m256 q0 = _mm256_mul_ps(c0, d0);
            __m256 r0 = _mm256_add_ps(q0, acc0);

            __m256 p1 = _mm256_mul_ps(a1, b1);
            acc1 = _mm256_add_ps(p1, acc1);
            __m256 q1 = _mm256_mul_ps(c1, d1);
            __m256 r1 = _mm256_add_ps(q1, acc1);

            __m256 p2 = _mm256_mul_ps(a2, b2);
            acc2 = _mm256_add_ps(p2, acc2);
            __m256 q2 = _mm256_mul_ps(c2, d2);
            __m256 r2 = _mm256_add_ps(q2, acc2);

            __m256 p3 = _mm256_mul_ps(a3, b3);
            acc3 = _mm256_add_ps(p3, acc3);
            __m256 q3 = _mm256_mul_ps(c3, d3);
            __m256 r3 = _mm256_add_ps(q3, acc3);

            __m256 t0 = _mm256_mul_ps(r0, k0);
            r0 = _mm256_add_ps(t0, a0);
            __m256 t1 = _mm256_mul_ps(r1, k1);
            r1 = _mm256_add_ps(t1, a1);
            __m256 t2 = _mm256_mul_ps(r2, k0);
            r2 = _mm256_add_ps(t2, a2);
            __m256 t3 = _mm256_mul_ps(r3, k1);
            r3 = _mm256_add_ps(t3, a3);

            _mm256_store_ps(&out_buf[i], r0);
            _mm256_store_ps(&out_buf[i + 8], r1);
            _mm256_store_ps(&out_buf[i + 16], r2);
            _mm256_store_ps(&out_buf[i + 24], r3);
        }
    }

    __m256 s = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    float tmp[8];
    _mm256_storeu_ps(tmp, s);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}

int main(void) {
    SetProcessAffinityMask(GetCurrentProcess(), 1ULL << 2);

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);

    init_data();
    g_sink_f = avx2_unfused_muladd();

    double samples[TIMED_SAMPLES];
    uint64_t final_checksum = 0;

    for (int s = 0; s < TIMED_SAMPLES; ++s) {
        init_data();
        QueryPerformanceCounter(&t0);
        float res = avx2_unfused_muladd();
        QueryPerformanceCounter(&t1);
        g_sink_f = res;
        samples[s] = (double)(t1.QuadPart - t0.QuadPart) * 1e9 / (double)freq.QuadPart;
        if (s == TIMED_SAMPLES - 1) {
            final_checksum = fnv1a_bytes(out_buf, sizeof(out_buf));
        }
    }

    qsort(samples, TIMED_SAMPLES, sizeof(double), cmp_double);
    double med = samples[TIMED_SAMPLES / 2];

    printf("{\"value\": %.3f, \"unit\": \"ns\", \"checksum\": \"0x%016llx\"}\n",
           med, (unsigned long long)final_checksum);
    fflush(stdout);
    return 0;
}
