#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N_ELEMS 2048
#define INNER_STEPS 512
#define TIMED_SAMPLES 7

static __declspec(align(32)) float in_a[N_ELEMS];
static __declspec(align(32)) float in_b[N_ELEMS];
static __declspec(align(32)) float out_buf[N_ELEMS];
static volatile float g_sink_f;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_data(void) {
    uint64_t s = 0x55aa55aa11223344ULL;
    for (int i = 0; i < N_ELEMS; ++i) {
        in_a[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0002f;
        in_b[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0002f;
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

/* High live YMM register pressure (>20 live values across both halves) causing
 * stack spills, reloads, and load-compute opportunities. */
__declspec(noinline)
static float spill_heavy_compute(void) {
    __m256 total = _mm256_setzero_ps();
    for (int step = 0; step < INNER_STEPS; ++step) {
        for (int i = 0; i < N_ELEMS; i += 8) {
            __m256 v0  = _mm256_load_ps(&in_a[i]);
            __m256 v1  = _mm256_load_ps(&in_b[i]);
            __m256 v2  = _mm256_add_ps(v0, v1);
            __m256 v3  = _mm256_sub_ps(v0, v1);
            __m256 v4  = _mm256_mul_ps(v2, v3);
            __m256 v5  = _mm256_mul_ps(v0, v2);
            __m256 v6  = _mm256_mul_ps(v1, v3);
            __m256 v7  = _mm256_add_ps(v4, v5);
            __m256 v8  = _mm256_sub_ps(v4, v6);
            __m256 v9  = _mm256_mul_ps(v7, v0);
            __m256 v10 = _mm256_mul_ps(v8, v1);
            __m256 v11 = _mm256_add_ps(v9, v2);
            __m256 v12 = _mm256_sub_ps(v10, v3);
            __m256 v13 = _mm256_mul_ps(v11, v4);
            __m256 v14 = _mm256_mul_ps(v12, v5);
            __m256 v15 = _mm256_add_ps(v13, v6);
            __m256 v16 = _mm256_sub_ps(v14, v7);
            __m256 v17 = _mm256_mul_ps(v15, v8);
            __m256 v18 = _mm256_mul_ps(v16, v9);
            __m256 v19 = _mm256_add_ps(v17, v10);
            __m256 v20 = _mm256_sub_ps(v18, v11);
            __m256 v21 = _mm256_mul_ps(v19, v12);
            __m256 v22 = _mm256_mul_ps(v20, v13);
            __m256 v23 = _mm256_add_ps(v21, v14);

            /* Force >16 YMM values simultaneously live across barrier so clang emits real stack spills/reloads */
            __asm__ volatile ("" : "+x"(v0), "+x"(v1), "+x"(v2), "+x"(v3),
                                   "+x"(v4), "+x"(v5), "+x"(v6), "+x"(v7),
                                   "+x"(v8), "+x"(v9), "+x"(v10), "+x"(v11),
                                   "+x"(v12), "+x"(v13), "+x"(v14), "+x"(v15));
            __asm__ volatile ("" : "+x"(v16), "+x"(v17), "+x"(v18), "+x"(v19),
                                   "+x"(v20), "+x"(v21), "+x"(v22), "+x"(v23));

            /* Second pass keeping all 24 values simultaneously live */
            __m256 r0 = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
            __m256 r1 = _mm256_add_ps(_mm256_add_ps(v4, v5), _mm256_add_ps(v6, v7));
            __m256 r2 = _mm256_add_ps(_mm256_add_ps(v8, v9), _mm256_add_ps(v10, v11));
            __m256 r3 = _mm256_add_ps(_mm256_add_ps(v12, v13), _mm256_add_ps(v14, v15));
            __m256 r4 = _mm256_add_ps(_mm256_add_ps(v16, v17), _mm256_add_ps(v18, v19));
            __m256 r5 = _mm256_add_ps(_mm256_add_ps(v20, v21), _mm256_add_ps(v22, v23));

            __m256 m0 = _mm256_mul_ps(r0, v23);
            __m256 m1 = _mm256_mul_ps(r1, v19);
            __m256 m2 = _mm256_mul_ps(r2, v15);
            __m256 m3 = _mm256_mul_ps(r3, v11);
            __m256 m4 = _mm256_mul_ps(r4, v7);
            __m256 m5 = _mm256_mul_ps(r5, v3);

            __m256 out = _mm256_add_ps(
                _mm256_add_ps(_mm256_add_ps(m0, m1), _mm256_add_ps(m2, m3)),
                _mm256_add_ps(m4, m5));
            _mm256_store_ps(&out_buf[i], out);
            total = _mm256_add_ps(total, out);
        }
    }

    float tmp[8];
    _mm256_storeu_ps(tmp, total);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}

int main(void) {
    SetProcessAffinityMask(GetCurrentProcess(), 1ULL << 2);

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);

    init_data();
    g_sink_f = spill_heavy_compute();

    double samples[TIMED_SAMPLES];
    uint64_t final_checksum = 0;

    for (int s = 0; s < TIMED_SAMPLES; ++s) {
        init_data();
        QueryPerformanceCounter(&t0);
        float res = spill_heavy_compute();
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
