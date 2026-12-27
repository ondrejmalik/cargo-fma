#include <windows.h>
#include <immintrin.h>
#include <emmintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N_ELEMS 4096
#define INNER_STEPS 1536
#define TIMED_SAMPLES 7

static __declspec(align(32)) float buf_a[N_ELEMS];
static __declspec(align(32)) float buf_b[N_ELEMS];
static __declspec(align(32)) float buf_out[N_ELEMS];
static __declspec(align(32)) const float ZERO_CONST_256[8] = {0, 0, 0, 0, 0, 0, 0, 0};
static __declspec(align(16)) const float ZERO_CONST_128[4] = {0, 0, 0, 0};
static volatile float g_sink_f;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_data(void) {
    uint64_t s = 0x777788889999aaaaULL;
    for (int i = 0; i < N_ELEMS; ++i) {
        buf_a[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0005f;
        buf_b[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0005f;
        buf_out[i] = 0.0f;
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

/* Non-inlined legacy SSE2 helper to force AVX2 <-> SSE transition boundary. */
__declspec(noinline)
__attribute__((target("sse2,no-avx")))
static float sse_boundary_helper(const float *p) {
    float out;
    __asm__ volatile (
        "movaps (%1), %%xmm0\n\t"
        "movaps (%2), %%xmm1\n\t"
        "addps %%xmm0, %%xmm1\n\t"
        "mulps %%xmm0, %%xmm1\n\t"
        "movss %%xmm1, %0\n\t"
        : "=x"(out)
        : "r"(p), "r"(ZERO_CONST_128)
        : "xmm0", "xmm1", "memory"
    );
    return out;
}

/* Mixed AVX2 / SSE call boundary + redundant vzeroupper + .rdata zero constant loads. */
__declspec(noinline)
static float vzeroupper_hazard_loop(void) {
    float scalar_acc = 0.0f;

    for (int step = 0; step < INNER_STEPS; ++step) {
        for (int i = 0; i < N_ELEMS; i += 8) {
            __m256 a = _mm256_load_ps(&buf_a[i]);
            __m256 b = _mm256_load_ps(&buf_b[i]);
            __m256 z256;

            /* Explicit .rdata zero constant load + redundant back-to-back vzeroupper */
            __asm__ volatile (
                "vmovaps %1, %0\n\t"
                : "=x"(z256)
                : "m"(ZERO_CONST_256[0])
            );

            __m256 c = _mm256_add_ps(_mm256_mul_ps(a, b), z256);
            _mm256_store_ps(&buf_out[i], c);

            /* Redundant vzeroupper pair across helper boundary */
            __asm__ volatile (
                "vzeroupper\n\t"
                "vzeroupper\n\t"
                ::: "memory"
            );

            if ((i & 63) == 0) {
                scalar_acc += sse_boundary_helper(&buf_out[i]);
                __asm__ volatile ("vzeroupper\n\t" ::: "memory");
            }
        }
    }
    return scalar_acc;
}

int main(void) {
    SetProcessAffinityMask(GetCurrentProcess(), 1ULL << 2);

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);

    init_data();
    g_sink_f = vzeroupper_hazard_loop();

    double samples[TIMED_SAMPLES];
    uint64_t final_checksum = 0;

    for (int s = 0; s < TIMED_SAMPLES; ++s) {
        init_data();
        QueryPerformanceCounter(&t0);
        float res = vzeroupper_hazard_loop();
        QueryPerformanceCounter(&t1);
        g_sink_f = res;
        samples[s] = (double)(t1.QuadPart - t0.QuadPart) * 1e9 / (double)freq.QuadPart;
        if (s == TIMED_SAMPLES - 1) {
            final_checksum = fnv1a_bytes(buf_out, sizeof(buf_out));
        }
    }

    qsort(samples, TIMED_SAMPLES, sizeof(double), cmp_double);
    double med = samples[TIMED_SAMPLES / 2];

    printf("{\"value\": %.3f, \"unit\": \"ns\", \"checksum\": \"0x%016llx\"}\n",
           med, (unsigned long long)final_checksum);
    fflush(stdout);
    return 0;
}
