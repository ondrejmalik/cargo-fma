#include <windows.h>
#include <emmintrin.h>
#include <xmmintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N_PARTICLES 4096
#define INNER_STEPS 256
#define TIMED_SAMPLES 7

static __declspec(align(16)) float px[N_PARTICLES], py[N_PARTICLES], pz[N_PARTICLES];
static __declspec(align(16)) float vx[N_PARTICLES], vy[N_PARTICLES], vz[N_PARTICLES];
static __declspec(align(16)) float ax[N_PARTICLES], ay[N_PARTICLES], az[N_PARTICLES];
static __declspec(align(16)) float drag[N_PARTICLES];
static __declspec(align(16)) float out_energy[N_PARTICLES];
static volatile float g_sink_f;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_data(void) {
    uint64_t s = 0x123456789abcdef0ULL;
    for (int i = 0; i < N_PARTICLES; ++i) {
        px[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.001f;
        py[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.001f;
        pz[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.001f;
        vx[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0005f;
        vy[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0005f;
        vz[i] = (float)((int32_t)(splitmix64(&s) & 0xFFFF) - 32768) * 0.0005f;
        ax[i] = (float)((int32_t)(splitmix64(&s) & 0xFFF) - 2048) * 0.0002f;
        ay[i] = (float)((int32_t)(splitmix64(&s) & 0xFFF) - 2048) * 0.0002f;
        az[i] = (float)((int32_t)(splitmix64(&s) & 0xFFF) - 2048) * 0.0002f;
        drag[i] = 0.995f + (float)(splitmix64(&s) & 0xFF) * 0.00001f;
        out_energy[i] = 0.0f;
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

/* Legacy SSE2 3D particle update with explicit vector copies, add/sub/mul, and zeroing. */
__declspec(noinline)
static float sse_particle_step(float dt) {
    __m128 vdt = _mm_set1_ps(dt);
    __m128 vhalf = _mm_set1_ps(0.5f);
    __m128 vzero = _mm_setzero_ps();
    __m128 vacc = _mm_setzero_ps();

    for (int step = 0; step < INNER_STEPS; ++step) {
        for (int i = 0; i < N_PARTICLES; i += 4) {
            __m128 x = _mm_load_ps(&px[i]);
            __m128 y = _mm_load_ps(&py[i]);
            __m128 z = _mm_load_ps(&pz[i]);

            __m128 ux = _mm_load_ps(&vx[i]);
            __m128 uy = _mm_load_ps(&vy[i]);
            __m128 uz = _mm_load_ps(&vz[i]);

            __m128 fx = _mm_load_ps(&ax[i]);
            __m128 fy = _mm_load_ps(&ay[i]);
            __m128 fz = _mm_load_ps(&az[i]);
            __m128 dr = _mm_load_ps(&drag[i]);

            /* Legacy SSE2 2-operand chains generate movaps copies before arithmetic */
            __m128 nx = _mm_add_ps(x, _mm_mul_ps(ux, vdt));
            __m128 ny = _mm_add_ps(y, _mm_mul_ps(uy, vdt));
            __m128 nz = _mm_add_ps(z, _mm_mul_ps(uz, vdt));

            __m128 nux = _mm_mul_ps(_mm_add_ps(ux, _mm_mul_ps(fx, vdt)), dr);
            __m128 nuy = _mm_mul_ps(_mm_add_ps(uy, _mm_mul_ps(fy, vdt)), dr);
            __m128 nuz = _mm_mul_ps(_mm_add_ps(uz, _mm_mul_ps(fz, vdt)), dr);

            __m128 dx = _mm_sub_ps(nx, x);
            __m128 dy = _mm_sub_ps(ny, y);
            __m128 dz = _mm_sub_ps(nz, z);

            __m128 ke = _mm_mul_ps(vhalf,
                _mm_add_ps(_mm_mul_ps(nux, nux),
                _mm_add_ps(_mm_mul_ps(nuy, nuy), _mm_mul_ps(nuz, nuz))));
            __m128 disp = _mm_add_ps(_mm_mul_ps(dx, dx),
                _mm_add_ps(_mm_mul_ps(dy, dy), _mm_mul_ps(dz, dz)));
            __m128 e = _mm_add_ps(_mm_sub_ps(ke, disp), vzero);

            _mm_store_ps(&px[i], nx);
            _mm_store_ps(&py[i], ny);
            _mm_store_ps(&pz[i], nz);
            _mm_store_ps(&vx[i], nux);
            _mm_store_ps(&vy[i], nuy);
            _mm_store_ps(&vz[i], nuz);
            _mm_store_ps(&out_energy[i], e);
            vacc = _mm_add_ps(vacc, e);
        }
    }

    float tmp[4];
    _mm_storeu_ps(tmp, vacc);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3];
}

int main(void) {
    SetProcessAffinityMask(GetCurrentProcess(), 1ULL << 2);

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);

    /* Warmup */
    init_data();
    g_sink_f = sse_particle_step(0.016f);

    double samples[TIMED_SAMPLES];
    uint64_t final_checksum = 0;

    for (int s = 0; s < TIMED_SAMPLES; ++s) {
        init_data();
        QueryPerformanceCounter(&t0);
        float res = sse_particle_step(0.016f);
        QueryPerformanceCounter(&t1);
        g_sink_f = res;
        samples[s] = (double)(t1.QuadPart - t0.QuadPart) * 1e9 / (double)freq.QuadPart;
        if (s == TIMED_SAMPLES - 1) {
            final_checksum = fnv1a_bytes(out_energy, sizeof(out_energy));
            final_checksum ^= fnv1a_bytes(px, sizeof(px));
        }
    }

    qsort(samples, TIMED_SAMPLES, sizeof(double), cmp_double);
    double med = samples[TIMED_SAMPLES / 2];

    printf("{\"value\": %.3f, \"unit\": \"ns\", \"checksum\": \"0x%016llx\"}\n",
           med, (unsigned long long)final_checksum);
    fflush(stdout);
    return 0;
}
