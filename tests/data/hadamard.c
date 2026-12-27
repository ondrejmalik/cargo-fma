#include <stdint.h>
#include <stdio.h>
#include <time.h>

extern void transform(const uint32_t *input, uint32_t *output, unsigned blocks);

int main(int argc, char **argv) {
    if (!REDUCTION && !__builtin_cpu_supports("avx")) return 2;
    enum { blocks = 64, words = blocks * 32 };
    _Alignas(64) uint32_t input[words], output[words];
    uint32_t seed = 1234567;
    for (unsigned n = 0; n < (argc > 1 ? 160u : 1u); ++n) {
        for (unsigned i = 0; i < words; ++i) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            input[i] = seed;
        }
        transform(input, output, blocks);
        for (unsigned i = 0; i < words; ++i) {
            unsigned row = (i / 4) % 8;
            uint32_t expected = 0;
            if (REDUCTION) {
                for (unsigned j = 0; j < 4; ++j) expected += input[(i / 4) * 4 + j];
            } else {
                for (unsigned j = 0; j < 8; ++j) {
                    uint32_t value = input[(i / 32) * 32 + j * 4 + i % 4];
                    expected += __builtin_parity(row & j) ? -value : value;
                }
            }
            if (expected != output[i]) return 1;
        }
    }
    if (argc > 1) return 0;
    struct timespec begin, end;
    clock_gettime(CLOCK_MONOTONIC, &begin);
    for (unsigned i = 0; i < 80000; ++i) transform(input, output, blocks);
    clock_gettime(CLOCK_MONOTONIC, &end);
    long elapsed = (end.tv_sec - begin.tv_sec) * 1000000000L + end.tv_nsec - begin.tv_nsec;
    printf("{\"value\":%ld,\"unit\":\"ns\"}\n", elapsed);
    return 0;
}
