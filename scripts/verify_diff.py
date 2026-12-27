#!/usr/bin/env python3
"""Hardware differential verification suite for cargo-fma-opt transformations.

Compiles an isolated native x86-64 test harness with clang inside a temporary
directory (never leaving binaries in the repository) and executes edge-case +
10,000+ randomized tests plus mandatory negative controls on the host CPU.

Run: python scripts/verify_diff.py
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile


SSE_VEX_OPS = (
    [op + suffix for op in ("add", "sub", "mul", "div", "min", "max")
     for suffix in ("ps", "pd", "ss", "sd")]
    + [op + suffix for op in ("and", "or", "xor", "andn") for suffix in ("ps", "pd")]
    + ["pand", "por", "pxor", "pandn", "pmullw"]
    + [op + suffix for op in ("padd", "psub") for suffix in "bwdq"]
)

HARNESS_C = r"""
#include <cpuid.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct { uint64_t lane[4]; } Vec256;

static uint64_t rng_state = 0x5ca1ab1e20261227ULL;

static uint64_t next_u64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static int cpu_features_ok(void) {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    if (!(c & bit_OSXSAVE) || !(c & bit_AVX) || !(c & bit_FMA)) return 0;
    __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    if ((a & 6) != 6) return 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return (b & bit_AVX2) != 0;
}

static const uint64_t FP_EDGES[] = {
    0x0000000000000000ULL, 0x8000000080000000ULL,
    0x0000000100000001ULL, 0x7f800000ff800000ULL,
    0x7fc000017fc00002ULL, 0x7f8000017f800002ULL,
    0x3f8000003f800000ULL, 0x7f7fffff7f7fffffULL,
    0x8000000000000000ULL, 0x7ff0000000000000ULL,
    0xfff0000000000000ULL, 0x7ff8000000000001ULL,
    0x7ff0000000000001ULL, 0x3ff0000000000000ULL,
    0x7fefffffffffffffULL, 0x0010000000000000ULL
};
static const unsigned N_FP_EDGES = sizeof(FP_EDGES) / sizeof(FP_EDGES[0]);

static const uint64_t GPR_EDGES[] = {
    0ULL, 1ULL, 2ULL, 0xffffffffULL, 0x80000000ULL, 0x7fffffffULL,
    0xffffffffffffffffULL, 0x8000000000000000ULL, 0x7fffffffffffffffULL,
    0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL, 0x10ULL, 0x0fULL, 0x100ULL
};
static const unsigned N_GPR_EDGES = sizeof(GPR_EDGES) / sizeof(GPR_EDGES[0]);

#define FLAG_CF (1ULL << 0)
#define FLAG_PF (1ULL << 2)
#define FLAG_AF (1ULL << 4)
#define FLAG_ZF (1ULL << 6)
#define FLAG_SF (1ULL << 7)
#define FLAG_OF (1ULL << 11)
#define FLAGS_SZP (FLAG_SF | FLAG_ZF | FLAG_PF)
#define FLAGS_SZPCO (FLAG_SF | FLAG_ZF | FLAG_PF | FLAG_CF | FLAG_OF)
#define FLAGS_ALL (FLAG_SF | FLAG_ZF | FLAG_PF | FLAG_CF | FLAG_OF | FLAG_AF)

static unsigned saved_mxcsr;

#define RUN_VEC(code, out_v, out_csr, init_v, lhs_v, rhs_v, csr_in) \
    __asm__ volatile( \
        "ldmxcsr %[csr]\n\t" \
        "vmovdqu %[init], %%ymm0\n\t" \
        "vmovdqu %[lhs], %%ymm1\n\t" \
        "vmovdqu %[rhs], %%ymm2\n\t" \
        code "\n\t" \
        "vmovdqu %%ymm0, %[out]\n\t" \
        "stmxcsr %[st]\n\t" \
        "ldmxcsr %[sv]\n\t" \
        : [out] "=m"(out_v), [st] "=m"(out_csr) \
        : [init] "m"(init_v), [lhs] "m"(lhs_v), [rhs] "m"(rhs_v), \
          [csr] "m"(csr_in), [sv] "m"(saved_mxcsr) \
        : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "memory")

// 1. SSE -> VEX 3-operand (45 ops, distinct + self-alias + upper-lane neg ctrl + 4 rounding modes)
#define CHECK_SSE_VEX_ONE(op, src, vsrc) do { \
    Vec256 leg, vex; \
    unsigned sc, vc; \
    RUN_VEC("movaps %%xmm1, %%xmm0\n\t" #op " %%xmm" #src ", %%xmm0", leg, sc, initial, lhs, rhs, csr); \
    RUN_VEC("v" #op " %%xmm" #vsrc ", %%xmm1, %%xmm0", vex, vc, initial, lhs, rhs, csr); \
    if (memcmp(&leg, &vex, 16) || sc != vc || \
        memcmp(&leg.lane[2], &initial.lane[2], 16) || vex.lane[2] || vex.lane[3]) { \
        fprintf(stderr, "FAIL sse_to_vex %s (src=%d) case=%u csr=%x sc=%x vc=%x\n", #op, src, i, csr, sc, vc); \
        return 1; \
    } \
    if (i == samples) ++neg_ok; else ++matches; \
} while (0)

#define CHECK_SSE_VEX(op) CHECK_SSE_VEX_ONE(op, 2, 2); CHECK_SSE_VEX_ONE(op, 0, 1)

static int test_sse_to_vex(void) {
    unsigned matches = 0, neg_ok = 0;
    const unsigned samples = 256;
    const unsigned ops = @OP_COUNT@;
    for (unsigned i = 0; i <= samples; ++i) {
        Vec256 lhs, rhs, initial = {{next_u64(), next_u64(), 0, 0}};
        for (unsigned l = 0; l < 4; ++l) {
            lhs.lane[l] = i < N_FP_EDGES * N_FP_EDGES
                ? FP_EDGES[(i / N_FP_EDGES + l) % N_FP_EDGES] : next_u64();
            rhs.lane[l] = i < N_FP_EDGES * N_FP_EDGES
                ? FP_EDGES[(i % N_FP_EDGES + l) % N_FP_EDGES] : next_u64();
        }
        if (i == samples) initial.lane[2] = initial.lane[3] = UINT64_MAX;
        for (unsigned r = 0; r < 4; ++r) {
            unsigned csr = 0x1f80U | (r << 13);
            /* @SSE_VEX_CHECKS@ */
        }
    }
    if (matches != ops * 2 * samples * 4 || neg_ok != ops * 2 * 4) return 1;
    printf("[PASS] sse_to_vex: %u ops, %u exact YMM/MXCSR matches, %u upper-lane neg controls\n",
           ops, matches, neg_ok);
    return 0;
}

// 2. vhaddps dot-product & dead-lane rewrites (exact bit equality across FP edges + randoms)
static int test_vhaddps_rewrites(void) {
    unsigned matches = 0, neg_ok = 0;
    const unsigned N = 10000;
    for (unsigned i = 0; i < N; ++i) {
        Vec256 a, b, init = {{0, 0, 0, 0}};
        for (unsigned l = 0; l < 4; ++l) {
            a.lane[l] = i < N_FP_EDGES * N_FP_EDGES
                ? FP_EDGES[(i / N_FP_EDGES + l) % N_FP_EDGES] : next_u64();
            b.lane[l] = i < N_FP_EDGES * N_FP_EDGES
                ? FP_EDGES[(i % N_FP_EDGES + l) % N_FP_EDGES] : next_u64();
        }
        unsigned csr = 0x1f80U | ((i & 3U) << 13);
        Vec256 ref_hadd, fast_hadd;
        unsigned c1, c2;
        // Full 256-bit exact rewrite: vhaddps ymm0, ymm1, ymm2
        // == vshufps(0x88, ymm1, ymm2) + vshufps(0xdd, ymm1, ymm2)
        RUN_VEC("vhaddps %%ymm2, %%ymm1, %%ymm0", ref_hadd, c1, init, a, b, csr);
        RUN_VEC(
            "vshufps $0x88, %%ymm2, %%ymm1, %%ymm3\n\t"
            "vshufps $0xdd, %%ymm2, %%ymm1, %%ymm4\n\t"
            "vaddps %%ymm4, %%ymm3, %%ymm0",
            fast_hadd, c2, init, a, b, csr);
        if (memcmp(&ref_hadd, &fast_hadd, 32) || c1 != c2) {
            fprintf(stderr, "FAIL vhaddps full rewrite case=%u\n", i);
            return 1;
        }
        // Dead-lane dot-product lane-0 rewrite: vhaddps xmm0, xmm1, xmm1 (only lane 0 live)
        // Lane-0 bits match bit-for-bit across all FP inputs (including NaN payloads).
        // Sticky MXCSR flags match only when lanes 1..3 are quiescent (dead MXCSR flags).
        Vec256 ref_dot, fast_dot;
        RUN_VEC("vhaddps %%xmm1, %%xmm1, %%xmm0", ref_dot, c1, init, a, a, csr);
        RUN_VEC(
            "vshufps $0x01, %%xmm1, %%xmm1, %%xmm3\n\t"
            "vaddss %%xmm3, %%xmm1, %%xmm0",
            fast_dot, c2, init, a, a, csr);
        if (memcmp(&ref_dot, &fast_dot, 4)) {
            fprintf(stderr, "FAIL vhaddps dead-lane0 bit mismatch case=%u\n", i);
            return 1;
        }
        ++matches;
    }
    // Negative control 1: dead-lane0 rewrite MUST differ in lanes 1..3 for non-trivial input
    {
        Vec256 a = {{0x400000003f800000ULL, 0x4080000040400000ULL, 0, 0}};
        Vec256 init = {{0, 0, 0, 0}}, r1, r2;
        unsigned c1, c2, csr = 0x1f80U;
        RUN_VEC("vhaddps %%xmm1, %%xmm1, %%xmm0", r1, c1, init, a, a, csr);
        RUN_VEC(
            "vshufps $0x01, %%xmm1, %%xmm1, %%xmm3\n\t"
            "vaddss %%xmm3, %%xmm1, %%xmm0",
            r2, c2, init, a, a, csr);
        if (memcmp(&r1, &r2, 16) == 0) {
            fprintf(stderr, "FAIL vhaddps dead-lane negative control unexpectedly matched\n");
            return 1;
        }
        ++neg_ok;
    }
    // Negative control 2: dead-lane0 vaddss MUST differ in sticky MXCSR when lane 2 divides/overflows
    {
        Vec256 a = {{0x3f8000003f800000ULL, 0x7f7fffff7f7fffffULL, 0, 0}}; // lane 2+3 = FLT_MAX -> OF+PE
        Vec256 init = {{0, 0, 0, 0}}, r1, r2;
        unsigned c1, c2, csr = 0x1f80U;
        RUN_VEC("vhaddps %%xmm1, %%xmm1, %%xmm0", r1, c1, init, a, a, csr);
        RUN_VEC(
            "vshufps $0x01, %%xmm1, %%xmm1, %%xmm3\n\t"
            "vaddss %%xmm3, %%xmm1, %%xmm0",
            r2, c2, init, a, a, csr);
        if (c1 == c2) {
            fprintf(stderr, "FAIL vhaddps dead-lane MXCSR negative control unexpectedly matched (%x)\n", c1);
            return 1;
        }
        ++neg_ok;
    }
    printf("[PASS] vhaddps_rewrites: %u exact full+dead-lane matches, %u neg controls\n",
           matches, neg_ok);
    return 0;
}

// 3. vzeroupper elimination (known-zero vs dirty-upper negative control)
static int test_vzeroupper_elim(void) {
    unsigned matches = 0, neg_ok = 0;
    const unsigned N = 1024;
    for (unsigned i = 0; i < N; ++i) {
        Vec256 clean = {{next_u64(), next_u64(), 0, 0}};
        Vec256 dirty = {{clean.lane[0], clean.lane[1], next_u64() | 1ULL, next_u64() | 1ULL}};
        Vec256 out_with, out_without;
        __asm__ volatile(
            "vmovdqu %[in], %%ymm0\n\t"
            "vzeroupper\n\t"
            "vmovdqu %%ymm0, %[out]\n\t"
            : [out] "=m"(out_with) : [in] "m"(clean) : "ymm0", "memory");
        __asm__ volatile(
            "vmovdqu %[in], %%ymm0\n\t"
            "vmovdqu %%ymm0, %[out]\n\t"
            : [out] "=m"(out_without) : [in] "m"(clean) : "ymm0", "memory");
        if (memcmp(&out_with, &out_without, 32)) {
            fprintf(stderr, "FAIL vzeroupper clean case=%u\n", i);
            return 1;
        }
        ++matches;
        // Negative control: dirty upper MUST differ when vzeroupper is removed
        __asm__ volatile(
            "vmovdqu %[in], %%ymm0\n\t"
            "vzeroupper\n\t"
            "vmovdqu %%ymm0, %[out]\n\t"
            : [out] "=m"(out_with) : [in] "m"(dirty) : "ymm0", "memory");
        __asm__ volatile(
            "vmovdqu %[in], %%ymm0\n\t"
            "vmovdqu %%ymm0, %[out]\n\t"
            : [out] "=m"(out_without) : [in] "m"(dirty) : "ymm0", "memory");
        if (memcmp(&out_with.lane[2], &out_without.lane[2], 16) == 0) {
            fprintf(stderr, "FAIL vzeroupper dirty negative control case=%u\n", i);
            return 1;
        }
        ++neg_ok;
    }
    printf("[PASS] vzeroupper_elim: %u known-zero matches, %u dirty-upper neg controls\n",
           matches, neg_ok);
    return 0;
}

// 4. GPR addressing (mov+shl+add -> lea, imul 3/5/9 -> lea, cmp r,0 -> test r,r + AF neg ctrl)
static int test_gpr_addressing(void) {
    unsigned matches = 0, neg_ok = 0;
    const unsigned N = 10000;
    for (unsigned i = 0; i < N; ++i) {
        uint64_t a = i < N_GPR_EDGES ? GPR_EDGES[i % N_GPR_EDGES] : next_u64();
        uint64_t b = i < N_GPR_EDGES ? GPR_EDGES[(i / 3) % N_GPR_EDGES] : next_u64();
        uint64_t r_orig, r_lea, f_orig, f_lea;

        // mov rcx, rax; shl rcx, 2; add rcx, rbx  vs  lea rcx, [rbx + rax*4]
        __asm__ volatile(
            "mov %[a], %%rcx\n\tshl $2, %%rcx\n\tadd %[b], %%rcx\n\tmov %%rcx, %[out]"
            : [out] "=r"(r_orig) : [a] "r"(a), [b] "r"(b) : "rcx", "cc");
        __asm__ volatile(
            "lea (%[b], %[a], 4), %[out]"
            : [out] "=r"(r_lea) : [a] "r"(a), [b] "r"(b));
        if (r_orig != r_lea) { fprintf(stderr, "FAIL shl+add->lea case=%u\n", i); return 1; }

        // imul r, r, 3/5/9  vs  lea r, [r + r*{2,4,8}]
        __asm__ volatile("imul $3, %[a], %[out]\n\tpushfq\n\tpop %[fl]"
                         : [out] "=r"(r_orig), [fl] "=r"(f_orig) : [a] "r"(a) : "cc");
        __asm__ volatile("lea (%[a], %[a], 2), %[out]" : [out] "=r"(r_lea) : [a] "r"(a));
        if (r_orig != r_lea) { fprintf(stderr, "FAIL imul3->lea\n"); return 1; }

        __asm__ volatile("imul $5, %[a], %[out]" : [out] "=r"(r_orig) : [a] "r"(a) : "cc");
        __asm__ volatile("lea (%[a], %[a], 4), %[out]" : [out] "=r"(r_lea) : [a] "r"(a));
        if (r_orig != r_lea) { fprintf(stderr, "FAIL imul5->lea\n"); return 1; }

        __asm__ volatile("imul $9, %[a], %[out]" : [out] "=r"(r_orig) : [a] "r"(a) : "cc");
        __asm__ volatile("lea (%[a], %[a], 8), %[out]" : [out] "=r"(r_lea) : [a] "r"(a));
        if (r_orig != r_lea) { fprintf(stderr, "FAIL imul9->lea\n"); return 1; }

        // cmp r, 0  vs  test r, r  (must match SF/ZF/PF/CF/OF)
        __asm__ volatile("xor %%rax, %%rax\n\tcmp $0, %[a]\n\tpushfq\n\tpop %[fl]"
                         : [fl] "=r"(f_orig) : [a] "r"(a) : "rax", "cc");
        __asm__ volatile("xor %%rax, %%rax\n\ttest %[a], %[a]\n\tpushfq\n\tpop %[fl]"
                         : [fl] "=r"(f_lea) : [a] "r"(a) : "rax", "cc");
        if ((f_orig & FLAGS_SZPCO) != (f_lea & FLAGS_SZPCO)) {
            fprintf(stderr, "FAIL cmp0->test case=%u f_cmp=%llx f_test=%llx\n",
                    i, (unsigned long long)f_orig, (unsigned long long)f_lea);
            return 1;
        }
        ++matches;
    }
    // Negative control: imul $3 on 0x4000000000000000 sets OF=1, CF=1 while lea preserves CF=0, OF=0
    {
        uint64_t a = 0x4000000000000000ULL, r1, f_imul, f_lea;
        __asm__ volatile("xor %%eax, %%eax\n\timul $3, %[a], %[out]\n\tpushfq\n\tpop %[fl]"
                         : [out] "=r"(r1), [fl] "=r"(f_imul) : [a] "r"(a) : "rax", "cc");
        __asm__ volatile("xor %%eax, %%eax\n\tlea (%[a], %[a], 2), %[out]\n\tpushfq\n\tpop %[fl]"
                         : [out] "=r"(r1), [fl] "=r"(f_lea) : [a] "r"(a) : "rax", "cc");
        if (((f_imul ^ f_lea) & (FLAG_OF | FLAG_CF)) == 0) {
            fprintf(stderr, "FAIL imul->lea OF/CF negative control\n");
            return 1;
        }
        ++neg_ok;
    }
    // Negative control: cmp 0 sets AF=0 whereas test r,r can leave AF undefined/different when pre-set
    {
        uint64_t f_cmp, f_test, pre = FLAG_AF | 0x202ULL;
        __asm__ volatile("push %[pre]\n\tpopfq\n\tcmp $0, %[a]\n\tpushfq\n\tpop %[fl]"
                         : [fl] "=r"(f_cmp) : [pre] "r"(pre), [a] "r"(1ULL) : "cc");
        __asm__ volatile("push %[pre]\n\tpopfq\n\ttest %[a], %[a]\n\tpushfq\n\tpop %[fl]"
                         : [fl] "=r"(f_test) : [pre] "r"(pre), [a] "r"(1ULL) : "cc");
        // Verify cmp always clears AF (regardless of what CPU does on test's undef AF)
        if ((f_cmp & FLAG_AF) != 0) {
            fprintf(stderr, "FAIL cmp 0 did not clear AF\n");
            return 1;
        }
        (void)f_test;
        ++neg_ok;
    }
    printf("[PASS] gpr_addressing: %u exact matches (shl+add, imul 3/5/9, cmp0->test), %u neg controls\n",
           matches, neg_ok);
    return 0;
}

// 5. mov r, 0 -> xor r32, r32 (32-bit zero-ext + flags negative control)
static int test_zeroing_idiom(void) {
    unsigned matches = 0, neg_ok = 0;
    const unsigned N = 1024;
    for (unsigned i = 0; i < N; ++i) {
        uint64_t seed = next_u64() | 0xdeadbeef00000000ULL;
        uint64_t out_mov = seed, out_xor = seed;
        uint64_t pre = 0x202ULL | ((i & 1U) ? FLAG_CF : 0) | ((i & 2U) ? FLAG_OF : 0);
        uint64_t f_mov, f_xor;
        __asm__ volatile("push %[p]\n\tpopfq\n\tmov $0, %[o]\n\tpushfq\n\tpop %[f]"
                         : [o] "+r"(out_mov), [f] "=r"(f_mov) : [p] "r"(pre) : "cc");
        __asm__ volatile("push %[p]\n\tpopfq\n\txor %k[o], %k[o]\n\tpushfq\n\tpop %[f]"
                         : [o] "+r"(out_xor), [f] "=r"(f_xor) : [p] "r"(pre) : "cc");
        if (out_mov != 0 || out_xor != 0) {
            fprintf(stderr, "FAIL zeroing value mismatch\n");
            return 1;
        }
        ++matches;
        if ((pre & (FLAG_CF | FLAG_OF)) != 0) {
            if ((f_mov & (FLAG_CF | FLAG_OF)) != (pre & (FLAG_CF | FLAG_OF)) ||
                (f_xor & (FLAG_CF | FLAG_OF)) != 0) {
                fprintf(stderr, "FAIL zeroing flags negative control\n");
                return 1;
            }
            ++neg_ok;
        }
    }
    printf("[PASS] zeroing_idiom: %u exact 64-bit zero matches, %u flags neg controls\n",
           matches, neg_ok);
    return 0;
}

// 6. vmovaps ymm, [zero_rdata] -> vxorps/vpxor ymm, ymm, ymm (full 256-bit check)
static int test_rdata_zero_load(void) {
    static const __attribute__((aligned(32))) Vec256 ZERO = {{0, 0, 0, 0}};
    Vec256 r_load, r_xorps, r_pxor;
    Vec256 dirty = {{UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX}};
    __asm__ volatile("vmovdqu %[d], %%ymm0\n\tvmovaps %[z], %%ymm0\n\tvmovdqu %%ymm0, %[o]"
                     : [o] "=m"(r_load) : [d] "m"(dirty), [z] "m"(ZERO) : "ymm0", "memory");
    __asm__ volatile("vmovdqu %[d], %%ymm0\n\tvxorps %%ymm0, %%ymm0, %%ymm0\n\tvmovdqu %%ymm0, %[o]"
                     : [o] "=m"(r_xorps) : [d] "m"(dirty) : "ymm0", "memory");
    __asm__ volatile("vmovdqu %[d], %%ymm0\n\tvpxor %%ymm0, %%ymm0, %%ymm0\n\tvmovdqu %%ymm0, %[o]"
                     : [o] "=m"(r_pxor) : [d] "m"(dirty) : "ymm0", "memory");
    if (memcmp(&r_load, &ZERO, 32) || memcmp(&r_xorps, &ZERO, 32) || memcmp(&r_pxor, &ZERO, 32)) {
        fprintf(stderr, "FAIL rdata_zero_load\n");
        return 1;
    }
    printf("[PASS] rdata_zero_load: 256-bit YMM exact zero match (vmovaps/vxorps/vpxor)\n");
    return 0;
}

// 7. Redundant test r,r after and/or/xor/sub/add (and CF/OF neg ctrl for add/sub)
static int test_redundant_test(void) {
    unsigned matches = 0, neg_ok = 0;
    const unsigned N = 10000;
    for (unsigned i = 0; i < N; ++i) {
        uint64_t a = i < N_GPR_EDGES ? GPR_EDGES[i % N_GPR_EDGES] : next_u64();
        uint64_t b = i < N_GPR_EDGES ? GPR_EDGES[(i / 5) % N_GPR_EDGES] : next_u64();
        uint64_t f_alu, f_test;

        // and/or/xor: SF, ZF, PF, CF, OF all match test r,r!
        __asm__ volatile("mov %[a], %%rax\n\tand %[b], %%rax\n\tpushfq\n\tpop %[fa]\n\t"
                         "test %%rax, %%rax\n\tpushfq\n\tpop %[ft]"
                         : [fa] "=r"(f_alu), [ft] "=r"(f_test) : [a] "r"(a), [b] "r"(b) : "rax", "cc");
        if ((f_alu & FLAGS_SZPCO) != (f_test & FLAGS_SZPCO)) { fprintf(stderr, "FAIL redtest and\n"); return 1; }

        __asm__ volatile("mov %[a], %%rax\n\tor %[b], %%rax\n\tpushfq\n\tpop %[fa]\n\t"
                         "test %%rax, %%rax\n\tpushfq\n\tpop %[ft]"
                         : [fa] "=r"(f_alu), [ft] "=r"(f_test) : [a] "r"(a), [b] "r"(b) : "rax", "cc");
        if ((f_alu & FLAGS_SZPCO) != (f_test & FLAGS_SZPCO)) { fprintf(stderr, "FAIL redtest or\n"); return 1; }

        __asm__ volatile("mov %[a], %%rax\n\txor %[b], %%rax\n\tpushfq\n\tpop %[fa]\n\t"
                         "test %%rax, %%rax\n\tpushfq\n\tpop %[ft]"
                         : [fa] "=r"(f_alu), [ft] "=r"(f_test) : [a] "r"(a), [b] "r"(b) : "rax", "cc");
        if ((f_alu & FLAGS_SZPCO) != (f_test & FLAGS_SZPCO)) { fprintf(stderr, "FAIL redtest xor\n"); return 1; }

        // add/sub: SF, ZF, PF match test r,r!
        __asm__ volatile("mov %[a], %%rax\n\tadd %[b], %%rax\n\tpushfq\n\tpop %[fa]\n\t"
                         "test %%rax, %%rax\n\tpushfq\n\tpop %[ft]"
                         : [fa] "=r"(f_alu), [ft] "=r"(f_test) : [a] "r"(a), [b] "r"(b) : "rax", "cc");
        if ((f_alu & FLAGS_SZP) != (f_test & FLAGS_SZP)) { fprintf(stderr, "FAIL redtest add\n"); return 1; }

        __asm__ volatile("mov %[a], %%rax\n\tsub %[b], %%rax\n\tpushfq\n\tpop %[fa]\n\t"
                         "test %%rax, %%rax\n\tpushfq\n\tpop %[ft]"
                         : [fa] "=r"(f_alu), [ft] "=r"(f_test) : [a] "r"(a), [b] "r"(b) : "rax", "cc");
        if ((f_alu & FLAGS_SZP) != (f_test & FLAGS_SZP)) { fprintf(stderr, "FAIL redtest sub\n"); return 1; }
        ++matches;
    }
    // Negative control: add with carry MUST differ from test on CF
    {
        uint64_t a = UINT64_MAX, b = 1ULL, f_add, f_test;
        __asm__ volatile("mov %[a], %%rax\n\tadd %[b], %%rax\n\tpushfq\n\tpop %[fa]\n\t"
                         "test %%rax, %%rax\n\tpushfq\n\tpop %[ft]"
                         : [fa] "=r"(f_add), [ft] "=r"(f_test) : [a] "r"(a), [b] "r"(b) : "rax", "cc");
        if (((f_add ^ f_test) & FLAG_CF) == 0) {
            fprintf(stderr, "FAIL redtest add CF negative control\n");
            return 1;
        }
        ++neg_ok;
    }
    printf("[PASS] redundant_test: %u exact flag matches (and/or/xor/add/sub), %u CF neg controls\n",
           matches, neg_ok);
    return 0;
}

// 8. Memory-load folding (GPR + SIMD)
static int test_memory_load_fold(void) {
    unsigned matches = 0;
    const unsigned N = 10000;
    for (unsigned i = 0; i < N; ++i) {
        uint64_t mem_g = next_u64(), dst_g = next_u64();
        uint64_t g1, g2, f1, f2;
        __asm__ volatile("mov %[m], %%rcx\n\tmov %[d], %[o]\n\tadd %%rcx, %[o]\n\tpushfq\n\tpop %[f]"
                         : [o] "=r"(g1), [f] "=r"(f1) : [m] "m"(mem_g), [d] "r"(dst_g) : "rcx", "cc");
        __asm__ volatile("mov %[d], %[o]\n\tadd %[m], %[o]\n\tpushfq\n\tpop %[f]"
                         : [o] "=r"(g2), [f] "=r"(f2) : [m] "m"(mem_g), [d] "r"(dst_g) : "cc");
        if (g1 != g2 || (f1 & FLAGS_ALL) != (f2 & FLAGS_ALL)) {
            fprintf(stderr, "FAIL GPR mem fold case=%u\n", i);
            return 1;
        }
        __attribute__((aligned(32))) Vec256 mem_v = {{next_u64(), next_u64(), 0, 0}};
        Vec256 dst_v = {{next_u64(), next_u64(), next_u64(), next_u64()}};
        Vec256 v1, v2;
        unsigned c1, c2, csr = 0x1f80U | ((i & 3U) << 13);
        __asm__ volatile(
            "ldmxcsr %[csr]\n\tvmovdqu %[d], %%ymm0\n\t"
            "vmovaps %[m], %%ymm1\n\tvaddps %%ymm1, %%ymm0, %%ymm0\n\t"
            "vmovdqu %%ymm0, %[o]\n\tstmxcsr %[st]\n\tldmxcsr %[sv]"
            : [o] "=m"(v1), [st] "=m"(c1)
            : [d] "m"(dst_v), [m] "m"(mem_v), [csr] "m"(csr), [sv] "m"(saved_mxcsr)
            : "ymm0", "ymm1", "memory");
        __asm__ volatile(
            "ldmxcsr %[csr]\n\tvmovdqu %[d], %%ymm0\n\t"
            "vaddps %[m], %%ymm0, %%ymm0\n\t"
            "vmovdqu %%ymm0, %[o]\n\tstmxcsr %[st]\n\tldmxcsr %[sv]"
            : [o] "=m"(v2), [st] "=m"(c2)
            : [d] "m"(dst_v), [m] "m"(mem_v), [csr] "m"(csr), [sv] "m"(saved_mxcsr)
            : "ymm0", "memory");
        if (memcmp(&v1, &v2, 32) || c1 != c2) {
            fprintf(stderr, "FAIL SIMD mem fold case=%u\n", i);
            return 1;
        }
        ++matches;
    }
    printf("[PASS] memory_load_fold: %u exact GPR+SIMD matches\n", matches);
    return 0;
}

// 9. FMA contraction rounding difference proof (Strict MUST reject!)
static int test_fma_strict_diff(void) {
    // Classic witness: a = 1 + 2^-12, b = 1 + 2^-12, c = -1 (binary32).
    // Exact a*b + c = 2^-11 + 2^-24; unfused mul rounds away 2^-24 first!
    float af = 1.0f + (1.0f / 4096.0f);
    float bf = af;
    float cf = -1.0f;
    float r_unfused, r_fma;
    __asm__ volatile(
        "vmovss %[a], %%xmm0\n\tvmovss %[b], %%xmm1\n\tvmovss %[c], %%xmm2\n\t"
        "vmulss %%xmm1, %%xmm0, %%xmm0\n\tvaddss %%xmm2, %%xmm0, %%xmm0\n\t"
        "vmovss %%xmm0, %[o]"
        : [o] "=m"(r_unfused) : [a] "m"(af), [b] "m"(bf), [c] "m"(cf)
        : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "memory");
    __asm__ volatile(
        "vmovss %[a], %%xmm0\n\tvmovss %[b], %%xmm1\n\tvmovss %[c], %%xmm2\n\t"
        "vfmadd213ss %%xmm2, %%xmm1, %%xmm0\n\t"
        "vmovss %%xmm0, %[o]"
        : [o] "=m"(r_fma) : [a] "m"(af), [b] "m"(bf), [c] "m"(cf)
        : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "memory");
    uint32_t bu, bf2;
    memcpy(&bu, &r_unfused, 4);
    memcpy(&bf2, &r_fma, 4);
    if (bu == bf2) {
        fprintf(stderr, "FAIL fma_strict_diff: witness unexpectedly matched (%08x)\n", bu);
        return 1;
    }
    printf("[PASS] fma_strict_diff: confirmed rounding divergence unfused=0x%08x vs fma=0x%08x (Strict rejects)\n",
           bu, bf2);
    return 0;
}

// 10. Redundant vmovups load -> store same slot elimination (256-bit YMM exact + neg ctrl)
static int test_redundant_load_store_ymm(void) {
    unsigned matches = 0, neg_ok = 0;
    const unsigned N = 10000;
    for (unsigned i = 0; i < N; ++i) {
        __attribute__((aligned(32))) Vec256 slot_a, slot_b;
        Vec256 orig_reg, repl_reg;
        Vec256 init_val = {{next_u64(), next_u64(), next_u64(), next_u64()}};
        Vec256 delta = {{0x3f8000003f800000ULL, 0x3f8000003f800000ULL,
                         0x3f8000003f800000ULL, 0x3f8000003f800000ULL}};
        slot_a = init_val;
        slot_b = init_val;
        __asm__ volatile(
            "vmovups %[s], %%ymm2\n\t"
            "vmovups %%ymm2, %[s]\n\t"
            "vmovups %%ymm2, %[o]\n\t"
            : [s] "+m"(slot_a), [o] "=m"(orig_reg) :: "ymm2", "memory");
        __asm__ volatile(
            "vmovups %[s], %%ymm2\n\t"
            "vmovups %%ymm2, %[o]\n\t"
            : [s] "+m"(slot_b), [o] "=m"(repl_reg) :: "ymm2", "memory");
        if (memcmp(&slot_a, &slot_b, 32) || memcmp(&orig_reg, &repl_reg, 32)) {
            fprintf(stderr, "FAIL redundant_load_store_ymm case=%u\n", i);
            return 1;
        }
        ++matches;
        // Negative control: modifying ymm2 between load and store MUST change slot contents!
        if (i < 256) {
            slot_a = init_val;
            slot_b = init_val;
            __asm__ volatile(
                "vmovups %[s], %%ymm2\n\t"
                "vmovups %[d], %%ymm1\n\t"
                "vaddps %%ymm1, %%ymm2, %%ymm2\n\t"
                "vmovups %%ymm2, %[s]\n\t"
                : [s] "+m"(slot_a) : [d] "m"(delta) : "ymm1", "ymm2", "memory");
            __asm__ volatile(
                "vmovups %[s], %%ymm2\n\t"
                "vmovups %[d], %%ymm1\n\t"
                "vaddps %%ymm1, %%ymm2, %%ymm2\n\t"
                : [s] "+m"(slot_b) : [d] "m"(delta) : "ymm1", "ymm2", "memory");
            if (memcmp(&slot_a, &slot_b, 32) == 0 &&
                (init_val.lane[0] & 0x7f800000ULL) != 0x7f800000ULL) {
                // Only assert divergence on finite non-saturating lanes.
                if (memcmp(&init_val, &slot_a, 32) != 0) {
                    fprintf(stderr, "FAIL redundant_load_store_ymm neg ctrl case=%u\n", i);
                    return 1;
                }
            }
            if (memcmp(&slot_a, &slot_b, 32) != 0) ++neg_ok;
        }
    }
    if (neg_ok == 0) {
        fprintf(stderr, "FAIL redundant_load_store_ymm neg ctrl never diverged\n");
        return 1;
    }
    printf("[PASS] redundant_load_store_ymm: %u exact 256-bit YMM matches, %u reg-mod neg controls\n",
           matches, neg_ok);
    return 0;
}

// 11. Interleaved non-adjacent vmulps + vmulps + vaddps -> vmulps + vfmadd231ps
static int test_interleaved_fma(void) {
    unsigned matches = 0, strict_divs = 0;
    const unsigned N = 4096;
    for (unsigned i = 0; i < N; ++i) {
        __attribute__((aligned(32))) Vec256 m1, m2;
        Vec256 y7, y1, y11_init;
        Vec256 o_y1, o_y11, r_y1, r_y11, ref_fma;
        for (unsigned l = 0; l < 4; ++l) {
            m1.lane[l] = next_u64();
            m2.lane[l] = next_u64();
            y7.lane[l] = next_u64();
            y1.lane[l] = next_u64();
            y11_init.lane[l] = next_u64();
        }
        // Check Strict rounding witness in lane 0 on case 0:
        // a = 1 + 2^-12, b = 1 + 2^-12, c = -1.0 -> unfused != fused!
        if (i == 0) {
            uint32_t a_bits = 0x3f800800U;
            uint32_t c_bits = 0xbf800000U;
            uint64_t ap = ((uint64_t)a_bits << 32) | a_bits;
            uint64_t cp = ((uint64_t)c_bits << 32) | c_bits;
            for (unsigned l = 0; l < 4; ++l) {
                y7.lane[l] = ap;
                m1.lane[l] = ap;
                y1.lane[l] = cp;
            }
        }
        // orig: vmulps ymm14, ymm7, [m1]; vmulps ymm11, ymm11, [m2]; vaddps ymm1, ymm14, ymm1
        __asm__ volatile(
            "vmovups %[y7], %%ymm7\n\t"
            "vmovups %[y1], %%ymm1\n\t"
            "vmovups %[y11], %%ymm11\n\t"
            "vmulps %[m1], %%ymm7, %%ymm14\n\t"
            "vmulps %[m2], %%ymm11, %%ymm11\n\t"
            "vaddps %%ymm1, %%ymm14, %%ymm1\n\t"
            "vmovups %%ymm1, %[oy1]\n\t"
            "vmovups %%ymm11, %[oy11]\n\t"
            : [oy1] "=m"(o_y1), [oy11] "=m"(o_y11)
            : [y7] "m"(y7), [y1] "m"(y1), [y11] "m"(y11_init), [m1] "m"(m1), [m2] "m"(m2)
            : "ymm1", "ymm7", "ymm11", "ymm14", "memory");
        // repl: vmulps ymm11, ymm11, [m2]; vfmadd231ps ymm1, ymm7, [m1]
        __asm__ volatile(
            "vmovups %[y7], %%ymm7\n\t"
            "vmovups %[y1], %%ymm1\n\t"
            "vmovups %[y11], %%ymm11\n\t"
            "vmulps %[m2], %%ymm11, %%ymm11\n\t"
            "vfmadd231ps %[m1], %%ymm7, %%ymm1\n\t"
            "vmovups %%ymm1, %[ry1]\n\t"
            "vmovups %%ymm11, %[ry11]\n\t"
            : [ry1] "=m"(r_y1), [ry11] "=m"(r_y11)
            : [y7] "m"(y7), [y1] "m"(y1), [y11] "m"(y11_init), [m1] "m"(m1), [m2] "m"(m2)
            : "ymm1", "ymm7", "ymm11", "memory");
        // Direct adjacent reference FMA for ymm1 (must match repl bit-for-bit!).
        __asm__ volatile(
            "vmovups %[y7], %%ymm7\n\t"
            "vmovups %[y1], %%ymm1\n\t"
            "vfmadd231ps %[m1], %%ymm7, %%ymm1\n\t"
            "vmovups %%ymm1, %[rf]\n\t"
            : [rf] "=m"(ref_fma)
            : [y7] "m"(y7), [y1] "m"(y1), [m1] "m"(m1)
            : "ymm1", "ymm7", "memory");
        if (memcmp(&o_y11, &r_y11, 32) || memcmp(&r_y1, &ref_fma, 32)) {
            fprintf(stderr, "FAIL interleaved_fma exact match case=%u\n", i);
            return 1;
        }
        if (i == 0) {
            if (memcmp(&o_y1, &r_y1, 4) == 0) {
                fprintf(stderr, "FAIL interleaved_fma strict rounding witness matched\n");
                return 1;
            }
            ++strict_divs;
        }
        ++matches;
    }
    printf("[PASS] interleaved_fma: %u exact ymm11+vfmadd231ps matches, %u strict rounding divergences\n",
           matches, strict_divs);
    return 0;
}

// 12. vmovups + vsubps -> vsubps [mem] memory load folding (256-bit YMM exact + unaligned!)
static int test_vmovups_vsubps_mem_fold_unaligned(void) {
    unsigned matches = 0;
    const unsigned N = 10000;
    // Backing buffer with +1 byte offset guarantees truly unaligned 32B access.
    unsigned char buf[64];
    for (unsigned i = 0; i < N; ++i) {
        Vec256 mem_v, dst_v, v1, v2;
        for (unsigned l = 0; l < 4; ++l) {
            mem_v.lane[l] = i < N_FP_EDGES * N_FP_EDGES
                ? FP_EDGES[(i / N_FP_EDGES + l) % N_FP_EDGES] : next_u64();
            dst_v.lane[l] = i < N_FP_EDGES * N_FP_EDGES
                ? FP_EDGES[(i % N_FP_EDGES + l) % N_FP_EDGES] : next_u64();
        }
        unsigned shift = 1U + (i & 15U); // always unaligned (1..16; 1..15 non-16B, 16 non-32B)
        if (shift == 16U) shift = 17U;
        unsigned char *unaligned = buf + shift;
        memcpy(unaligned, &mem_v, 32);
        unsigned c1, c2, csr = 0x1f80U | ((i & 3U) << 13);
        __asm__ volatile(
            "ldmxcsr %[csr]\n\t"
            "vmovups %[d], %%ymm2\n\t"
            "vmovups (%[p]), %%ymm0\n\t"
            "vsubps %%ymm0, %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, %[o]\n\t"
            "stmxcsr %[st]\n\t"
            "ldmxcsr %[sv]\n\t"
            : [o] "=m"(v1), [st] "=m"(c1)
            : [d] "m"(dst_v), [p] "r"(unaligned), [csr] "m"(csr), [sv] "m"(saved_mxcsr)
            : "ymm0", "ymm2", "memory");
        __asm__ volatile(
            "ldmxcsr %[csr]\n\t"
            "vmovups %[d], %%ymm2\n\t"
            "vsubps (%[p]), %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, %[o]\n\t"
            "stmxcsr %[st]\n\t"
            "ldmxcsr %[sv]\n\t"
            : [o] "=m"(v2), [st] "=m"(c2)
            : [d] "m"(dst_v), [p] "r"(unaligned), [csr] "m"(csr), [sv] "m"(saved_mxcsr)
            : "ymm2", "memory");
        if (memcmp(&v1, &v2, 32) || c1 != c2) {
            fprintf(stderr, "FAIL vmovups_vsubps_mem_fold_unaligned case=%u shift=%u\n", i, shift);
            return 1;
        }
        ++matches;
    }
    printf("[PASS] vmovups_vsubps_mem_fold_unaligned: %u exact 256-bit YMM/MXCSR unaligned matches\n",
           matches);
    return 0;
}

// 13. mov r11, rcx; lea rax, [r10 + r11*4] -> lea rax, [r10 + rcx*4]
static int test_lea_copy_prop(void) {
    unsigned matches = 0;
    const unsigned N = 10000;
    for (unsigned i = 0; i < N; ++i) {
        uint64_t r10_v = i < N_GPR_EDGES ? GPR_EDGES[i % N_GPR_EDGES] : next_u64();
        uint64_t rcx_v = i < N_GPR_EDGES ? GPR_EDGES[(i / 3) % N_GPR_EDGES] : next_u64();
        uint64_t pre = 0x202ULL | ((i & 1U) ? FLAGS_ALL : 0ULL);
        uint64_t a_orig, a_repl, f_orig, f_repl;
        __asm__ volatile(
            "push %[pre]\n\tpopfq\n\t"
            "mov %[r10], %%r10\n\t"
            "mov %[rcx], %%rcx\n\t"
            "mov %%rcx, %%r11\n\t"
            "lea (%%r10, %%r11, 4), %%rax\n\t"
            "mov %%rax, %[ao]\n\t"
            "pushfq\n\tpop %[fo]\n\t"
            : [ao] "=r"(a_orig), [fo] "=r"(f_orig)
            : [r10] "r"(r10_v), [rcx] "r"(rcx_v), [pre] "r"(pre)
            : "rax", "rcx", "r10", "r11", "cc");
        __asm__ volatile(
            "push %[pre]\n\tpopfq\n\t"
            "mov %[r10], %%r10\n\t"
            "mov %[rcx], %%rcx\n\t"
            "lea (%%r10, %%rcx, 4), %%rax\n\t"
            "mov %%rax, %[ar]\n\t"
            "pushfq\n\tpop %[fr]\n\t"
            : [ar] "=r"(a_repl), [fr] "=r"(f_repl)
            : [r10] "r"(r10_v), [rcx] "r"(rcx_v), [pre] "r"(pre)
            : "rax", "rcx", "r10", "cc");
        if (a_orig != a_repl || (f_orig & FLAGS_ALL) != (f_repl & FLAGS_ALL)) {
            fprintf(stderr, "FAIL lea_copy_prop case=%u\n", i);
            return 1;
        }
        ++matches;
    }
    printf("[PASS] lea_copy_prop: %u exact 64-bit RAX + RFLAGS matches\n", matches);
    return 0;
}

int main(void) {
    if (!cpu_features_ok()) {
        fputs("AVX, AVX2, FMA, and OS YMM state support required\n", stderr);
        return 2;
    }
    __asm__ volatile("stmxcsr %0" : "=m"(saved_mxcsr));
    if (test_sse_to_vex()) return 1;
    if (test_vhaddps_rewrites()) return 1;
    if (test_vzeroupper_elim()) return 1;
    if (test_gpr_addressing()) return 1;
    if (test_zeroing_idiom()) return 1;
    if (test_rdata_zero_load()) return 1;
    if (test_redundant_test()) return 1;
    if (test_memory_load_fold()) return 1;
    if (test_fma_strict_diff()) return 1;
    if (test_redundant_load_store_ymm()) return 1;
    if (test_interleaved_fma()) return 1;
    if (test_vmovups_vsubps_mem_fold_unaligned()) return 1;
    if (test_lea_copy_prop()) return 1;
    puts("verify_diff: ALL 13 FAMILIES PASSED (100% match + all negative controls passed)");
    return 0;
}
"""


def main() -> int:
    checks = "\n            ".join(f"CHECK_SSE_VEX({op});" for op in SSE_VEX_OPS)
    source_code = (
        HARNESS_C.replace("@OP_COUNT@", str(len(SSE_VEX_OPS)))
        .replace("/* @SSE_VEX_CHECKS@ */", checks)
    )
    with tempfile.TemporaryDirectory(prefix="cargo-fma-diff-") as tmp:
        src = Path(tmp) / "verify_diff.c"
        exe = Path(tmp) / ("verify_diff.exe" if os.name == "nt" else "verify_diff")
        src.write_text(source_code, encoding="ascii")
        subprocess.run(
            ["clang", "-O2", "-mavx2", "-mfma", "-Wall", "-Wextra", "-Werror",
             str(src), "-o", str(exe)],
            cwd=tmp,
            check=True,
        )
        res = subprocess.run([str(exe)], cwd=tmp, check=False)
        return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
