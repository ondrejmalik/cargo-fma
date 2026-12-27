//! Static AMD Zen 2 microarchitectural cost model.
//!
//! Models Zen 2 (Family 17h Models 30h+) frontend decode, 32-byte fetch footprint,
//! op-cache MOP count, macro-fusion (`cmp`/`test`/`sub`/`add`/`and` + `jcc`),
//! move elimination, zero idioms, 4 ALU / 3 AGU (2L+1S) / 4 native 256-bit FPU pipes,
//! fast-path vs microcoded vector-path ops (such as `haddps`/`vhaddps`/`hsubps`/`vhsubps`),
//! SSE<->AVX transition penalties, critical-path DAG latency, and reciprocal throughput.

use iced_x86::{
    Code, Encoder, EncodingKind, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpAccess, OpKind, Register,
};

use crate::optimize::model::{Zen2Cost, Zen2CostDelta};

/// Float comparison tolerance for cost deltas and Pareto dominance checks.
const EPS: f64 = 1e-6;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AvxState {
    Clean,
    DirtyUpper,
}

#[derive(Clone, Copy, Debug)]
struct InsnCost {
    mops: f64,
    uops: f64,
    latency: f64,
    alu: f64,
    int_mul: f64,
    complex_lea: f64,
    agu_load: f64,
    agu_store: f64,
    fpu_mul: f64,
    fpu_add: f64,
    fpu_other: f64,
    microcoded: bool,
    move_eliminated: bool,
    zero_idiom: bool,
}

impl Default for InsnCost {
    fn default() -> Self {
        Self {
            mops: 1.0,
            uops: 1.0,
            latency: 1.0,
            alu: 0.0,
            int_mul: 0.0,
            complex_lea: 0.0,
            agu_load: 0.0,
            agu_store: 0.0,
            fpu_mul: 0.0,
            fpu_add: 0.0,
            fpu_other: 0.0,
            microcoded: false,
            move_eliminated: false,
            zero_idiom: false,
        }
    }
}

fn canonical_gpr(reg: Register) -> Option<usize> {
    if !reg.is_gpr() {
        return None;
    }
    let idx = reg.number();
    (idx < 16).then_some(idx)
}

fn canonical_simd(reg: Register) -> Option<usize> {
    if !(reg.is_xmm() || reg.is_ymm() || reg.is_zmm()) {
        return None;
    }
    let idx = reg.number();
    (idx < 16).then_some(idx)
}

fn is_nop_or_padding(mnemonic: Mnemonic) -> bool {
    matches!(
        mnemonic,
        Mnemonic::Nop | Mnemonic::Fnop | Mnemonic::Endbr64 | Mnemonic::Endbr32
    )
}

fn is_zero_idiom(insn: &Instruction) -> bool {
    if insn.op_count() < 2 {
        return false;
    }
    match insn.mnemonic() {
        Mnemonic::Xor | Mnemonic::Sub | Mnemonic::Sbb => {
            if insn.mnemonic() == Mnemonic::Sbb {
                return false;
            }
            insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op0_register() == insn.op1_register()
                && (insn.op0_register().is_gpr32() || insn.op0_register().is_gpr64())
        }
        Mnemonic::Pxor | Mnemonic::Xorps | Mnemonic::Xorpd => {
            insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op0_register() == insn.op1_register()
                && insn.op0_register().is_xmm()
        }
        Mnemonic::Vpxor
        | Mnemonic::Vpxord
        | Mnemonic::Vpxorq
        | Mnemonic::Vxorps
        | Mnemonic::Vxorpd => {
            insn.op_count() >= 3
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register
                && insn.op1_register() == insn.op2_register()
                && (insn.op0_register().is_xmm() || insn.op0_register().is_ymm())
        }
        _ => false,
    }
}

fn is_reg_reg_move(insn: &Instruction) -> bool {
    if insn.op_count() != 2
        || insn.op0_kind() != OpKind::Register
        || insn.op1_kind() != OpKind::Register
    {
        return false;
    }
    let dst = insn.op0_register();
    let src = insn.op1_register();
    match insn.mnemonic() {
        Mnemonic::Mov => (dst.is_gpr32() && src.is_gpr32()) || (dst.is_gpr64() && src.is_gpr64()),
        Mnemonic::Movaps
        | Mnemonic::Movups
        | Mnemonic::Movapd
        | Mnemonic::Movupd
        | Mnemonic::Movdqa
        | Mnemonic::Movdqu
        | Mnemonic::Vmovaps
        | Mnemonic::Vmovups
        | Mnemonic::Vmovapd
        | Mnemonic::Vmovupd
        | Mnemonic::Vmovdqa
        | Mnemonic::Vmovdqu => (dst.is_xmm() && src.is_xmm()) || (dst.is_ymm() && src.is_ymm()),
        _ => false,
    }
}

fn is_macro_fusible_alu(insn: &Instruction) -> bool {
    matches!(
        insn.mnemonic(),
        Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Sub | Mnemonic::Add | Mnemonic::And
    ) && insn.op_count() == 2
        && !insn.is_ip_rel_memory_operand()
        && !(insn.op0_kind() == OpKind::Memory
            && insn.memory_displacement64() != 0
            && insn.op1_kind() != OpKind::Register)
}

fn is_legacy_sse_insn(insn: &Instruction) -> bool {
    if insn.encoding() != EncodingKind::Legacy {
        return false;
    }
    matches!(
        insn.mnemonic(),
        Mnemonic::Addps
            | Mnemonic::Addpd
            | Mnemonic::Addss
            | Mnemonic::Addsd
            | Mnemonic::Subps
            | Mnemonic::Subpd
            | Mnemonic::Subss
            | Mnemonic::Subsd
            | Mnemonic::Mulps
            | Mnemonic::Mulpd
            | Mnemonic::Mulss
            | Mnemonic::Mulsd
            | Mnemonic::Divps
            | Mnemonic::Divpd
            | Mnemonic::Divss
            | Mnemonic::Divsd
            | Mnemonic::Sqrtps
            | Mnemonic::Sqrtpd
            | Mnemonic::Sqrtss
            | Mnemonic::Sqrtsd
            | Mnemonic::Minps
            | Mnemonic::Minpd
            | Mnemonic::Minss
            | Mnemonic::Minsd
            | Mnemonic::Maxps
            | Mnemonic::Maxpd
            | Mnemonic::Maxss
            | Mnemonic::Maxsd
            | Mnemonic::Andps
            | Mnemonic::Andpd
            | Mnemonic::Andnps
            | Mnemonic::Andnpd
            | Mnemonic::Orps
            | Mnemonic::Orpd
            | Mnemonic::Xorps
            | Mnemonic::Xorpd
            | Mnemonic::Pand
            | Mnemonic::Pandn
            | Mnemonic::Por
            | Mnemonic::Pxor
            | Mnemonic::Paddb
            | Mnemonic::Paddw
            | Mnemonic::Paddd
            | Mnemonic::Paddq
            | Mnemonic::Psubb
            | Mnemonic::Psubw
            | Mnemonic::Psubd
            | Mnemonic::Psubq
            | Mnemonic::Pmullw
            | Mnemonic::Pmulld
            | Mnemonic::Movaps
            | Mnemonic::Movups
            | Mnemonic::Movapd
            | Mnemonic::Movupd
            | Mnemonic::Movdqa
            | Mnemonic::Movdqu
            | Mnemonic::Movss
            | Mnemonic::Movsd
            | Mnemonic::Haddps
            | Mnemonic::Haddpd
            | Mnemonic::Hsubps
            | Mnemonic::Hsubpd
            | Mnemonic::Shufps
            | Mnemonic::Shufpd
            | Mnemonic::Pshufd
            | Mnemonic::Unpcklps
            | Mnemonic::Unpckhps
            | Mnemonic::Unpcklpd
            | Mnemonic::Unpckhpd
            | Mnemonic::Comiss
            | Mnemonic::Ucomiss
            | Mnemonic::Comisd
            | Mnemonic::Ucomisd
    )
}

fn is_vex_256_insn(insn: &Instruction) -> bool {
    if insn.encoding() != EncodingKind::VEX {
        return false;
    }
    (0..insn.op_count())
        .any(|i| insn.op_kind(i) == OpKind::Register && insn.op_register(i).is_ymm())
}

fn is_fma(mnemonic: Mnemonic) -> bool {
    matches!(
        mnemonic,
        Mnemonic::Vfmadd132ps
            | Mnemonic::Vfmadd213ps
            | Mnemonic::Vfmadd231ps
            | Mnemonic::Vfmadd132pd
            | Mnemonic::Vfmadd213pd
            | Mnemonic::Vfmadd231pd
            | Mnemonic::Vfmadd132ss
            | Mnemonic::Vfmadd213ss
            | Mnemonic::Vfmadd231ss
            | Mnemonic::Vfmadd132sd
            | Mnemonic::Vfmadd213sd
            | Mnemonic::Vfmadd231sd
            | Mnemonic::Vfmsub132ps
            | Mnemonic::Vfmsub213ps
            | Mnemonic::Vfmsub231ps
            | Mnemonic::Vfmsub132pd
            | Mnemonic::Vfmsub213pd
            | Mnemonic::Vfmsub231pd
            | Mnemonic::Vfmsub132ss
            | Mnemonic::Vfmsub213ss
            | Mnemonic::Vfmsub231ss
            | Mnemonic::Vfmsub132sd
            | Mnemonic::Vfmsub213sd
            | Mnemonic::Vfmsub231sd
            | Mnemonic::Vfnmadd132ps
            | Mnemonic::Vfnmadd213ps
            | Mnemonic::Vfnmadd231ps
            | Mnemonic::Vfnmadd132pd
            | Mnemonic::Vfnmadd213pd
            | Mnemonic::Vfnmadd231pd
            | Mnemonic::Vfnmadd132ss
            | Mnemonic::Vfnmadd213ss
            | Mnemonic::Vfnmadd231ss
            | Mnemonic::Vfnmadd132sd
            | Mnemonic::Vfnmadd213sd
            | Mnemonic::Vfnmadd231sd
            | Mnemonic::Vfnmsub132ps
            | Mnemonic::Vfnmsub213ps
            | Mnemonic::Vfnmsub231ps
            | Mnemonic::Vfnmsub132pd
            | Mnemonic::Vfnmsub213pd
            | Mnemonic::Vfnmsub231pd
            | Mnemonic::Vfnmsub132ss
            | Mnemonic::Vfnmsub213ss
            | Mnemonic::Vfnmsub231ss
            | Mnemonic::Vfnmsub132sd
            | Mnemonic::Vfnmsub213sd
            | Mnemonic::Vfnmsub231sd
    )
}

fn memory_access_counts(
    info_factory: &mut InstructionInfoFactory,
    insn: &Instruction,
) -> (bool, bool) {
    if insn.mnemonic() == Mnemonic::Lea {
        return (false, false);
    }
    let info = info_factory.info(insn);
    let mut has_load = false;
    let mut has_store = false;
    for i in 0..insn.op_count() {
        if insn.op_kind(i) == OpKind::Memory {
            match info.op_access(i) {
                OpAccess::Read | OpAccess::CondRead => has_load = true,
                OpAccess::Write | OpAccess::CondWrite => has_store = true,
                OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                    has_load = true;
                    has_store = true;
                }
                _ => {}
            }
        }
    }
    match insn.mnemonic() {
        Mnemonic::Push => has_store = true,
        Mnemonic::Pop | Mnemonic::Ret => has_load = true,
        Mnemonic::Call => has_store = true,
        _ => {}
    }
    (has_load, has_store)
}

fn classify_insn(
    info_factory: &mut InstructionInfoFactory,
    insn: &Instruction,
) -> (InsnCost, bool, bool) {
    let m = insn.mnemonic();
    if is_nop_or_padding(m) {
        return (
            InsnCost {
                mops: 0.25,
                uops: 0.0,
                latency: 0.0,
                ..InsnCost::default()
            },
            false,
            false,
        );
    }

    if matches!(m, Mnemonic::Vzeroupper | Mnemonic::Vzeroall) {
        return (
            InsnCost {
                mops: 1.0,
                uops: 1.0,
                latency: 0.0,
                ..InsnCost::default()
            },
            false,
            false,
        );
    }

    let (has_load, has_store) = memory_access_counts(info_factory, insn);
    let agu_load = if has_load { 1.0 } else { 0.0 };
    let agu_store = if has_store { 1.0 } else { 0.0 };

    if is_zero_idiom(insn) {
        return (
            InsnCost {
                mops: 1.0,
                uops: 1.0,
                latency: 0.0,
                zero_idiom: true,
                ..InsnCost::default()
            },
            false,
            false,
        );
    }

    if is_reg_reg_move(insn) {
        return (
            InsnCost {
                mops: 1.0,
                uops: 1.0,
                latency: 0.0,
                move_eliminated: true,
                ..InsnCost::default()
            },
            false,
            false,
        );
    }

    let is_simd_load_use = (has_load)
        && (0..insn.op_count()).any(|i| {
            insn.op_kind(i) == OpKind::Register
                && (insn.op_register(i).is_xmm() || insn.op_register(i).is_ymm())
        });
    let load_lat = if has_load {
        if is_simd_load_use { 7.0 } else { 4.0 }
    } else {
        0.0
    };

    let mut cost = if is_fma(m) {
        // Zen 2 FPU0/FPU1: native 256-bit FMA, lat 5, rtp 0.5 (2/cyc).
        InsnCost {
            mops: 1.0,
            uops: 1.0 + agu_load,
            latency: 5.0 + if has_load { load_lat } else { 0.0 },
            fpu_mul: 1.0,
            agu_load,
            agu_store,
            ..InsnCost::default()
        }
    } else {
        match m {
            // Horizontal FP ops: microcoded vector-path on Zen 2 (~7 uops, ~7c lat).
            Mnemonic::Haddps
            | Mnemonic::Vhaddps
            | Mnemonic::Hsubps
            | Mnemonic::Vhsubps
            | Mnemonic::Haddpd
            | Mnemonic::Vhaddpd
            | Mnemonic::Hsubpd
            | Mnemonic::Vhsubpd => InsnCost {
                mops: 2.0,
                uops: 7.0 + agu_load,
                latency: 7.0 + load_lat,
                fpu_add: 2.0,
                fpu_other: 2.0,
                agu_load,
                agu_store,
                microcoded: true,
                ..InsnCost::default()
            },
            Mnemonic::Phaddw
            | Mnemonic::Phaddd
            | Mnemonic::Phsubw
            | Mnemonic::Phsubd
            | Mnemonic::Vphaddw
            | Mnemonic::Vphaddd
            | Mnemonic::Vphsubw
            | Mnemonic::Vphsubd
            | Mnemonic::Dpps
            | Mnemonic::Vdpps
            | Mnemonic::Dppd
            | Mnemonic::Vdppd => InsnCost {
                mops: 2.0,
                uops: 9.0 + agu_load,
                latency: 9.0 + load_lat,
                fpu_mul: 1.0,
                fpu_add: 2.0,
                fpu_other: 2.0,
                agu_load,
                agu_store,
                microcoded: true,
                ..InsnCost::default()
            },
            // FP mul: FPU0/FPU1, lat 4 (per Zen 2 model spec).
            Mnemonic::Mulps
            | Mnemonic::Vmulps
            | Mnemonic::Mulpd
            | Mnemonic::Vmulpd
            | Mnemonic::Mulss
            | Mnemonic::Vmulss
            | Mnemonic::Mulsd
            | Mnemonic::Vmulsd => InsnCost {
                mops: 1.0,
                uops: 1.0 + agu_load,
                latency: 4.0 + load_lat,
                fpu_mul: 1.0,
                agu_load,
                agu_store,
                ..InsnCost::default()
            },
            // FP add/sub: FPU2/FPU3, lat 3.
            Mnemonic::Addps
            | Mnemonic::Vaddps
            | Mnemonic::Addpd
            | Mnemonic::Vaddpd
            | Mnemonic::Addss
            | Mnemonic::Vaddss
            | Mnemonic::Addsd
            | Mnemonic::Vaddsd
            | Mnemonic::Subps
            | Mnemonic::Vsubps
            | Mnemonic::Subpd
            | Mnemonic::Vsubpd
            | Mnemonic::Subss
            | Mnemonic::Vsubss
            | Mnemonic::Subsd
            | Mnemonic::Vsubsd => InsnCost {
                mops: 1.0,
                uops: 1.0 + agu_load,
                latency: 3.0 + load_lat,
                fpu_add: 1.0,
                agu_load,
                agu_store,
                ..InsnCost::default()
            },
            // FP div/sqrt: slow, high-latency FPU3.
            Mnemonic::Divps
            | Mnemonic::Vdivps
            | Mnemonic::Divss
            | Mnemonic::Vdivss
            | Mnemonic::Sqrtps
            | Mnemonic::Vsqrtps
            | Mnemonic::Sqrtss
            | Mnemonic::Vsqrtss => InsnCost {
                mops: 1.0,
                uops: 1.0 + agu_load,
                latency: 10.0 + load_lat,
                fpu_other: 4.0,
                agu_load,
                agu_store,
                ..InsnCost::default()
            },
            Mnemonic::Divpd
            | Mnemonic::Vdivpd
            | Mnemonic::Divsd
            | Mnemonic::Vdivsd
            | Mnemonic::Sqrtpd
            | Mnemonic::Vsqrtpd
            | Mnemonic::Sqrtsd
            | Mnemonic::Vsqrtsd => InsnCost {
                mops: 1.0,
                uops: 1.0 + agu_load,
                latency: 14.0 + load_lat,
                fpu_other: 6.0,
                agu_load,
                agu_store,
                ..InsnCost::default()
            },
            // FP min/max: lat 2.
            Mnemonic::Minps
            | Mnemonic::Vminps
            | Mnemonic::Minpd
            | Mnemonic::Vminpd
            | Mnemonic::Minss
            | Mnemonic::Vminss
            | Mnemonic::Minsd
            | Mnemonic::Vminsd
            | Mnemonic::Maxps
            | Mnemonic::Vmaxps
            | Mnemonic::Maxpd
            | Mnemonic::Vmaxpd
            | Mnemonic::Maxss
            | Mnemonic::Vmaxss
            | Mnemonic::Maxsd
            | Mnemonic::Vmaxsd => InsnCost {
                mops: 1.0,
                uops: 1.0 + agu_load,
                latency: 2.0 + load_lat,
                fpu_mul: 1.0,
                agu_load,
                agu_store,
                ..InsnCost::default()
            },
            // Vector integer ALU: lat 1.
            Mnemonic::Paddb
            | Mnemonic::Paddw
            | Mnemonic::Paddd
            | Mnemonic::Paddq
            | Mnemonic::Psubb
            | Mnemonic::Psubw
            | Mnemonic::Psubd
            | Mnemonic::Psubq
            | Mnemonic::Vpaddb
            | Mnemonic::Vpaddw
            | Mnemonic::Vpaddd
            | Mnemonic::Vpaddq
            | Mnemonic::Vpsubb
            | Mnemonic::Vpsubw
            | Mnemonic::Vpsubd
            | Mnemonic::Vpsubq => InsnCost {
                mops: 1.0,
                uops: 1.0 + agu_load,
                latency: 1.0 + load_lat,
                fpu_other: 1.0,
                agu_load,
                agu_store,
                ..InsnCost::default()
            },
            Mnemonic::Pmullw | Mnemonic::Vpmullw | Mnemonic::Pmulld | Mnemonic::Vpmulld => {
                InsnCost {
                    mops: 1.0,
                    uops: 1.0 + agu_load,
                    latency: 3.0 + load_lat,
                    fpu_mul: 1.0,
                    agu_load,
                    agu_store,
                    ..InsnCost::default()
                }
            }
            // FP & integer SIMD bitwise logic: lat 1.
            Mnemonic::Andps
            | Mnemonic::Andpd
            | Mnemonic::Andnps
            | Mnemonic::Andnpd
            | Mnemonic::Orps
            | Mnemonic::Orpd
            | Mnemonic::Xorps
            | Mnemonic::Xorpd
            | Mnemonic::Pand
            | Mnemonic::Pandn
            | Mnemonic::Por
            | Mnemonic::Pxor
            | Mnemonic::Vandps
            | Mnemonic::Vandpd
            | Mnemonic::Vandnps
            | Mnemonic::Vandnpd
            | Mnemonic::Vorps
            | Mnemonic::Vorpd
            | Mnemonic::Vxorps
            | Mnemonic::Vxorpd
            | Mnemonic::Vpand
            | Mnemonic::Vpandn
            | Mnemonic::Vpor
            | Mnemonic::Vpxor
            | Mnemonic::Vpxord
            | Mnemonic::Vpxorq => InsnCost {
                mops: 1.0,
                uops: 1.0 + agu_load,
                latency: 1.0 + load_lat,
                fpu_other: 1.0,
                agu_load,
                agu_store,
                ..InsnCost::default()
            },
            // SIMD shuffles & permutes.
            Mnemonic::Shufps
            | Mnemonic::Vshufps
            | Mnemonic::Shufpd
            | Mnemonic::Vshufpd
            | Mnemonic::Pshufd
            | Mnemonic::Vpshufd
            | Mnemonic::Vpermilps
            | Mnemonic::Vpermilpd
            | Mnemonic::Unpcklps
            | Mnemonic::Unpckhps
            | Mnemonic::Unpcklpd
            | Mnemonic::Unpckhpd
            | Mnemonic::Vunpcklps
            | Mnemonic::Vunpckhps
            | Mnemonic::Vunpcklpd
            | Mnemonic::Vunpckhpd
            | Mnemonic::Vblendps
            | Mnemonic::Vblendpd => InsnCost {
                mops: 1.0,
                uops: 1.0 + agu_load,
                latency: 1.0 + load_lat,
                fpu_other: 1.0,
                agu_load,
                agu_store,
                ..InsnCost::default()
            },
            Mnemonic::Vperm2f128
            | Mnemonic::Vperm2i128
            | Mnemonic::Vextractf128
            | Mnemonic::Vextracti128
            | Mnemonic::Vinsertf128
            | Mnemonic::Vinserti128
            | Mnemonic::Vpermps
            | Mnemonic::Vpermd
            | Mnemonic::Vpermpd
            | Mnemonic::Vpermq => InsnCost {
                mops: 1.0,
                uops: 1.0 + agu_load,
                latency: 3.0 + load_lat,
                fpu_other: 1.0,
                agu_load,
                agu_store,
                ..InsnCost::default()
            },
            // Pure SIMD load/store.
            Mnemonic::Movaps
            | Mnemonic::Movups
            | Mnemonic::Movapd
            | Mnemonic::Movupd
            | Mnemonic::Movdqa
            | Mnemonic::Movdqu
            | Mnemonic::Vmovaps
            | Mnemonic::Vmovups
            | Mnemonic::Vmovapd
            | Mnemonic::Vmovupd
            | Mnemonic::Vmovdqa
            | Mnemonic::Vmovdqu
            | Mnemonic::Movss
            | Mnemonic::Movsd
            | Mnemonic::Vmovss
            | Mnemonic::Vmovsd => InsnCost {
                mops: 1.0,
                uops: 1.0,
                latency: if has_load {
                    load_lat
                } else if has_store {
                    1.0
                } else {
                    1.0
                },
                agu_load,
                agu_store,
                fpu_other: if has_load || has_store { 0.0 } else { 1.0 },
                ..InsnCost::default()
            },
            // LEA: simple base+disp / base+index is 1 uop, 1c lat, 4/cyc on Zen 2 ALUs;
            // scaled or 3-component forms are 1 uop, 2c lat, 2/cyc (AGU -> ALU2/ALU3).
            Mnemonic::Lea => {
                let has_base = insn.memory_base() != Register::None;
                let has_index = insn.memory_index() != Register::None;
                let scaled = insn.memory_index_scale() > 1;
                let has_disp = insn.memory_displacement64() != 0;
                let complex = has_base && has_index && (scaled || has_disp);
                InsnCost {
                    mops: 1.0,
                    uops: 1.0,
                    latency: if complex { 2.0 } else { 1.0 },
                    alu: 1.0,
                    complex_lea: if complex { 1.0 } else { 0.0 },
                    ..InsnCost::default()
                }
            }
            // Integer multiply: Zen 2 ALU1 multiplier, 1 uop, lat 3, rtp 1.0.
            Mnemonic::Imul | Mnemonic::Mul => InsnCost {
                mops: 1.0,
                uops: 1.0 + agu_load,
                latency: 3.0 + load_lat,
                alu: 1.0,
                int_mul: 1.0,
                agu_load,
                agu_store,
                ..InsnCost::default()
            },
            // Integer divide: microcoded, very expensive.
            Mnemonic::Div | Mnemonic::Idiv => InsnCost {
                mops: 2.0,
                uops: 14.0 + agu_load,
                latency: 18.0 + load_lat,
                alu: 4.0,
                agu_load,
                agu_store,
                microcoded: true,
                ..InsnCost::default()
            },
            // GPR load/store/push/pop.
            Mnemonic::Mov if has_load || has_store => InsnCost {
                mops: 1.0,
                uops: 1.0,
                latency: if has_load { load_lat } else { 1.0 },
                agu_load,
                agu_store,
                ..InsnCost::default()
            },
            Mnemonic::Push => InsnCost {
                mops: 1.0,
                uops: 1.0,
                latency: 1.0,
                agu_store: 1.0,
                alu: 0.5,
                ..InsnCost::default()
            },
            Mnemonic::Pop => InsnCost {
                mops: 1.0,
                uops: 1.0,
                latency: 4.0,
                agu_load: 1.0,
                alu: 0.5,
                ..InsnCost::default()
            },
            // Branches.
            _ if matches!(
                insn.flow_control(),
                FlowControl::ConditionalBranch
                    | FlowControl::UnconditionalBranch
                    | FlowControl::IndirectBranch
                    | FlowControl::Call
                    | FlowControl::IndirectCall
                    | FlowControl::Return
            ) =>
            {
                InsnCost {
                    mops: 1.0,
                    uops: 1.0 + agu_load + agu_store,
                    latency: 1.0 + load_lat,
                    alu: 1.0,
                    agu_load,
                    agu_store,
                    ..InsnCost::default()
                }
            }
            // Default GPR ALU (add, sub, and, or, xor, cmp, test, shl, shr, sar, mov imm, etc.).
            _ => {
                let is_rmw = has_load && has_store;
                InsnCost {
                    mops: 1.0,
                    uops: 1.0 + if is_rmw { 2.0 } else { agu_load + agu_store },
                    latency: 1.0 + if has_load { load_lat } else { 0.0 },
                    alu: 1.0,
                    agu_load,
                    agu_store,
                    ..InsnCost::default()
                }
            }
        }
    };

    // Guard against unrecognized encodings flagged as scalar-byte microcoded helpers.
    if insn.code() == Code::INVALID {
        cost.microcoded = true;
    }

    (cost, has_load, has_store)
}

fn encode_single_len_at(enc: &mut Encoder, insn: &Instruction, ip: u64) -> Option<u32> {
    let res = enc.encode(insn, ip);
    let mut buf = enc.take_buffer();
    buf.clear();
    enc.set_buffer(buf);
    res.ok().filter(|&n| n > 0).map(|n| n as u32)
}

/// Return the encoded byte length of `insn`.
///
/// Decoded instructions already carry a non-zero `len()`. Synthetic instructions
/// constructed via `Instruction::with*` have `len() == 0`, so encode them with
/// `iced_x86::Encoder` instead of silently reporting 0 bytes.
fn effective_insn_len(insn: &Instruction, encoder: &mut Option<Encoder>) -> u32 {
    let raw_len = insn.len();
    if raw_len > 0 {
        return raw_len as u32;
    }
    if insn.is_invalid() {
        return 0;
    }

    let enc = encoder.get_or_insert_with(|| Encoder::new(64));
    if let Some(len) = encode_single_len_at(enc, insn, insn.ip()) {
        return len;
    }

    // Retry relative branches and RIP-relative operands at their target address
    // when a synthetic instruction carries a placeholder `ip() == 0`.
    if insn.flow_control() != FlowControl::Next
        && let Some(len) = encode_single_len_at(enc, insn, insn.near_branch_target())
    {
        return len;
    }
    if insn.is_ip_rel_memory_operand()
        && let Some(len) = encode_single_len_at(enc, insn, insn.ip_rel_memory_address())
    {
        return len;
    }

    // Never silently return 0 bytes for a non-invalid instruction.
    match insn.encoding() {
        EncodingKind::EVEX | EncodingKind::MVEX => 6,
        EncodingKind::VEX | EncodingKind::XOP => 4,
        _ => 3,
    }
}

/// Estimate the AMD Zen 2 microarchitectural execution cost of a linear instruction sequence.
pub fn estimate_sequence(insns: &[Instruction]) -> Zen2Cost {
    let mut info_factory = InstructionInfoFactory::new();
    let mut encoder: Option<Encoder> = None;

    let mut total_bytes: u32 = 0;
    let mut total_mops: f64 = 0.0;
    let mut total_uops: f64 = 0.0;
    let mut alu_pressure: f64 = 0.0;
    let mut int_mul_pressure: f64 = 0.0;
    let mut complex_lea_pressure: f64 = 0.0;
    let mut agu_load_pressure: f64 = 0.0;
    let mut agu_store_pressure: f64 = 0.0;
    let mut fpu_mul_pressure: f64 = 0.0;
    let mut fpu_add_pressure: f64 = 0.0;
    let mut fpu_other_pressure: f64 = 0.0;
    let mut macro_fused_pairs: u32 = 0;
    let mut sse_avx_transitions: u32 = 0;
    let mut microcoded_ops: u32 = 0;

    // Critical-path ready cycles for architectural state.
    let mut gpr_ready = [0.0f64; 16];
    let mut simd_ready = [0.0f64; 16];
    let mut flags_ready: f64 = 0.0;
    let mut last_store_ready: f64 = 0.0;
    let mut critical_path: f64 = 0.0;

    let mut avx_state = AvxState::Clean;
    let mut prev_fusible_alu = false;

    for insn in insns {
        let m = insn.mnemonic();
        let len = effective_insn_len(insn, &mut encoder);
        total_bytes = total_bytes.saturating_add(len);

        // SSE <-> AVX transition check (dirty upper YMM followed by legacy SSE).
        let mut transition_penalty = 0.0f64;
        if matches!(m, Mnemonic::Vzeroupper | Mnemonic::Vzeroall) {
            avx_state = AvxState::Clean;
        } else if is_vex_256_insn(insn) {
            avx_state = AvxState::DirtyUpper;
        } else if is_legacy_sse_insn(insn) && avx_state == AvxState::DirtyUpper {
            sse_avx_transitions += 1;
            transition_penalty = 4.0;
            avx_state = AvxState::Clean;
        }

        let (cost, has_load, has_store) = classify_insn(&mut info_factory, insn);

        // Zen 2 macro-fusion: adjacent cmp/test/sub/add/and + conditional branch.
        let fused = prev_fusible_alu && insn.flow_control() == FlowControl::ConditionalBranch;
        if fused {
            macro_fused_pairs += 1;
            total_mops = (total_mops - 1.0).max(0.0);
        }
        prev_fusible_alu = !is_nop_or_padding(m) && is_macro_fusible_alu(insn);

        total_mops += cost.mops;
        total_uops += cost.uops;
        alu_pressure += cost.alu;
        int_mul_pressure += cost.int_mul;
        complex_lea_pressure += cost.complex_lea;
        agu_load_pressure += cost.agu_load;
        agu_store_pressure += cost.agu_store;
        fpu_mul_pressure += cost.fpu_mul;
        fpu_add_pressure += cost.fpu_add;
        fpu_other_pressure += cost.fpu_other;
        if cost.microcoded {
            microcoded_ops += 1;
        }

        // DAG critical-path simulation.
        let info = info_factory.info(insn);
        let mut start = transition_penalty;

        if cost.zero_idiom {
            // Zero idioms break all input register dependencies.
            let finish = transition_penalty;
            if info.op0_access() == OpAccess::Write && insn.op0_kind() == OpKind::Register {
                let dst = insn.op0_register();
                if let Some(i) = canonical_gpr(dst) {
                    gpr_ready[i] = finish;
                } else if let Some(i) = canonical_simd(dst) {
                    simd_ready[i] = finish;
                }
            }
            if insn.rflags_modified() != 0 {
                flags_ready = finish;
            }
            critical_path = critical_path.max(finish);
            continue;
        }

        if cost.move_eliminated {
            // Move elimination forwards the source ready time directly with 0 added latency.
            let dst = insn.op0_register();
            let src = insn.op1_register();
            if let (Some(d), Some(s)) = (canonical_gpr(dst), canonical_gpr(src)) {
                gpr_ready[d] = gpr_ready[s].max(transition_penalty);
                critical_path = critical_path.max(gpr_ready[d]);
            } else if let (Some(d), Some(s)) = (canonical_simd(dst), canonical_simd(src)) {
                simd_ready[d] = simd_ready[s].max(transition_penalty);
                critical_path = critical_path.max(simd_ready[d]);
            }
            continue;
        }

        for reg_use in info.used_registers() {
            let reg = reg_use.register();
            if matches!(
                reg_use.access(),
                OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
            ) {
                if let Some(i) = canonical_gpr(reg) {
                    start = start.max(gpr_ready[i]);
                } else if let Some(i) = canonical_simd(reg) {
                    start = start.max(simd_ready[i]);
                }
            }
        }
        if insn.rflags_read() != 0 {
            start = start.max(flags_ready);
        }
        if has_load {
            start = start.max(last_store_ready);
        }

        let finish = start + cost.latency;

        for reg_use in info.used_registers() {
            let reg = reg_use.register();
            if matches!(
                reg_use.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            ) {
                if let Some(i) = canonical_gpr(reg) {
                    gpr_ready[i] = finish;
                } else if let Some(i) = canonical_simd(reg) {
                    simd_ready[i] = finish;
                }
            }
        }
        if insn.rflags_modified() != 0 {
            flags_ready = finish;
        }
        if has_store {
            // Model conservative store-to-load forwarding latency floor.
            last_store_ready = start + 1.0;
        }
        critical_path = critical_path.max(finish);
    }

    let agu_pressure = agu_load_pressure + agu_store_pressure;
    let total_fpu = fpu_mul_pressure + fpu_add_pressure + fpu_other_pressure;

    // Reciprocal throughput lower bound across Zen 2 pipes and frontend.
    let mut rthroughput = 0.0f64;
    rthroughput = rthroughput.max(total_mops / 4.0);
    rthroughput = rthroughput.max(f64::from(total_bytes) / 32.0);
    rthroughput = rthroughput.max(alu_pressure / 4.0);
    rthroughput = rthroughput.max(int_mul_pressure / 1.0);
    rthroughput = rthroughput.max(complex_lea_pressure / 2.0);
    rthroughput = rthroughput.max(agu_load_pressure / 2.0);
    rthroughput = rthroughput.max(agu_store_pressure / 1.0);
    rthroughput = rthroughput.max(agu_pressure / 3.0);
    rthroughput = rthroughput.max(fpu_mul_pressure / 2.0);
    rthroughput = rthroughput.max(fpu_add_pressure / 2.0);
    rthroughput = rthroughput.max(total_fpu / 4.0);
    if microcoded_ops > 0 {
        rthroughput = rthroughput.max(f64::from(microcoded_ops) * 2.0);
    }

    Zen2Cost {
        instructions: insns.len() as u32,
        bytes: total_bytes,
        mops: total_mops,
        uops: total_uops,
        critical_path_cycles: critical_path,
        rthroughput,
        agu_pressure,
        alu_pressure,
        fpu_mul_pressure,
        fpu_add_pressure,
        macro_fused_pairs,
        sse_avx_transitions,
        microcoded_ops,
    }
}

/// Compare two instruction sequences using the AMD Zen 2 cost model.
pub fn compare_sequences(before: &[Instruction], after: &[Instruction]) -> Zen2CostDelta {
    Zen2CostDelta {
        before: estimate_sequence(before),
        after: estimate_sequence(after),
    }
}

/// Returns `true` if `after` Pareto-dominates `before` on Zen 2 metrics
/// (no regression on any primary metric, strictly better on at least one).
pub fn is_pareto_better(before: &Zen2Cost, after: &Zen2Cost) -> bool {
    let no_regression = after.critical_path_cycles <= before.critical_path_cycles + EPS
        && after.rthroughput <= before.rthroughput + EPS
        && after.mops <= before.mops + EPS
        && after.uops <= before.uops + EPS
        && after.microcoded_ops <= before.microcoded_ops
        && after.sse_avx_transitions <= before.sse_avx_transitions
        && after.bytes <= before.bytes;
    let strictly_better = after.critical_path_cycles + EPS < before.critical_path_cycles
        || after.rthroughput + EPS < before.rthroughput
        || after.mops + EPS < before.mops
        || after.uops + EPS < before.uops
        || after.microcoded_ops < before.microcoded_ops
        || after.sse_avx_transitions < before.sse_avx_transitions
        || after.bytes < before.bytes;
    no_regression && strictly_better
}

/// Returns `true` if a transformation delta is net profitable on AMD Zen 2.
pub fn zen2_profitable(delta: &Zen2CostDelta) -> bool {
    let b = &delta.before;
    let a = &delta.after;
    if is_pareto_better(b, a) {
        return true;
    }
    // Reject hard microarchitectural regressions.
    if a.microcoded_ops > b.microcoded_ops
        || a.sse_avx_transitions > b.sse_avx_transitions
        || a.critical_path_cycles > b.critical_path_cycles + EPS
        || a.rthroughput > b.rthroughput + EPS
    {
        return false;
    }
    let b_peak = b
        .agu_pressure
        .max(b.alu_pressure)
        .max(b.fpu_mul_pressure)
        .max(b.fpu_add_pressure);
    let a_peak = a
        .agu_pressure
        .max(a.alu_pressure)
        .max(a.fpu_mul_pressure)
        .max(a.fpu_add_pressure);

    a.critical_path_cycles + EPS < b.critical_path_cycles
        || a.rthroughput + EPS < b.rthroughput
        || a.microcoded_ops < b.microcoded_ops
        || a.sse_avx_transitions < b.sse_avx_transitions
        || a.mops + EPS < b.mops
        || a.uops + EPS < b.uops
        || a.macro_fused_pairs > b.macro_fused_pairs
        || a_peak + EPS < b_peak
        || (a.bytes < b.bytes && a.mops <= b.mops + EPS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions, MemoryOperand};

    fn encode_all(insns: &[Instruction]) -> Vec<Instruction> {
        let mut encoder = Encoder::new(64);
        let mut ip = 0x1000u64;
        for i in insns {
            let len = encoder.encode(i, ip).expect("encode");
            ip += len as u64;
        }
        let bytes = encoder.take_buffer();
        Decoder::with_ip(64, &bytes, 0x1000, DecoderOptions::NONE)
            .into_iter()
            .collect()
    }

    #[test]
    fn move_elimination_saves_mops_not_fake_latency() {
        let before = encode_all(&[
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM0, Register::XMM2).unwrap(),
        ]);
        let after = encode_all(&[Instruction::with3(
            Code::VEX_Vaddps_xmm_xmm_xmmm128,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
        )
        .unwrap()]);
        let delta = compare_sequences(&before, &after);
        assert_eq!(delta.before.critical_path_cycles, 3.0);
        assert_eq!(delta.after.critical_path_cycles, 3.0);
        assert!(delta.after.mops < delta.before.mops);
        assert!(is_pareto_better(&delta.before, &delta.after));
        assert!(zen2_profitable(&delta));
    }

    #[test]
    fn zero_idiom_beats_mov_zero() {
        let before =
            encode_all(&[Instruction::with2(Code::Mov_r64_imm64, Register::RAX, 0u64).unwrap()]);
        let after =
            encode_all(&[
                Instruction::with2(Code::Xor_rm32_r32, Register::EAX, Register::EAX).unwrap(),
            ]);
        let delta = compare_sequences(&before, &after);
        assert!(delta.after.critical_path_cycles < delta.before.critical_path_cycles);
        assert!(delta.after.bytes < delta.before.bytes);
        assert!(zen2_profitable(&delta));
    }

    #[test]
    fn vhaddps_is_microcoded() {
        let seq = encode_all(&[Instruction::with3(
            Code::VEX_Vhaddps_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM1,
            Register::YMM2,
        )
        .unwrap()]);
        let cost = estimate_sequence(&seq);
        assert_eq!(cost.microcoded_ops, 1);
        assert!(cost.uops >= 7.0);
        assert!(cost.critical_path_cycles >= 7.0);
    }

    #[test]
    fn macro_fusion_reduces_mops() {
        let fused = encode_all(&[
            Instruction::with2(Code::Cmp_rm64_imm8, Register::RAX, 0i32).unwrap(),
            Instruction::with_branch(Code::Je_rel8_64, 0x1020).unwrap(),
        ]);
        let cost = estimate_sequence(&fused);
        assert_eq!(cost.macro_fused_pairs, 1);
        assert_eq!(cost.mops, 1.0);
    }

    #[test]
    fn sse_after_vex256_incurs_transition_penalty() {
        let dirty = encode_all(&[
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                Register::YMM2,
            )
            .unwrap(),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM3, Register::XMM4).unwrap(),
        ]);
        let clean = encode_all(&[
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                Register::YMM2,
            )
            .unwrap(),
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM3, Register::XMM4).unwrap(),
        ]);
        assert_eq!(estimate_sequence(&dirty).sse_avx_transitions, 1);
        assert_eq!(estimate_sequence(&clean).sse_avx_transitions, 0);
    }

    #[test]
    fn fma_beats_unfused_mul_add() {
        let before = encode_all(&[
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                Register::YMM2,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
                Register::YMM3,
            )
            .unwrap(),
        ]);
        let after = encode_all(&[Instruction::with3(
            Code::VEX_Vfmadd213ps_ymm_ymm_ymmm256,
            Register::YMM1,
            Register::YMM2,
            Register::YMM3,
        )
        .unwrap()]);
        let delta = compare_sequences(&before, &after);
        assert_eq!(delta.before.critical_path_cycles, 7.0); // 4 (mul) + 3 (add)
        assert_eq!(delta.after.critical_path_cycles, 5.0); // 5 (fma)
        assert!(delta.after.mops < delta.before.mops);
        assert!(zen2_profitable(&delta));
    }

    #[test]
    fn unencoded_sse_to_vex_single_reports_exact_bytes() {
        let before = encode_all(&[Instruction::with2(
            Code::Mulsd_xmm_xmmm64,
            Register::XMM0,
            Register::XMM7,
        )
        .unwrap()]);
        let unencoded_after = [Instruction::with3(
            Code::VEX_Vmulsd_xmm_xmm_xmmm64,
            Register::XMM0,
            Register::XMM0,
            Register::XMM7,
        )
        .unwrap()];
        assert_eq!(unencoded_after[0].len(), 0);
        let delta = compare_sequences(&before, &unencoded_after);
        assert_eq!(delta.before.bytes, 4);
        assert_eq!(delta.after.bytes, 4);
        assert!(!is_pareto_better(&delta.before, &delta.after));
        assert!(!zen2_profitable(&delta));
    }

    #[test]
    fn unencoded_valid_insns_and_branches_never_report_zero_bytes() {
        let add = Instruction::with2(Code::Add_rm64_r64, Register::RAX, Register::RCX).unwrap();
        let mov = Instruction::with2(Code::Mov_r64_imm64, Register::RAX, 0u64).unwrap();
        let je = Instruction::with_branch(Code::Je_rel8_64, 0x1020).unwrap();
        assert_eq!(add.len(), 0);
        assert_eq!(mov.len(), 0);
        assert_eq!(je.len(), 0);
        assert_eq!(estimate_sequence(&[add]).bytes, 3);
        assert_eq!(estimate_sequence(&[mov]).bytes, 10);
        assert_eq!(estimate_sequence(&[je]).bytes, 2);
        assert_eq!(estimate_sequence(&[Instruction::default()]).bytes, 0);
    }

    #[test]
    fn imul_const_to_scaled_lea_is_profitable_on_zen2() {
        let before = encode_all(&[Instruction::with3(
            Code::Imul_r64_rm64_imm8,
            Register::RAX,
            Register::RCX,
            5i32,
        )
        .unwrap()]);
        let after = [Instruction::with2(
            Code::Lea_r64_m,
            Register::RAX,
            MemoryOperand::with_base_index_scale(Register::RCX, Register::RCX, 4),
        )
        .unwrap()];
        assert_eq!(after[0].len(), 0);
        let delta = compare_sequences(&before, &after);
        assert_eq!(delta.before.bytes, 4);
        assert_eq!(delta.after.bytes, 4);
        assert_eq!(delta.before.uops, 1.0);
        assert_eq!(delta.after.uops, 1.0);
        assert_eq!(delta.before.critical_path_cycles, 3.0);
        assert_eq!(delta.after.critical_path_cycles, 2.0);
        assert_eq!(delta.before.rthroughput, 1.0);
        assert_eq!(delta.after.rthroughput, 0.5);
        assert!(is_pareto_better(&delta.before, &delta.after));
        assert!(zen2_profitable(&delta));
    }
}
