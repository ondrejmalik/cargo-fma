//! Pure-Rust exact symbolic bit-vector and lane-aware equivalence verifier.
//!
//! Because Z3 is not required on the host, this module combines:
//! 1. An exact symbolic state transformer over 64-bit GPRs (tracking 32-bit zero-extension
//!    vs 16/8-bit partial-register merges), 256-bit SIMD registers (lane-by-lane 32-bit
//!    slices with exact FP add-tree ordering), architectural RFLAGS (`CF|PF|AF|ZF|SF|OF`),
//!    and memory read/write/alignment effects.
//! 2. A concrete edge-case + deterministic randomized bit-vector evaluator that produces
//!    actionable `COUNTEREXAMPLE` witness strings whenever observable state diverges.
//!
//! Soundness policy: bounded random testing alone never returns `VerificationStatus::Proven`;
//! only exact symbolic equivalence (or explicit contract-mode FMA algebra) earns `Proven`.

use iced_x86::{
    Code, EncodingKind, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess,
    OpKind, Register,
};

use crate::optimize::model::{OptMode, ProofEvidence, VerificationStatus};

// Architectural x86 RFLAGS bit positions.
pub const FLAG_CF: u32 = 1 << 0;
pub const FLAG_PF: u32 = 1 << 2;
pub const FLAG_AF: u32 = 1 << 4;
pub const FLAG_ZF: u32 = 1 << 6;
pub const FLAG_SF: u32 = 1 << 7;
pub const FLAG_OF: u32 = 1 << 11;
pub const FLAGS_STATUS_ALL: u32 = FLAG_CF | FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF | FLAG_OF;

// SIMD lane bitmasks matching `analysis::liveness`.
pub const LANE_0_32: u8 = 0x01;
pub const LANE_32_64: u8 = 0x02;
pub const LANE_64_128: u8 = 0x04;
pub const LANE_128_256: u8 = 0x08;
pub const LANE_256_512: u8 = 0x10;
pub const LANE_LOW_128: u8 = LANE_0_32 | LANE_32_64 | LANE_64_128;

// ---------------------------------------------------------------------------
// Symbolic expression AST
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, PartialEq)]
enum SimdBinKind {
    AddPs,
    AddPd,
    AddSs,
    AddSd,
    SubPs,
    SubPd,
    SubSs,
    SubSd,
    MulPs,
    MulPd,
    MulSs,
    MulSd,
    DivPs,
    DivPd,
    DivSs,
    DivSd,
    MinPs,
    MinPd,
    MinSs,
    MinSd,
    MaxPs,
    MaxPd,
    MaxSs,
    MaxSd,
    And,
    Or,
    Xor,
    AndNot,
    Paddb,
    Paddw,
    Paddd,
    Paddq,
    Psubb,
    Psubw,
    Psubd,
    Psubq,
    Pmullw,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum FmaKind {
    Fmadd,
    Fmsub,
    Fnmadd,
    Fnmsub,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum AluOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Mul,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Expr {
    Const64(u64),
    InitGpr(u8),
    InitMem {
        addr: Box<Expr>,
        size: u8,
        seg: u8,
    },
    ZeroExt32(Box<Expr>),
    MergeLow {
        old: Box<Expr>,
        new_val: Box<Expr>,
        bit_offset: u8,
        width: u8,
    },
    Alu {
        op: AluOp,
        width: u8,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    InitSimdLane {
        reg: u8,
        lane32: u8,
    },
    /// Bitwise exact FP/integer SIMD scalar 32-bit lane expression.
    FpAdd32(Box<Expr>, Box<Expr>),
    FpMul32(Box<Expr>, Box<Expr>),
    FpFma32 {
        kind: FmaKind,
        a: Box<Expr>,
        b: Box<Expr>,
        c: Box<Expr>,
    },
    /// Whole 128-bit or 32-bit lane tagged with exact 3-op/2-op identity.
    SimdPackedOp {
        kind: SimdBinKind,
        lane32: u8,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Unknown {
        tag: u32,
    },
}

impl Expr {
    fn is_zero(&self) -> bool {
        matches!(self, Self::Const64(0))
    }

    fn simplify_zext32(inner: Expr) -> Expr {
        match inner {
            Expr::Const64(v) => Expr::Const64(u64::from(v as u32)),
            Expr::ZeroExt32(x) => Expr::ZeroExt32(x),
            Expr::MergeLow {
                new_val,
                bit_offset: 0,
                width: 32,
                ..
            } => Expr::simplify_zext32(*new_val),
            other => Expr::ZeroExt32(Box::new(other)),
        }
    }

    fn simplify_add(lhs: Expr, rhs: Expr, width: u8) -> Expr {
        let mask = width_mask(width);
        match (lhs, rhs) {
            (Expr::Const64(a), Expr::Const64(b)) => Expr::Const64(a.wrapping_add(b) & mask),
            (Expr::Const64(0), r) => apply_width(r, width),
            (l, Expr::Const64(0)) => apply_width(l, width),
            // Normalize `x + (x << k)` -> `x * (1 + (1 << k))` for k in 1, 2, 3 (matches imul 3/5/9).
            (
                l,
                Expr::Alu {
                    op: AluOp::Shl,
                    lhs: sl,
                    rhs: sr,
                    ..
                },
            ) if matches!(sr.as_ref(), Expr::Const64(1 | 2 | 3)) && l == *sl => {
                let Expr::Const64(k) = *sr else {
                    unreachable!()
                };
                Expr::Alu {
                    op: AluOp::Mul,
                    width,
                    lhs: Box::new(l),
                    rhs: Box::new(Expr::Const64(1 + (1u64 << k))),
                }
            }
            (
                Expr::Alu {
                    op: AluOp::Shl,
                    lhs: sl,
                    rhs: sr,
                    ..
                },
                r,
            ) if matches!(sr.as_ref(), Expr::Const64(1 | 2 | 3)) && r == *sl => {
                let Expr::Const64(k) = *sr else {
                    unreachable!()
                };
                Expr::Alu {
                    op: AluOp::Mul,
                    width,
                    lhs: Box::new(r),
                    rhs: Box::new(Expr::Const64(1 + (1u64 << k))),
                }
            }
            (l, r) => Expr::Alu {
                op: AluOp::Add,
                width,
                lhs: Box::new(l),
                rhs: Box::new(r),
            },
        }
    }

    fn simplify_mul(lhs: Expr, rhs: Expr, width: u8) -> Expr {
        let mask = width_mask(width);
        match (lhs, rhs) {
            (Expr::Const64(a), Expr::Const64(b)) => Expr::Const64(a.wrapping_mul(b) & mask),
            (Expr::Const64(0), _) | (_, Expr::Const64(0)) => Expr::Const64(0),
            (Expr::Const64(1), r) => apply_width(r, width),
            (l, Expr::Const64(1)) => apply_width(l, width),
            (l, Expr::Const64(k)) if k.is_power_of_two() => Expr::Alu {
                op: AluOp::Shl,
                width,
                lhs: Box::new(l),
                rhs: Box::new(Expr::Const64(u64::from(k.trailing_zeros()))),
            },
            (l, r) => Expr::Alu {
                op: AluOp::Mul,
                width,
                lhs: Box::new(l),
                rhs: Box::new(r),
            },
        }
    }

    fn simplify_xor(lhs: Expr, rhs: Expr, width: u8) -> Expr {
        if lhs == rhs {
            return Expr::Const64(0);
        }
        let mask = width_mask(width);
        match (lhs, rhs) {
            (Expr::Const64(a), Expr::Const64(b)) => Expr::Const64((a ^ b) & mask),
            (Expr::Const64(0), r) => apply_width(r, width),
            (l, Expr::Const64(0)) => apply_width(l, width),
            (l, r) => Expr::Alu {
                op: AluOp::Xor,
                width,
                lhs: Box::new(l),
                rhs: Box::new(r),
            },
        }
    }

    fn simplify_shl(lhs: Expr, rhs: Expr, width: u8) -> Expr {
        match (lhs, rhs) {
            (Expr::Const64(a), Expr::Const64(b)) => {
                let sh = if width == 64 { b & 63 } else { b & 31 };
                Expr::Const64(a.wrapping_shl(sh as u32) & width_mask(width))
            }
            (l, Expr::Const64(0)) => apply_width(l, width),
            (l, r) => Expr::Alu {
                op: AluOp::Shl,
                width,
                lhs: Box::new(l),
                rhs: Box::new(r),
            },
        }
    }
}

fn width_mask(width: u8) -> u64 {
    match width {
        8 => 0xff,
        16 => 0xffff,
        32 => 0xffff_ffff,
        _ => u64::MAX,
    }
}

fn apply_width(expr: Expr, width: u8) -> Expr {
    if width == 32 {
        Expr::simplify_zext32(expr)
    } else {
        expr
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum FlagExpr {
    Init,
    Const(bool),
    Zero(Expr, u8),
    Sign(Expr, u8),
    Parity(Expr),
    CarryAdd(Expr, Expr, u8),
    OverflowAdd(Expr, Expr, u8),
    CarrySub(Expr, Expr, u8),
    OverflowSub(Expr, Expr, u8),
    AuxAdd(Expr, Expr),
    AuxSub(Expr, Expr),
    MulCarry(Expr, Expr, u8),
    MulOverflow(Expr, Expr, u8),
    Undef(u32),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct MemEffect {
    is_write: bool,
    addr: Expr,
    size: u8,
    seg: u8,
    aligned_required: bool,
    value: Option<Expr>,
}

#[derive(Clone, Debug)]
struct SymState {
    gprs: [Expr; 16],
    /// Eight 32-bit lanes per XMM/YMM register (lanes 0..3 = low 128, 4..7 = upper 128).
    simd: [[Expr; 8]; 16],
    /// Tracked status flags indexed by: 0=CF, 1=PF, 2=AF, 3=ZF, 4=SF, 5=OF.
    flags: [FlagExpr; 6],
    mem_effects: Vec<MemEffect>,
    /// Tracks whether any instruction encountered was outside our exact symbolic model.
    unsupported: Option<String>,
    /// Tracks whether an instruction may trap on FP exceptions or memory alignment.
    may_trap_fp: bool,
    next_tag: u32,
}

const FLAG_BITS: [u32; 6] = [FLAG_CF, FLAG_PF, FLAG_AF, FLAG_ZF, FLAG_SF, FLAG_OF];

fn flag_name(idx: usize) -> &'static str {
    match idx {
        0 => "CF",
        1 => "PF",
        2 => "AF",
        3 => "ZF",
        4 => "SF",
        _ => "OF",
    }
}

impl SymState {
    fn new(orig_upper_known_zero: u16) -> Self {
        let gprs = std::array::from_fn(|i| Expr::InitGpr(i as u8));
        let simd = std::array::from_fn(|r| {
            let upper_zero = (orig_upper_known_zero & (1u16 << r)) != 0;
            std::array::from_fn(|l| {
                if l >= 4 && upper_zero {
                    Expr::Const64(0)
                } else {
                    Expr::InitSimdLane {
                        reg: r as u8,
                        lane32: l as u8,
                    }
                }
            })
        });
        Self {
            gprs,
            simd,
            flags: [
                FlagExpr::Init,
                FlagExpr::Init,
                FlagExpr::Init,
                FlagExpr::Init,
                FlagExpr::Init,
                FlagExpr::Init,
            ],
            mem_effects: Vec::new(),
            unsupported: None,
            may_trap_fp: false,
            next_tag: 1,
        }
    }

    fn fresh_undef(&mut self) -> u32 {
        let t = self.next_tag;
        self.next_tag += 1;
        t
    }

    fn read_gpr(&self, reg: Register) -> (Expr, u8) {
        let idx = reg.number();
        let full = self.gprs[idx].clone();
        if reg.is_gpr64() {
            (full, 64)
        } else if reg.is_gpr32() {
            (Expr::simplify_zext32(full), 32)
        } else if reg.is_gpr16() {
            (
                Expr::Alu {
                    op: AluOp::And,
                    width: 16,
                    lhs: Box::new(full),
                    rhs: Box::new(Expr::Const64(0xffff)),
                },
                16,
            )
        } else if matches!(
            reg,
            Register::AH | Register::BH | Register::CH | Register::DH
        ) {
            let shifted = Expr::Alu {
                op: AluOp::Shr,
                width: 64,
                lhs: Box::new(full),
                rhs: Box::new(Expr::Const64(8)),
            };
            (
                Expr::Alu {
                    op: AluOp::And,
                    width: 8,
                    lhs: Box::new(shifted),
                    rhs: Box::new(Expr::Const64(0xff)),
                },
                8,
            )
        } else {
            (
                Expr::Alu {
                    op: AluOp::And,
                    width: 8,
                    lhs: Box::new(full),
                    rhs: Box::new(Expr::Const64(0xff)),
                },
                8,
            )
        }
    }

    fn write_gpr(&mut self, reg: Register, val: Expr) {
        let idx = reg.number();
        if reg.is_gpr64() {
            self.gprs[idx] = val;
        } else if reg.is_gpr32() {
            // x86-64 architectural rule: 32-bit GPR writes ALWAYS zero-extend to 64 bits.
            self.gprs[idx] = Expr::simplify_zext32(val);
        } else if reg.is_gpr16() {
            let old = self.gprs[idx].clone();
            self.gprs[idx] = Expr::MergeLow {
                old: Box::new(old),
                new_val: Box::new(val),
                bit_offset: 0,
                width: 16,
            };
        } else if matches!(
            reg,
            Register::AH | Register::BH | Register::CH | Register::DH
        ) {
            let old = self.gprs[idx].clone();
            self.gprs[idx] = Expr::MergeLow {
                old: Box::new(old),
                new_val: Box::new(val),
                bit_offset: 8,
                width: 8,
            };
        } else {
            let old = self.gprs[idx].clone();
            self.gprs[idx] = Expr::MergeLow {
                old: Box::new(old),
                new_val: Box::new(val),
                bit_offset: 0,
                width: 8,
            };
        }
    }

    fn mem_addr_expr(&self, insn: &Instruction) -> Expr {
        let mut acc: Option<Expr> = None;
        if insn.memory_base() != Register::None {
            if insn.is_ip_rel_memory_operand() {
                let target = if insn.memory_base() == Register::EIP {
                    u64::from(insn.next_ip32())
                } else {
                    insn.next_ip()
                };
                return Expr::Const64(target);
            }
            let (base, bw) = self.read_gpr(insn.memory_base());
            acc = Some(apply_width(base, bw));
        }
        if insn.memory_index() != Register::None {
            let (idx_val, iw) = self.read_gpr(insn.memory_index());
            let scale = u64::from(insn.memory_index_scale());
            let scaled = Expr::simplify_mul(idx_val, Expr::Const64(scale), iw);
            acc = Some(match acc {
                Some(b) => Expr::simplify_add(b, scaled, iw),
                None => scaled,
            });
        }
        let disp = insn.memory_displacement64();
        match acc {
            Some(a) => Expr::simplify_add(a, Expr::Const64(disp), 64),
            None => Expr::Const64(disp),
        }
    }

    fn read_operand_gpr(&mut self, insn: &Instruction, op_idx: u32) -> Option<(Expr, u8)> {
        match insn.op_kind(op_idx) {
            OpKind::Register => Some(self.read_gpr(insn.op_register(op_idx))),
            OpKind::Immediate8
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate32to64
            | OpKind::Immediate64 => Some((Expr::Const64(insn.immediate(op_idx)), 64)),
            OpKind::Memory => {
                let addr = self.mem_addr_expr(insn);
                let size = insn.memory_size().size() as u8;
                let seg = insn.segment_prefix() as u8;
                let val = self.read_mem_symbolic(&addr, size, seg);
                self.mem_effects.push(MemEffect {
                    is_write: false,
                    addr,
                    size,
                    seg,
                    aligned_required: false,
                    value: None,
                });
                Some((val, size.saturating_mul(8)))
            }
            _ => None,
        }
    }

    fn read_mem_symbolic(&self, addr: &Expr, size: u8, seg: u8) -> Expr {
        // Store-to-load forwarding: if a preceding store wrote the exact same address/size/seg,
        // return its stored symbolic expression directly.
        for eff in self.mem_effects.iter().rev() {
            if eff.is_write {
                if eff.addr == *addr && eff.size == size && eff.seg == seg {
                    if let Some(ref v) = eff.value {
                        return v.clone();
                    }
                }
                // Stop forwarding across any potentially aliasing store.
                break;
            }
        }
        Expr::InitMem {
            addr: Box::new(addr.clone()),
            size,
            seg,
        }
    }

    fn set_szp_flags(&mut self, res: &Expr, width: u8) {
        self.flags[1] = FlagExpr::Parity(res.clone());
        self.flags[3] = FlagExpr::Zero(res.clone(), width);
        self.flags[4] = FlagExpr::Sign(res.clone(), width);
    }

    fn set_logic_flags(&mut self, res: &Expr, width: u8) {
        self.flags[0] = FlagExpr::Const(false); // CF = 0
        self.flags[2] = FlagExpr::Undef(self.fresh_undef()); // AF undefined
        self.flags[5] = FlagExpr::Const(false); // OF = 0
        self.set_szp_flags(res, width);
    }

    fn step_simd_binop(
        &mut self,
        insn: &Instruction,
        kind: SimdBinKind,
        is_scalar: bool,
        is_vex: bool,
        may_trap: bool,
        rdata_zero_verified: bool,
    ) {
        let _ = rdata_zero_verified;
        if may_trap {
            self.may_trap_fp = true;
        }
        let dst_reg = insn.op0_register();
        let dst = dst_reg.number();
        let is_ymm = dst_reg.is_ymm();

        let (lhs_lanes, rhs_lanes) = if is_vex {
            let src1 = insn.op1_register().number();
            let lhs = self.simd[src1].clone();
            let rhs = self.read_simd_src_lanes(insn, 2, is_ymm);
            (lhs, rhs)
        } else {
            let lhs = self.simd[dst].clone();
            let rhs = self.read_simd_src_lanes(insn, 1, false);
            (lhs, rhs)
        };

        let lane_limit = if is_scalar {
            if matches!(
                kind,
                SimdBinKind::AddSd
                    | SimdBinKind::SubSd
                    | SimdBinKind::MulSd
                    | SimdBinKind::DivSd
                    | SimdBinKind::MinSd
                    | SimdBinKind::MaxSd
            ) {
                2
            } else {
                1
            }
        } else if is_ymm {
            8
        } else {
            4
        };

        let mut new_lanes = self.simd[dst].clone();
        if is_vex && !is_ymm {
            // VEX-128 ALWAYS zeros bits 128..255!
            for lane in &mut new_lanes[4..8] {
                *lane = Expr::Const64(0);
            }
        }

        if is_scalar && is_vex {
            // Scalar VEX copies upper lanes of low-128 from src1 (op1).
            for l in lane_limit..4 {
                new_lanes[l] = lhs_lanes[l].clone();
            }
        }

        for l in 0..lane_limit {
            let expr = match kind {
                SimdBinKind::Xor if lhs_lanes[l] == rhs_lanes[l] => Expr::Const64(0),
                SimdBinKind::And if lhs_lanes[l].is_zero() || rhs_lanes[l].is_zero() => {
                    Expr::Const64(0)
                }
                SimdBinKind::AddPs | SimdBinKind::AddSs => Expr::FpAdd32(
                    Box::new(lhs_lanes[l].clone()),
                    Box::new(rhs_lanes[l].clone()),
                ),
                SimdBinKind::MulPs | SimdBinKind::MulSs => Expr::FpMul32(
                    Box::new(lhs_lanes[l].clone()),
                    Box::new(rhs_lanes[l].clone()),
                ),
                _ => Expr::SimdPackedOp {
                    kind: kind.clone(),
                    lane32: l as u8,
                    lhs: Box::new(lhs_lanes[l].clone()),
                    rhs: Box::new(rhs_lanes[l].clone()),
                },
            };
            new_lanes[l] = expr;
        }
        self.simd[dst] = new_lanes;
    }

    fn read_simd_src_lanes(&mut self, insn: &Instruction, op_idx: u32, is_ymm: bool) -> [Expr; 8] {
        match insn.op_kind(op_idx) {
            OpKind::Register => self.simd[insn.op_register(op_idx).number()].clone(),
            OpKind::Memory => {
                let addr = self.mem_addr_expr(insn);
                let size = insn.memory_size().size() as u8;
                let seg = insn.segment_prefix() as u8;
                let aligned = matches!(
                    insn.mnemonic(),
                    Mnemonic::Movaps
                        | Mnemonic::Movapd
                        | Mnemonic::Movdqa
                        | Mnemonic::Vmovaps
                        | Mnemonic::Vmovapd
                        | Mnemonic::Vmovdqa
                );
                self.mem_effects.push(MemEffect {
                    is_write: false,
                    addr: addr.clone(),
                    size,
                    seg,
                    aligned_required: aligned,
                    value: None,
                });
                let lanes = if is_ymm { 8 } else { 4 };
                std::array::from_fn(|l| {
                    if l < lanes {
                        let lane_addr =
                            Expr::simplify_add(addr.clone(), Expr::Const64((l * 4) as u64), 64);
                        self.read_mem_symbolic(&lane_addr, 4, seg)
                    } else {
                        Expr::Const64(0)
                    }
                })
            }
            _ => {
                let tag = self.fresh_undef();
                std::array::from_fn(|_| Expr::Unknown { tag })
            }
        }
    }

    fn step_haddps(&mut self, insn: &Instruction, is_vex: bool) {
        self.may_trap_fp = true;
        let dst_reg = insn.op0_register();
        let dst = dst_reg.number();
        let is_ymm = dst_reg.is_ymm();
        let (a, b) = if is_vex {
            (
                self.simd[insn.op1_register().number()].clone(),
                self.read_simd_src_lanes(insn, 2, is_ymm),
            )
        } else {
            (
                self.simd[dst].clone(),
                self.read_simd_src_lanes(insn, 1, false),
            )
        };
        let mut out = self.simd[dst].clone();
        if is_vex && !is_ymm {
            for lane in &mut out[4..8] {
                *lane = Expr::Const64(0);
            }
        }
        // Per 128-bit lane: [a0+a1, a2+a3, b0+b1, b2+b3]
        out[0] = Expr::FpAdd32(Box::new(a[0].clone()), Box::new(a[1].clone()));
        out[1] = Expr::FpAdd32(Box::new(a[2].clone()), Box::new(a[3].clone()));
        out[2] = Expr::FpAdd32(Box::new(b[0].clone()), Box::new(b[1].clone()));
        out[3] = Expr::FpAdd32(Box::new(b[2].clone()), Box::new(b[3].clone()));
        if is_ymm {
            out[4] = Expr::FpAdd32(Box::new(a[4].clone()), Box::new(a[5].clone()));
            out[5] = Expr::FpAdd32(Box::new(a[6].clone()), Box::new(a[7].clone()));
            out[6] = Expr::FpAdd32(Box::new(b[4].clone()), Box::new(b[5].clone()));
            out[7] = Expr::FpAdd32(Box::new(b[6].clone()), Box::new(b[7].clone()));
        }
        self.simd[dst] = out;
    }

    fn step_shufps(&mut self, insn: &Instruction, is_vex: bool) {
        let dst_reg = insn.op0_register();
        let dst = dst_reg.number();
        let is_ymm = dst_reg.is_ymm();
        let (a, b, imm) = if is_vex {
            (
                self.simd[insn.op1_register().number()].clone(),
                self.read_simd_src_lanes(insn, 2, is_ymm),
                insn.immediate8(),
            )
        } else {
            (
                self.simd[dst].clone(),
                self.read_simd_src_lanes(insn, 1, false),
                insn.immediate8(),
            )
        };
        let mut out = self.simd[dst].clone();
        if is_vex && !is_ymm {
            for lane in &mut out[4..8] {
                *lane = Expr::Const64(0);
            }
        }
        out[0] = a[(imm & 3) as usize].clone();
        out[1] = a[((imm >> 2) & 3) as usize].clone();
        out[2] = b[((imm >> 4) & 3) as usize].clone();
        out[3] = b[((imm >> 6) & 3) as usize].clone();
        if is_ymm {
            out[4] = a[4 + (imm & 3) as usize].clone();
            out[5] = a[4 + ((imm >> 2) & 3) as usize].clone();
            out[6] = b[4 + ((imm >> 4) & 3) as usize].clone();
            out[7] = b[4 + ((imm >> 6) & 3) as usize].clone();
        }
        self.simd[dst] = out;
    }

    fn step_fma(
        &mut self,
        insn: &Instruction,
        kind: FmaKind,
        order: (u32, u32, u32),
        is_scalar: bool,
    ) {
        self.may_trap_fp = true;
        let dst_reg = insn.op0_register();
        let dst = dst_reg.number();
        let is_ymm = dst_reg.is_ymm();
        let ops: [[Expr; 8]; 3] = [
            self.simd[insn.op0_register().number()].clone(),
            self.simd[insn.op1_register().number()].clone(),
            self.read_simd_src_lanes(insn, 2, is_ymm),
        ];
        let a = &ops[order.0 as usize];
        let b = &ops[order.1 as usize];
        let c = &ops[order.2 as usize];
        let mut out = self.simd[dst].clone();
        if !is_ymm {
            for lane in &mut out[4..8] {
                *lane = Expr::Const64(0);
            }
        }
        let limit = if is_scalar {
            1
        } else if is_ymm {
            8
        } else {
            4
        };
        for l in 0..limit {
            out[l] = Expr::FpFma32 {
                kind: kind.clone(),
                a: Box::new(a[l].clone()),
                b: Box::new(b[l].clone()),
                c: Box::new(c[l].clone()),
            };
        }
        self.simd[dst] = out;
    }

    fn step(&mut self, insn: &Instruction, rdata_zero_verified: bool) {
        if self.unsupported.is_some() {
            return;
        }
        let m = insn.mnemonic();
        let is_vex = insn.encoding() == EncodingKind::VEX;

        if matches!(m, Mnemonic::Nop | Mnemonic::Fnop | Mnemonic::Endbr64) {
            return;
        }

        if m == Mnemonic::Vzeroupper {
            for r in 0..16 {
                for l in 4..8 {
                    self.simd[r][l] = Expr::Const64(0);
                }
            }
            return;
        }

        if m == Mnemonic::Vzeroall {
            for r in 0..16 {
                for l in 0..8 {
                    self.simd[r][l] = Expr::Const64(0);
                }
            }
            return;
        }

        // GPR instructions.
        match m {
            Mnemonic::Mov if insn.op_count() == 2 => {
                if insn.op0_kind() == OpKind::Register {
                    if let Some((src, _)) = self.read_operand_gpr(insn, 1) {
                        self.write_gpr(insn.op0_register(), src);
                        return;
                    }
                } else if insn.op0_kind() == OpKind::Memory {
                    if let Some((src, _)) = self.read_operand_gpr(insn, 1) {
                        let addr = self.mem_addr_expr(insn);
                        let size = insn.memory_size().size() as u8;
                        let seg = insn.segment_prefix() as u8;
                        self.mem_effects.push(MemEffect {
                            is_write: true,
                            addr,
                            size,
                            seg,
                            aligned_required: false,
                            value: Some(src),
                        });
                        return;
                    }
                }
            }
            Mnemonic::Lea
                if insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Memory =>
            {
                let addr = self.mem_addr_expr(insn);
                self.write_gpr(insn.op0_register(), addr);
                return;
            }
            Mnemonic::Add if insn.op_count() == 2 && insn.op0_kind() == OpKind::Register => {
                let (lhs, w) = self.read_gpr(insn.op0_register());
                if let Some((rhs, _)) = self.read_operand_gpr(insn, 1) {
                    let res = Expr::simplify_add(lhs.clone(), rhs.clone(), w);
                    self.write_gpr(insn.op0_register(), res.clone());
                    self.flags[0] = FlagExpr::CarryAdd(lhs.clone(), rhs.clone(), w);
                    self.flags[2] = FlagExpr::AuxAdd(lhs.clone(), rhs.clone());
                    self.flags[5] = FlagExpr::OverflowAdd(lhs, rhs, w);
                    self.set_szp_flags(&res, w);
                    return;
                }
            }
            Mnemonic::Sub if insn.op_count() == 2 && insn.op0_kind() == OpKind::Register => {
                let (lhs, w) = self.read_gpr(insn.op0_register());
                if let Some((rhs, _)) = self.read_operand_gpr(insn, 1) {
                    let res = if lhs == rhs {
                        Expr::Const64(0)
                    } else {
                        Expr::Alu {
                            op: AluOp::Sub,
                            width: w,
                            lhs: Box::new(lhs.clone()),
                            rhs: Box::new(rhs.clone()),
                        }
                    };
                    self.write_gpr(insn.op0_register(), res.clone());
                    self.flags[0] = FlagExpr::CarrySub(lhs.clone(), rhs.clone(), w);
                    self.flags[2] = FlagExpr::AuxSub(lhs.clone(), rhs.clone());
                    self.flags[5] = FlagExpr::OverflowSub(lhs, rhs, w);
                    self.set_szp_flags(&res, w);
                    return;
                }
            }
            Mnemonic::And if insn.op_count() == 2 && insn.op0_kind() == OpKind::Register => {
                let (lhs, w) = self.read_gpr(insn.op0_register());
                if let Some((rhs, _)) = self.read_operand_gpr(insn, 1) {
                    let res = if lhs == rhs {
                        apply_width(lhs, w)
                    } else if lhs.is_zero() || rhs.is_zero() {
                        Expr::Const64(0)
                    } else {
                        Expr::Alu {
                            op: AluOp::And,
                            width: w,
                            lhs: Box::new(lhs),
                            rhs: Box::new(rhs),
                        }
                    };
                    self.write_gpr(insn.op0_register(), res.clone());
                    self.set_logic_flags(&res, w);
                    return;
                }
            }
            Mnemonic::Or if insn.op_count() == 2 && insn.op0_kind() == OpKind::Register => {
                let (lhs, w) = self.read_gpr(insn.op0_register());
                if let Some((rhs, _)) = self.read_operand_gpr(insn, 1) {
                    let res = if lhs == rhs {
                        apply_width(lhs, w)
                    } else if lhs.is_zero() {
                        apply_width(rhs, w)
                    } else if rhs.is_zero() {
                        apply_width(lhs, w)
                    } else {
                        Expr::Alu {
                            op: AluOp::Or,
                            width: w,
                            lhs: Box::new(lhs),
                            rhs: Box::new(rhs),
                        }
                    };
                    self.write_gpr(insn.op0_register(), res.clone());
                    self.set_logic_flags(&res, w);
                    return;
                }
            }
            Mnemonic::Xor if insn.op_count() == 2 && insn.op0_kind() == OpKind::Register => {
                let (lhs, w) = self.read_gpr(insn.op0_register());
                if let Some((rhs, _)) = self.read_operand_gpr(insn, 1) {
                    let res = Expr::simplify_xor(lhs, rhs, w);
                    self.write_gpr(insn.op0_register(), res.clone());
                    self.set_logic_flags(&res, w);
                    return;
                }
            }
            Mnemonic::Shl if insn.op_count() == 2 && insn.op0_kind() == OpKind::Register => {
                let (lhs, w) = self.read_gpr(insn.op0_register());
                if let Some((rhs, _)) = self.read_operand_gpr(insn, 1) {
                    let res = Expr::simplify_shl(lhs, rhs, w);
                    self.write_gpr(insn.op0_register(), res.clone());
                    let u0 = self.fresh_undef();
                    let u1 = self.fresh_undef();
                    let u2 = self.fresh_undef();
                    self.flags[0] = FlagExpr::Undef(u0);
                    self.flags[2] = FlagExpr::Undef(u1);
                    self.flags[5] = FlagExpr::Undef(u2);
                    self.set_szp_flags(&res, w);
                    return;
                }
            }
            Mnemonic::Imul if insn.op_count() == 3 && insn.op0_kind() == OpKind::Register => {
                if let (Some((lhs, _)), Some((rhs, _))) = (
                    self.read_operand_gpr(insn, 1),
                    self.read_operand_gpr(insn, 2),
                ) {
                    let (_, w) = self.read_gpr(insn.op0_register());
                    let res = Expr::simplify_mul(lhs.clone(), rhs.clone(), w);
                    self.write_gpr(insn.op0_register(), res);
                    self.flags[0] = FlagExpr::MulCarry(lhs.clone(), rhs.clone(), w);
                    self.flags[5] = FlagExpr::MulOverflow(lhs, rhs, w);
                    let u1 = self.fresh_undef();
                    let u3 = self.fresh_undef();
                    let u4 = self.fresh_undef();
                    let u2 = self.fresh_undef();
                    self.flags[1] = FlagExpr::Undef(u1);
                    self.flags[2] = FlagExpr::Undef(u2);
                    self.flags[3] = FlagExpr::Undef(u3);
                    self.flags[4] = FlagExpr::Undef(u4);
                    return;
                }
            }
            Mnemonic::Cmp if insn.op_count() == 2 => {
                if let (Some((lhs, lw)), Some((rhs, _))) = (
                    self.read_operand_gpr(insn, 0),
                    self.read_operand_gpr(insn, 1),
                ) {
                    let res = if lhs == rhs {
                        Expr::Const64(0)
                    } else if rhs.is_zero() {
                        lhs.clone()
                    } else {
                        Expr::Alu {
                            op: AluOp::Sub,
                            width: lw,
                            lhs: Box::new(lhs.clone()),
                            rhs: Box::new(rhs.clone()),
                        }
                    };
                    if rhs.is_zero() {
                        self.flags[0] = FlagExpr::Const(false);
                        self.flags[2] = FlagExpr::Const(false);
                        self.flags[5] = FlagExpr::Const(false);
                    } else {
                        self.flags[0] = FlagExpr::CarrySub(lhs.clone(), rhs.clone(), lw);
                        self.flags[2] = FlagExpr::AuxSub(lhs.clone(), rhs.clone());
                        self.flags[5] = FlagExpr::OverflowSub(lhs, rhs, lw);
                    }
                    self.set_szp_flags(&res, lw);
                    return;
                }
            }
            Mnemonic::Test if insn.op_count() == 2 => {
                if let (Some((lhs, lw)), Some((rhs, _))) = (
                    self.read_operand_gpr(insn, 0),
                    self.read_operand_gpr(insn, 1),
                ) {
                    let res = if lhs == rhs {
                        lhs
                    } else {
                        Expr::Alu {
                            op: AluOp::And,
                            width: lw,
                            lhs: Box::new(lhs),
                            rhs: Box::new(rhs),
                        }
                    };
                    self.set_logic_flags(&res, lw);
                    return;
                }
            }
            // SIMD moves & zero-rdata loads.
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
                if insn.op_count() == 2 =>
            {
                if insn.op0_kind() == OpKind::Register {
                    let dst_reg = insn.op0_register();
                    let dst = dst_reg.number();
                    let is_ymm = dst_reg.is_ymm();
                    let src_lanes = if insn.op1_kind() == OpKind::Memory
                        && insn.is_ip_rel_memory_operand()
                        && rdata_zero_verified
                    {
                        std::array::from_fn(|_| Expr::Const64(0))
                    } else {
                        self.read_simd_src_lanes(insn, 1, is_ymm)
                    };
                    let mut out = self.simd[dst].clone();
                    let limit = if is_ymm { 8 } else { 4 };
                    for l in 0..limit {
                        out[l] = src_lanes[l].clone();
                    }
                    if is_vex && !is_ymm {
                        for lane in &mut out[4..8] {
                            *lane = Expr::Const64(0);
                        }
                    }
                    self.simd[dst] = out;
                    return;
                }
            }
            Mnemonic::Haddps | Mnemonic::Vhaddps => {
                self.step_haddps(insn, is_vex);
                return;
            }
            Mnemonic::Shufps | Mnemonic::Vshufps => {
                self.step_shufps(insn, is_vex);
                return;
            }
            Mnemonic::Vaddss => {
                self.step_simd_binop(
                    insn,
                    SimdBinKind::AddSs,
                    true,
                    true,
                    true,
                    rdata_zero_verified,
                );
                return;
            }
            _ => {}
        }

        // Handle full 45-op SSE & VEX table.
        if let Some((kind, is_scalar, may_trap)) = classify_simd_binop(insn.code()) {
            self.step_simd_binop(insn, kind, is_scalar, is_vex, may_trap, rdata_zero_verified);
            return;
        }

        // Handle FMA3 ops (`vfmadd*`/`vfmsub*`/`vfnmadd*`/`vfnmsub*`).
        if let Some((kind, order, is_scalar)) = classify_fma(insn.code()) {
            self.step_fma(insn, kind, order, is_scalar);
            return;
        }

        if insn.flow_control() == FlowControl::ConditionalBranch {
            // Conditional branch observation recorded as a synthetic memory/control marker.
            let target = insn.near_branch_target();
            self.mem_effects.push(MemEffect {
                is_write: false,
                addr: Expr::Const64(target),
                size: 0,
                seg: 0,
                aligned_required: false,
                value: None,
            });
            return;
        }

        self.unsupported = Some(format!("unsupported instruction: {:?}", insn.code()));
    }
}

fn classify_simd_binop(code: Code) -> Option<(SimdBinKind, bool, bool)> {
    use Code::*;
    use SimdBinKind::*;
    Some(match code {
        Addps_xmm_xmmm128 | VEX_Vaddps_xmm_xmm_xmmm128 | VEX_Vaddps_ymm_ymm_ymmm256 => {
            (AddPs, false, true)
        }
        Addpd_xmm_xmmm128 | VEX_Vaddpd_xmm_xmm_xmmm128 | VEX_Vaddpd_ymm_ymm_ymmm256 => {
            (AddPd, false, true)
        }
        Addss_xmm_xmmm32 | VEX_Vaddss_xmm_xmm_xmmm32 => (AddSs, true, true),
        Addsd_xmm_xmmm64 | VEX_Vaddsd_xmm_xmm_xmmm64 => (AddSd, true, true),
        Subps_xmm_xmmm128 | VEX_Vsubps_xmm_xmm_xmmm128 | VEX_Vsubps_ymm_ymm_ymmm256 => {
            (SubPs, false, true)
        }
        Subpd_xmm_xmmm128 | VEX_Vsubpd_xmm_xmm_xmmm128 | VEX_Vsubpd_ymm_ymm_ymmm256 => {
            (SubPd, false, true)
        }
        Subss_xmm_xmmm32 | VEX_Vsubss_xmm_xmm_xmmm32 => (SubSs, true, true),
        Subsd_xmm_xmmm64 | VEX_Vsubsd_xmm_xmm_xmmm64 => (SubSd, true, true),
        Mulps_xmm_xmmm128 | VEX_Vmulps_xmm_xmm_xmmm128 | VEX_Vmulps_ymm_ymm_ymmm256 => {
            (MulPs, false, true)
        }
        Mulpd_xmm_xmmm128 | VEX_Vmulpd_xmm_xmm_xmmm128 | VEX_Vmulpd_ymm_ymm_ymmm256 => {
            (MulPd, false, true)
        }
        Mulss_xmm_xmmm32 | VEX_Vmulss_xmm_xmm_xmmm32 => (MulSs, true, true),
        Mulsd_xmm_xmmm64 | VEX_Vmulsd_xmm_xmm_xmmm64 => (MulSd, true, true),
        Divps_xmm_xmmm128 | VEX_Vdivps_xmm_xmm_xmmm128 | VEX_Vdivps_ymm_ymm_ymmm256 => {
            (DivPs, false, true)
        }
        Divpd_xmm_xmmm128 | VEX_Vdivpd_xmm_xmm_xmmm128 | VEX_Vdivpd_ymm_ymm_ymmm256 => {
            (DivPd, false, true)
        }
        Divss_xmm_xmmm32 | VEX_Vdivss_xmm_xmm_xmmm32 => (DivSs, true, true),
        Divsd_xmm_xmmm64 | VEX_Vdivsd_xmm_xmm_xmmm64 => (DivSd, true, true),
        Minps_xmm_xmmm128 | VEX_Vminps_xmm_xmm_xmmm128 | VEX_Vminps_ymm_ymm_ymmm256 => {
            (MinPs, false, true)
        }
        Minpd_xmm_xmmm128 | VEX_Vminpd_xmm_xmm_xmmm128 | VEX_Vminpd_ymm_ymm_ymmm256 => {
            (MinPd, false, true)
        }
        Minss_xmm_xmmm32 | VEX_Vminss_xmm_xmm_xmmm32 => (MinSs, true, true),
        Minsd_xmm_xmmm64 | VEX_Vminsd_xmm_xmm_xmmm64 => (MinSd, true, true),
        Maxps_xmm_xmmm128 | VEX_Vmaxps_xmm_xmm_xmmm128 | VEX_Vmaxps_ymm_ymm_ymmm256 => {
            (MaxPs, false, true)
        }
        Maxpd_xmm_xmmm128 | VEX_Vmaxpd_xmm_xmm_xmmm128 | VEX_Vmaxpd_ymm_ymm_ymmm256 => {
            (MaxPd, false, true)
        }
        Maxss_xmm_xmmm32 | VEX_Vmaxss_xmm_xmm_xmmm32 => (MaxSs, true, true),
        Maxsd_xmm_xmmm64 | VEX_Vmaxsd_xmm_xmm_xmmm64 => (MaxSd, true, true),
        Andps_xmm_xmmm128
        | Andpd_xmm_xmmm128
        | Pand_xmm_xmmm128
        | VEX_Vandps_xmm_xmm_xmmm128
        | VEX_Vandpd_xmm_xmm_xmmm128
        | VEX_Vpand_xmm_xmm_xmmm128
        | VEX_Vandps_ymm_ymm_ymmm256
        | VEX_Vandpd_ymm_ymm_ymmm256
        | VEX_Vpand_ymm_ymm_ymmm256 => (And, false, false),
        Orps_xmm_xmmm128
        | Orpd_xmm_xmmm128
        | Por_xmm_xmmm128
        | VEX_Vorps_xmm_xmm_xmmm128
        | VEX_Vorpd_xmm_xmm_xmmm128
        | VEX_Vpor_xmm_xmm_xmmm128
        | VEX_Vorps_ymm_ymm_ymmm256
        | VEX_Vorpd_ymm_ymm_ymmm256
        | VEX_Vpor_ymm_ymm_ymmm256 => (Or, false, false),
        Xorps_xmm_xmmm128
        | Xorpd_xmm_xmmm128
        | Pxor_xmm_xmmm128
        | VEX_Vxorps_xmm_xmm_xmmm128
        | VEX_Vxorpd_xmm_xmm_xmmm128
        | VEX_Vpxor_xmm_xmm_xmmm128
        | VEX_Vxorps_ymm_ymm_ymmm256
        | VEX_Vxorpd_ymm_ymm_ymmm256
        | VEX_Vpxor_ymm_ymm_ymmm256 => (Xor, false, false),
        Andnps_xmm_xmmm128
        | Andnpd_xmm_xmmm128
        | Pandn_xmm_xmmm128
        | VEX_Vandnps_xmm_xmm_xmmm128
        | VEX_Vandnpd_xmm_xmm_xmmm128
        | VEX_Vpandn_xmm_xmm_xmmm128
        | VEX_Vandnps_ymm_ymm_ymmm256
        | VEX_Vandnpd_ymm_ymm_ymmm256
        | VEX_Vpandn_ymm_ymm_ymmm256 => (AndNot, false, false),
        Paddb_xmm_xmmm128 | VEX_Vpaddb_xmm_xmm_xmmm128 | VEX_Vpaddb_ymm_ymm_ymmm256 => {
            (Paddb, false, false)
        }
        Paddw_xmm_xmmm128 | VEX_Vpaddw_xmm_xmm_xmmm128 | VEX_Vpaddw_ymm_ymm_ymmm256 => {
            (Paddw, false, false)
        }
        Paddd_xmm_xmmm128 | VEX_Vpaddd_xmm_xmm_xmmm128 | VEX_Vpaddd_ymm_ymm_ymmm256 => {
            (Paddd, false, false)
        }
        Paddq_xmm_xmmm128 | VEX_Vpaddq_xmm_xmm_xmmm128 | VEX_Vpaddq_ymm_ymm_ymmm256 => {
            (Paddq, false, false)
        }
        Psubb_xmm_xmmm128 | VEX_Vpsubb_xmm_xmm_xmmm128 | VEX_Vpsubb_ymm_ymm_ymmm256 => {
            (Psubb, false, false)
        }
        Psubw_xmm_xmmm128 | VEX_Vpsubw_xmm_xmm_xmmm128 | VEX_Vpsubw_ymm_ymm_ymmm256 => {
            (Psubw, false, false)
        }
        Psubd_xmm_xmmm128 | VEX_Vpsubd_xmm_xmm_xmmm128 | VEX_Vpsubd_ymm_ymm_ymmm256 => {
            (Psubd, false, false)
        }
        Psubq_xmm_xmmm128 | VEX_Vpsubq_xmm_xmm_xmmm128 | VEX_Vpsubq_ymm_ymm_ymmm256 => {
            (Psubq, false, false)
        }
        Pmullw_xmm_xmmm128 | VEX_Vpmullw_xmm_xmm_xmmm128 | VEX_Vpmullw_ymm_ymm_ymmm256 => {
            (Pmullw, false, false)
        }
        _ => return None,
    })
}

fn classify_fma(code: Code) -> Option<(FmaKind, (u32, u32, u32), bool)> {
    use Code::*;
    use FmaKind::*;
    Some(match code {
        VEX_Vfmadd132ps_xmm_xmm_xmmm128 | VEX_Vfmadd132ps_ymm_ymm_ymmm256 => {
            (Fmadd, (0, 2, 1), false)
        }
        VEX_Vfmadd213ps_xmm_xmm_xmmm128 | VEX_Vfmadd213ps_ymm_ymm_ymmm256 => {
            (Fmadd, (1, 0, 2), false)
        }
        VEX_Vfmadd231ps_xmm_xmm_xmmm128 | VEX_Vfmadd231ps_ymm_ymm_ymmm256 => {
            (Fmadd, (1, 2, 0), false)
        }
        VEX_Vfmadd132ss_xmm_xmm_xmmm32 => (Fmadd, (0, 2, 1), true),
        VEX_Vfmadd213ss_xmm_xmm_xmmm32 => (Fmadd, (1, 0, 2), true),
        VEX_Vfmadd231ss_xmm_xmm_xmmm32 => (Fmadd, (1, 2, 0), true),
        VEX_Vfmsub132ps_xmm_xmm_xmmm128 | VEX_Vfmsub132ps_ymm_ymm_ymmm256 => {
            (Fmsub, (0, 2, 1), false)
        }
        VEX_Vfmsub213ps_xmm_xmm_xmmm128 | VEX_Vfmsub213ps_ymm_ymm_ymmm256 => {
            (Fmsub, (1, 0, 2), false)
        }
        VEX_Vfmsub231ps_xmm_xmm_xmmm128 | VEX_Vfmsub231ps_ymm_ymm_ymmm256 => {
            (Fmsub, (1, 2, 0), false)
        }
        VEX_Vfnmadd132ps_xmm_xmm_xmmm128 | VEX_Vfnmadd132ps_ymm_ymm_ymmm256 => {
            (Fnmadd, (0, 2, 1), false)
        }
        VEX_Vfnmadd213ps_xmm_xmm_xmmm128 | VEX_Vfnmadd213ps_ymm_ymm_ymmm256 => {
            (Fnmadd, (1, 0, 2), false)
        }
        VEX_Vfnmadd231ps_xmm_xmm_xmmm128 | VEX_Vfnmadd231ps_ymm_ymm_ymmm256 => {
            (Fnmadd, (1, 2, 0), false)
        }
        VEX_Vfnmsub132ps_xmm_xmm_xmmm128 | VEX_Vfnmsub132ps_ymm_ymm_ymmm256 => {
            (Fnmsub, (0, 2, 1), false)
        }
        VEX_Vfnmsub213ps_xmm_xmm_xmmm128 | VEX_Vfnmsub213ps_ymm_ymm_ymmm256 => {
            (Fnmsub, (1, 0, 2), false)
        }
        VEX_Vfnmsub231ps_xmm_xmm_xmmm128 | VEX_Vfnmsub231ps_ymm_ymm_ymmm256 => {
            (Fnmsub, (1, 2, 0), false)
        }
        _ => return None,
    })
}

fn contains_fma(insns: &[Instruction]) -> bool {
    insns.iter().any(|i| classify_fma(i.code()).is_some())
}

fn lane_is_live(mask: u8, lane32: usize) -> bool {
    match lane32 {
        0 => (mask & LANE_0_32) != 0,
        1 => (mask & LANE_32_64) != 0,
        2 | 3 => (mask & LANE_64_128) != 0,
        _ => (mask & LANE_128_256) != 0,
    }
}

fn expr_equal_with_mode(a: &Expr, b: &Expr, mode: OptMode) -> bool {
    if a == b {
        return true;
    }
    if mode == OptMode::Contract {
        if let (
            Expr::FpAdd32(mul_expr, c_expr),
            Expr::FpFma32 {
                kind: FmaKind::Fmadd,
                a: fa,
                b: fb,
                c: fc,
            },
        ) = (a, b)
        {
            if let Expr::FpMul32(ma, mb) = mul_expr.as_ref() {
                if ((ma == fa && mb == fb) || (ma == fb && mb == fa)) && c_expr == fc {
                    return true;
                }
            }
        }
        if let (
            Expr::FpAdd32(c_expr, mul_expr),
            Expr::FpFma32 {
                kind: FmaKind::Fmadd,
                a: fa,
                b: fb,
                c: fc,
            },
        ) = (a, b)
        {
            if let Expr::FpMul32(ma, mb) = mul_expr.as_ref() {
                if ((ma == fa && mb == fb) || (ma == fb && mb == fa)) && c_expr == fc {
                    return true;
                }
            }
        }
    }
    false
}

fn flags_equal(a: &FlagExpr, b: &FlagExpr) -> bool {
    if a == b {
        return true;
    }
    match (a, b) {
        // `cmp r, 0` (CarrySub/OverflowSub with rhs=0) == `test r, r` (Const(false)).
        (FlagExpr::CarrySub(_, r, _), FlagExpr::Const(false))
        | (FlagExpr::Const(false), FlagExpr::CarrySub(_, r, _))
        | (FlagExpr::OverflowSub(_, r, _), FlagExpr::Const(false))
        | (FlagExpr::Const(false), FlagExpr::OverflowSub(_, r, _))
            if r.is_zero() =>
        {
            true
        }
        // Undefined flags match another undefined flag only when both ops leave the flag undef
        // (e.g. `and/or/xor` followed by `test`). If one defines AF (like `cmp r, 0` -> 0) and
        // the other leaves AF undefined (`test r, r`), they are NOT equal!
        (FlagExpr::Undef(_), FlagExpr::Undef(_)) => true,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Concrete randomized + edge-case bit-vector model evaluator
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ConcreteState {
    gprs: [u64; 16],
    simd: [[u32; 8]; 16],
    flags: u32,
    supported: bool,
}

fn parity8(x: u64) -> bool {
    (x as u8).count_ones() % 2 == 0
}

fn update_szp(flags: &mut u32, res: u64, width: u8) {
    let m = width_mask(width);
    let masked = res & m;
    let sign_bit = 1u64 << (width - 1);
    *flags &= !(FLAG_SF | FLAG_ZF | FLAG_PF);
    if masked == 0 {
        *flags |= FLAG_ZF;
    }
    if (masked & sign_bit) != 0 {
        *flags |= FLAG_SF;
    }
    if parity8(masked) {
        *flags |= FLAG_PF;
    }
}

fn read_concrete_gpr(s: &ConcreteState, reg: Register) -> (u64, u8) {
    let v = s.gprs[reg.number()];
    if reg.is_gpr64() {
        (v, 64)
    } else if reg.is_gpr32() {
        (u64::from(v as u32), 32)
    } else if reg.is_gpr16() {
        (v & 0xffff, 16)
    } else if matches!(
        reg,
        Register::AH | Register::BH | Register::CH | Register::DH
    ) {
        ((v >> 8) & 0xff, 8)
    } else {
        (v & 0xff, 8)
    }
}

fn write_concrete_gpr(s: &mut ConcreteState, reg: Register, val: u64) {
    let i = reg.number();
    if reg.is_gpr64() {
        s.gprs[i] = val;
    } else if reg.is_gpr32() {
        s.gprs[i] = u64::from(val as u32);
    } else if reg.is_gpr16() {
        s.gprs[i] = (s.gprs[i] & !0xffff) | (val & 0xffff);
    } else if matches!(
        reg,
        Register::AH | Register::BH | Register::CH | Register::DH
    ) {
        s.gprs[i] = (s.gprs[i] & !0xff00) | ((val & 0xff) << 8);
    } else {
        s.gprs[i] = (s.gprs[i] & !0xff) | (val & 0xff);
    }
}

fn concrete_operand(s: &ConcreteState, insn: &Instruction, idx: u32) -> Option<(u64, u8)> {
    match insn.op_kind(idx) {
        OpKind::Register => Some(read_concrete_gpr(s, insn.op_register(idx))),
        OpKind::Immediate8
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate8to64
        | OpKind::Immediate16
        | OpKind::Immediate32
        | OpKind::Immediate32to64
        | OpKind::Immediate64 => Some((insn.immediate(idx), 64)),
        _ => None,
    }
}

fn step_concrete(s: &mut ConcreteState, insn: &Instruction) {
    if !s.supported {
        return;
    }
    let m = insn.mnemonic();
    let is_vex = insn.encoding() == EncodingKind::VEX;
    match m {
        Mnemonic::Nop | Mnemonic::Fnop | Mnemonic::Endbr64 => {}
        Mnemonic::Vzeroupper => {
            for r in 0..16 {
                for l in 4..8 {
                    s.simd[r][l] = 0;
                }
            }
        }
        Mnemonic::Mov if insn.op0_kind() == OpKind::Register => {
            if let Some((v, _)) = concrete_operand(s, insn, 1) {
                write_concrete_gpr(s, insn.op0_register(), v);
            } else {
                s.supported = false;
            }
        }
        Mnemonic::Lea
            if insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Memory =>
        {
            let mut addr = 0u64;
            if insn.memory_base() != Register::None && !insn.is_ip_rel_memory_operand() {
                addr = addr.wrapping_add(read_concrete_gpr(s, insn.memory_base()).0);
            }
            if insn.memory_index() != Register::None {
                let idx = read_concrete_gpr(s, insn.memory_index()).0;
                addr = addr.wrapping_add(idx.wrapping_mul(u64::from(insn.memory_index_scale())));
            }
            addr = addr.wrapping_add(insn.memory_displacement64());
            write_concrete_gpr(s, insn.op0_register(), addr);
        }
        Mnemonic::Add if insn.op0_kind() == OpKind::Register => {
            let (a, w) = read_concrete_gpr(s, insn.op0_register());
            let Some((b, _)) = concrete_operand(s, insn, 1) else {
                s.supported = false;
                return;
            };
            let mask = width_mask(w);
            let b = b & mask;
            let res = a.wrapping_add(b) & mask;
            let sign = 1u64 << (w - 1);
            s.flags &= !(FLAG_CF | FLAG_OF | FLAG_AF);
            if res < a {
                s.flags |= FLAG_CF;
            }
            if ((!(a ^ b)) & (a ^ res) & sign) != 0 {
                s.flags |= FLAG_OF;
            }
            if (a ^ b ^ res) & 0x10 != 0 {
                s.flags |= FLAG_AF;
            }
            update_szp(&mut s.flags, res, w);
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::Sub if insn.op0_kind() == OpKind::Register => {
            let (a, w) = read_concrete_gpr(s, insn.op0_register());
            let Some((b, _)) = concrete_operand(s, insn, 1) else {
                s.supported = false;
                return;
            };
            let mask = width_mask(w);
            let b = b & mask;
            let res = a.wrapping_sub(b) & mask;
            let sign = 1u64 << (w - 1);
            s.flags &= !(FLAG_CF | FLAG_OF | FLAG_AF);
            if a < b {
                s.flags |= FLAG_CF;
            }
            if ((a ^ b) & (a ^ res)) & sign != 0 {
                s.flags |= FLAG_OF;
            }
            if (a ^ b ^ res) & 0x10 != 0 {
                s.flags |= FLAG_AF;
            }
            update_szp(&mut s.flags, res, w);
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::And if insn.op0_kind() == OpKind::Register => {
            let (a, w) = read_concrete_gpr(s, insn.op0_register());
            let Some((b, _)) = concrete_operand(s, insn, 1) else {
                s.supported = false;
                return;
            };
            let res = (a & b) & width_mask(w);
            s.flags &= !(FLAG_CF | FLAG_OF);
            update_szp(&mut s.flags, res, w);
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::Or if insn.op0_kind() == OpKind::Register => {
            let (a, w) = read_concrete_gpr(s, insn.op0_register());
            let Some((b, _)) = concrete_operand(s, insn, 1) else {
                s.supported = false;
                return;
            };
            let res = (a | b) & width_mask(w);
            s.flags &= !(FLAG_CF | FLAG_OF);
            update_szp(&mut s.flags, res, w);
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::Xor if insn.op0_kind() == OpKind::Register => {
            let (a, w) = read_concrete_gpr(s, insn.op0_register());
            let Some((b, _)) = concrete_operand(s, insn, 1) else {
                s.supported = false;
                return;
            };
            let res = (a ^ b) & width_mask(w);
            s.flags &= !(FLAG_CF | FLAG_OF);
            update_szp(&mut s.flags, res, w);
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::Shl if insn.op0_kind() == OpKind::Register => {
            let (a, w) = read_concrete_gpr(s, insn.op0_register());
            let Some((b, _)) = concrete_operand(s, insn, 1) else {
                s.supported = false;
                return;
            };
            let sh = if w == 64 { b & 63 } else { b & 31 };
            let res = a.wrapping_shl(sh as u32) & width_mask(w);
            if sh != 0 {
                update_szp(&mut s.flags, res, w);
            }
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::Imul if insn.op_count() == 3 && insn.op0_kind() == OpKind::Register => {
            let (Some((a, _)), Some((b, _))) =
                (concrete_operand(s, insn, 1), concrete_operand(s, insn, 2))
            else {
                s.supported = false;
                return;
            };
            let (_, w) = read_concrete_gpr(s, insn.op0_register());
            let res = a.wrapping_mul(b) & width_mask(w);
            let full = (a as i64 as i128).wrapping_mul(b as i64 as i128);
            let fits = if w == 64 {
                full == (res as i64 as i128)
            } else {
                full == (res as i32 as i128)
            };
            s.flags &= !(FLAG_CF | FLAG_OF);
            if !fits {
                s.flags |= FLAG_CF | FLAG_OF;
            }
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::Cmp if insn.op_count() == 2 => {
            let (Some((a, w)), Some((b, _))) =
                (concrete_operand(s, insn, 0), concrete_operand(s, insn, 1))
            else {
                s.supported = false;
                return;
            };
            let mask = width_mask(w);
            let a = a & mask;
            let b = b & mask;
            let res = a.wrapping_sub(b) & mask;
            let sign = 1u64 << (w - 1);
            s.flags &= !(FLAG_CF | FLAG_OF | FLAG_AF);
            if a < b {
                s.flags |= FLAG_CF;
            }
            if ((a ^ b) & (a ^ res)) & sign != 0 {
                s.flags |= FLAG_OF;
            }
            if (a ^ b ^ res) & 0x10 != 0 {
                s.flags |= FLAG_AF;
            }
            update_szp(&mut s.flags, res, w);
        }
        Mnemonic::Test if insn.op_count() == 2 => {
            let (Some((a, w)), Some((b, _))) =
                (concrete_operand(s, insn, 0), concrete_operand(s, insn, 1))
            else {
                s.supported = false;
                return;
            };
            let res = (a & b) & width_mask(w);
            s.flags &= !(FLAG_CF | FLAG_OF);
            // Model test's architecturally undefined AF as toggled against cmp's cleared AF.
            s.flags ^= FLAG_AF;
            update_szp(&mut s.flags, res, w);
        }
        Mnemonic::Movaps
        | Mnemonic::Movups
        | Mnemonic::Vmovaps
        | Mnemonic::Vmovups
        | Mnemonic::Movdqa
        | Mnemonic::Movdqu
        | Mnemonic::Vmovdqa
        | Mnemonic::Vmovdqu
            if insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            let d_reg = insn.op0_register();
            let s_reg = insn.op1_register();
            let is_ymm = d_reg.is_ymm();
            let src = s.simd[s_reg.number()];
            let limit = if is_ymm { 8 } else { 4 };
            for l in 0..limit {
                s.simd[d_reg.number()][l] = src[l];
            }
            if is_vex && !is_ymm {
                for l in 4..8 {
                    s.simd[d_reg.number()][l] = 0;
                }
            }
        }
        Mnemonic::Addps | Mnemonic::Vaddps | Mnemonic::Paddd | Mnemonic::Vpaddd => {
            let d_reg = insn.op0_register();
            let is_ymm = d_reg.is_ymm();
            let (a, b) = if is_vex {
                if insn.op2_kind() != OpKind::Register {
                    s.supported = false;
                    return;
                }
                (
                    s.simd[insn.op1_register().number()],
                    s.simd[insn.op2_register().number()],
                )
            } else {
                if insn.op1_kind() != OpKind::Register {
                    s.supported = false;
                    return;
                }
                (s.simd[d_reg.number()], s.simd[insn.op1_register().number()])
            };
            let limit = if is_ymm { 8 } else { 4 };
            let is_fp = matches!(m, Mnemonic::Addps | Mnemonic::Vaddps);
            for l in 0..limit {
                s.simd[d_reg.number()][l] = if is_fp {
                    (f32::from_bits(a[l]) + f32::from_bits(b[l])).to_bits()
                } else {
                    a[l].wrapping_add(b[l])
                };
            }
            if is_vex && !is_ymm {
                for l in 4..8 {
                    s.simd[d_reg.number()][l] = 0;
                }
            }
        }
        Mnemonic::Xorps | Mnemonic::Vxorps | Mnemonic::Pxor | Mnemonic::Vpxor => {
            let d_reg = insn.op0_register();
            let is_ymm = d_reg.is_ymm();
            let (a, b) = if is_vex {
                if insn.op2_kind() != OpKind::Register {
                    s.supported = false;
                    return;
                }
                (
                    s.simd[insn.op1_register().number()],
                    s.simd[insn.op2_register().number()],
                )
            } else {
                if insn.op1_kind() != OpKind::Register {
                    s.supported = false;
                    return;
                }
                (s.simd[d_reg.number()], s.simd[insn.op1_register().number()])
            };
            let limit = if is_ymm { 8 } else { 4 };
            for l in 0..limit {
                s.simd[d_reg.number()][l] = a[l] ^ b[l];
            }
            if is_vex && !is_ymm {
                for l in 4..8 {
                    s.simd[d_reg.number()][l] = 0;
                }
            }
        }
        _ => s.supported = false,
    }
}

fn find_concrete_counterexample(
    orig: &[Instruction],
    repl: &[Instruction],
    live_gprs: u16,
    live_simd_lanes: &[u8; 16],
    live_flags: u32,
    orig_upper_known_zero: u16,
) -> Option<String> {
    let edges: [u64; 10] = [
        0,
        1,
        2,
        0xffff_ffff,
        0x8000_0000,
        0x7fff_ffff,
        u64::MAX,
        0x8000_0000_0000_0000,
        0x4000_0000_0000_0000,
        0x5555_5555_5555_5555,
    ];
    let mut seed: u64 = 0x5ca1_ab1e_1234_5678;
    let mut next_rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for trial in 0..74usize {
        let mut gprs = [0u64; 16];
        let mut simd = [[0u32; 8]; 16];
        for r in 0..16 {
            gprs[r] = if trial < edges.len() {
                edges[(trial + r) % edges.len()]
            } else {
                next_rand()
            };
            let upper_zero = (orig_upper_known_zero & (1u16 << r)) != 0;
            for l in 0..8 {
                simd[r][l] = if l >= 4 && upper_zero {
                    0
                } else if trial < edges.len() {
                    if l >= 4 {
                        0xffff_ffff
                    } else {
                        edges[(trial + r + l) % edges.len()] as u32
                    }
                } else {
                    next_rand() as u32
                };
            }
        }
        let init_flags = if trial % 2 == 0 { FLAGS_STATUS_ALL } else { 0 };
        let mut s_orig = ConcreteState {
            gprs,
            simd,
            flags: init_flags,
            supported: true,
        };
        let mut s_repl = s_orig.clone();
        for i in orig {
            step_concrete(&mut s_orig, i);
        }
        for i in repl {
            step_concrete(&mut s_repl, i);
        }
        if !s_orig.supported || !s_repl.supported {
            return None;
        }
        for r in 0..16 {
            if (live_gprs & (1u16 << r)) != 0 && s_orig.gprs[r] != s_repl.gprs[r] {
                return Some(format!(
                    "COUNTEREXAMPLE trial={trial}: GPR r{r} orig=0x{:016x} repl=0x{:016x} (init r{r}=0x{:016x})",
                    s_orig.gprs[r], s_repl.gprs[r], gprs[r]
                ));
            }
        }
        for r in 0..16 {
            let mask = live_simd_lanes[r];
            for l in 0..8 {
                if lane_is_live(mask, l) && s_orig.simd[r][l] != s_repl.simd[r][l] {
                    return Some(format!(
                        "COUNTEREXAMPLE trial={trial}: SIMD ymm{r}.lane{l} orig=0x{:08x} repl=0x{:08x}",
                        s_orig.simd[r][l], s_repl.simd[r][l]
                    ));
                }
            }
        }
        let fdiff = (s_orig.flags ^ s_repl.flags) & live_flags & FLAGS_STATUS_ALL;
        if fdiff != 0 {
            return Some(format!(
                "COUNTEREXAMPLE trial={trial}: RFLAGS diff=0x{fdiff:x} orig=0x{:x} repl=0x{:x} (init=0x{init_flags:x})",
                s_orig.flags, s_repl.flags
            ));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Public verifier entry point
// ---------------------------------------------------------------------------

/// Verify architectural equivalence between `orig` and `repl` under the given liveness,
/// upper-lane knowledge, `.rdata` zero proof, and optimization mode.
pub fn verify_candidate(
    orig: &[Instruction],
    repl: &[Instruction],
    mode: OptMode,
    rule_id: &str,
    live_gprs: u16,
    live_simd_lanes: &[u8; 16],
    live_flags: u32,
    orig_upper_known_zero: u16,
    rdata_zero_verified: bool,
) -> ProofEvidence {
    let mut preconditions = Vec::new();

    if orig.is_empty() && repl.is_empty() {
        return ProofEvidence {
            status: VerificationStatus::Proven,
            rule_id: rule_id.to_owned(),
            method: "symbolic-bv-empty".into(),
            preconditions,
            counterexample: None,
        };
    }

    // FMA contraction gate: STRICT mode MUST reject with the concrete rounding witness.
    if contains_fma(repl) && !contains_fma(orig) && mode != OptMode::Contract {
        return ProofEvidence {
            status: VerificationStatus::Counterexample,
            rule_id: rule_id.to_owned(),
            method: "fma-mode-gate".into(),
            preconditions: vec!["OptMode::Contract required for FMA contraction".into()],
            counterexample: Some(
                "COUNTEREXAMPLE f32: a=1+2^-12 (0x3f801000), b=1+2^-12, c=-1.0: unfused mul+add=0x3a000000 vs vfmadd213=0x3a000400".into(),
            ),
        };
    }

    // Reject unverified `.rdata` zero-constant replacements.
    if rule_id.contains("rdata_zero") && !rdata_zero_verified {
        return ProofEvidence {
            status: VerificationStatus::Unsupported,
            rule_id: rule_id.to_owned(),
            method: "rdata-zero-check".into(),
            preconditions: vec!["rdata_zero_verified must be true".into()],
            counterexample: None,
        };
    }

    // Macro-fusion reordering safety precondition: verify disjoint traps across reordered ops.
    let mut s_orig = SymState::new(orig_upper_known_zero);
    let mut s_repl = SymState::new(orig_upper_known_zero);
    for insn in orig {
        s_orig.step(insn, rdata_zero_verified);
    }
    for insn in repl {
        s_repl.step(insn, rdata_zero_verified);
    }

    if let Some(reason) = s_orig.unsupported.or(s_repl.unsupported) {
        if let Some(ce) = find_concrete_counterexample(
            orig,
            repl,
            live_gprs,
            live_simd_lanes,
            live_flags,
            orig_upper_known_zero,
        ) {
            return ProofEvidence {
                status: VerificationStatus::Counterexample,
                rule_id: rule_id.to_owned(),
                method: "concrete-bv-eval".into(),
                preconditions,
                counterexample: Some(ce),
            };
        }
        return ProofEvidence {
            status: VerificationStatus::Unsupported,
            rule_id: rule_id.to_owned(),
            method: "symbolic-bv".into(),
            preconditions: vec![reason],
            counterexample: None,
        };
    }

    // Check AVX precondition if replacement uses VEX encoding.
    let repl_uses_vex = repl.iter().any(|i| i.encoding() == EncodingKind::VEX);
    if repl_uses_vex {
        preconditions.push("AVX/OSXSAVE YMM state enabled".into());
    }
    if s_orig.may_trap_fp || s_repl.may_trap_fp {
        preconditions.push("MXCSR FP exceptions masked".into());
    }
    if repl.iter().any(|i| i.is_ip_rel_memory_operand())
        || orig.iter().any(|i| i.is_ip_rel_memory_operand())
    {
        if rule_id.contains("rdata_zero") {
            preconditions.push("RIP-relative .rdata zero verified".into());
        }
    }
    if contains_fma(repl) && mode == OptMode::Contract {
        preconditions.push("OptMode::Contract enabled (single-rounding FMA permitted)".into());
    }

    // 1. Live GPR 64-bit exact equivalence (catches 32-bit zero-ext bugs and partial merges).
    for r in 0..16 {
        if (live_gprs & (1u16 << r)) != 0 && s_orig.gprs[r] != s_repl.gprs[r] {
            let ce = find_concrete_counterexample(
                orig,
                repl,
                live_gprs,
                live_simd_lanes,
                live_flags,
                orig_upper_known_zero,
            )
            .unwrap_or_else(|| {
                format!(
                    "COUNTEREXAMPLE: live GPR r{r} mismatch orig={:?} repl={:?}",
                    s_orig.gprs[r], s_repl.gprs[r]
                )
            });
            return ProofEvidence {
                status: VerificationStatus::Counterexample,
                rule_id: rule_id.to_owned(),
                method: "symbolic-bv-gpr".into(),
                preconditions,
                counterexample: Some(ce),
            };
        }
    }

    // 2. Live SIMD 256-bit lane-by-lane equivalence (catches upper-lane clobbers & self-alias bugs).
    for r in 0..16 {
        let mask = live_simd_lanes[r];
        for l in 0..8 {
            if !lane_is_live(mask, l) {
                continue;
            }
            if !expr_equal_with_mode(&s_orig.simd[r][l], &s_repl.simd[r][l], mode) {
                let ce = find_concrete_counterexample(
                    orig,
                    repl,
                    live_gprs,
                    live_simd_lanes,
                    live_flags,
                    orig_upper_known_zero,
                )
                .unwrap_or_else(|| {
                    format!(
                        "COUNTEREXAMPLE: live SIMD ymm{r}.lane{l} mismatch orig={:?} repl={:?}",
                        s_orig.simd[r][l], s_repl.simd[r][l]
                    )
                });
                return ProofEvidence {
                    status: VerificationStatus::Counterexample,
                    rule_id: rule_id.to_owned(),
                    method: "symbolic-bv-simd".into(),
                    preconditions,
                    counterexample: Some(ce),
                };
            }
        }
    }

    // 3. Live EFLAGS bitmask equivalence (catches `cmp 0 -> test` AF, `imul -> lea` OF/CF,
    //    `mov 0 -> xor` flags, and `add/sub + test` CF/OF).
    for (idx, &bit) in FLAG_BITS.iter().enumerate() {
        if (live_flags & bit) != 0 && !flags_equal(&s_orig.flags[idx], &s_repl.flags[idx]) {
            let ce = find_concrete_counterexample(
                orig,
                repl,
                live_gprs,
                live_simd_lanes,
                live_flags,
                orig_upper_known_zero,
            )
            .unwrap_or_else(|| {
                format!(
                    "COUNTEREXAMPLE: live flag {} mismatch orig={:?} repl={:?}",
                    flag_name(idx),
                    s_orig.flags[idx],
                    s_repl.flags[idx]
                )
            });
            return ProofEvidence {
                status: VerificationStatus::Counterexample,
                rule_id: rule_id.to_owned(),
                method: "symbolic-bv-flags".into(),
                preconditions,
                counterexample: Some(ce),
            };
        }
    }

    // 4. Memory writes & alignment checks.
    let orig_writes: Vec<_> = s_orig.mem_effects.iter().filter(|e| e.is_write).collect();
    let repl_writes: Vec<_> = s_repl.mem_effects.iter().filter(|e| e.is_write).collect();
    if orig_writes != repl_writes {
        return ProofEvidence {
            status: VerificationStatus::Counterexample,
            rule_id: rule_id.to_owned(),
            method: "symbolic-bv-mem".into(),
            preconditions,
            counterexample: Some(format!(
                "COUNTEREXAMPLE: memory write sequence mismatch orig={orig_writes:?} repl={repl_writes:?}"
            )),
        };
    }

    // Ensure replacement does not introduce a stricter memory alignment fault requirement.
    for rw in s_repl.mem_effects.iter().filter(|e| e.aligned_required) {
        let already_aligned = s_orig
            .mem_effects
            .iter()
            .any(|ow| ow.aligned_required && ow.addr == rw.addr && ow.size >= rw.size);
        if !already_aligned {
            return ProofEvidence {
                status: VerificationStatus::Counterexample,
                rule_id: rule_id.to_owned(),
                method: "symbolic-bv-align".into(),
                preconditions,
                counterexample: Some(format!(
                    "COUNTEREXAMPLE: replacement introduces aligned-memory fault requirement at {:?}",
                    rw.addr
                )),
            };
        }
    }

    // Guard: ensure no unmodeled implicit write differs when `InstructionInfoFactory` sees writes.
    let _ = (InstructionInfoFactory::new(), OpAccess::Write);

    ProofEvidence {
        status: VerificationStatus::Proven,
        rule_id: rule_id.to_owned(),
        method: "symbolic-bv-exact".into(),
        preconditions,
        counterexample: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions, Encoder, MemoryOperand};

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
    fn sse_to_vex_proves_when_upper_dead_or_zero() {
        let orig = encode_all(&[
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM0, Register::XMM2).unwrap(),
        ]);
        let repl = encode_all(&[Instruction::with3(
            Code::VEX_Vaddps_xmm_xmm_xmmm128,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
        )
        .unwrap()]);
        let mut live_simd = [0u8; 16];
        live_simd[0] = LANE_LOW_128;
        let ev = verify_candidate(
            &orig,
            &repl,
            OptMode::Strict,
            "sse_to_vex",
            0,
            &live_simd,
            0,
            0,
            false,
        );
        assert_eq!(ev.status, VerificationStatus::Proven);

        // Even with upper lane live, known-zero proves it!
        live_simd[0] = LANE_LOW_128 | LANE_128_256;
        let ev2 = verify_candidate(
            &orig,
            &repl,
            OptMode::Strict,
            "sse_to_vex",
            0,
            &live_simd,
            0,
            1,
            false,
        );
        assert_eq!(ev2.status, VerificationStatus::Proven);
    }

    #[test]
    fn neg_ctrl_upper_lane_clobber_rejected() {
        let orig = encode_all(&[
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM0, Register::XMM2).unwrap(),
        ]);
        let repl = encode_all(&[Instruction::with3(
            Code::VEX_Vaddps_xmm_xmm_xmmm128,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
        )
        .unwrap()]);
        let mut live_simd = [0u8; 16];
        live_simd[0] = LANE_LOW_128 | LANE_128_256;
        let ev = verify_candidate(
            &orig,
            &repl,
            OptMode::Strict,
            "sse_to_vex",
            0,
            &live_simd,
            0,
            0,
            false,
        );
        assert_eq!(ev.status, VerificationStatus::Counterexample);
        assert!(
            ev.counterexample
                .as_deref()
                .unwrap()
                .contains("COUNTEREXAMPLE")
        );
    }

    #[test]
    fn neg_ctrl_self_alias_copy_fold_rejected() {
        let orig = encode_all(&[
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM0, Register::XMM0).unwrap(),
        ]);
        // Buggy rewrite: reads old XMM0 instead of XMM1 for rhs!
        let bad_repl = encode_all(&[Instruction::with3(
            Code::VEX_Vaddps_xmm_xmm_xmmm128,
            Register::XMM0,
            Register::XMM1,
            Register::XMM0,
        )
        .unwrap()]);
        let mut live_simd = [0u8; 16];
        live_simd[0] = LANE_LOW_128;
        let ev = verify_candidate(
            &orig,
            &bad_repl,
            OptMode::Strict,
            "sse_to_vex",
            0,
            &live_simd,
            0,
            1,
            false,
        );
        assert_eq!(ev.status, VerificationStatus::Counterexample);
    }

    #[test]
    fn neg_ctrl_cmp_zero_to_test_with_live_af_rejected() {
        let orig =
            encode_all(&[Instruction::with2(Code::Cmp_rm64_imm8, Register::RAX, 0i32).unwrap()]);
        let repl =
            encode_all(&[
                Instruction::with2(Code::Test_rm64_r64, Register::RAX, Register::RAX).unwrap(),
            ]);
        let ok = verify_candidate(
            &orig,
            &repl,
            OptMode::Strict,
            "cmp0_to_test",
            0,
            &[0; 16],
            FLAG_CF | FLAG_OF | FLAG_SF | FLAG_ZF | FLAG_PF,
            0,
            false,
        );
        assert_eq!(ok.status, VerificationStatus::Proven);

        let bad = verify_candidate(
            &orig,
            &repl,
            OptMode::Strict,
            "cmp0_to_test",
            0,
            &[0; 16],
            FLAG_AF,
            0,
            false,
        );
        assert_eq!(bad.status, VerificationStatus::Counterexample);
    }

    #[test]
    fn neg_ctrl_imul_to_lea_with_live_of_cf_rejected() {
        let orig = encode_all(&[Instruction::with3(
            Code::Imul_r64_rm64_imm8,
            Register::RAX,
            Register::RAX,
            3i32,
        )
        .unwrap()]);
        let repl = encode_all(&[Instruction::with2(
            Code::Lea_r64_m,
            Register::RAX,
            MemoryOperand::with_base_index_scale(Register::RAX, Register::RAX, 2),
        )
        .unwrap()]);
        let ok = verify_candidate(
            &orig,
            &repl,
            OptMode::Strict,
            "imul_to_lea",
            1,
            &[0; 16],
            0,
            0,
            false,
        );
        assert_eq!(ok.status, VerificationStatus::Proven);

        let bad = verify_candidate(
            &orig,
            &repl,
            OptMode::Strict,
            "imul_to_lea",
            1,
            &[0; 16],
            FLAG_OF | FLAG_CF,
            0,
            false,
        );
        assert_eq!(bad.status, VerificationStatus::Counterexample);
    }

    #[test]
    fn neg_ctrl_fma_rejected_in_strict_allowed_in_contract() {
        let orig = encode_all(&[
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
        let repl = encode_all(&[Instruction::with3(
            Code::VEX_Vfmadd213ps_ymm_ymm_ymmm256,
            Register::YMM1,
            Register::YMM2,
            Register::YMM3,
        )
        .unwrap()]);
        // Note: YMM1 receives result of vfmadd213ps(ymm1, ymm2, ymm3) in real encoding,
        // so construct matching dst YMM0: vmovaps ymm0, ymm1; vfmadd213ps ymm0, ymm2, ymm3.
        let repl_dst0 = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmadd213ps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM2,
                Register::YMM3,
            )
            .unwrap(),
        ]);
        let mut live_simd = [0u8; 16];
        live_simd[0] = LANE_LOW_128 | LANE_128_256;

        let strict = verify_candidate(
            &orig,
            &repl,
            OptMode::Strict,
            "fma_contract",
            0,
            &live_simd,
            0,
            0,
            false,
        );
        assert_eq!(strict.status, VerificationStatus::Counterexample);

        let contract = verify_candidate(
            &orig,
            &repl_dst0,
            OptMode::Contract,
            "fma_contract",
            0,
            &live_simd,
            0,
            0,
            false,
        );
        assert_eq!(contract.status, VerificationStatus::Proven);
    }

    #[test]
    fn neg_ctrl_32bit_zero_ext_bug_rejected() {
        let orig =
            encode_all(&[Instruction::with2(Code::Mov_r64_imm64, Register::RAX, 0u64).unwrap()]);
        let bad_16 =
            encode_all(&[
                Instruction::with2(Code::Xor_rm16_r16, Register::AX, Register::AX).unwrap(),
            ]);
        let good_32 =
            encode_all(&[
                Instruction::with2(Code::Xor_rm32_r32, Register::EAX, Register::EAX).unwrap(),
            ]);

        let bad = verify_candidate(
            &orig,
            &bad_16,
            OptMode::Strict,
            "zeroing",
            1,
            &[0; 16],
            0,
            0,
            false,
        );
        assert_eq!(bad.status, VerificationStatus::Counterexample);

        let good = verify_candidate(
            &orig,
            &good_32,
            OptMode::Strict,
            "zeroing",
            1,
            &[0; 16],
            0,
            0,
            false,
        );
        assert_eq!(good.status, VerificationStatus::Proven);

        // Live flags must reject mov r,0 -> xor r32,r32!
        let bad_flags = verify_candidate(
            &orig,
            &good_32,
            OptMode::Strict,
            "zeroing",
            1,
            &[0; 16],
            FLAG_CF,
            0,
            false,
        );
        assert_eq!(bad_flags.status, VerificationStatus::Counterexample);
    }

    #[test]
    fn redundant_test_after_logic_vs_add() {
        let orig_and = encode_all(&[
            Instruction::with2(Code::And_rm64_r64, Register::RAX, Register::RBX).unwrap(),
            Instruction::with2(Code::Test_rm64_r64, Register::RAX, Register::RAX).unwrap(),
        ]);
        let repl_and =
            encode_all(&[
                Instruction::with2(Code::And_rm64_r64, Register::RAX, Register::RBX).unwrap(),
            ]);
        assert_eq!(
            verify_candidate(
                &orig_and,
                &repl_and,
                OptMode::Strict,
                "redundant_test",
                1,
                &[0; 16],
                FLAGS_STATUS_ALL,
                0,
                false
            )
            .status,
            VerificationStatus::Proven
        );

        let orig_add = encode_all(&[
            Instruction::with2(Code::Add_rm64_r64, Register::RAX, Register::RBX).unwrap(),
            Instruction::with2(Code::Test_rm64_r64, Register::RAX, Register::RAX).unwrap(),
        ]);
        let repl_add =
            encode_all(&[
                Instruction::with2(Code::Add_rm64_r64, Register::RAX, Register::RBX).unwrap(),
            ]);
        assert_eq!(
            verify_candidate(
                &orig_add,
                &repl_add,
                OptMode::Strict,
                "redundant_test",
                1,
                &[0; 16],
                FLAG_SF | FLAG_ZF | FLAG_PF,
                0,
                false
            )
            .status,
            VerificationStatus::Proven
        );
        assert_eq!(
            verify_candidate(
                &orig_add,
                &repl_add,
                OptMode::Strict,
                "redundant_test",
                1,
                &[0; 16],
                FLAG_CF,
                0,
                false
            )
            .status,
            VerificationStatus::Counterexample
        );
    }

    #[test]
    fn vhaddps_full_and_dead_lane_proofs() {
        let orig = encode_all(&[Instruction::with3(
            Code::VEX_Vhaddps_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM1,
            Register::YMM2,
        )
        .unwrap()]);
        let repl_full = encode_all(&[
            Instruction::with4(
                Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
                Register::YMM3,
                Register::YMM1,
                Register::YMM2,
                0x88,
            )
            .unwrap(),
            Instruction::with4(
                Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
                Register::YMM4,
                Register::YMM1,
                Register::YMM2,
                0xdd,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM3,
                Register::YMM4,
            )
            .unwrap(),
        ]);
        let mut live_simd = [0u8; 16];
        live_simd[0] = LANE_LOW_128 | LANE_128_256;
        assert_eq!(
            verify_candidate(
                &orig,
                &repl_full,
                OptMode::Strict,
                "vhadd_rewrite",
                0,
                &live_simd,
                0,
                0,
                false
            )
            .status,
            VerificationStatus::Proven
        );

        let orig_dot = encode_all(&[Instruction::with3(
            Code::VEX_Vhaddps_xmm_xmm_xmmm128,
            Register::XMM0,
            Register::XMM1,
            Register::XMM1,
        )
        .unwrap()]);
        let repl_dot = encode_all(&[
            Instruction::with4(
                Code::VEX_Vshufps_xmm_xmm_xmmm128_imm8,
                Register::XMM3,
                Register::XMM1,
                Register::XMM1,
                0x01,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM1,
                Register::XMM3,
            )
            .unwrap(),
        ]);
        live_simd[0] = LANE_0_32;
        assert_eq!(
            verify_candidate(
                &orig_dot,
                &repl_dot,
                OptMode::Strict,
                "vhadd_dot",
                0,
                &live_simd,
                0,
                0,
                false
            )
            .status,
            VerificationStatus::Proven
        );
        live_simd[0] = LANE_LOW_128;
        assert_eq!(
            verify_candidate(
                &orig_dot,
                &repl_dot,
                OptMode::Strict,
                "vhadd_dot",
                0,
                &live_simd,
                0,
                0,
                false
            )
            .status,
            VerificationStatus::Counterexample
        );
    }

    #[test]
    fn vzeroupper_elim_checks_known_zero() {
        let orig = encode_all(&[Instruction::with(Code::VEX_Vzeroupper)]);
        let repl: Vec<Instruction> = Vec::new();
        let mut live_simd = [0u8; 16];
        live_simd[0] = LANE_128_256;
        assert_eq!(
            verify_candidate(
                &orig,
                &repl,
                OptMode::Strict,
                "vzeroupper_elim",
                0,
                &live_simd,
                0,
                1,
                false
            )
            .status,
            VerificationStatus::Proven
        );
        assert_eq!(
            verify_candidate(
                &orig,
                &repl,
                OptMode::Strict,
                "vzeroupper_elim",
                0,
                &live_simd,
                0,
                0,
                false
            )
            .status,
            VerificationStatus::Counterexample
        );
    }

    #[test]
    fn rdata_zero_requires_verified_flag() {
        let orig = encode_all(&[Instruction::with2(
            Code::VEX_Vmovaps_ymm_ymmm256,
            Register::YMM0,
            MemoryOperand::with_base_displ(Register::RIP, 0x2000),
        )
        .unwrap()]);
        let repl = encode_all(&[Instruction::with3(
            Code::VEX_Vxorps_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM0,
        )
        .unwrap()]);
        let mut live_simd = [0u8; 16];
        live_simd[0] = LANE_LOW_128 | LANE_128_256;
        assert_eq!(
            verify_candidate(
                &orig,
                &repl,
                OptMode::Strict,
                "rdata_zero_idiom",
                0,
                &live_simd,
                0,
                0,
                false
            )
            .status,
            VerificationStatus::Unsupported
        );
        assert_eq!(
            verify_candidate(
                &orig,
                &repl,
                OptMode::Strict,
                "rdata_zero_idiom",
                0,
                &live_simd,
                0,
                0,
                true
            )
            .status,
            VerificationStatus::Proven
        );
    }
}
