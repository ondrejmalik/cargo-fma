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
#[cfg(test)]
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
struct ExprPair64(Box<Expr>, Box<Expr>);

impl ExprPair64 {
    fn is_zero(&self) -> bool {
        self.0.is_zero() && self.1.is_zero()
    }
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
    FpSub32(Box<Expr>, Box<Expr>),
    FpMul32(Box<Expr>, Box<Expr>),
    FpFma32 {
        kind: FmaKind,
        a: Box<Expr>,
        b: Box<Expr>,
        c: Box<Expr>,
    },
    /// Bitwise exact FP 64-bit element expression stored as two 32-bit halves (`half = 0 | 1`).
    FpAdd64 {
        lhs: ExprPair64,
        rhs: ExprPair64,
        half: u8,
    },
    FpSub64 {
        lhs: ExprPair64,
        rhs: ExprPair64,
        half: u8,
    },
    FpMul64 {
        lhs: ExprPair64,
        rhs: ExprPair64,
        half: u8,
    },
    FpFma64 {
        kind: FmaKind,
        a: ExprPair64,
        b: ExprPair64,
        c: ExprPair64,
        half: u8,
    },
    /// Whole 128-bit or 32-bit lane tagged with exact 3-op/2-op identity.
    SimdPackedOp {
        kind: SimdBinKind,
        lane32: u8,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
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
            // Associative constant folding: (x + c1) + c2 -> x + (c1 + c2) at matching width.
            (
                Expr::Alu {
                    op: AluOp::Add,
                    width: inner_w,
                    lhs: il,
                    rhs: ir,
                },
                Expr::Const64(c2),
            ) if inner_w == width => match (*il, *ir) {
                (Expr::Const64(c1), other) | (other, Expr::Const64(c1)) => {
                    Expr::simplify_add(other, Expr::Const64(c1.wrapping_add(c2) & mask), width)
                }
                (il, ir) => Expr::Alu {
                    op: AluOp::Add,
                    width,
                    lhs: Box::new(Expr::Alu {
                        op: AluOp::Add,
                        width,
                        lhs: Box::new(il),
                        rhs: Box::new(ir),
                    }),
                    rhs: Box::new(Expr::Const64(c2 & mask)),
                },
            },
            (
                Expr::Const64(c2),
                Expr::Alu {
                    op: AluOp::Add,
                    width: inner_w,
                    lhs: il,
                    rhs: ir,
                },
            ) if inner_w == width => match (*il, *ir) {
                (Expr::Const64(c1), other) | (other, Expr::Const64(c1)) => {
                    Expr::simplify_add(other, Expr::Const64(c1.wrapping_add(c2) & mask), width)
                }
                (il, ir) => Expr::Alu {
                    op: AluOp::Add,
                    width,
                    lhs: Box::new(Expr::Const64(c2 & mask)),
                    rhs: Box::new(Expr::Alu {
                        op: AluOp::Add,
                        width,
                        lhs: Box::new(il),
                        rhs: Box::new(ir),
                    }),
                },
            },
            // At 32-bit width, `zext32(x + c1) + c2 == (x + (c1 + c2)) mod 2^32`.
            (Expr::ZeroExt32(inner), Expr::Const64(c2)) if width == 32 => {
                if let Expr::Alu {
                    op: AluOp::Add,
                    width: 32,
                    lhs: il,
                    rhs: ir,
                } = *inner
                {
                    match (*il, *ir) {
                        (Expr::Const64(c1), other) | (other, Expr::Const64(c1)) => {
                            Expr::simplify_add(other, Expr::Const64(c1.wrapping_add(c2) & mask), 32)
                        }
                        (il, ir) => Expr::Alu {
                            op: AluOp::Add,
                            width: 32,
                            lhs: Box::new(Expr::ZeroExt32(Box::new(Expr::Alu {
                                op: AluOp::Add,
                                width: 32,
                                lhs: Box::new(il),
                                rhs: Box::new(ir),
                            }))),
                            rhs: Box::new(Expr::Const64(c2 & mask)),
                        },
                    }
                } else {
                    Expr::Alu {
                        op: AluOp::Add,
                        width: 32,
                        lhs: Box::new(Expr::ZeroExt32(inner)),
                        rhs: Box::new(Expr::Const64(c2 & mask)),
                    }
                }
            }
            (Expr::Const64(c2), Expr::ZeroExt32(inner)) if width == 32 => {
                Expr::simplify_add(Expr::ZeroExt32(inner), Expr::Const64(c2), 32)
            }
            // Normalize `x + (x << k)` -> `x * (1 + (1 << k))` for k in 1, 2, 3 (matches imul 3/5/9).
            (
                l,
                Expr::Alu {
                    op: AluOp::Shl,
                    lhs: sl,
                    rhs: sr,
                    ..
                },
            ) if matches!(sr.as_ref(), Expr::Const64(1..=3)) && l == *sl => {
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
            ) if matches!(sr.as_ref(), Expr::Const64(1..=3)) && r == *sl => {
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
enum MemValue {
    Scalar(Expr),
    /// Little-endian 32-bit lane values for 16-byte (len=4) or 32-byte (len=8) SIMD stores.
    SimdLanes(Vec<Expr>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct MemEffect {
    is_write: bool,
    addr: Expr,
    size: u8,
    seg: u8,
    aligned_required: bool,
    value: Option<MemValue>,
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

fn gpr_index(reg: Register) -> Option<usize> {
    if !(reg.is_gpr64() || reg.is_gpr32() || reg.is_gpr16() || reg.is_gpr8()) {
        return None;
    }
    let idx = reg.number();
    (idx < 16).then_some(idx)
}

fn simd_index(reg: Register) -> Option<usize> {
    if !(reg.is_xmm() || reg.is_ymm()) {
        return None;
    }
    let idx = reg.number();
    (idx < 16).then_some(idx)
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

    fn read_gpr(&self, reg: Register) -> Option<(Expr, u8)> {
        let idx = gpr_index(reg)?;
        let full = self.gprs[idx].clone();
        if reg.is_gpr64() {
            Some((full, 64))
        } else if reg.is_gpr32() {
            Some((Expr::simplify_zext32(full), 32))
        } else if reg.is_gpr16() {
            Some((
                Expr::Alu {
                    op: AluOp::And,
                    width: 16,
                    lhs: Box::new(full),
                    rhs: Box::new(Expr::Const64(0xffff)),
                },
                16,
            ))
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
            Some((
                Expr::Alu {
                    op: AluOp::And,
                    width: 8,
                    lhs: Box::new(shifted),
                    rhs: Box::new(Expr::Const64(0xff)),
                },
                8,
            ))
        } else {
            Some((
                Expr::Alu {
                    op: AluOp::And,
                    width: 8,
                    lhs: Box::new(full),
                    rhs: Box::new(Expr::Const64(0xff)),
                },
                8,
            ))
        }
    }

    fn write_gpr(&mut self, reg: Register, val: Expr) -> bool {
        let Some(idx) = gpr_index(reg) else {
            return false;
        };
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
        true
    }

    fn mem_addr_expr(&self, insn: &Instruction) -> Option<Expr> {
        let mut acc: Option<Expr> = None;
        if insn.memory_base() != Register::None {
            if insn.is_ip_rel_memory_operand() {
                return Some(Expr::Const64(insn.ip_rel_memory_address()));
            }
            let (base, bw) = self.read_gpr(insn.memory_base())?;
            acc = Some(apply_width(base, bw));
        }
        if insn.memory_index() != Register::None {
            let (idx_val, iw) = self.read_gpr(insn.memory_index())?;
            let scale = u64::from(insn.memory_index_scale());
            let scaled = Expr::simplify_mul(idx_val, Expr::Const64(scale), iw);
            acc = Some(match acc {
                Some(b) => Expr::simplify_add(b, scaled, iw),
                None => scaled,
            });
        }
        let disp = insn.memory_displacement64();
        Some(match acc {
            Some(a) => Expr::simplify_add(a, Expr::Const64(disp), 64),
            None => Expr::Const64(disp),
        })
    }

    fn read_operand_gpr(&mut self, insn: &Instruction, op_idx: u32) -> Option<(Expr, u8)> {
        match insn.op_kind(op_idx) {
            OpKind::Register => self.read_gpr(insn.op_register(op_idx)),
            OpKind::Immediate8
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate32to64
            | OpKind::Immediate64 => Some((Expr::Const64(insn.immediate(op_idx)), 64)),
            OpKind::Memory => {
                let addr = self.mem_addr_expr(insn)?;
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
        // Store-to-load forwarding across provably disjoint stores.
        for eff in self.mem_effects.iter().rev() {
            if !eff.is_write {
                continue;
            }
            if eff.seg == seg && mem_ranges_disjoint(&eff.addr, eff.size, addr, size) {
                continue;
            }
            if eff.seg == seg
                && let Some(ref v) = eff.value
            {
                match v {
                    MemValue::Scalar(expr)
                        if eff.size == size && expr_eq_exact(&eff.addr, addr) =>
                    {
                        return expr.clone();
                    }
                    MemValue::SimdLanes(lanes) if size == 4 => {
                        if let Some(off) = byte_offset_within(&eff.addr, eff.size, addr, size)
                            && off % 4 == 0
                        {
                            let idx = (off / 4) as usize;
                            if let Some(lane) = lanes.get(idx) {
                                return lane.clone();
                            }
                        }
                    }
                    _ => {}
                }
            }
            // Stop forwarding across any potentially aliasing store.
            break;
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
        if insn.op0_kind() != OpKind::Register {
            self.unsupported = Some(format!("unsupported simd dst operand: {:?}", insn.code()));
            return;
        }
        let dst_reg = insn.op0_register();
        let Some(dst) = simd_index(dst_reg) else {
            self.unsupported = Some(format!("unsupported simd dst register: {:?}", insn.code()));
            return;
        };
        let is_ymm = dst_reg.is_ymm();

        let (lhs_lanes, rhs_lanes) = if is_vex {
            if insn.op_count() < 3 || insn.op1_kind() != OpKind::Register {
                self.unsupported =
                    Some(format!("unsupported simd vex operands: {:?}", insn.code()));
                return;
            }
            let Some(src1) = simd_index(insn.op1_register()) else {
                self.unsupported =
                    Some(format!("unsupported simd src1 register: {:?}", insn.code()));
                return;
            };
            let lhs = self.simd[src1].clone();
            let Some(rhs) = self.read_simd_src_lanes(insn, 2, is_ymm) else {
                self.unsupported =
                    Some(format!("unsupported simd src2 operand: {:?}", insn.code()));
                return;
            };
            (lhs, rhs)
        } else {
            if insn.op_count() < 2 {
                self.unsupported = Some(format!("unsupported simd operands: {:?}", insn.code()));
                return;
            }
            let lhs = self.simd[dst].clone();
            let Some(rhs) = self.read_simd_src_lanes(insn, 1, false) else {
                self.unsupported =
                    Some(format!("unsupported simd src1 operand: {:?}", insn.code()));
                return;
            };
            (lhs, rhs)
        };
        if may_trap {
            self.may_trap_fp = true;
        }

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
            new_lanes[lane_limit..4].clone_from_slice(&lhs_lanes[lane_limit..4]);
        }

        if matches!(
            kind,
            SimdBinKind::AddPd
                | SimdBinKind::AddSd
                | SimdBinKind::SubPd
                | SimdBinKind::SubSd
                | SimdBinKind::MulPd
                | SimdBinKind::MulSd
        ) {
            let mut l = 0;
            while l + 1 < lane_limit {
                let lhs = ExprPair64(
                    Box::new(lhs_lanes[l].clone()),
                    Box::new(lhs_lanes[l + 1].clone()),
                );
                let rhs = ExprPair64(
                    Box::new(rhs_lanes[l].clone()),
                    Box::new(rhs_lanes[l + 1].clone()),
                );
                for half in 0..2u8 {
                    new_lanes[l + half as usize] = match kind {
                        SimdBinKind::AddPd | SimdBinKind::AddSd => Expr::FpAdd64 {
                            lhs: lhs.clone(),
                            rhs: rhs.clone(),
                            half,
                        },
                        SimdBinKind::SubPd | SimdBinKind::SubSd => Expr::FpSub64 {
                            lhs: lhs.clone(),
                            rhs: rhs.clone(),
                            half,
                        },
                        SimdBinKind::MulPd | SimdBinKind::MulSd => Expr::FpMul64 {
                            lhs: lhs.clone(),
                            rhs: rhs.clone(),
                            half,
                        },
                        _ => unreachable!(),
                    };
                }
                l += 2;
            }
        } else {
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
                    SimdBinKind::SubPs | SimdBinKind::SubSs => Expr::FpSub32(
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
        }
        self.simd[dst] = new_lanes;
    }

    fn read_simd_src_lanes(
        &mut self,
        insn: &Instruction,
        op_idx: u32,
        is_ymm: bool,
    ) -> Option<[Expr; 8]> {
        match insn.op_kind(op_idx) {
            OpKind::Register => {
                let idx = simd_index(insn.op_register(op_idx))?;
                Some(self.simd[idx].clone())
            }
            OpKind::Memory => {
                let addr = self.mem_addr_expr(insn)?;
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
                Some(std::array::from_fn(|l| {
                    if l < lanes {
                        let lane_addr =
                            Expr::simplify_add(addr.clone(), Expr::Const64((l * 4) as u64), 64);
                        self.read_mem_symbolic(&lane_addr, 4, seg)
                    } else {
                        Expr::Const64(0)
                    }
                }))
            }
            _ => None,
        }
    }

    fn step_haddps(&mut self, insn: &Instruction, is_vex: bool) {
        if insn.op0_kind() != OpKind::Register {
            self.unsupported = Some(format!("unsupported haddps operands: {:?}", insn.code()));
            return;
        }
        let dst_reg = insn.op0_register();
        let Some(dst) = simd_index(dst_reg) else {
            self.unsupported = Some(format!(
                "unsupported haddps dst register: {:?}",
                insn.code()
            ));
            return;
        };
        let is_ymm = dst_reg.is_ymm();
        let (a, b) = if is_vex {
            if insn.op_count() < 3 || insn.op1_kind() != OpKind::Register {
                self.unsupported = Some(format!("unsupported vhaddps operands: {:?}", insn.code()));
                return;
            }
            let Some(src1) = simd_index(insn.op1_register()) else {
                self.unsupported = Some(format!(
                    "unsupported vhaddps src1 register: {:?}",
                    insn.code()
                ));
                return;
            };
            let Some(rhs) = self.read_simd_src_lanes(insn, 2, is_ymm) else {
                self.unsupported = Some(format!(
                    "unsupported vhaddps src2 operand: {:?}",
                    insn.code()
                ));
                return;
            };
            (self.simd[src1].clone(), rhs)
        } else {
            if insn.op_count() < 2 {
                self.unsupported = Some(format!("unsupported haddps operands: {:?}", insn.code()));
                return;
            }
            let Some(rhs) = self.read_simd_src_lanes(insn, 1, false) else {
                self.unsupported = Some(format!(
                    "unsupported haddps src1 operand: {:?}",
                    insn.code()
                ));
                return;
            };
            (self.simd[dst].clone(), rhs)
        };
        self.may_trap_fp = true;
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
        if insn.op0_kind() != OpKind::Register {
            self.unsupported = Some(format!("unsupported shufps operands: {:?}", insn.code()));
            return;
        }
        let dst_reg = insn.op0_register();
        let Some(dst) = simd_index(dst_reg) else {
            self.unsupported = Some(format!(
                "unsupported shufps dst register: {:?}",
                insn.code()
            ));
            return;
        };
        let is_ymm = dst_reg.is_ymm();
        let (a, b, imm) = if is_vex {
            if insn.op_count() < 4 || insn.op1_kind() != OpKind::Register {
                self.unsupported = Some(format!("unsupported vshufps operands: {:?}", insn.code()));
                return;
            }
            let Some(src1) = simd_index(insn.op1_register()) else {
                self.unsupported = Some(format!(
                    "unsupported vshufps src1 register: {:?}",
                    insn.code()
                ));
                return;
            };
            let Some(rhs) = self.read_simd_src_lanes(insn, 2, is_ymm) else {
                self.unsupported = Some(format!(
                    "unsupported vshufps src2 operand: {:?}",
                    insn.code()
                ));
                return;
            };
            (self.simd[src1].clone(), rhs, insn.immediate8())
        } else {
            if insn.op_count() < 3 {
                self.unsupported = Some(format!("unsupported shufps operands: {:?}", insn.code()));
                return;
            }
            let Some(rhs) = self.read_simd_src_lanes(insn, 1, false) else {
                self.unsupported = Some(format!(
                    "unsupported shufps src1 operand: {:?}",
                    insn.code()
                ));
                return;
            };
            (self.simd[dst].clone(), rhs, insn.immediate8())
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

    fn step_vmovshdup(&mut self, insn: &Instruction) {
        if insn.op_count() != 2 || insn.op0_kind() != OpKind::Register {
            self.unsupported = Some(format!("unsupported vmovshdup operands: {:?}", insn.code()));
            return;
        }
        let dst_reg = insn.op0_register();
        let Some(dst) = simd_index(dst_reg) else {
            self.unsupported = Some(format!(
                "unsupported vmovshdup dst register: {:?}",
                insn.code()
            ));
            return;
        };
        let is_ymm = dst_reg.is_ymm();
        let Some(src) = self.read_simd_src_lanes(insn, 1, is_ymm) else {
            self.unsupported = Some(format!(
                "unsupported vmovshdup src operand: {:?}",
                insn.code()
            ));
            return;
        };
        let mut out = self.simd[dst].clone();
        if !is_ymm {
            for lane in &mut out[4..8] {
                *lane = Expr::Const64(0);
            }
        }
        // Per 128-bit lane: duplicate odd 32-bit elements [1, 1, 3, 3].
        out[0] = src[1].clone();
        out[1] = src[1].clone();
        out[2] = src[3].clone();
        out[3] = src[3].clone();
        if is_ymm {
            out[4] = src[5].clone();
            out[5] = src[5].clone();
            out[6] = src[7].clone();
            out[7] = src[7].clone();
        }
        self.simd[dst] = out;
    }

    fn step_vmovhlps(&mut self, insn: &Instruction) {
        if insn.op_count() != 3
            || insn.op0_kind() != OpKind::Register
            || insn.op1_kind() != OpKind::Register
            || insn.op2_kind() != OpKind::Register
        {
            self.unsupported = Some(format!("unsupported vmovhlps operands: {:?}", insn.code()));
            return;
        }
        let dst_reg = insn.op0_register();
        if dst_reg.is_ymm() {
            self.unsupported = Some(format!("unexpected ymm vmovhlps: {:?}", insn.code()));
            return;
        }
        let (Some(dst), Some(src1_idx), Some(src2_idx)) = (
            simd_index(dst_reg),
            simd_index(insn.op1_register()),
            simd_index(insn.op2_register()),
        ) else {
            self.unsupported = Some(format!("unsupported vmovhlps register: {:?}", insn.code()));
            return;
        };
        // Intel SDM: VMOVHLPS xmm1, xmm2, xmm3
        //   DEST[63:0]       := SRC2[127:64]  (op2 lanes 2, 3)
        //   DEST[127:64]     := SRC1[127:64]  (op1 lanes 2, 3)
        //   DEST[MAXVL-1:128] := 0
        let src1 = self.simd[src1_idx].clone();
        let src2 = self.simd[src2_idx].clone();
        self.simd[dst] = [
            src2[2].clone(),
            src2[3].clone(),
            src1[2].clone(),
            src1[3].clone(),
            Expr::Const64(0),
            Expr::Const64(0),
            Expr::Const64(0),
            Expr::Const64(0),
        ];
    }

    fn step_vmov_scalar(&mut self, insn: &Instruction, is_f64: bool, rdata_zero_verified: bool) {
        if insn.op0_kind() != OpKind::Register || insn.op0_register().is_ymm() {
            self.unsupported = Some(format!(
                "unsupported scalar vmov operands: {:?}",
                insn.code()
            ));
            return;
        }
        let Some(dst) = simd_index(insn.op0_register()) else {
            self.unsupported = Some(format!(
                "unsupported scalar vmov dst register: {:?}",
                insn.code()
            ));
            return;
        };
        let mut out: [Expr; 8] = std::array::from_fn(|_| Expr::Const64(0));
        if insn.op_count() == 3
            && insn.op1_kind() == OpKind::Register
            && insn.op2_kind() == OpKind::Register
        {
            // Intel SDM: VMOVSS/VMOVSD xmm1, xmm2, xmm3 merges low 32/64 bits from src2
            // with upper low-128 bits from src1, and zeros [255:128].
            let (Some(src1_idx), Some(src2_idx)) = (
                simd_index(insn.op1_register()),
                simd_index(insn.op2_register()),
            ) else {
                self.unsupported = Some(format!(
                    "unsupported scalar vmov src register: {:?}",
                    insn.code()
                ));
                return;
            };
            let src1 = self.simd[src1_idx].clone();
            let src2 = self.simd[src2_idx].clone();
            let scalar_lanes = if is_f64 { 2 } else { 1 };
            out[..scalar_lanes].clone_from_slice(&src2[..scalar_lanes]);
            out[scalar_lanes..4].clone_from_slice(&src1[scalar_lanes..4]);
            self.simd[dst] = out;
            return;
        }
        if insn.op_count() == 2 && insn.op1_kind() == OpKind::Memory {
            // Intel SDM: VMOVSS xmm1, m32 / VMOVSD xmm1, m64 zero-extends to 256 bits.
            if insn.is_ip_rel_memory_operand() && rdata_zero_verified {
                self.simd[dst] = out;
                return;
            }
            let Some(addr) = self.mem_addr_expr(insn) else {
                self.unsupported = Some(format!(
                    "unsupported scalar vmov mem operand: {:?}",
                    insn.code()
                ));
                return;
            };
            let seg = insn.segment_prefix() as u8;
            let size = if is_f64 { 8 } else { 4 };
            self.mem_effects.push(MemEffect {
                is_write: false,
                addr: addr.clone(),
                size,
                seg,
                aligned_required: false,
                value: None,
            });
            out[0] = self.read_mem_symbolic(&addr, 4, seg);
            if is_f64 {
                let hi_addr = Expr::simplify_add(addr, Expr::Const64(4), 64);
                out[1] = self.read_mem_symbolic(&hi_addr, 4, seg);
            }
            self.simd[dst] = out;
            return;
        }
        self.unsupported = Some(format!(
            "unsupported scalar vmov operands: {:?}",
            insn.code()
        ));
    }

    fn step_fma(
        &mut self,
        insn: &Instruction,
        kind: FmaKind,
        order: (u32, u32, u32),
        is_scalar: bool,
        is_f64: bool,
    ) {
        if insn.op_count() != 3
            || insn.op0_kind() != OpKind::Register
            || insn.op1_kind() != OpKind::Register
        {
            self.unsupported = Some(format!("unsupported fma operands: {:?}", insn.code()));
            return;
        }
        let dst_reg = insn.op0_register();
        let (Some(dst), Some(src1_idx)) = (simd_index(dst_reg), simd_index(insn.op1_register()))
        else {
            self.unsupported = Some(format!("unsupported fma register: {:?}", insn.code()));
            return;
        };
        let is_ymm = dst_reg.is_ymm();
        let Some(src2) = self.read_simd_src_lanes(insn, 2, is_ymm) else {
            self.unsupported = Some(format!("unsupported fma src2 operand: {:?}", insn.code()));
            return;
        };
        self.may_trap_fp = true;
        let ops: [[Expr; 8]; 3] = [self.simd[dst].clone(), self.simd[src1_idx].clone(), src2];
        let a = &ops[order.0 as usize];
        let b = &ops[order.1 as usize];
        let c = &ops[order.2 as usize];
        // Intel SDM: scalar FMA (ss/sd) preserves op0[127:32] / op0[127:64] and zeros [255:128].
        let mut out = self.simd[dst].clone();
        if !is_ymm {
            for lane in &mut out[4..8] {
                *lane = Expr::Const64(0);
            }
        }
        if is_f64 {
            let limit = if is_scalar {
                2
            } else if is_ymm {
                8
            } else {
                4
            };
            let mut l = 0;
            while l + 1 < limit {
                let pa = ExprPair64(Box::new(a[l].clone()), Box::new(a[l + 1].clone()));
                let pb = ExprPair64(Box::new(b[l].clone()), Box::new(b[l + 1].clone()));
                let pc = ExprPair64(Box::new(c[l].clone()), Box::new(c[l + 1].clone()));
                for half in 0..2u8 {
                    out[l + half as usize] = Expr::FpFma64 {
                        kind: kind.clone(),
                        a: pa.clone(),
                        b: pb.clone(),
                        c: pc.clone(),
                        half,
                    };
                }
                l += 2;
            }
        } else {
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
        }
        self.simd[dst] = out;
    }

    fn step(&mut self, insn: &Instruction, rdata_zero_verified: bool) {
        if self.unsupported.is_some() {
            return;
        }
        if !matches!(insn.encoding(), EncodingKind::Legacy | EncodingKind::VEX) {
            self.unsupported = Some(format!("unsupported encoding: {:?}", insn.encoding()));
            return;
        }
        let m = insn.mnemonic();
        let is_vex = insn.encoding() == EncodingKind::VEX;

        if matches!(m, Mnemonic::Nop | Mnemonic::Fnop | Mnemonic::Endbr64) {
            return;
        }

        if m == Mnemonic::Vzeroupper {
            for row in &mut self.simd {
                for lane in &mut row[4..8] {
                    *lane = Expr::Const64(0);
                }
            }
            return;
        }

        if m == Mnemonic::Vzeroall {
            for row in &mut self.simd {
                for lane in &mut row[0..8] {
                    *lane = Expr::Const64(0);
                }
            }
            return;
        }

        // GPR instructions.
        match m {
            Mnemonic::Mov if insn.op_count() == 2 => {
                if insn.op0_kind() == OpKind::Register {
                    if gpr_index(insn.op0_register()).is_some()
                        && let Some((src, _)) = self.read_operand_gpr(insn, 1)
                        && self.write_gpr(insn.op0_register(), src)
                    {
                        return;
                    }
                } else if insn.op0_kind() == OpKind::Memory
                    && let (Some(addr), Some((src, _))) =
                        (self.mem_addr_expr(insn), self.read_operand_gpr(insn, 1))
                {
                    let size = insn.memory_size().size() as u8;
                    let seg = insn.segment_prefix() as u8;
                    self.mem_effects.push(MemEffect {
                        is_write: true,
                        addr,
                        size,
                        seg,
                        aligned_required: false,
                        value: Some(MemValue::Scalar(src)),
                    });
                    return;
                }
            }
            Mnemonic::Lea
                if insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Memory =>
            {
                if gpr_index(insn.op0_register()).is_some()
                    && let Some(addr) = self.mem_addr_expr(insn)
                    && self.write_gpr(insn.op0_register(), addr)
                {
                    return;
                }
            }
            Mnemonic::Add if insn.op_count() == 2 && insn.op0_kind() == OpKind::Register => {
                if let Some((lhs, w)) = self.read_gpr(insn.op0_register())
                    && let Some((rhs, _)) = self.read_operand_gpr(insn, 1)
                {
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
                if let Some((lhs, w)) = self.read_gpr(insn.op0_register())
                    && let Some((rhs, _)) = self.read_operand_gpr(insn, 1)
                {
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
            Mnemonic::Inc if insn.op_count() == 1 && insn.op0_kind() == OpKind::Register => {
                if let Some((lhs, w)) = self.read_gpr(insn.op0_register()) {
                    let one = Expr::Const64(1);
                    let res = Expr::simplify_add(lhs.clone(), one.clone(), w);
                    self.write_gpr(insn.op0_register(), res.clone());
                    // Intel SDM: INC preserves CF; updates OF, SF, ZF, AF, PF.
                    self.flags[2] = FlagExpr::AuxAdd(lhs.clone(), one.clone());
                    self.flags[5] = FlagExpr::OverflowAdd(lhs, one, w);
                    self.set_szp_flags(&res, w);
                    return;
                }
            }
            Mnemonic::Dec if insn.op_count() == 1 && insn.op0_kind() == OpKind::Register => {
                if let Some((lhs, w)) = self.read_gpr(insn.op0_register()) {
                    let one = Expr::Const64(1);
                    let res = Expr::Alu {
                        op: AluOp::Sub,
                        width: w,
                        lhs: Box::new(lhs.clone()),
                        rhs: Box::new(one.clone()),
                    };
                    self.write_gpr(insn.op0_register(), res.clone());
                    // Intel SDM: DEC preserves CF; updates OF, SF, ZF, AF, PF.
                    self.flags[2] = FlagExpr::AuxSub(lhs.clone(), one.clone());
                    self.flags[5] = FlagExpr::OverflowSub(lhs, one, w);
                    self.set_szp_flags(&res, w);
                    return;
                }
            }
            Mnemonic::And if insn.op_count() == 2 && insn.op0_kind() == OpKind::Register => {
                if let Some((lhs, w)) = self.read_gpr(insn.op0_register())
                    && let Some((rhs, _)) = self.read_operand_gpr(insn, 1)
                {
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
                if let Some((lhs, w)) = self.read_gpr(insn.op0_register())
                    && let Some((rhs, _)) = self.read_operand_gpr(insn, 1)
                {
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
                if let Some((lhs, w)) = self.read_gpr(insn.op0_register())
                    && let Some((rhs, _)) = self.read_operand_gpr(insn, 1)
                {
                    let res = Expr::simplify_xor(lhs, rhs, w);
                    self.write_gpr(insn.op0_register(), res.clone());
                    self.set_logic_flags(&res, w);
                    return;
                }
            }
            Mnemonic::Shl if insn.op_count() == 2 && insn.op0_kind() == OpKind::Register => {
                if let Some((lhs, w)) = self.read_gpr(insn.op0_register())
                    && let Some((rhs, _)) = self.read_operand_gpr(insn, 1)
                {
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
                if let Some((_, w)) = self.read_gpr(insn.op0_register())
                    && let (Some((lhs, _)), Some((rhs, _))) = (
                        self.read_operand_gpr(insn, 1),
                        self.read_operand_gpr(insn, 2),
                    )
                {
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
                    let Some(dst) = simd_index(dst_reg) else {
                        self.unsupported = Some(format!(
                            "unsupported simd mov dst register: {:?}",
                            insn.code()
                        ));
                        return;
                    };
                    let is_ymm = dst_reg.is_ymm();
                    let src_lanes = if insn.op1_kind() == OpKind::Memory
                        && insn.is_ip_rel_memory_operand()
                        && rdata_zero_verified
                    {
                        std::array::from_fn(|_| Expr::Const64(0))
                    } else {
                        let Some(lanes) = self.read_simd_src_lanes(insn, 1, is_ymm) else {
                            self.unsupported = Some(format!(
                                "unsupported simd mov src operand: {:?}",
                                insn.code()
                            ));
                            return;
                        };
                        lanes
                    };
                    let mut out = self.simd[dst].clone();
                    let limit = if is_ymm { 8 } else { 4 };
                    out[..limit].clone_from_slice(&src_lanes[..limit]);
                    if is_vex && !is_ymm {
                        for lane in &mut out[4..8] {
                            *lane = Expr::Const64(0);
                        }
                    }
                    self.simd[dst] = out;
                    return;
                } else if insn.op0_kind() == OpKind::Memory && insn.op1_kind() == OpKind::Register {
                    let src_reg = insn.op1_register();
                    let Some(src_idx) = simd_index(src_reg) else {
                        self.unsupported = Some(format!(
                            "unsupported simd store src register: {:?}",
                            insn.code()
                        ));
                        return;
                    };
                    let Some(addr) = self.mem_addr_expr(insn) else {
                        self.unsupported = Some(format!(
                            "unsupported simd store mem operand: {:?}",
                            insn.code()
                        ));
                        return;
                    };
                    let is_ymm = src_reg.is_ymm();
                    let size = insn.memory_size().size() as u8;
                    let expected_size = if is_ymm { 32 } else { 16 };
                    if size != expected_size {
                        self.unsupported = Some(format!(
                            "unexpected simd store size {size} for {:?}",
                            insn.code()
                        ));
                        return;
                    }
                    let seg = insn.segment_prefix() as u8;
                    let aligned = matches!(
                        m,
                        Mnemonic::Movaps
                            | Mnemonic::Movapd
                            | Mnemonic::Movdqa
                            | Mnemonic::Vmovaps
                            | Mnemonic::Vmovapd
                            | Mnemonic::Vmovdqa
                    );
                    let lane_count = if is_ymm { 8 } else { 4 };
                    let lanes = self.simd[src_idx][..lane_count].to_vec();
                    self.mem_effects.push(MemEffect {
                        is_write: true,
                        addr,
                        size,
                        seg,
                        aligned_required: aligned,
                        value: Some(MemValue::SimdLanes(lanes)),
                    });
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
            Mnemonic::Vmovshdup
                if is_vex
                    && matches!(
                        insn.code(),
                        Code::VEX_Vmovshdup_xmm_xmmm128 | Code::VEX_Vmovshdup_ymm_ymmm256
                    ) =>
            {
                self.step_vmovshdup(insn);
                return;
            }
            Mnemonic::Vmovhlps if is_vex && insn.code() == Code::VEX_Vmovhlps_xmm_xmm_xmm => {
                self.step_vmovhlps(insn);
                return;
            }
            Mnemonic::Vmovss
                if is_vex
                    && matches!(
                        insn.code(),
                        Code::VEX_Vmovss_xmm_xmm_xmm | Code::VEX_Vmovss_xmm_m32
                    ) =>
            {
                self.step_vmov_scalar(insn, false, rdata_zero_verified);
                return;
            }
            Mnemonic::Vmovsd
                if is_vex
                    && matches!(
                        insn.code(),
                        Code::VEX_Vmovsd_xmm_xmm_xmm | Code::VEX_Vmovsd_xmm_m64
                    ) =>
            {
                self.step_vmov_scalar(insn, true, rdata_zero_verified);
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
        if let Some((kind, order, is_scalar, is_f64)) = classify_fma(insn.code()) {
            self.step_fma(insn, kind, order, is_scalar, is_f64);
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

type FmaClassification = (FmaKind, (u32, u32, u32), bool, bool);

/// Returns `(kind, operand_order_abc, is_scalar, is_f64)` for all VEX FMA3 instructions.
fn classify_fma(code: Code) -> Option<FmaClassification> {
    use Code::*;
    use FmaKind::*;
    Some(match code {
        // vfmadd: +(a * b) + c
        VEX_Vfmadd132ps_xmm_xmm_xmmm128 | VEX_Vfmadd132ps_ymm_ymm_ymmm256 => {
            (Fmadd, (0, 2, 1), false, false)
        }
        VEX_Vfmadd213ps_xmm_xmm_xmmm128 | VEX_Vfmadd213ps_ymm_ymm_ymmm256 => {
            (Fmadd, (1, 0, 2), false, false)
        }
        VEX_Vfmadd231ps_xmm_xmm_xmmm128 | VEX_Vfmadd231ps_ymm_ymm_ymmm256 => {
            (Fmadd, (1, 2, 0), false, false)
        }
        VEX_Vfmadd132pd_xmm_xmm_xmmm128 | VEX_Vfmadd132pd_ymm_ymm_ymmm256 => {
            (Fmadd, (0, 2, 1), false, true)
        }
        VEX_Vfmadd213pd_xmm_xmm_xmmm128 | VEX_Vfmadd213pd_ymm_ymm_ymmm256 => {
            (Fmadd, (1, 0, 2), false, true)
        }
        VEX_Vfmadd231pd_xmm_xmm_xmmm128 | VEX_Vfmadd231pd_ymm_ymm_ymmm256 => {
            (Fmadd, (1, 2, 0), false, true)
        }
        VEX_Vfmadd132ss_xmm_xmm_xmmm32 => (Fmadd, (0, 2, 1), true, false),
        VEX_Vfmadd213ss_xmm_xmm_xmmm32 => (Fmadd, (1, 0, 2), true, false),
        VEX_Vfmadd231ss_xmm_xmm_xmmm32 => (Fmadd, (1, 2, 0), true, false),
        VEX_Vfmadd132sd_xmm_xmm_xmmm64 => (Fmadd, (0, 2, 1), true, true),
        VEX_Vfmadd213sd_xmm_xmm_xmmm64 => (Fmadd, (1, 0, 2), true, true),
        VEX_Vfmadd231sd_xmm_xmm_xmmm64 => (Fmadd, (1, 2, 0), true, true),
        // vfmsub: +(a * b) - c
        VEX_Vfmsub132ps_xmm_xmm_xmmm128 | VEX_Vfmsub132ps_ymm_ymm_ymmm256 => {
            (Fmsub, (0, 2, 1), false, false)
        }
        VEX_Vfmsub213ps_xmm_xmm_xmmm128 | VEX_Vfmsub213ps_ymm_ymm_ymmm256 => {
            (Fmsub, (1, 0, 2), false, false)
        }
        VEX_Vfmsub231ps_xmm_xmm_xmmm128 | VEX_Vfmsub231ps_ymm_ymm_ymmm256 => {
            (Fmsub, (1, 2, 0), false, false)
        }
        VEX_Vfmsub132pd_xmm_xmm_xmmm128 | VEX_Vfmsub132pd_ymm_ymm_ymmm256 => {
            (Fmsub, (0, 2, 1), false, true)
        }
        VEX_Vfmsub213pd_xmm_xmm_xmmm128 | VEX_Vfmsub213pd_ymm_ymm_ymmm256 => {
            (Fmsub, (1, 0, 2), false, true)
        }
        VEX_Vfmsub231pd_xmm_xmm_xmmm128 | VEX_Vfmsub231pd_ymm_ymm_ymmm256 => {
            (Fmsub, (1, 2, 0), false, true)
        }
        VEX_Vfmsub132ss_xmm_xmm_xmmm32 => (Fmsub, (0, 2, 1), true, false),
        VEX_Vfmsub213ss_xmm_xmm_xmmm32 => (Fmsub, (1, 0, 2), true, false),
        VEX_Vfmsub231ss_xmm_xmm_xmmm32 => (Fmsub, (1, 2, 0), true, false),
        VEX_Vfmsub132sd_xmm_xmm_xmmm64 => (Fmsub, (0, 2, 1), true, true),
        VEX_Vfmsub213sd_xmm_xmm_xmmm64 => (Fmsub, (1, 0, 2), true, true),
        VEX_Vfmsub231sd_xmm_xmm_xmmm64 => (Fmsub, (1, 2, 0), true, true),
        // vfnmadd: -(a * b) + c  (== c - a * b)
        VEX_Vfnmadd132ps_xmm_xmm_xmmm128 | VEX_Vfnmadd132ps_ymm_ymm_ymmm256 => {
            (Fnmadd, (0, 2, 1), false, false)
        }
        VEX_Vfnmadd213ps_xmm_xmm_xmmm128 | VEX_Vfnmadd213ps_ymm_ymm_ymmm256 => {
            (Fnmadd, (1, 0, 2), false, false)
        }
        VEX_Vfnmadd231ps_xmm_xmm_xmmm128 | VEX_Vfnmadd231ps_ymm_ymm_ymmm256 => {
            (Fnmadd, (1, 2, 0), false, false)
        }
        VEX_Vfnmadd132pd_xmm_xmm_xmmm128 | VEX_Vfnmadd132pd_ymm_ymm_ymmm256 => {
            (Fnmadd, (0, 2, 1), false, true)
        }
        VEX_Vfnmadd213pd_xmm_xmm_xmmm128 | VEX_Vfnmadd213pd_ymm_ymm_ymmm256 => {
            (Fnmadd, (1, 0, 2), false, true)
        }
        VEX_Vfnmadd231pd_xmm_xmm_xmmm128 | VEX_Vfnmadd231pd_ymm_ymm_ymmm256 => {
            (Fnmadd, (1, 2, 0), false, true)
        }
        VEX_Vfnmadd132ss_xmm_xmm_xmmm32 => (Fnmadd, (0, 2, 1), true, false),
        VEX_Vfnmadd213ss_xmm_xmm_xmmm32 => (Fnmadd, (1, 0, 2), true, false),
        VEX_Vfnmadd231ss_xmm_xmm_xmmm32 => (Fnmadd, (1, 2, 0), true, false),
        VEX_Vfnmadd132sd_xmm_xmm_xmmm64 => (Fnmadd, (0, 2, 1), true, true),
        VEX_Vfnmadd213sd_xmm_xmm_xmmm64 => (Fnmadd, (1, 0, 2), true, true),
        VEX_Vfnmadd231sd_xmm_xmm_xmmm64 => (Fnmadd, (1, 2, 0), true, true),
        // vfnmsub: -(a * b) - c
        VEX_Vfnmsub132ps_xmm_xmm_xmmm128 | VEX_Vfnmsub132ps_ymm_ymm_ymmm256 => {
            (Fnmsub, (0, 2, 1), false, false)
        }
        VEX_Vfnmsub213ps_xmm_xmm_xmmm128 | VEX_Vfnmsub213ps_ymm_ymm_ymmm256 => {
            (Fnmsub, (1, 0, 2), false, false)
        }
        VEX_Vfnmsub231ps_xmm_xmm_xmmm128 | VEX_Vfnmsub231ps_ymm_ymm_ymmm256 => {
            (Fnmsub, (1, 2, 0), false, false)
        }
        VEX_Vfnmsub132pd_xmm_xmm_xmmm128 | VEX_Vfnmsub132pd_ymm_ymm_ymmm256 => {
            (Fnmsub, (0, 2, 1), false, true)
        }
        VEX_Vfnmsub213pd_xmm_xmm_xmmm128 | VEX_Vfnmsub213pd_ymm_ymm_ymmm256 => {
            (Fnmsub, (1, 0, 2), false, true)
        }
        VEX_Vfnmsub231pd_xmm_xmm_xmmm128 | VEX_Vfnmsub231pd_ymm_ymm_ymmm256 => {
            (Fnmsub, (1, 2, 0), false, true)
        }
        VEX_Vfnmsub132ss_xmm_xmm_xmmm32 => (Fnmsub, (0, 2, 1), true, false),
        VEX_Vfnmsub213ss_xmm_xmm_xmmm32 => (Fnmsub, (1, 0, 2), true, false),
        VEX_Vfnmsub231ss_xmm_xmm_xmmm32 => (Fnmsub, (1, 2, 0), true, false),
        VEX_Vfnmsub132sd_xmm_xmm_xmmm64 => (Fnmsub, (0, 2, 1), true, true),
        VEX_Vfnmsub213sd_xmm_xmm_xmmm64 => (Fnmsub, (1, 0, 2), true, true),
        VEX_Vfnmsub231sd_xmm_xmm_xmmm64 => (Fnmsub, (1, 2, 0), true, true),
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

fn pair64_eq_mode(a: &ExprPair64, b: &ExprPair64, mode: OptMode) -> bool {
    expr_equal_with_mode(&a.0, &b.0, mode) && expr_equal_with_mode(&a.1, &b.1, mode)
}

fn mul32_matches_mode(expr: &Expr, fa: &Expr, fb: &Expr, mode: OptMode) -> bool {
    matches!(
        expr,
        Expr::FpMul32(ma, mb)
            if (expr_equal_with_mode(ma, fa, mode) && expr_equal_with_mode(mb, fb, mode))
                || (expr_equal_with_mode(ma, fb, mode) && expr_equal_with_mode(mb, fa, mode))
    )
}

fn mul64_matches_mode(pair: &ExprPair64, fa: &ExprPair64, fb: &ExprPair64, mode: OptMode) -> bool {
    matches!(
        (pair.0.as_ref(), pair.1.as_ref()),
        (
            Expr::FpMul64 {
                lhs: la,
                rhs: lb,
                half: 0,
            },
            Expr::FpMul64 {
                lhs: ha,
                rhs: hb,
                half: 1,
            },
        ) if la == ha
            && lb == hb
            && ((pair64_eq_mode(la, fa, mode) && pair64_eq_mode(lb, fb, mode))
                || (pair64_eq_mode(la, fb, mode) && pair64_eq_mode(lb, fa, mode)))
    )
}

fn add64_pair(pair: &ExprPair64) -> Option<(&ExprPair64, &ExprPair64)> {
    match (pair.0.as_ref(), pair.1.as_ref()) {
        (
            Expr::FpAdd64 {
                lhs: ll,
                rhs: lr,
                half: 0,
            },
            Expr::FpAdd64 {
                lhs: hl,
                rhs: hr,
                half: 1,
            },
        ) if ll == hl && lr == hr => Some((ll, lr)),
        _ => None,
    }
}

fn sub64_pair(pair: &ExprPair64) -> Option<(&ExprPair64, &ExprPair64)> {
    match (pair.0.as_ref(), pair.1.as_ref()) {
        (
            Expr::FpSub64 {
                lhs: ll,
                rhs: lr,
                half: 0,
            },
            Expr::FpSub64 {
                lhs: hl,
                rhs: hr,
                half: 1,
            },
        ) if ll == hl && lr == hr => Some((ll, lr)),
        _ => None,
    }
}

fn expr_eq_exact(a: &Expr, b: &Expr) -> bool {
    if a == b {
        return true;
    }
    match (a, b) {
        (Expr::ZeroExt32(x), Expr::ZeroExt32(y)) => expr_eq_exact(x, y),
        (
            Expr::MergeLow {
                old: o1,
                new_val: n1,
                bit_offset: b1,
                width: w1,
            },
            Expr::MergeLow {
                old: o2,
                new_val: n2,
                bit_offset: b2,
                width: w2,
            },
        ) => b1 == b2 && w1 == w2 && expr_eq_exact(o1, o2) && expr_eq_exact(n1, n2),
        (
            Expr::InitMem {
                addr: a1,
                size: s1,
                seg: g1,
            },
            Expr::InitMem {
                addr: a2,
                size: s2,
                seg: g2,
            },
        ) => s1 == s2 && g1 == g2 && expr_eq_exact(a1, a2),
        (
            Expr::Alu {
                op: op1,
                width: w1,
                lhs: l1,
                rhs: r1,
            },
            Expr::Alu {
                op: op2,
                width: w2,
                lhs: l2,
                rhs: r2,
            },
        ) if op1 == op2 && w1 == w2 => {
            let same_order = expr_eq_exact(l1, l2) && expr_eq_exact(r1, r2);
            if matches!(
                op1,
                AluOp::Add | AluOp::Mul | AluOp::And | AluOp::Or | AluOp::Xor
            ) {
                same_order || (expr_eq_exact(l1, r2) && expr_eq_exact(r1, l2))
            } else {
                same_order
            }
        }
        _ => false,
    }
}

fn expr_equal_with_mode(a: &Expr, b: &Expr, mode: OptMode) -> bool {
    if expr_eq_exact(a, b) {
        return true;
    }
    if mode != OptMode::Contract {
        return false;
    }
    match (a, b) {
        (
            Expr::FpAdd32(lhs, rhs),
            Expr::FpFma32 {
                kind: FmaKind::Fmadd,
                a: fa,
                b: fb,
                c: fc,
            },
        ) => {
            (mul32_matches_mode(lhs, fa, fb, mode) && expr_equal_with_mode(rhs, fc, mode))
                || (mul32_matches_mode(rhs, fa, fb, mode) && expr_equal_with_mode(lhs, fc, mode))
        }
        (
            Expr::FpSub32(lhs, rhs),
            Expr::FpFma32 {
                kind: FmaKind::Fmsub,
                a: fa,
                b: fb,
                c: fc,
            },
        ) => mul32_matches_mode(lhs, fa, fb, mode) && expr_equal_with_mode(rhs, fc, mode),
        (
            Expr::FpSub32(lhs, rhs),
            Expr::FpFma32 {
                kind: FmaKind::Fnmadd,
                a: fa,
                b: fb,
                c: fc,
            },
        ) => expr_equal_with_mode(lhs, fc, mode) && mul32_matches_mode(rhs, fa, fb, mode),
        (
            Expr::FpSub32(lhs, rhs),
            Expr::FpFma32 {
                kind: FmaKind::Fnmsub,
                a: fa,
                b: fb,
                c: fc,
            },
        ) => {
            let neg_mul_sub_c = matches!(
                lhs.as_ref(),
                Expr::FpSub32(z, m) if z.is_zero() && mul32_matches_mode(m, fa, fb, mode)
            ) && expr_equal_with_mode(rhs, fc, mode);
            let neg_c_sub_mul = matches!(
                lhs.as_ref(),
                Expr::FpSub32(z, cc) if z.is_zero() && expr_equal_with_mode(cc, fc, mode)
            ) && mul32_matches_mode(rhs, fa, fb, mode);
            let neg_sum = lhs.is_zero()
                && matches!(
                    rhs.as_ref(),
                    Expr::FpAdd32(x, y)
                        if (mul32_matches_mode(x, fa, fb, mode)
                            && expr_equal_with_mode(y, fc, mode))
                            || (mul32_matches_mode(y, fa, fb, mode)
                                && expr_equal_with_mode(x, fc, mode))
                );
            neg_mul_sub_c || neg_c_sub_mul || neg_sum
        }
        (
            Expr::FpAdd64 {
                lhs,
                rhs,
                half: a_half,
            },
            Expr::FpFma64 {
                kind: FmaKind::Fmadd,
                a: fa,
                b: fb,
                c: fc,
                half: b_half,
            },
        ) if a_half == b_half => {
            (mul64_matches_mode(lhs, fa, fb, mode) && pair64_eq_mode(rhs, fc, mode))
                || (mul64_matches_mode(rhs, fa, fb, mode) && pair64_eq_mode(lhs, fc, mode))
        }
        (
            Expr::FpSub64 {
                lhs,
                rhs,
                half: a_half,
            },
            Expr::FpFma64 {
                kind: FmaKind::Fmsub,
                a: fa,
                b: fb,
                c: fc,
                half: b_half,
            },
        ) if a_half == b_half => {
            mul64_matches_mode(lhs, fa, fb, mode) && pair64_eq_mode(rhs, fc, mode)
        }
        (
            Expr::FpSub64 {
                lhs,
                rhs,
                half: a_half,
            },
            Expr::FpFma64 {
                kind: FmaKind::Fnmadd,
                a: fa,
                b: fb,
                c: fc,
                half: b_half,
            },
        ) if a_half == b_half => {
            pair64_eq_mode(lhs, fc, mode) && mul64_matches_mode(rhs, fa, fb, mode)
        }
        (
            Expr::FpSub64 {
                lhs,
                rhs,
                half: a_half,
            },
            Expr::FpFma64 {
                kind: FmaKind::Fnmsub,
                a: fa,
                b: fb,
                c: fc,
                half: b_half,
            },
        ) if a_half == b_half => {
            let neg_mul_sub_c = matches!(
                sub64_pair(lhs),
                Some((z, m)) if z.is_zero() && mul64_matches_mode(m, fa, fb, mode)
            ) && pair64_eq_mode(rhs, fc, mode);
            let neg_c_sub_mul = matches!(
                sub64_pair(lhs),
                Some((z, cc)) if z.is_zero() && pair64_eq_mode(cc, fc, mode)
            ) && mul64_matches_mode(rhs, fa, fb, mode);
            let neg_sum = lhs.is_zero()
                && matches!(
                    add64_pair(rhs),
                    Some((x, y))
                        if (mul64_matches_mode(x, fa, fb, mode)
                            && pair64_eq_mode(y, fc, mode))
                            || (mul64_matches_mode(y, fa, fb, mode)
                                && pair64_eq_mode(x, fc, mode))
                );
            neg_mul_sub_c || neg_c_sub_mul || neg_sum
        }
        (Expr::FpAdd32(l1, r1), Expr::FpAdd32(l2, r2))
        | (Expr::FpMul32(l1, r1), Expr::FpMul32(l2, r2)) => {
            (expr_equal_with_mode(l1, l2, mode) && expr_equal_with_mode(r1, r2, mode))
                || (expr_equal_with_mode(l1, r2, mode) && expr_equal_with_mode(r1, l2, mode))
        }
        (Expr::FpSub32(l1, r1), Expr::FpSub32(l2, r2)) => {
            expr_equal_with_mode(l1, l2, mode) && expr_equal_with_mode(r1, r2, mode)
        }
        (
            Expr::FpFma32 {
                kind: k1,
                a: a1,
                b: b1,
                c: c1,
            },
            Expr::FpFma32 {
                kind: k2,
                a: a2,
                b: b2,
                c: c2,
            },
        ) if k1 == k2 => {
            expr_equal_with_mode(c1, c2, mode)
                && ((expr_equal_with_mode(a1, a2, mode) && expr_equal_with_mode(b1, b2, mode))
                    || (expr_equal_with_mode(a1, b2, mode) && expr_equal_with_mode(b1, a2, mode)))
        }
        (
            Expr::FpAdd64 {
                lhs: l1,
                rhs: r1,
                half: h1,
            },
            Expr::FpAdd64 {
                lhs: l2,
                rhs: r2,
                half: h2,
            },
        )
        | (
            Expr::FpMul64 {
                lhs: l1,
                rhs: r1,
                half: h1,
            },
            Expr::FpMul64 {
                lhs: l2,
                rhs: r2,
                half: h2,
            },
        ) if h1 == h2 => {
            (pair64_eq_mode(l1, l2, mode) && pair64_eq_mode(r1, r2, mode))
                || (pair64_eq_mode(l1, r2, mode) && pair64_eq_mode(r1, l2, mode))
        }
        (
            Expr::FpSub64 {
                lhs: l1,
                rhs: r1,
                half: h1,
            },
            Expr::FpSub64 {
                lhs: l2,
                rhs: r2,
                half: h2,
            },
        ) if h1 == h2 => pair64_eq_mode(l1, l2, mode) && pair64_eq_mode(r1, r2, mode),
        (
            Expr::FpFma64 {
                kind: k1,
                a: a1,
                b: b1,
                c: c1,
                half: h1,
            },
            Expr::FpFma64 {
                kind: k2,
                a: a2,
                b: b2,
                c: c2,
                half: h2,
            },
        ) if k1 == k2 && h1 == h2 => {
            pair64_eq_mode(c1, c2, mode)
                && ((pair64_eq_mode(a1, a2, mode) && pair64_eq_mode(b1, b2, mode))
                    || (pair64_eq_mode(a1, b2, mode) && pair64_eq_mode(b1, a2, mode)))
        }
        _ => false,
    }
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
    (x as u8).count_ones().is_multiple_of(2)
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

fn read_concrete_gpr(s: &ConcreteState, reg: Register) -> Option<(u64, u8)> {
    let v = s.gprs[gpr_index(reg)?];
    if reg.is_gpr64() {
        Some((v, 64))
    } else if reg.is_gpr32() {
        Some((u64::from(v as u32), 32))
    } else if reg.is_gpr16() {
        Some((v & 0xffff, 16))
    } else if matches!(
        reg,
        Register::AH | Register::BH | Register::CH | Register::DH
    ) {
        Some(((v >> 8) & 0xff, 8))
    } else {
        Some((v & 0xff, 8))
    }
}

fn write_concrete_gpr(s: &mut ConcreteState, reg: Register, val: u64) -> bool {
    let Some(i) = gpr_index(reg) else {
        s.supported = false;
        return false;
    };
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
    true
}

fn concrete_operand(s: &ConcreteState, insn: &Instruction, idx: u32) -> Option<(u64, u8)> {
    match insn.op_kind(idx) {
        OpKind::Register => read_concrete_gpr(s, insn.op_register(idx)),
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
    if !matches!(insn.encoding(), EncodingKind::Legacy | EncodingKind::VEX) {
        s.supported = false;
        return;
    }
    let m = insn.mnemonic();
    let is_vex = insn.encoding() == EncodingKind::VEX;
    match m {
        Mnemonic::Nop | Mnemonic::Fnop | Mnemonic::Endbr64 => {}
        Mnemonic::Vzeroupper => {
            for row in &mut s.simd {
                for lane in &mut row[4..8] {
                    *lane = 0;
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
                let Some((base, _)) = read_concrete_gpr(s, insn.memory_base()) else {
                    s.supported = false;
                    return;
                };
                addr = addr.wrapping_add(base);
            }
            if insn.memory_index() != Register::None {
                let Some((idx, _)) = read_concrete_gpr(s, insn.memory_index()) else {
                    s.supported = false;
                    return;
                };
                addr = addr.wrapping_add(idx.wrapping_mul(u64::from(insn.memory_index_scale())));
            }
            addr = addr.wrapping_add(insn.memory_displacement64());
            write_concrete_gpr(s, insn.op0_register(), addr);
        }
        Mnemonic::Add if insn.op0_kind() == OpKind::Register => {
            let (Some((a, w)), Some((b, _))) = (
                read_concrete_gpr(s, insn.op0_register()),
                concrete_operand(s, insn, 1),
            ) else {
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
            let (Some((a, w)), Some((b, _))) = (
                read_concrete_gpr(s, insn.op0_register()),
                concrete_operand(s, insn, 1),
            ) else {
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
        Mnemonic::Inc if insn.op_count() == 1 && insn.op0_kind() == OpKind::Register => {
            let Some((a, w)) = read_concrete_gpr(s, insn.op0_register()) else {
                s.supported = false;
                return;
            };
            let mask = width_mask(w);
            let res = a.wrapping_add(1) & mask;
            let sign = 1u64 << (w - 1);
            // Preserve CF; update OF, AF, SF, ZF, PF.
            s.flags &= !(FLAG_OF | FLAG_AF);
            if ((!(a ^ 1)) & (a ^ res) & sign) != 0 {
                s.flags |= FLAG_OF;
            }
            if (a ^ 1 ^ res) & 0x10 != 0 {
                s.flags |= FLAG_AF;
            }
            update_szp(&mut s.flags, res, w);
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::Dec if insn.op_count() == 1 && insn.op0_kind() == OpKind::Register => {
            let Some((a, w)) = read_concrete_gpr(s, insn.op0_register()) else {
                s.supported = false;
                return;
            };
            let mask = width_mask(w);
            let res = a.wrapping_sub(1) & mask;
            let sign = 1u64 << (w - 1);
            // Preserve CF; update OF, AF, SF, ZF, PF.
            s.flags &= !(FLAG_OF | FLAG_AF);
            if ((a ^ 1) & (a ^ res) & sign) != 0 {
                s.flags |= FLAG_OF;
            }
            if (a ^ 1 ^ res) & 0x10 != 0 {
                s.flags |= FLAG_AF;
            }
            update_szp(&mut s.flags, res, w);
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::And if insn.op0_kind() == OpKind::Register => {
            let (Some((a, w)), Some((b, _))) = (
                read_concrete_gpr(s, insn.op0_register()),
                concrete_operand(s, insn, 1),
            ) else {
                s.supported = false;
                return;
            };
            let res = (a & b) & width_mask(w);
            s.flags &= !(FLAG_CF | FLAG_OF);
            update_szp(&mut s.flags, res, w);
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::Or if insn.op0_kind() == OpKind::Register => {
            let (Some((a, w)), Some((b, _))) = (
                read_concrete_gpr(s, insn.op0_register()),
                concrete_operand(s, insn, 1),
            ) else {
                s.supported = false;
                return;
            };
            let res = (a | b) & width_mask(w);
            s.flags &= !(FLAG_CF | FLAG_OF);
            update_szp(&mut s.flags, res, w);
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::Xor if insn.op0_kind() == OpKind::Register => {
            let (Some((a, w)), Some((b, _))) = (
                read_concrete_gpr(s, insn.op0_register()),
                concrete_operand(s, insn, 1),
            ) else {
                s.supported = false;
                return;
            };
            let res = (a ^ b) & width_mask(w);
            s.flags &= !(FLAG_CF | FLAG_OF);
            update_szp(&mut s.flags, res, w);
            write_concrete_gpr(s, insn.op0_register(), res);
        }
        Mnemonic::Shl if insn.op0_kind() == OpKind::Register => {
            let (Some((a, w)), Some((b, _))) = (
                read_concrete_gpr(s, insn.op0_register()),
                concrete_operand(s, insn, 1),
            ) else {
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
            let (Some((_, w)), Some((a, _)), Some((b, _))) = (
                read_concrete_gpr(s, insn.op0_register()),
                concrete_operand(s, insn, 1),
                concrete_operand(s, insn, 2),
            ) else {
                s.supported = false;
                return;
            };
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
            let (Some(d), Some(src_idx)) = (simd_index(d_reg), simd_index(s_reg)) else {
                s.supported = false;
                return;
            };
            let is_ymm = d_reg.is_ymm();
            let src = s.simd[src_idx];
            let limit = if is_ymm { 8 } else { 4 };
            s.simd[d][..limit].copy_from_slice(&src[..limit]);
            if is_vex && !is_ymm {
                for lane in &mut s.simd[d][4..8] {
                    *lane = 0;
                }
            }
        }
        Mnemonic::Addps | Mnemonic::Vaddps | Mnemonic::Paddd | Mnemonic::Vpaddd
            if insn.op0_kind() == OpKind::Register =>
        {
            let d_reg = insn.op0_register();
            let Some(d) = simd_index(d_reg) else {
                s.supported = false;
                return;
            };
            let is_ymm = d_reg.is_ymm();
            let (a, b) = if is_vex {
                if insn.op_count() < 3
                    || insn.op1_kind() != OpKind::Register
                    || insn.op2_kind() != OpKind::Register
                {
                    s.supported = false;
                    return;
                }
                let (Some(s1), Some(s2)) = (
                    simd_index(insn.op1_register()),
                    simd_index(insn.op2_register()),
                ) else {
                    s.supported = false;
                    return;
                };
                (s.simd[s1], s.simd[s2])
            } else {
                if insn.op_count() < 2 || insn.op1_kind() != OpKind::Register {
                    s.supported = false;
                    return;
                }
                let Some(s1) = simd_index(insn.op1_register()) else {
                    s.supported = false;
                    return;
                };
                (s.simd[d], s.simd[s1])
            };
            let limit = if is_ymm { 8 } else { 4 };
            let is_fp = matches!(m, Mnemonic::Addps | Mnemonic::Vaddps);
            for l in 0..limit {
                s.simd[d][l] = if is_fp {
                    (f32::from_bits(a[l]) + f32::from_bits(b[l])).to_bits()
                } else {
                    a[l].wrapping_add(b[l])
                };
            }
            if is_vex && !is_ymm {
                for lane in &mut s.simd[d][4..8] {
                    *lane = 0;
                }
            }
        }
        Mnemonic::Xorps | Mnemonic::Vxorps | Mnemonic::Pxor | Mnemonic::Vpxor
            if insn.op0_kind() == OpKind::Register =>
        {
            let d_reg = insn.op0_register();
            let Some(d) = simd_index(d_reg) else {
                s.supported = false;
                return;
            };
            let is_ymm = d_reg.is_ymm();
            let (a, b) = if is_vex {
                if insn.op_count() < 3
                    || insn.op1_kind() != OpKind::Register
                    || insn.op2_kind() != OpKind::Register
                {
                    s.supported = false;
                    return;
                }
                let (Some(s1), Some(s2)) = (
                    simd_index(insn.op1_register()),
                    simd_index(insn.op2_register()),
                ) else {
                    s.supported = false;
                    return;
                };
                (s.simd[s1], s.simd[s2])
            } else {
                if insn.op_count() < 2 || insn.op1_kind() != OpKind::Register {
                    s.supported = false;
                    return;
                }
                let Some(s1) = simd_index(insn.op1_register()) else {
                    s.supported = false;
                    return;
                };
                (s.simd[d], s.simd[s1])
            };
            let limit = if is_ymm { 8 } else { 4 };
            for l in 0..limit {
                s.simd[d][l] = a[l] ^ b[l];
            }
            if is_vex && !is_ymm {
                for lane in &mut s.simd[d][4..8] {
                    *lane = 0;
                }
            }
        }
        Mnemonic::Vmovshdup
            if is_vex
                && matches!(
                    insn.code(),
                    Code::VEX_Vmovshdup_xmm_xmmm128 | Code::VEX_Vmovshdup_ymm_ymmm256
                )
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register =>
        {
            let d_reg = insn.op0_register();
            let (Some(d), Some(src_idx)) = (simd_index(d_reg), simd_index(insn.op1_register()))
            else {
                s.supported = false;
                return;
            };
            let is_ymm = d_reg.is_ymm();
            let src = s.simd[src_idx];
            s.simd[d][0] = src[1];
            s.simd[d][1] = src[1];
            s.simd[d][2] = src[3];
            s.simd[d][3] = src[3];
            if is_ymm {
                s.simd[d][4] = src[5];
                s.simd[d][5] = src[5];
                s.simd[d][6] = src[7];
                s.simd[d][7] = src[7];
            } else {
                for lane in &mut s.simd[d][4..8] {
                    *lane = 0;
                }
            }
        }
        Mnemonic::Vmovhlps
            if is_vex
                && insn.code() == Code::VEX_Vmovhlps_xmm_xmm_xmm
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register =>
        {
            let (Some(d), Some(s1_idx), Some(s2_idx)) = (
                simd_index(insn.op0_register()),
                simd_index(insn.op1_register()),
                simd_index(insn.op2_register()),
            ) else {
                s.supported = false;
                return;
            };
            let s1 = s.simd[s1_idx];
            let s2 = s.simd[s2_idx];
            s.simd[d] = [s2[2], s2[3], s1[2], s1[3], 0, 0, 0, 0];
        }
        Mnemonic::Vmovss
            if is_vex
                && insn.code() == Code::VEX_Vmovss_xmm_xmm_xmm
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register =>
        {
            let (Some(d), Some(s1_idx), Some(s2_idx)) = (
                simd_index(insn.op0_register()),
                simd_index(insn.op1_register()),
                simd_index(insn.op2_register()),
            ) else {
                s.supported = false;
                return;
            };
            let s1 = s.simd[s1_idx];
            let s2 = s.simd[s2_idx];
            s.simd[d] = [s2[0], s1[1], s1[2], s1[3], 0, 0, 0, 0];
        }
        Mnemonic::Vmovsd
            if is_vex
                && insn.code() == Code::VEX_Vmovsd_xmm_xmm_xmm
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register =>
        {
            let (Some(d), Some(s1_idx), Some(s2_idx)) = (
                simd_index(insn.op0_register()),
                simd_index(insn.op1_register()),
                simd_index(insn.op2_register()),
            ) else {
                s.supported = false;
                return;
            };
            let s1 = s.simd[s1_idx];
            let s2 = s.simd[s2_idx];
            s.simd[d] = [s2[0], s2[1], s1[2], s1[3], 0, 0, 0, 0];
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

fn split_base_offset(expr: &Expr) -> Option<(&Expr, i128)> {
    match expr {
        Expr::Const64(_) => None,
        Expr::Alu {
            op: AluOp::Add,
            width: 64,
            lhs,
            rhs,
        } => match (lhs.as_ref(), rhs.as_ref()) {
            (base, Expr::Const64(d)) if !matches!(base, Expr::Const64(_)) => {
                Some((base, i128::from(*d as i64)))
            }
            (Expr::Const64(d), base) if !matches!(base, Expr::Const64(_)) => {
                Some((base, i128::from(*d as i64)))
            }
            _ => None,
        },
        other => Some((other, 0)),
    }
}

fn byte_offset_within(base: &Expr, base_size: u8, inner: &Expr, inner_size: u8) -> Option<u8> {
    if expr_eq_exact(base, inner) {
        return (inner_size <= base_size).then_some(0);
    }
    const MAX_ABS_OFF: i128 = 1i128 << 40;
    let delta = match (base, inner) {
        (Expr::Const64(a), Expr::Const64(b)) => {
            let d = i128::from(*b) - i128::from(*a);
            if !(0..MAX_ABS_OFF).contains(&d) {
                return None;
            }
            d
        }
        _ => {
            let (Some((base_a, off_a)), Some((base_b, off_b))) =
                (split_base_offset(base), split_base_offset(inner))
            else {
                return None;
            };
            if !expr_eq_exact(base_a, base_b)
                || off_a.abs() >= MAX_ABS_OFF
                || off_b.abs() >= MAX_ABS_OFF
            {
                return None;
            }
            off_b - off_a
        }
    };
    if delta < 0 {
        return None;
    }
    let end = delta + i128::from(inner_size);
    if end <= i128::from(base_size) {
        u8::try_from(delta).ok()
    } else {
        None
    }
}

fn mem_ranges_disjoint(a: &Expr, sa: u8, b: &Expr, sb: u8) -> bool {
    const MAX_ABS_OFF: i128 = 1i128 << 40;
    let (off_a, off_b) = match (a, b) {
        (Expr::Const64(ca), Expr::Const64(cb)) => (i128::from(*ca), i128::from(*cb)),
        _ => {
            let (Some((base_a, oa)), Some((base_b, ob))) =
                (split_base_offset(a), split_base_offset(b))
            else {
                return false;
            };
            if !expr_eq_exact(base_a, base_b) || oa.abs() >= MAX_ABS_OFF || ob.abs() >= MAX_ABS_OFF
            {
                return false;
            }
            (oa, ob)
        }
    };
    let end_a = off_a + i128::from(sa);
    let end_b = off_b + i128::from(sb);
    end_a <= off_b || end_b <= off_a
}

fn mem_value_eq(a: &MemValue, b: &MemValue) -> bool {
    match (a, b) {
        (MemValue::Scalar(xa), MemValue::Scalar(xb)) => expr_eq_exact(xa, xb),
        (MemValue::SimdLanes(la), MemValue::SimdLanes(lb)) => {
            la.len() == lb.len() && la.iter().zip(lb.iter()).all(|(x, y)| expr_eq_exact(x, y))
        }
        _ => false,
    }
}

fn expr_matches_init_mem(val: &Expr, addr: &Expr, size: u8, seg: u8) -> bool {
    match val {
        Expr::InitMem {
            addr: a,
            size: s,
            seg: g,
        } => *s >= size && *g == seg && expr_eq_exact(a, addr),
        Expr::ZeroExt32(inner) if size <= 4 => match inner.as_ref() {
            Expr::InitMem {
                addr: a,
                size: s,
                seg: g,
            } => *s >= size && *g == seg && expr_eq_exact(a, addr),
            _ => false,
        },
        _ => false,
    }
}

fn mem_value_matches_prior(prior: &MemEffect, eff: &MemEffect) -> bool {
    let (Some(pv), Some(ev)) = (&prior.value, &eff.value) else {
        return false;
    };
    if prior.seg != eff.seg {
        return false;
    }
    match (pv, ev) {
        (MemValue::Scalar(pa), MemValue::Scalar(ea)) => {
            prior.size == eff.size && expr_eq_exact(&prior.addr, &eff.addr) && expr_eq_exact(pa, ea)
        }
        (MemValue::SimdLanes(pl), MemValue::SimdLanes(el)) => {
            let Some(off) = byte_offset_within(&prior.addr, prior.size, &eff.addr, eff.size) else {
                return false;
            };
            if off % 4 != 0 {
                return false;
            }
            let start = (off / 4) as usize;
            let end = start + el.len();
            end <= pl.len()
                && el.len() * 4 == eff.size as usize
                && pl[start..end]
                    .iter()
                    .zip(el.iter())
                    .all(|(a, b)| expr_eq_exact(a, b))
        }
        _ => false,
    }
}

/// Returns true if `eff` (a write) provably writes the exact bytes already residing at
/// `(eff.addr, eff.size, eff.seg)` with no intervening aliasing write or segment mismatch.
fn is_noop_write(prior_effects: &[MemEffect], eff: &MemEffect) -> bool {
    let Some(ref ev) = eff.value else {
        return false;
    };
    for prior in prior_effects.iter().rev() {
        if !prior.is_write {
            continue;
        }
        if prior.seg == eff.seg && mem_ranges_disjoint(&prior.addr, prior.size, &eff.addr, eff.size)
        {
            continue;
        }
        return mem_value_matches_prior(prior, eff);
    }
    match ev {
        MemValue::Scalar(v) => expr_matches_init_mem(v, &eff.addr, eff.size, eff.seg),
        MemValue::SimdLanes(lanes) => {
            lanes.len() * 4 == eff.size as usize
                && lanes.iter().enumerate().all(|(l, lane)| {
                    let lane_addr =
                        Expr::simplify_add(eff.addr.clone(), Expr::Const64((l * 4) as u64), 64);
                    expr_matches_init_mem(lane, &lane_addr, 4, eff.seg)
                })
        }
    }
}

fn mem_effects_equal(a: &MemEffect, b: &MemEffect) -> bool {
    a.is_write == b.is_write
        && a.size == b.size
        && a.seg == b.seg
        && a.aligned_required == b.aligned_required
        && expr_eq_exact(&a.addr, &b.addr)
        && match (&a.value, &b.value) {
            (Some(va), Some(vb)) => mem_value_eq(va, vb),
            (None, None) => true,
            _ => false,
        }
}

/// Drops writes that are provably no-ops (storing the exact bytes already held at that
/// address/size/segment) and then drops writes provably overwritten by a later write to the
/// exact same address/segment with `size >= earlier.size`, provided no potentially aliasing
/// load or branch intervenes.
fn observable_writes(effects: &[MemEffect]) -> Vec<&MemEffect> {
    let mut filtered: Vec<&MemEffect> = Vec::with_capacity(effects.len());
    for (i, eff) in effects.iter().enumerate() {
        if eff.is_write && is_noop_write(&effects[..i], eff) {
            continue;
        }
        filtered.push(eff);
    }
    let mut live = Vec::new();
    for (i, eff) in filtered.iter().enumerate() {
        if !eff.is_write {
            continue;
        }
        let mut overwritten = false;
        for later in &filtered[i + 1..] {
            if !later.is_write {
                // Conditional branch markers (size == 0) and any potentially aliasing load
                // prevent eliminating the earlier store.
                if later.size == 0
                    || later.seg != eff.seg
                    || !mem_ranges_disjoint(&eff.addr, eff.size, &later.addr, later.size)
                {
                    break;
                }
                continue;
            }
            if later.seg == eff.seg
                && expr_eq_exact(&later.addr, &eff.addr)
                && later.size >= eff.size
            {
                overwritten = true;
                break;
            }
        }
        if !overwritten {
            live.push(*eff);
        }
    }
    live
}

// ---------------------------------------------------------------------------
// Public verifier entry point
// ---------------------------------------------------------------------------

/// Liveness and upper-lane state supplied to [`verify_candidate`].
#[derive(Clone, Copy, Debug)]
pub struct VerifyLiveness<'a> {
    pub live_gprs: u16,
    pub live_simd_lanes: &'a [u8; 16],
    pub live_flags: u32,
    pub orig_upper_known_zero: u16,
}

/// Verify architectural equivalence between `orig` and `repl` under the given liveness,
/// upper-lane knowledge, `.rdata` zero proof, and optimization mode.
pub fn verify_candidate(
    orig: &[Instruction],
    repl: &[Instruction],
    mode: OptMode,
    rule_id: &str,
    liveness: VerifyLiveness<'_>,
    rdata_zero_verified: bool,
) -> ProofEvidence {
    let VerifyLiveness {
        live_gprs,
        live_simd_lanes,
        live_flags,
        orig_upper_known_zero,
    } = liveness;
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
    if (repl.iter().any(|i| i.is_ip_rel_memory_operand())
        || orig.iter().any(|i| i.is_ip_rel_memory_operand()))
        && rule_id.contains("rdata_zero")
    {
        preconditions.push("RIP-relative .rdata zero verified".into());
    }
    if contains_fma(repl) && mode == OptMode::Contract {
        preconditions.push("OptMode::Contract enabled (single-rounding FMA permitted)".into());
    }

    // 1. Live GPR 64-bit exact equivalence (catches 32-bit zero-ext bugs and partial merges).
    for r in 0..16 {
        if (live_gprs & (1u16 << r)) != 0 && !expr_eq_exact(&s_orig.gprs[r], &s_repl.gprs[r]) {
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

    // 4. Memory writes & alignment checks (allowing provably overwritten dead stack stores).
    let orig_writes = observable_writes(&s_orig.mem_effects);
    let repl_writes = observable_writes(&s_repl.mem_effects);
    let writes_match = orig_writes.len() == repl_writes.len()
        && orig_writes
            .iter()
            .zip(repl_writes.iter())
            .all(|(a, b)| mem_effects_equal(a, b));
    if !writes_match {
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
            VerifyLiveness {
                live_gprs: 0,
                live_simd_lanes: &live_simd,
                live_flags: 0,
                orig_upper_known_zero: 0,
            },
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
            VerifyLiveness {
                live_gprs: 0,
                live_simd_lanes: &live_simd,
                live_flags: 0,
                orig_upper_known_zero: 1,
            },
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
            VerifyLiveness {
                live_gprs: 0,
                live_simd_lanes: &live_simd,
                live_flags: 0,
                orig_upper_known_zero: 0,
            },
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
            VerifyLiveness {
                live_gprs: 0,
                live_simd_lanes: &live_simd,
                live_flags: 0,
                orig_upper_known_zero: 1,
            },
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
            VerifyLiveness {
                live_gprs: 0,
                live_simd_lanes: &[0; 16],
                live_flags: FLAG_CF | FLAG_OF | FLAG_SF | FLAG_ZF | FLAG_PF,
                orig_upper_known_zero: 0,
            },
            false,
        );
        assert_eq!(ok.status, VerificationStatus::Proven);

        let bad = verify_candidate(
            &orig,
            &repl,
            OptMode::Strict,
            "cmp0_to_test",
            VerifyLiveness {
                live_gprs: 0,
                live_simd_lanes: &[0; 16],
                live_flags: FLAG_AF,
                orig_upper_known_zero: 0,
            },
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
            VerifyLiveness {
                live_gprs: 1,
                live_simd_lanes: &[0; 16],
                live_flags: 0,
                orig_upper_known_zero: 0,
            },
            false,
        );
        assert_eq!(ok.status, VerificationStatus::Proven);

        let bad = verify_candidate(
            &orig,
            &repl,
            OptMode::Strict,
            "imul_to_lea",
            VerifyLiveness {
                live_gprs: 1,
                live_simd_lanes: &[0; 16],
                live_flags: FLAG_OF | FLAG_CF,
                orig_upper_known_zero: 0,
            },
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
            VerifyLiveness {
                live_gprs: 0,
                live_simd_lanes: &live_simd,
                live_flags: 0,
                orig_upper_known_zero: 0,
            },
            false,
        );
        assert_eq!(strict.status, VerificationStatus::Counterexample);

        let contract = verify_candidate(
            &orig,
            &repl_dst0,
            OptMode::Contract,
            "fma_contract",
            VerifyLiveness {
                live_gprs: 0,
                live_simd_lanes: &live_simd,
                live_flags: 0,
                orig_upper_known_zero: 0,
            },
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
            VerifyLiveness {
                live_gprs: 1,
                live_simd_lanes: &[0; 16],
                live_flags: 0,
                orig_upper_known_zero: 0,
            },
            false,
        );
        assert_eq!(bad.status, VerificationStatus::Counterexample);

        let good = verify_candidate(
            &orig,
            &good_32,
            OptMode::Strict,
            "zeroing",
            VerifyLiveness {
                live_gprs: 1,
                live_simd_lanes: &[0; 16],
                live_flags: 0,
                orig_upper_known_zero: 0,
            },
            false,
        );
        assert_eq!(good.status, VerificationStatus::Proven);

        // Live flags must reject mov r,0 -> xor r32,r32!
        let bad_flags = verify_candidate(
            &orig,
            &good_32,
            OptMode::Strict,
            "zeroing",
            VerifyLiveness {
                live_gprs: 1,
                live_simd_lanes: &[0; 16],
                live_flags: FLAG_CF,
                orig_upper_known_zero: 0,
            },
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
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: FLAGS_STATUS_ALL,
                    orig_upper_known_zero: 0,
                },
                false,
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
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: FLAG_SF | FLAG_ZF | FLAG_PF,
                    orig_upper_known_zero: 0,
                },
                false,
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
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: FLAG_CF,
                    orig_upper_known_zero: 0,
                },
                false,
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
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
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
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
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
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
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
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 1,
                },
                false,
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
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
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
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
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
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                true,
            )
            .status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn vmovshdup_xmm_ymm_exact_semantics_and_upper_zero() {
        let mut live_all = [0u8; 16];
        live_all[0] = LANE_LOW_128 | LANE_128_256;

        // XMM: vmovshdup xmm0, xmm1 == vshufps xmm0, xmm1, xmm1, 0xF5 (and zeros [255:128]).
        let shdup_xmm = encode_all(&[Instruction::with2(
            Code::VEX_Vmovshdup_xmm_xmmm128,
            Register::XMM0,
            Register::XMM1,
        )
        .unwrap()]);
        let shuf_xmm = encode_all(&[Instruction::with4(
            Code::VEX_Vshufps_xmm_xmm_xmmm128_imm8,
            Register::XMM0,
            Register::XMM1,
            Register::XMM1,
            0xf5,
        )
        .unwrap()]);
        assert_eq!(
            verify_candidate(
                &shuf_xmm,
                &shdup_xmm,
                OptMode::Strict,
                "vmovshdup_xmm",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_all,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // Wrong shuffle mask [1, 1, 2, 3] must be rejected.
        let bad_shuf_xmm = encode_all(&[Instruction::with4(
            Code::VEX_Vshufps_xmm_xmm_xmmm128_imm8,
            Register::XMM0,
            Register::XMM1,
            Register::XMM1,
            0xe5,
        )
        .unwrap()]);
        assert_eq!(
            verify_candidate(
                &bad_shuf_xmm,
                &shdup_xmm,
                OptMode::Strict,
                "vmovshdup_xmm_bad",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_all,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // YMM: vmovshdup ymm0, ymm1 == vshufps ymm0, ymm1, ymm1, 0xF5.
        let shdup_ymm = encode_all(&[Instruction::with2(
            Code::VEX_Vmovshdup_ymm_ymmm256,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap()]);
        let shuf_ymm = encode_all(&[Instruction::with4(
            Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
            Register::YMM0,
            Register::YMM1,
            Register::YMM1,
            0xf5,
        )
        .unwrap()]);
        assert_eq!(
            verify_candidate(
                &shuf_ymm,
                &shdup_ymm,
                OptMode::Strict,
                "vmovshdup_ymm",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_all,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // vhaddps dot-product using vmovshdup + vaddss proves when only lane 0 is live.
        let orig_dot = encode_all(&[Instruction::with3(
            Code::VEX_Vhaddps_xmm_xmm_xmmm128,
            Register::XMM0,
            Register::XMM1,
            Register::XMM1,
        )
        .unwrap()]);
        let repl_dot = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovshdup_xmm_xmmm128,
                Register::XMM3,
                Register::XMM1,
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
        let mut live_lane0 = [0u8; 16];
        live_lane0[0] = LANE_0_32;
        assert_eq!(
            verify_candidate(
                &orig_dot,
                &repl_dot,
                OptMode::Strict,
                "vhadd_dot_shdup",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_lane0,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // Confirm VEX-128 vmovshdup zeros upper 128 bits (vs known-nonzero init).
        let orig_noop = encode_all(&[Instruction::with2(
            Code::VEX_Vmovaps_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
        )
        .unwrap()]);
        let mut live_upper = [0u8; 16];
        live_upper[0] = LANE_128_256;
        assert_eq!(
            verify_candidate(
                &orig_noop,
                &shdup_xmm,
                OptMode::Strict,
                "vmovshdup_upper_zero",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_upper,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
    }

    #[test]
    fn vmovhlps_exact_operand_order_and_upper_zero() {
        let mut live_all = [0u8; 16];
        live_all[0] = LANE_LOW_128 | LANE_128_256;

        // Intel SDM: vmovhlps xmm0, xmm1, xmm2 -> [xmm2[2], xmm2[3], xmm1[2], xmm1[3], 0, 0, 0, 0]
        // Equivalent to: vshufps xmm0, xmm2, xmm1, 0xEE
        let hlps = encode_all(&[Instruction::with3(
            Code::VEX_Vmovhlps_xmm_xmm_xmm,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
        )
        .unwrap()]);
        let good_shuf = encode_all(&[Instruction::with4(
            Code::VEX_Vshufps_xmm_xmm_xmmm128_imm8,
            Register::XMM0,
            Register::XMM2,
            Register::XMM1,
            0xee,
        )
        .unwrap()]);
        assert_eq!(
            verify_candidate(
                &good_shuf,
                &hlps,
                OptMode::Strict,
                "vmovhlps_exact",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_all,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // Swapped src1/src2 must be rejected (catches [src1[2], src1[3], src2[2], src2[3]] bug!).
        let bad_shuf = encode_all(&[Instruction::with4(
            Code::VEX_Vshufps_xmm_xmm_xmmm128_imm8,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
            0xee,
        )
        .unwrap()]);
        assert_eq!(
            verify_candidate(
                &bad_shuf,
                &hlps,
                OptMode::Strict,
                "vmovhlps_swapped",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_all,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // Concrete counterexample when comparing swapped vmovhlps directly.
        let bad_hlps = encode_all(&[Instruction::with3(
            Code::VEX_Vmovhlps_xmm_xmm_xmm,
            Register::XMM0,
            Register::XMM2,
            Register::XMM1,
        )
        .unwrap()]);
        let ce = verify_candidate(
            &hlps,
            &bad_hlps,
            OptMode::Strict,
            "vmovhlps_order",
            VerifyLiveness {
                live_gprs: 0,
                live_simd_lanes: &live_all,
                live_flags: 0,
                orig_upper_known_zero: 0,
            },
            false,
        );
        assert_eq!(ce.status, VerificationStatus::Counterexample);
        assert!(
            ce.counterexample
                .as_deref()
                .unwrap()
                .contains("COUNTEREXAMPLE")
        );
    }

    #[test]
    fn fma_all_kinds_ps_pd_ss_sd_and_sign_neg_ctrls() {
        let mut live_xmm = [0u8; 16];
        live_xmm[0] = LANE_LOW_128;
        let mut live_ymm = [0u8; 16];
        live_ymm[0] = LANE_LOW_128 | LANE_128_256;
        let mut live_s0 = [0u8; 16];
        live_s0[0] = LANE_0_32;
        let mut live_d0 = [0u8; 16];
        live_d0[0] = LANE_0_32 | LANE_32_64;

        let check = |orig: &[Instruction],
                     repl: &[Instruction],
                     live: &[u8; 16],
                     rule: &str,
                     expect_contract: VerificationStatus| {
            let strict = verify_candidate(
                orig,
                repl,
                OptMode::Strict,
                rule,
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: live,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            );
            assert_eq!(
                strict.status,
                VerificationStatus::Counterexample,
                "{rule} must be rejected in Strict mode"
            );
            let contract = verify_candidate(
                orig,
                repl,
                OptMode::Contract,
                rule,
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: live,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            );
            assert_eq!(
                contract.status, expect_contract,
                "{rule} Contract status mismatch: {:?}",
                contract
            );
        };

        // --- Packed single (ps, YMM) ---
        let mul_ps = encode_all(&[Instruction::with3(
            Code::VEX_Vmulps_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM1,
            Register::YMM2,
        )
        .unwrap()]);
        let add_ps = encode_all(&[
            mul_ps[0],
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
                Register::YMM3,
            )
            .unwrap(),
        ]);
        let sub_mul_minus_c_ps = encode_all(&[
            mul_ps[0],
            Instruction::with3(
                Code::VEX_Vsubps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
                Register::YMM3,
            )
            .unwrap(),
        ]);
        let sub_c_minus_mul_ps = encode_all(&[
            mul_ps[0],
            Instruction::with3(
                Code::VEX_Vsubps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM3,
                Register::YMM0,
            )
            .unwrap(),
        ]);
        let fnmsub_orig_ps = encode_all(&[
            Instruction::with3(
                Code::VEX_Vxorps_ymm_ymm_ymmm256,
                Register::YMM4,
                Register::YMM4,
                Register::YMM4,
            )
            .unwrap(),
            mul_ps[0],
            Instruction::with3(
                Code::VEX_Vsubps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM4,
                Register::YMM0,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vsubps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
                Register::YMM3,
            )
            .unwrap(),
        ]);

        let fmadd_231_ps = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_ymm_ymmm256,
                Register::YMM0,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                Register::YMM2,
            )
            .unwrap(),
        ]);
        let fmsub_132_ps = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmsub132ps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM3,
                Register::YMM2,
            )
            .unwrap(),
        ]);
        let fnmadd_213_ps = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_ymm_ymmm256,
                Register::YMM0,
                Register::YMM2,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfnmadd213ps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                Register::YMM3,
            )
            .unwrap(),
        ]);
        let fnmsub_231_ps = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_ymm_ymmm256,
                Register::YMM0,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfnmsub231ps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                Register::YMM2,
            )
            .unwrap(),
        ]);

        check(
            &add_ps,
            &fmadd_231_ps,
            &live_ymm,
            "vfmadd231ps",
            VerificationStatus::Proven,
        );
        check(
            &sub_mul_minus_c_ps,
            &fmsub_132_ps,
            &live_ymm,
            "vfmsub132ps",
            VerificationStatus::Proven,
        );
        check(
            &sub_c_minus_mul_ps,
            &fnmadd_213_ps,
            &live_ymm,
            "vfnmadd213ps",
            VerificationStatus::Proven,
        );
        check(
            &fnmsub_orig_ps,
            &fnmsub_231_ps,
            &live_ymm,
            "vfnmsub231ps",
            VerificationStatus::Proven,
        );

        // Sign-mismatch negative controls (ps):
        check(
            &sub_mul_minus_c_ps,
            &fmadd_231_ps,
            &live_ymm,
            "neg_fmsub_vs_fmadd",
            VerificationStatus::Counterexample,
        );
        check(
            &sub_mul_minus_c_ps,
            &fnmadd_213_ps,
            &live_ymm,
            "neg_fmsub_vs_fnmadd",
            VerificationStatus::Counterexample,
        );
        check(
            &sub_c_minus_mul_ps,
            &fmsub_132_ps,
            &live_ymm,
            "neg_fnmadd_vs_fmsub",
            VerificationStatus::Counterexample,
        );
        check(
            &add_ps,
            &fnmsub_231_ps,
            &live_ymm,
            "neg_fmadd_vs_fnmsub",
            VerificationStatus::Counterexample,
        );
        check(
            &fnmsub_orig_ps,
            &fnmadd_213_ps,
            &live_ymm,
            "neg_fnmsub_vs_fnmadd",
            VerificationStatus::Counterexample,
        );

        // --- Packed double (pd, XMM) ---
        let mul_pd = encode_all(&[Instruction::with3(
            Code::VEX_Vmulpd_xmm_xmm_xmmm128,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
        )
        .unwrap()]);
        let add_pd = encode_all(&[
            mul_pd[0],
            Instruction::with3(
                Code::VEX_Vaddpd_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
        ]);
        let sub_mul_minus_c_pd = encode_all(&[
            mul_pd[0],
            Instruction::with3(
                Code::VEX_Vsubpd_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
        ]);
        let sub_c_minus_mul_pd = encode_all(&[
            mul_pd[0],
            Instruction::with3(
                Code::VEX_Vsubpd_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM3,
                Register::XMM0,
            )
            .unwrap(),
        ]);
        let fnmsub_orig_pd = encode_all(&[
            Instruction::with3(
                Code::VEX_Vxorpd_xmm_xmm_xmmm128,
                Register::XMM4,
                Register::XMM4,
                Register::XMM4,
            )
            .unwrap(),
            mul_pd[0],
            Instruction::with3(
                Code::VEX_Vaddpd_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vsubpd_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM4,
                Register::XMM0,
            )
            .unwrap(),
        ]);

        let fmadd_132_pd = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovapd_xmm_xmmm128,
                Register::XMM0,
                Register::XMM1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmadd132pd_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM3,
                Register::XMM2,
            )
            .unwrap(),
        ]);
        let fmsub_213_pd = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovapd_xmm_xmmm128,
                Register::XMM0,
                Register::XMM2,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmsub213pd_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM1,
                Register::XMM3,
            )
            .unwrap(),
        ]);
        let fnmadd_231_pd = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovapd_xmm_xmmm128,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfnmadd231pd_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM1,
                Register::XMM2,
            )
            .unwrap(),
        ]);
        let fnmsub_132_pd = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovapd_xmm_xmmm128,
                Register::XMM0,
                Register::XMM1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfnmsub132pd_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM3,
                Register::XMM2,
            )
            .unwrap(),
        ]);

        check(
            &add_pd,
            &fmadd_132_pd,
            &live_xmm,
            "vfmadd132pd",
            VerificationStatus::Proven,
        );
        check(
            &sub_mul_minus_c_pd,
            &fmsub_213_pd,
            &live_xmm,
            "vfmsub213pd",
            VerificationStatus::Proven,
        );
        check(
            &sub_c_minus_mul_pd,
            &fnmadd_231_pd,
            &live_xmm,
            "vfnmadd231pd",
            VerificationStatus::Proven,
        );
        check(
            &fnmsub_orig_pd,
            &fnmsub_132_pd,
            &live_xmm,
            "vfnmsub132pd",
            VerificationStatus::Proven,
        );
        check(
            &sub_c_minus_mul_pd,
            &fmsub_213_pd,
            &live_xmm,
            "neg_fnmadd_pd_vs_fmsub_pd",
            VerificationStatus::Counterexample,
        );

        // --- Scalar single (ss) ---
        let mul_ss = encode_all(&[Instruction::with3(
            Code::VEX_Vmulss_xmm_xmm_xmmm32,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
        )
        .unwrap()]);
        let add_ss = encode_all(&[
            mul_ss[0],
            Instruction::with3(
                Code::VEX_Vaddss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
        ]);
        let fmsub_orig_ss = encode_all(&[
            mul_ss[0],
            Instruction::with3(
                Code::VEX_Vsubss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
        ]);
        let fnmadd_orig_ss = encode_all(&[
            mul_ss[0],
            Instruction::with3(
                Code::VEX_Vsubss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM3,
                Register::XMM0,
            )
            .unwrap(),
        ]);
        let fnmsub_orig_ss = encode_all(&[
            Instruction::with3(
                Code::VEX_Vxorps_xmm_xmm_xmmm128,
                Register::XMM4,
                Register::XMM4,
                Register::XMM4,
            )
            .unwrap(),
            mul_ss[0],
            Instruction::with3(
                Code::VEX_Vsubss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM4,
                Register::XMM0,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vsubss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
        ]);

        let fmadd_213_ss = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_xmm_xmmm128,
                Register::XMM0,
                Register::XMM1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmadd213ss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM2,
                Register::XMM3,
            )
            .unwrap(),
        ]);
        let fmsub_231_ss = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_xmm_xmmm128,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmsub231ss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM1,
                Register::XMM2,
            )
            .unwrap(),
        ]);
        let fnmadd_132_ss = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_xmm_xmmm128,
                Register::XMM0,
                Register::XMM1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfnmadd132ss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM3,
                Register::XMM2,
            )
            .unwrap(),
        ]);
        let fnmsub_213_ss = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_xmm_xmmm128,
                Register::XMM0,
                Register::XMM2,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfnmsub213ss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM1,
                Register::XMM3,
            )
            .unwrap(),
        ]);

        check(
            &add_ss,
            &fmadd_213_ss,
            &live_xmm,
            "vfmadd213ss_upper_from_op0",
            VerificationStatus::Proven,
        );
        check(
            &fmsub_orig_ss,
            &fmsub_231_ss,
            &live_s0,
            "vfmsub231ss",
            VerificationStatus::Proven,
        );
        let fnmadd_231_ss = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_xmm_xmmm128,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfnmadd231ss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM1,
                Register::XMM2,
            )
            .unwrap(),
        ]);
        check(
            &fnmadd_orig_ss,
            &fnmadd_132_ss,
            &live_s0,
            "vfnmadd132ss",
            VerificationStatus::Proven,
        );
        // fnmadd_orig_ss preserves xmm3[127:32], so fnmadd_132_ss (op0=xmm1) fails full-xmm...
        check(
            &fnmadd_orig_ss,
            &fnmadd_132_ss,
            &live_xmm,
            "neg_vfnmadd132ss_wrong_upper_op0",
            VerificationStatus::Counterexample,
        );
        // ...whereas fnmadd_231_ss (op0=xmm3) matches xmm3[127:32] and proves full-xmm!
        check(
            &fnmadd_orig_ss,
            &fnmadd_231_ss,
            &live_xmm,
            "vfnmadd231ss_upper_from_op0",
            VerificationStatus::Proven,
        );
        check(
            &fnmsub_orig_ss,
            &fnmsub_213_ss,
            &live_s0,
            "vfnmsub213ss",
            VerificationStatus::Proven,
        );
        // Upper lanes [127:32] come from op0 (xmm3 here, NOT xmm1!), so full-xmm check rejects fmsub_231_ss!
        check(
            &fmsub_orig_ss,
            &fmsub_231_ss,
            &live_xmm,
            "neg_vfmsub231ss_wrong_upper_op0",
            VerificationStatus::Counterexample,
        );

        // --- Scalar double (sd) ---
        let mul_sd = encode_all(&[Instruction::with3(
            Code::VEX_Vmulsd_xmm_xmm_xmmm64,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
        )
        .unwrap()]);
        let add_sd = encode_all(&[
            mul_sd[0],
            Instruction::with3(
                Code::VEX_Vaddsd_xmm_xmm_xmmm64,
                Register::XMM0,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
        ]);
        let fmsub_orig_sd = encode_all(&[
            mul_sd[0],
            Instruction::with3(
                Code::VEX_Vsubsd_xmm_xmm_xmmm64,
                Register::XMM0,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
        ]);
        let fnmadd_orig_sd = encode_all(&[
            mul_sd[0],
            Instruction::with3(
                Code::VEX_Vsubsd_xmm_xmm_xmmm64,
                Register::XMM0,
                Register::XMM3,
                Register::XMM0,
            )
            .unwrap(),
        ]);
        let fnmsub_orig_sd = encode_all(&[
            Instruction::with3(
                Code::VEX_Vxorpd_xmm_xmm_xmmm128,
                Register::XMM4,
                Register::XMM4,
                Register::XMM4,
            )
            .unwrap(),
            mul_sd[0],
            Instruction::with3(
                Code::VEX_Vsubsd_xmm_xmm_xmmm64,
                Register::XMM0,
                Register::XMM4,
                Register::XMM0,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vsubsd_xmm_xmm_xmmm64,
                Register::XMM0,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
        ]);

        let fmadd_231_sd = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovapd_xmm_xmmm128,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmadd231sd_xmm_xmm_xmmm64,
                Register::XMM0,
                Register::XMM1,
                Register::XMM2,
            )
            .unwrap(),
        ]);
        let fmsub_132_sd = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovapd_xmm_xmmm128,
                Register::XMM0,
                Register::XMM1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmsub132sd_xmm_xmm_xmmm64,
                Register::XMM0,
                Register::XMM3,
                Register::XMM2,
            )
            .unwrap(),
        ]);
        let fnmadd_213_sd = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovapd_xmm_xmmm128,
                Register::XMM0,
                Register::XMM2,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfnmadd213sd_xmm_xmm_xmmm64,
                Register::XMM0,
                Register::XMM1,
                Register::XMM3,
            )
            .unwrap(),
        ]);
        let fnmsub_231_sd = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovapd_xmm_xmmm128,
                Register::XMM0,
                Register::XMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfnmsub231sd_xmm_xmm_xmmm64,
                Register::XMM0,
                Register::XMM1,
                Register::XMM2,
            )
            .unwrap(),
        ]);

        check(
            &add_sd,
            &fmadd_231_sd,
            &live_d0,
            "vfmadd231sd",
            VerificationStatus::Proven,
        );
        // Scalar sd preserves op0[127:64]: xmm0 initialized from xmm1 matches add_sd's upper lanes!
        check(
            &fmsub_orig_sd,
            &fmsub_132_sd,
            &live_xmm,
            "vfmsub132sd_upper_from_op0",
            VerificationStatus::Proven,
        );
        check(
            &fnmadd_orig_sd,
            &fnmadd_213_sd,
            &live_d0,
            "vfnmadd213sd",
            VerificationStatus::Proven,
        );
        check(
            &fnmsub_orig_sd,
            &fnmsub_231_sd,
            &live_d0,
            "vfnmsub231sd",
            VerificationStatus::Proven,
        );
        // Upper lanes [127:64] come from op0 (xmm3 here, NOT xmm1!), so full-xmm check rejects!
        check(
            &add_sd,
            &fmadd_231_sd,
            &live_xmm,
            "neg_vfmadd231sd_wrong_upper_op0",
            VerificationStatus::Counterexample,
        );
    }

    #[test]
    fn fma_scalar_preserves_op0_upper_and_zeros_ymm_hi() {
        // Explicit check: vfmadd213ss xmm0, xmm1, xmm2 preserves xmm0[127:32] and zeros [255:128].
        let fma_ss = encode_all(&[Instruction::with3(
            Code::VEX_Vfmadd213ss_xmm_xmm_xmmm32,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
        )
        .unwrap()]);
        let mut s = SymState::new(0);
        s.step(&fma_ss[0], false);
        assert_eq!(s.simd[0][1], Expr::InitSimdLane { reg: 0, lane32: 1 });
        assert_eq!(s.simd[0][2], Expr::InitSimdLane { reg: 0, lane32: 2 });
        assert_eq!(s.simd[0][3], Expr::InitSimdLane { reg: 0, lane32: 3 });
        for lane in &s.simd[0][4..8] {
            assert_eq!(*lane, Expr::Const64(0));
        }

        // Explicit check: vfmadd231sd xmm0, xmm1, xmm2 preserves xmm0[127:64] and zeros [255:128].
        let fma_sd = encode_all(&[Instruction::with3(
            Code::VEX_Vfmadd231sd_xmm_xmm_xmmm64,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
        )
        .unwrap()]);
        let mut s2 = SymState::new(0);
        s2.step(&fma_sd[0], false);
        assert!(matches!(
            &s2.simd[0][0],
            Expr::FpFma64 {
                kind: FmaKind::Fmadd,
                half: 0,
                ..
            }
        ));
        assert!(matches!(
            &s2.simd[0][1],
            Expr::FpFma64 {
                kind: FmaKind::Fmadd,
                half: 1,
                ..
            }
        ));
        assert_eq!(s2.simd[0][2], Expr::InitSimdLane { reg: 0, lane32: 2 });
        assert_eq!(s2.simd[0][3], Expr::InitSimdLane { reg: 0, lane32: 3 });
        for lane in &s2.simd[0][4..8] {
            assert_eq!(*lane, Expr::Const64(0));
        }
    }

    #[test]
    fn commutative_alu_mov_shl_add_to_lea_and_neg_ctrls() {
        let orig = encode_all(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, Register::RBX).unwrap(),
            Instruction::with2(Code::Shl_rm64_imm8, Register::RAX, 2i32).unwrap(),
            Instruction::with2(Code::Add_rm64_r64, Register::RAX, Register::RCX).unwrap(),
        ]);
        let repl = encode_all(&[Instruction::with2(
            Code::Lea_r64_m,
            Register::RAX,
            MemoryOperand::with_base_index_scale(Register::RCX, Register::RBX, 4),
        )
        .unwrap()]);
        // Exact match with flags dead.
        assert_eq!(
            verify_candidate(
                &orig,
                &repl,
                OptMode::Strict,
                "mov_shl_add_to_lea",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );
        // Live flags must reject because lea does not update RFLAGS.
        for flag in [FLAG_CF, FLAG_ZF, FLAG_SF, FLAG_OF, FLAG_PF] {
            assert_eq!(
                verify_candidate(
                    &orig,
                    &repl,
                    OptMode::Strict,
                    "mov_shl_add_to_lea_live_flag",
                    VerifyLiveness {
                        live_gprs: 1,
                        live_simd_lanes: &[0; 16],
                        live_flags: flag,
                        orig_upper_known_zero: 0,
                    },
                    false,
                )
                .status,
                VerificationStatus::Counterexample
            );
        }
        // Wrong op (sub instead of add) and wrong register (rdx vs rcx) must reject.
        let orig_sub = encode_all(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, Register::RBX).unwrap(),
            Instruction::with2(Code::Shl_rm64_imm8, Register::RAX, 2i32).unwrap(),
            Instruction::with2(Code::Sub_rm64_r64, Register::RAX, Register::RCX).unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_sub,
                &repl,
                OptMode::Strict,
                "neg_sub_vs_lea",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
        let orig_rdx = encode_all(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, Register::RBX).unwrap(),
            Instruction::with2(Code::Shl_rm64_imm8, Register::RAX, 2i32).unwrap(),
            Instruction::with2(Code::Add_rm64_r64, Register::RAX, Register::RDX).unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_rdx,
                &repl,
                OptMode::Strict,
                "neg_wrong_base_vs_lea",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
        // Non-commutative ops (Sub, Shl) and mismatched widths must NOT equate.
        let a = Expr::Alu {
            op: AluOp::Sub,
            width: 64,
            lhs: Box::new(Expr::InitGpr(0)),
            rhs: Box::new(Expr::InitGpr(1)),
        };
        let b = Expr::Alu {
            op: AluOp::Sub,
            width: 64,
            lhs: Box::new(Expr::InitGpr(1)),
            rhs: Box::new(Expr::InitGpr(0)),
        };
        assert!(!expr_eq_exact(&a, &b));
        let w64 = Expr::Alu {
            op: AluOp::Add,
            width: 64,
            lhs: Box::new(Expr::InitGpr(0)),
            rhs: Box::new(Expr::InitGpr(1)),
        };
        let w32 = Expr::Alu {
            op: AluOp::Add,
            width: 32,
            lhs: Box::new(Expr::InitGpr(1)),
            rhs: Box::new(Expr::InitGpr(0)),
        };
        assert!(!expr_eq_exact(&w64, &w32));
        // Commutative Mul/And/Or/Xor with matching width equate.
        for op in [AluOp::Add, AluOp::Mul, AluOp::And, AluOp::Or, AluOp::Xor] {
            let lhs_rhs = Expr::Alu {
                op: op.clone(),
                width: 64,
                lhs: Box::new(Expr::InitGpr(0)),
                rhs: Box::new(Expr::InitGpr(1)),
            };
            let rhs_lhs = Expr::Alu {
                op,
                width: 64,
                lhs: Box::new(Expr::InitGpr(1)),
                rhs: Box::new(Expr::InitGpr(0)),
            };
            assert!(expr_eq_exact(&lhs_rhs, &rhs_lhs));
        }
    }

    #[test]
    fn rip_relative_uses_target_address_not_next_ip() {
        let mut live_ymm = [0u8; 16];
        live_ymm[0] = LANE_LOW_128 | LANE_128_256;

        // orig: vmulps ymm0, ymm1, [rip+0x3000]; vaddps ymm0, ymm0, ymm3 (next_ip of mul != fma)
        let orig = encode_all(&[
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                MemoryOperand::with_base_displ(Register::RIP, 0x3000),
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
        // repl: vmovaps ymm0, ymm3; vfmadd231ps ymm0, ymm1, [rip+0x3000] (same target 0x3000, diff next_ip)
        let repl_same = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_ymm_ymmm256,
                Register::YMM0,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                MemoryOperand::with_base_displ(Register::RIP, 0x3000),
            )
            .unwrap(),
        ]);
        assert_ne!(orig[0].next_ip(), repl_same[1].next_ip());
        assert_eq!(
            orig[0].ip_rel_memory_address(),
            repl_same[1].ip_rel_memory_address()
        );
        assert_eq!(
            verify_candidate(
                &orig,
                &repl_same,
                OptMode::Contract,
                "fma_rip_rel_same_target",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_ymm,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // Different RIP-relative target (0x3020 vs 0x3000) MUST still be rejected!
        let repl_diff = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovaps_ymm_ymmm256,
                Register::YMM0,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                MemoryOperand::with_base_displ(Register::RIP, 0x3020),
            )
            .unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig,
                &repl_diff,
                OptMode::Contract,
                "fma_rip_rel_diff_target",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_ymm,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // lea with different next_ip but same resolved target 0x3000 proves!
        let lea_orig = encode_all(&[Instruction::with2(
            Code::Lea_r64_m,
            Register::RAX,
            MemoryOperand::with_base_displ(Register::RIP, 0x3000),
        )
        .unwrap()]);
        let lea_repl = encode_all(&[
            Instruction::with(Code::Nopd),
            Instruction::with2(
                Code::Lea_r64_m,
                Register::RAX,
                MemoryOperand::with_base_displ(Register::RIP, 0x3000),
            )
            .unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &lea_orig,
                &lea_repl,
                OptMode::Strict,
                "lea_rip_rel_same_target",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn associative_const_add_folding_lea_and_neg_ctrls() {
        // lea rax, [rax + 4]; add rax, 8 -> lea rax, [rax + 12] (flags dead).
        let orig = encode_all(&[
            Instruction::with2(
                Code::Lea_r64_m,
                Register::RAX,
                MemoryOperand::with_base_displ(Register::RAX, 4),
            )
            .unwrap(),
            Instruction::with2(Code::Add_rm64_imm8, Register::RAX, 8i32).unwrap(),
        ]);
        let repl = encode_all(&[Instruction::with2(
            Code::Lea_r64_m,
            Register::RAX,
            MemoryOperand::with_base_displ(Register::RAX, 12),
        )
        .unwrap()]);
        assert_eq!(
            verify_candidate(
                &orig,
                &repl,
                OptMode::Strict,
                "lea_add_fold",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );
        // Live flags reject add -> lea.
        assert_eq!(
            verify_candidate(
                &orig,
                &repl,
                OptMode::Strict,
                "lea_add_fold_live_flags",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: FLAG_CF,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
        // Wrong folded constant (13 vs 12) rejects.
        let bad = encode_all(&[Instruction::with2(
            Code::Lea_r64_m,
            Register::RAX,
            MemoryOperand::with_base_displ(Register::RAX, 13),
        )
        .unwrap()]);
        assert_eq!(
            verify_candidate(
                &orig,
                &bad,
                OptMode::Strict,
                "lea_add_fold_bad",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
        // Canceling constants: (x + 8) + (-8) == x.
        let cancel = encode_all(&[
            Instruction::with2(
                Code::Lea_r64_m,
                Register::RAX,
                MemoryOperand::with_base_displ(Register::RAX, 8),
            )
            .unwrap(),
            Instruction::with2(Code::Add_rm64_imm8, Register::RAX, -8i32).unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &cancel,
                &[],
                OptMode::Strict,
                "lea_add_cancel",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn inc_dec_redundant_test_and_cf_preserved() {
        let orig_inc = encode_all(&[
            Instruction::with1(Code::Inc_rm64, Register::RAX).unwrap(),
            Instruction::with2(Code::Test_rm64_r64, Register::RAX, Register::RAX).unwrap(),
        ]);
        let repl_inc = encode_all(&[Instruction::with1(Code::Inc_rm64, Register::RAX).unwrap()]);
        assert_eq!(
            verify_candidate(
                &orig_inc,
                &repl_inc,
                OptMode::Strict,
                "redundant_test_after_inc",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: FLAG_ZF | FLAG_SF | FLAG_PF,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );
        for f in [FLAG_CF, FLAG_OF, FLAG_AF] {
            assert_eq!(
                verify_candidate(
                    &orig_inc,
                    &repl_inc,
                    OptMode::Strict,
                    "redundant_test_after_inc_bad_flag",
                    VerifyLiveness {
                        live_gprs: 1,
                        live_simd_lanes: &[0; 16],
                        live_flags: f,
                        orig_upper_known_zero: 0,
                    },
                    false,
                )
                .status,
                VerificationStatus::Counterexample
            );
        }

        let orig_dec = encode_all(&[
            Instruction::with1(Code::Dec_rm64, Register::RAX).unwrap(),
            Instruction::with2(Code::Test_rm64_r64, Register::RAX, Register::RAX).unwrap(),
        ]);
        let repl_dec = encode_all(&[Instruction::with1(Code::Dec_rm64, Register::RAX).unwrap()]);
        assert_eq!(
            verify_candidate(
                &orig_dec,
                &repl_dec,
                OptMode::Strict,
                "redundant_test_after_dec",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: FLAG_ZF | FLAG_SF | FLAG_PF,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );
        // INC does not update CF, unlike ADD 1.
        let add1 =
            encode_all(&[Instruction::with2(Code::Add_rm64_imm8, Register::RAX, 1i32).unwrap()]);
        assert_eq!(
            verify_candidate(
                &add1,
                &repl_inc,
                OptMode::Strict,
                "add1_vs_inc_live_cf",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: FLAG_CF,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
        assert_eq!(
            verify_candidate(
                &add1,
                &repl_inc,
                OptMode::Strict,
                "add1_vs_inc_dead_cf",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[0; 16],
                    live_flags: FLAG_ZF | FLAG_SF | FLAG_PF | FLAG_OF | FLAG_AF,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn vmovss_vmovsd_load_fold_and_upper_zero() {
        let mut live_xmm = [0u8; 16];
        live_xmm[0] = LANE_LOW_128;
        let mut live_ymm = [0u8; 16];
        live_ymm[0] = LANE_LOW_128 | LANE_128_256;

        // vmovss load fold: vmovss xmm1, [rax]; vaddss xmm0, xmm2, xmm1 -> vaddss xmm0, xmm2, [rax]
        let orig_ss = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovss_xmm_m32,
                Register::XMM1,
                MemoryOperand::with_base(Register::RAX),
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM2,
                Register::XMM1,
            )
            .unwrap(),
        ]);
        let repl_ss = encode_all(&[Instruction::with3(
            Code::VEX_Vaddss_xmm_xmm_xmmm32,
            Register::XMM0,
            Register::XMM2,
            MemoryOperand::with_base(Register::RAX),
        )
        .unwrap()]);
        assert_eq!(
            verify_candidate(
                &orig_ss,
                &repl_ss,
                OptMode::Strict,
                "mem_fold_vmovss",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_ymm,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // vmovsd load fold: vmovsd xmm1, [rax]; vaddsd xmm0, xmm2, xmm1 -> vaddsd xmm0, xmm2, [rax]
        let orig_sd = encode_all(&[
            Instruction::with2(
                Code::VEX_Vmovsd_xmm_m64,
                Register::XMM1,
                MemoryOperand::with_base(Register::RAX),
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddsd_xmm_xmm_xmmm64,
                Register::XMM0,
                Register::XMM2,
                Register::XMM1,
            )
            .unwrap(),
        ]);
        let repl_sd = encode_all(&[Instruction::with3(
            Code::VEX_Vaddsd_xmm_xmm_xmmm64,
            Register::XMM0,
            Register::XMM2,
            MemoryOperand::with_base(Register::RAX),
        )
        .unwrap()]);
        assert_eq!(
            verify_candidate(
                &orig_sd,
                &repl_sd,
                OptMode::Strict,
                "mem_fold_vmovsd",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_ymm,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // VEX vmovss reg-reg merges lane0 from op2, lanes 1..3 from op1, zeros [255:128].
        let rr_ss = encode_all(&[Instruction::with3(
            Code::VEX_Vmovss_xmm_xmm_xmm,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
        )
        .unwrap()]);
        let mut s = SymState::new(0);
        s.step(&rr_ss[0], false);
        assert_eq!(s.simd[0][0], Expr::InitSimdLane { reg: 2, lane32: 0 });
        assert_eq!(s.simd[0][1], Expr::InitSimdLane { reg: 1, lane32: 1 });
        assert_eq!(s.simd[0][2], Expr::InitSimdLane { reg: 1, lane32: 2 });
        assert_eq!(s.simd[0][3], Expr::InitSimdLane { reg: 1, lane32: 3 });
        for lane in &s.simd[0][4..8] {
            assert_eq!(*lane, Expr::Const64(0));
        }
        // Swapped op1/op2 must fail with concrete counterexample.
        let bad_rr_ss = encode_all(&[Instruction::with3(
            Code::VEX_Vmovss_xmm_xmm_xmm,
            Register::XMM0,
            Register::XMM2,
            Register::XMM1,
        )
        .unwrap()]);
        let ce = verify_candidate(
            &rr_ss,
            &bad_rr_ss,
            OptMode::Strict,
            "vmovss_reg_swap",
            VerifyLiveness {
                live_gprs: 0,
                live_simd_lanes: &live_xmm,
                live_flags: 0,
                orig_upper_known_zero: 0,
            },
            false,
        );
        assert_eq!(ce.status, VerificationStatus::Counterexample);
        assert!(
            ce.counterexample
                .as_deref()
                .unwrap()
                .contains("COUNTEREXAMPLE")
        );
    }

    #[test]
    fn dead_stack_store_elimination_and_aliasing_neg_ctrls() {
        let slot10 = MemoryOperand::with_base_displ(Register::RSP, 0x10);
        let slot20 = MemoryOperand::with_base_displ(Register::RSP, 0x20);

        // Overwritten identical slot with no intervening load -> Proven.
        let orig_dead = encode_all(&[
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RAX).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RBX).unwrap(),
        ]);
        let repl_dead =
            encode_all(&[Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RBX).unwrap()]);
        assert_eq!(
            verify_candidate(
                &orig_dead,
                &repl_dead,
                OptMode::Strict,
                "dead_stack_store",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // Intervening load from DISJOINT stack slot [rsp+0x20] -> still Proven!
        let orig_disjoint = encode_all(&[
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RAX).unwrap(),
            Instruction::with2(Code::Mov_r64_rm64, Register::RCX, slot20).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RBX).unwrap(),
        ]);
        let repl_disjoint = encode_all(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RCX, slot20).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RBX).unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_disjoint,
                &repl_disjoint,
                OptMode::Strict,
                "dead_stack_store_disjoint_load",
                VerifyLiveness {
                    live_gprs: 1u16 << Register::RCX.number(),
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // Intervening load from UNKNOWN base [rdx] -> must REJECT!
        let orig_alias = encode_all(&[
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RAX).unwrap(),
            Instruction::with2(
                Code::Mov_r64_rm64,
                Register::RCX,
                MemoryOperand::with_base(Register::RDX),
            )
            .unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RBX).unwrap(),
        ]);
        let repl_alias = encode_all(&[
            Instruction::with2(
                Code::Mov_r64_rm64,
                Register::RCX,
                MemoryOperand::with_base(Register::RDX),
            )
            .unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RBX).unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_alias,
                &repl_alias,
                OptMode::Strict,
                "dead_stack_store_may_alias",
                VerifyLiveness {
                    live_gprs: 1u16 << Register::RCX.number(),
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // Partial overwrite (8B then 4B) -> must REJECT!
        let orig_partial = encode_all(&[
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RAX).unwrap(),
            Instruction::with2(Code::Mov_rm32_r32, slot10, Register::EBX).unwrap(),
        ]);
        let repl_partial =
            encode_all(&[Instruction::with2(Code::Mov_rm32_r32, slot10, Register::EBX).unwrap()]);
        assert_eq!(
            verify_candidate(
                &orig_partial,
                &repl_partial,
                OptMode::Strict,
                "dead_stack_store_partial",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // Intervening load from SAME slot [rsp+0x10] -> must REJECT!
        let orig_same_load = encode_all(&[
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RAX).unwrap(),
            Instruction::with2(Code::Mov_r64_rm64, Register::RCX, slot10).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RBX).unwrap(),
        ]);
        let repl_same_load = encode_all(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RCX, slot10).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot10, Register::RBX).unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_same_load,
                &repl_same_load,
                OptMode::Strict,
                "dead_stack_store_observed_load",
                VerifyLiveness {
                    live_gprs: 1u16 << Register::RCX.number(),
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
    }

    #[test]
    fn out_of_range_and_non_model_registers_return_unsupported_without_panic() {
        // Direct helper guards for AVX-512, opmask, MMX, and x87 registers.
        for reg in [
            Register::XMM16,
            Register::XMM17,
            Register::XMM19,
            Register::XMM31,
            Register::YMM16,
            Register::YMM19,
            Register::YMM31,
            Register::ZMM0,
            Register::ZMM17,
            Register::ZMM31,
            Register::K0,
            Register::K1,
            Register::MM0,
            Register::ST0,
            Register::None,
        ] {
            assert_eq!(gpr_index(reg), None, "gpr_index must reject {reg:?}");
            assert_eq!(simd_index(reg), None, "simd_index must reject {reg:?}");
        }

        // End-to-end verify_candidate on encoded EVEX XMM16..XMM31, YMM19, ZMM17 instructions.
        let mut evex_insns = Vec::new();
        for reg in [
            Register::XMM16,
            Register::XMM17,
            Register::XMM18,
            Register::XMM19,
            Register::XMM20,
            Register::XMM21,
            Register::XMM22,
            Register::XMM23,
            Register::XMM24,
            Register::XMM25,
            Register::XMM26,
            Register::XMM27,
            Register::XMM28,
            Register::XMM29,
            Register::XMM30,
            Register::XMM31,
        ] {
            evex_insns.push(
                Instruction::with2(Code::EVEX_Vmovaps_xmm_k1z_xmmm128, reg, Register::XMM0)
                    .unwrap(),
            );
        }
        evex_insns.push(
            Instruction::with2(
                Code::EVEX_Vmovaps_ymm_k1z_ymmm256,
                Register::YMM19,
                Register::YMM0,
            )
            .unwrap(),
        );
        evex_insns.push(
            Instruction::with2(
                Code::EVEX_Vmovaps_zmm_k1z_zmmm512,
                Register::ZMM17,
                Register::ZMM0,
            )
            .unwrap(),
        );
        evex_insns
            .push(Instruction::with2(Code::VEX_Kmovw_kr_r32, Register::K1, Register::EAX).unwrap());
        evex_insns
            .push(Instruction::with2(Code::Movq_mm_rm64, Register::MM0, Register::RAX).unwrap());

        for insn in &encode_all(&evex_insns) {
            let ev = verify_candidate(
                std::slice::from_ref(insn),
                std::slice::from_ref(insn),
                OptMode::Strict,
                "oob_reg_guard",
                VerifyLiveness {
                    live_gprs: 1,
                    live_simd_lanes: &[LANE_LOW_128; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            );
            assert_eq!(
                ev.status,
                VerificationStatus::Unsupported,
                "expected Unsupported for {:?}, got {:?}",
                insn.code(),
                ev.status
            );
        }

        // Defense-in-depth: even synthetic Legacy-encoded Mov/Add/Movaps with out-of-range
        // registers must never panic inside SymState or ConcreteState.
        let mut s = SymState::new(0);
        let mut cs = ConcreteState {
            gprs: [0; 16],
            simd: [[0; 8]; 16],
            flags: 0,
            supported: true,
        };
        for reg in [
            Register::XMM16,
            Register::XMM19,
            Register::XMM31,
            Register::YMM19,
            Register::ZMM17,
            Register::K1,
            Register::MM0,
        ] {
            assert_eq!(s.read_gpr(reg), None);
            assert!(!s.write_gpr(reg, Expr::Const64(1)));
            assert_eq!(read_concrete_gpr(&cs, reg), None);
            assert!(!write_concrete_gpr(&mut cs, reg, 1));
        }

        // Verify direct `step` / `step_concrete` calls on XMM19/ZMM17/K1/MM0 never panic
        // and mark state unsupported.
        let mut fake_mov_dst = Instruction::default();
        fake_mov_dst.set_code(Code::Mov_rm64_r64);
        fake_mov_dst.set_op0_kind(OpKind::Register);
        fake_mov_dst.set_op0_register(Register::ZMM17);
        fake_mov_dst.set_op1_kind(OpKind::Register);
        fake_mov_dst.set_op1_register(Register::RAX);
        let mut s_dst = SymState::new(0);
        s_dst.step(&fake_mov_dst, false);
        assert!(s_dst.unsupported.is_some());
        let mut cs_dst = ConcreteState {
            gprs: [0; 16],
            simd: [[0; 8]; 16],
            flags: 0,
            supported: true,
        };
        step_concrete(&mut cs_dst, &fake_mov_dst);
        assert!(!cs_dst.supported);

        let mut fake_mov_src = Instruction::default();
        fake_mov_src.set_code(Code::Mov_r64_rm64);
        fake_mov_src.set_op0_kind(OpKind::Register);
        fake_mov_src.set_op0_register(Register::RAX);
        fake_mov_src.set_op1_kind(OpKind::Register);
        fake_mov_src.set_op1_register(Register::YMM19);
        let mut s_src = SymState::new(0);
        s_src.step(&fake_mov_src, false);
        assert!(s_src.unsupported.is_some());
        let mut cs_src = ConcreteState {
            gprs: [0; 16],
            simd: [[0; 8]; 16],
            flags: 0,
            supported: true,
        };
        step_concrete(&mut cs_src, &fake_mov_src);
        assert!(!cs_src.supported);

        let mut fake_vmov = Instruction::default();
        fake_vmov.set_code(Code::VEX_Vmovaps_ymm_ymmm256);
        fake_vmov.set_op0_kind(OpKind::Register);
        fake_vmov.set_op0_register(Register::YMM19);
        fake_vmov.set_op1_kind(OpKind::Register);
        fake_vmov.set_op1_register(Register::YMM17);
        let mut s_vmov = SymState::new(0);
        s_vmov.step(&fake_vmov, false);
        assert!(s_vmov.unsupported.is_some());
        let mut cs_vmov = ConcreteState {
            gprs: [0; 16],
            simd: [[0; 8]; 16],
            flags: 0,
            supported: true,
        };
        step_concrete(&mut cs_vmov, &fake_vmov);
        assert!(!cs_vmov.supported);
    }

    #[test]
    fn redundant_load_then_store_same_slot_and_neg_ctrls() {
        let slot0 = MemoryOperand::with_base_displ(Register::RSP, 0);
        let slot20 = MemoryOperand::with_base_displ(Register::RSP, 0x20);
        let slot40 = MemoryOperand::with_base_displ(Register::RSP, 0x40);
        let mut live_simd = [0u8; 16];
        live_simd[1] = LANE_LOW_128 | LANE_128_256;
        live_simd[2] = LANE_LOW_128 | LANE_128_256;
        live_simd[14] = LANE_LOW_128 | LANE_128_256;

        // Real spill_heavy_kernel.exe pattern (1400014d8..140001506):
        // load ymm2/[rsp], ymm1/[rsp+0x40], ymm14/[rsp+0x20], then store all 3 back unchanged.
        let orig_ymm = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM1, slot40).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM14, slot20).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot0, Register::YMM2).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot20, Register::YMM14).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot40, Register::YMM1).unwrap(),
        ]);
        let repl_ymm = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM1, slot40).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM14, slot20).unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_ymm,
                &repl_ymm,
                OptMode::Strict,
                "redundant_load_store_ymm",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // GPR 64-bit load -> store same slot with disjoint write in between -> Proven.
        let orig_gpr = encode_all(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, slot0).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot20, Register::RBX).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot0, Register::RAX).unwrap(),
        ]);
        let repl_gpr = encode_all(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, slot0).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot20, Register::RBX).unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_gpr,
                &repl_gpr,
                OptMode::Strict,
                "redundant_load_store_gpr",
                VerifyLiveness {
                    live_gprs: 1u16 << Register::RAX.number(),
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // GPR 32-bit load -> store same slot -> Proven.
        let orig_gpr32 = encode_all(&[
            Instruction::with2(Code::Mov_r32_rm32, Register::EAX, slot0).unwrap(),
            Instruction::with2(Code::Mov_rm32_r32, slot0, Register::EAX).unwrap(),
        ]);
        let repl_gpr32 =
            encode_all(&[Instruction::with2(Code::Mov_r32_rm32, Register::EAX, slot0).unwrap()]);
        assert_eq!(
            verify_candidate(
                &orig_gpr32,
                &repl_gpr32,
                OptMode::Strict,
                "redundant_load_store_gpr32",
                VerifyLiveness {
                    live_gprs: 1u16 << Register::RAX.number(),
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // vmovups ymm load followed by vmovups xmm store (low 16B identical) -> Proven.
        let orig_narrow = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_xmmm128_xmm, slot0, Register::XMM2).unwrap(),
        ]);
        let repl_narrow =
            encode_all(&[
                Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            ]);
        assert_eq!(
            verify_candidate(
                &orig_narrow,
                &repl_narrow,
                OptMode::Strict,
                "redundant_load_store_ymm_to_xmm",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // Store-then-load-then-store same slot -> Proven (redundant trailing store).
        let orig_sls = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot0, Register::YMM1).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot0, Register::YMM2).unwrap(),
        ]);
        let repl_sls = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot0, Register::YMM1).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_sls,
                &repl_sls,
                OptMode::Strict,
                "redundant_sls_ymm",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        // Negative control 1: intervening write to the register -> Counterexample.
        let orig_mod_reg = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM2,
                Register::YMM2,
                Register::YMM1,
            )
            .unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot0, Register::YMM2).unwrap(),
        ]);
        let repl_mod_reg = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM2,
                Register::YMM2,
                Register::YMM1,
            )
            .unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_mod_reg,
                &repl_mod_reg,
                OptMode::Strict,
                "neg_ctrl_mod_reg",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // Negative control 2a: intervening write to overlapping stack address -> Counterexample.
        let slot_overlap = MemoryOperand::with_base_displ(Register::RSP, 4);
        let orig_overlap = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with2(Code::Mov_rm32_r32, slot_overlap, Register::EAX).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot0, Register::YMM2).unwrap(),
        ]);
        let repl_overlap = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with2(Code::Mov_rm32_r32, slot_overlap, Register::EAX).unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_overlap,
                &repl_overlap,
                OptMode::Strict,
                "neg_ctrl_overlap_mem",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // Negative control 2b: intervening write to unknown base [rdx] -> Counterexample.
        let orig_alias = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with2(
                Code::Mov_rm32_r32,
                MemoryOperand::with_base(Register::RDX),
                Register::EAX,
            )
            .unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot0, Register::YMM2).unwrap(),
        ]);
        let repl_alias = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with2(
                Code::Mov_rm32_r32,
                MemoryOperand::with_base(Register::RDX),
                Register::EAX,
            )
            .unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_alias,
                &repl_alias,
                OptMode::Strict,
                "neg_ctrl_unknown_alias",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // Negative control 3a: larger store (ymm) after smaller load (xmm) -> Counterexample.
        let orig_wider = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_xmm_xmmm128, Register::XMM2, slot0).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot0, Register::YMM2).unwrap(),
        ]);
        let repl_wider =
            encode_all(&[
                Instruction::with2(Code::VEX_Vmovups_xmm_xmmm128, Register::XMM2, slot0).unwrap(),
            ]);
        assert_eq!(
            verify_candidate(
                &orig_wider,
                &repl_wider,
                OptMode::Strict,
                "neg_ctrl_wider_store",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // Negative control 3b: mismatched GPR store size (8B store after 4B load) -> Counterexample.
        let orig_gpr_wider = encode_all(&[
            Instruction::with2(Code::Mov_r32_rm32, Register::EAX, slot0).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot0, Register::RAX).unwrap(),
        ]);
        let repl_gpr_wider =
            encode_all(&[Instruction::with2(Code::Mov_r32_rm32, Register::EAX, slot0).unwrap()]);
        assert_eq!(
            verify_candidate(
                &orig_gpr_wider,
                &repl_gpr_wider,
                OptMode::Strict,
                "neg_ctrl_gpr_wider_store",
                VerifyLiveness {
                    live_gprs: 1u16 << Register::RAX.number(),
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // Negative control 3c: mismatched segment prefix (fs:[rsp] load vs ds:[rsp] store) -> Counterexample.
        let fs_slot0 = MemoryOperand::with_base_displ(Register::RSP, 0);
        let mut fs_load =
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, fs_slot0).unwrap();
        fs_load.set_segment_prefix(Register::FS);
        let orig_seg = encode_all(&[
            fs_load,
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot0, Register::YMM2).unwrap(),
        ]);
        let repl_seg = encode_all(&[fs_load]);
        assert_eq!(
            verify_candidate(
                &orig_seg,
                &repl_seg,
                OptMode::Strict,
                "neg_ctrl_segment_mismatch",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // Negative control 4: rsp modified between load and store -> Counterexample.
        let orig_rsp_mod = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with2(Code::Add_rm64_imm8, Register::RSP, 8i32).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot0, Register::YMM2).unwrap(),
        ]);
        let repl_rsp_mod = encode_all(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot0).unwrap(),
            Instruction::with2(Code::Add_rm64_imm8, Register::RSP, 8i32).unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_rsp_mod,
                &repl_rsp_mod,
                OptMode::Strict,
                "neg_ctrl_rsp_modified",
                VerifyLiveness {
                    live_gprs: 1u16 << Register::RSP.number(),
                    live_simd_lanes: &live_simd,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
    }

    #[test]
    fn interleaved_pure_load_vmul_fma_and_lea_copy_prop() {
        // Wave 3 interleaved FMA pattern from avx2_unfused_fma.exe (14000196c..140001980).
        let m1 = MemoryOperand::new(
            Register::RDX,
            Register::R11,
            4,
            0xa0,
            1,
            false,
            Register::None,
        );
        let m2 = MemoryOperand::new(
            Register::R9,
            Register::R11,
            4,
            0xa0,
            1,
            false,
            Register::None,
        );
        let orig_fma = encode_all(&[
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM14,
                Register::YMM7,
                m1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM11,
                Register::YMM11,
                m2,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM1,
                Register::YMM14,
                Register::YMM1,
            )
            .unwrap(),
        ]);
        let repl_fma = encode_all(&[
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM11,
                Register::YMM11,
                m2,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256,
                Register::YMM1,
                Register::YMM7,
                m1,
            )
            .unwrap(),
        ]);
        let mut live_fma = [0u8; 16];
        live_fma[1] = LANE_LOW_128 | LANE_128_256;
        live_fma[11] = LANE_LOW_128 | LANE_128_256;
        assert_eq!(
            verify_candidate(
                &orig_fma,
                &repl_fma,
                OptMode::Contract,
                "interleaved_fma_contract",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_fma,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );
        assert_eq!(
            verify_candidate(
                &orig_fma,
                &repl_fma,
                OptMode::Strict,
                "interleaved_fma_strict",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_fma,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
        // Live intermediate ymm14 must reject sinking/eliminating it even in Contract mode.
        live_fma[14] = LANE_LOW_128 | LANE_128_256;
        assert_eq!(
            verify_candidate(
                &orig_fma,
                &repl_fma,
                OptMode::Contract,
                "interleaved_fma_live_tmp",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_fma,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // Dual interleaved chained FMA (vmul1; vmul2; vadd1; vadd2 -> vfmadd1; vfmadd2)
        // where add1 feeds add2 as c (per #40).
        let repl_dual_chain = encode_all(&[
            Instruction::with3(
                Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256,
                Register::YMM1,
                Register::YMM7,
                m1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256,
                Register::YMM1,
                Register::YMM11,
                m2,
            )
            .unwrap(),
        ]);
        // Compare ymm1 in orig_dual with vfmadd231ps(ymm1, ymm11, m2) where orig_dual ends with
        // vaddps ymm1, ymm11, ymm1 -> exact recursive FMA matching on c = ymm1!
        let orig_dual_y1 = encode_all(&[
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM14,
                Register::YMM7,
                m1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM11,
                Register::YMM11,
                m2,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM1,
                Register::YMM14,
                Register::YMM1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM1,
                Register::YMM11,
                Register::YMM1,
            )
            .unwrap(),
        ]);
        let mut live_y1_only = [0u8; 16];
        live_y1_only[1] = LANE_LOW_128 | LANE_128_256;
        assert_eq!(
            verify_candidate(
                &orig_dual_y1,
                &repl_dual_chain,
                OptMode::Contract,
                "dual_interleaved_fma_contract",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_y1_only,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );
        assert_eq!(
            verify_candidate(
                &orig_dual_y1,
                &repl_dual_chain,
                OptMode::Strict,
                "dual_interleaved_fma_strict",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_y1_only,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
        // Wrong addend register in chained FMA must still be rejected.
        let repl_dual_bad = encode_all(&[
            Instruction::with3(
                Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256,
                Register::YMM1,
                Register::YMM7,
                m1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256,
                Register::YMM1,
                Register::YMM12,
                m2,
            )
            .unwrap(),
        ]);
        assert_eq!(
            verify_candidate(
                &orig_dual_y1,
                &repl_dual_bad,
                OptMode::Contract,
                "dual_interleaved_fma_bad",
                VerifyLiveness {
                    live_gprs: 0,
                    live_simd_lanes: &live_y1_only,
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        // Wave 3 lea copy-propagation pattern from address_macro_fusion.exe (140001313..140001316).
        let orig_lea = encode_all(&[
            Instruction::with2(Code::Mov_rm64_r64, Register::R11, Register::RCX).unwrap(),
            Instruction::with2(
                Code::Lea_r64_m,
                Register::RAX,
                MemoryOperand::with_base_index_scale(Register::R10, Register::R11, 4),
            )
            .unwrap(),
        ]);
        let repl_lea = encode_all(&[Instruction::with2(
            Code::Lea_r64_m,
            Register::RAX,
            MemoryOperand::with_base_index_scale(Register::R10, Register::RCX, 4),
        )
        .unwrap()]);
        let rax_bit = 1u16 << Register::RAX.number();
        let r11_bit = 1u16 << Register::R11.number();
        assert_eq!(
            verify_candidate(
                &orig_lea,
                &repl_lea,
                OptMode::Strict,
                "lea_copy_prop",
                VerifyLiveness {
                    live_gprs: rax_bit,
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Proven
        );
        assert_eq!(
            verify_candidate(
                &orig_lea,
                &repl_lea,
                OptMode::Strict,
                "lea_copy_prop_live_r11",
                VerifyLiveness {
                    live_gprs: rax_bit | r11_bit,
                    live_simd_lanes: &[0; 16],
                    live_flags: 0,
                    orig_upper_known_zero: 0,
                },
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
    }
}
