//! Per-instruction semantic metadata (`MachineInsn`) and intra-block
//! dependency DAG construction (`BlockDag`).

use iced_x86::{
    CpuidFeature, EncodingKind, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpAccess, OpKind, Register, RflagsBits,
};
use serde::{Deserialize, Serialize};

pub const EFLAGS_CF: u32 = 1 << 0;
pub const EFLAGS_PF: u32 = 1 << 2;
pub const EFLAGS_AF: u32 = 1 << 4;
pub const EFLAGS_ZF: u32 = 1 << 6;
pub const EFLAGS_SF: u32 = 1 << 7;
pub const EFLAGS_DF: u32 = 1 << 10;
pub const EFLAGS_OF: u32 = 1 << 11;
pub const EFLAGS_ARITH_MASK: u32 =
    EFLAGS_CF | EFLAGS_PF | EFLAGS_AF | EFLAGS_ZF | EFLAGS_SF | EFLAGS_OF;

pub const BYTE_MASK_64: u8 = 0xFF;
pub const BYTE_MASK_32: u8 = 0x0F;
pub const BYTE_MASK_16: u8 = 0x03;
pub const BYTE_MASK_8L: u8 = 0x01;
pub const BYTE_MASK_8H: u8 = 0x02;

pub const LANE_0_32: u8 = 1 << 0;
pub const LANE_32_64: u8 = 1 << 1;
pub const LANE_64_128: u8 = 1 << 2;
pub const LANE_128_256: u8 = 1 << 3;
pub const LANE_256_512: u8 = 1 << 4;
pub const LANE_LOW_64: u8 = LANE_0_32 | LANE_32_64;
pub const LANE_LOW_128: u8 = LANE_0_32 | LANE_32_64 | LANE_64_128;
pub const LANE_UPPER_128_256: u8 = LANE_128_256;
pub const LANE_UPPER_256_512: u8 = LANE_256_512;
pub const LANE_UPPER_ALL: u8 = LANE_128_256 | LANE_256_512;
pub const LANE_ALL_256: u8 = LANE_LOW_128 | LANE_128_256;
pub const LANE_ALL_512: u8 = LANE_ALL_256 | LANE_256_512;

/// Convert `iced_x86::RflagsBits` flags into architectural x86 bit positions.
pub const fn rflags_bits_to_mask(bits: u32) -> u32 {
    let mut mask = 0u32;
    if bits & RflagsBits::CF != 0 {
        mask |= EFLAGS_CF;
    }
    if bits & RflagsBits::PF != 0 {
        mask |= EFLAGS_PF;
    }
    if bits & RflagsBits::AF != 0 {
        mask |= EFLAGS_AF;
    }
    if bits & RflagsBits::ZF != 0 {
        mask |= EFLAGS_ZF;
    }
    if bits & RflagsBits::SF != 0 {
        mask |= EFLAGS_SF;
    }
    if bits & RflagsBits::DF != 0 {
        mask |= EFLAGS_DF;
    }
    if bits & RflagsBits::OF != 0 {
        mask |= EFLAGS_OF;
    }
    mask
}

/// Map any architectural x86-64 GPR alias to `(index 0..16, byte_mask, zero_extends_to_64)`.
pub const fn gpr_info(reg: Register) -> Option<(u8, u8, bool)> {
    match reg {
        Register::RAX => Some((0, BYTE_MASK_64, false)),
        Register::RCX => Some((1, BYTE_MASK_64, false)),
        Register::RDX => Some((2, BYTE_MASK_64, false)),
        Register::RBX => Some((3, BYTE_MASK_64, false)),
        Register::RSP => Some((4, BYTE_MASK_64, false)),
        Register::RBP => Some((5, BYTE_MASK_64, false)),
        Register::RSI => Some((6, BYTE_MASK_64, false)),
        Register::RDI => Some((7, BYTE_MASK_64, false)),
        Register::R8 => Some((8, BYTE_MASK_64, false)),
        Register::R9 => Some((9, BYTE_MASK_64, false)),
        Register::R10 => Some((10, BYTE_MASK_64, false)),
        Register::R11 => Some((11, BYTE_MASK_64, false)),
        Register::R12 => Some((12, BYTE_MASK_64, false)),
        Register::R13 => Some((13, BYTE_MASK_64, false)),
        Register::R14 => Some((14, BYTE_MASK_64, false)),
        Register::R15 => Some((15, BYTE_MASK_64, false)),

        Register::EAX => Some((0, BYTE_MASK_32, true)),
        Register::ECX => Some((1, BYTE_MASK_32, true)),
        Register::EDX => Some((2, BYTE_MASK_32, true)),
        Register::EBX => Some((3, BYTE_MASK_32, true)),
        Register::ESP => Some((4, BYTE_MASK_32, true)),
        Register::EBP => Some((5, BYTE_MASK_32, true)),
        Register::ESI => Some((6, BYTE_MASK_32, true)),
        Register::EDI => Some((7, BYTE_MASK_32, true)),
        Register::R8D => Some((8, BYTE_MASK_32, true)),
        Register::R9D => Some((9, BYTE_MASK_32, true)),
        Register::R10D => Some((10, BYTE_MASK_32, true)),
        Register::R11D => Some((11, BYTE_MASK_32, true)),
        Register::R12D => Some((12, BYTE_MASK_32, true)),
        Register::R13D => Some((13, BYTE_MASK_32, true)),
        Register::R14D => Some((14, BYTE_MASK_32, true)),
        Register::R15D => Some((15, BYTE_MASK_32, true)),

        Register::AX => Some((0, BYTE_MASK_16, false)),
        Register::CX => Some((1, BYTE_MASK_16, false)),
        Register::DX => Some((2, BYTE_MASK_16, false)),
        Register::BX => Some((3, BYTE_MASK_16, false)),
        Register::SP => Some((4, BYTE_MASK_16, false)),
        Register::BP => Some((5, BYTE_MASK_16, false)),
        Register::SI => Some((6, BYTE_MASK_16, false)),
        Register::DI => Some((7, BYTE_MASK_16, false)),
        Register::R8W => Some((8, BYTE_MASK_16, false)),
        Register::R9W => Some((9, BYTE_MASK_16, false)),
        Register::R10W => Some((10, BYTE_MASK_16, false)),
        Register::R11W => Some((11, BYTE_MASK_16, false)),
        Register::R12W => Some((12, BYTE_MASK_16, false)),
        Register::R13W => Some((13, BYTE_MASK_16, false)),
        Register::R14W => Some((14, BYTE_MASK_16, false)),
        Register::R15W => Some((15, BYTE_MASK_16, false)),

        Register::AL => Some((0, BYTE_MASK_8L, false)),
        Register::CL => Some((1, BYTE_MASK_8L, false)),
        Register::DL => Some((2, BYTE_MASK_8L, false)),
        Register::BL => Some((3, BYTE_MASK_8L, false)),
        Register::SPL => Some((4, BYTE_MASK_8L, false)),
        Register::BPL => Some((5, BYTE_MASK_8L, false)),
        Register::SIL => Some((6, BYTE_MASK_8L, false)),
        Register::DIL => Some((7, BYTE_MASK_8L, false)),
        Register::R8L => Some((8, BYTE_MASK_8L, false)),
        Register::R9L => Some((9, BYTE_MASK_8L, false)),
        Register::R10L => Some((10, BYTE_MASK_8L, false)),
        Register::R11L => Some((11, BYTE_MASK_8L, false)),
        Register::R12L => Some((12, BYTE_MASK_8L, false)),
        Register::R13L => Some((13, BYTE_MASK_8L, false)),
        Register::R14L => Some((14, BYTE_MASK_8L, false)),
        Register::R15L => Some((15, BYTE_MASK_8L, false)),

        Register::AH => Some((0, BYTE_MASK_8H, false)),
        Register::CH => Some((1, BYTE_MASK_8H, false)),
        Register::DH => Some((2, BYTE_MASK_8H, false)),
        Register::BH => Some((3, BYTE_MASK_8H, false)),
        _ => None,
    }
}

/// Map any XMM/YMM/ZMM register to `(index 0..32, full_width_lane_mask)`.
pub fn vec_info(reg: Register) -> Option<(u8, u8)> {
    if reg.is_xmm() {
        Some((reg.number() as u8, LANE_LOW_128))
    } else if reg.is_ymm() {
        Some((reg.number() as u8, LANE_ALL_256))
    } else if reg.is_zmm() {
        Some((reg.number() as u8, LANE_ALL_512))
    } else {
        None
    }
}

/// Upper-lane preservation vs zeroing semantics of a SIMD instruction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum SimdLaneBehavior {
    #[default]
    None,
    /// Legacy SSE (packed or scalar): writes `written_lanes`, preserves `preserved_lanes`.
    PreserveUpper {
        written_lanes: u8,
        preserved_lanes: u8,
    },
    /// VEX-128 or VEX-256: writes `written_lanes`, zeroes `zeroed_lanes`.
    ZeroUpper { written_lanes: u8, zeroed_lanes: u8 },
    /// `vzeroupper`: zeroes lanes `[128..512)` on all vector registers.
    ZeroUpperAll,
    /// `vzeroall`: zeroes all lanes `[0..512)` on all vector registers.
    ZeroAll,
    /// Full-width write (e.g., EVEX 512-bit).
    FullWrite { written_lanes: u8 },
}

/// Register access metadata with partial-register byte and SIMD lane masks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RegAccess {
    pub reg: Register,
    pub access: OpAccess,
    pub byte_mask: u8,
    pub lane_mask: u8,
    pub zero_extends_gpr64: bool,
    pub simd_behavior: SimdLaneBehavior,
    pub is_cond_write: bool,
}

impl RegAccess {
    fn from_iced(
        reg: Register,
        access: OpAccess,
        simd_behavior: SimdLaneBehavior,
        is_cond_write: bool,
    ) -> Self {
        let (byte_mask, zero_extends_gpr64) = match gpr_info(reg) {
            Some((_, mask, zext)) => (mask, zext),
            None => (0, false),
        };
        let lane_mask = vec_info(reg).map_or(0, |(_, mask)| mask);
        Self {
            reg,
            access,
            byte_mask,
            lane_mask,
            zero_extends_gpr64,
            simd_behavior,
            is_cond_write,
        }
    }
}

/// Memory operand direction.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum MemAccessDir {
    Read,
    Write,
    ReadWrite,
    Lea,
}

/// Fixed-offset `RSP`/`RBP` stack slot description (no index register).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct StackSlot {
    pub is_rbp: bool,
    pub offset: i64,
    pub size: u8,
}

/// Decoded memory operand metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MemAccess {
    pub base: Register,
    pub index: Register,
    pub scale: u8,
    pub disp: i64,
    pub size: u8,
    pub dir: MemAccessDir,
    pub is_rip_rel: bool,
    pub rip_target: Option<u64>,
    pub stack_slot: Option<StackSlot>,
    pub segment: Register,
}

/// Decoded machine instruction with full semantic metadata for liveness,
/// dependency DAG construction, and rewrite safety checks.
#[derive(Clone, Debug)]
pub struct MachineInsn {
    pub address: u64,
    pub bytes: Vec<u8>,
    pub len: u8,
    pub instr: Instruction,
    pub explicit_reads: Vec<RegAccess>,
    pub explicit_writes: Vec<RegAccess>,
    pub implicit_reads: Vec<RegAccess>,
    pub implicit_writes: Vec<RegAccess>,
    pub mem_accesses: Vec<MemAccess>,
    pub flags_read: u32,
    pub flags_write: u32,
    pub flags_undef: u32,
    pub simd_lane_behavior: SimdLaneBehavior,
    pub may_trap: bool,
    pub is_barrier: bool,
    pub is_zero_idiom: bool,
    pub cpuid_features: Vec<CpuidFeature>,
    pub flow_control: FlowControl,
}

impl MachineInsn {
    pub fn decode_with_factory(
        instr: Instruction,
        bytes: Vec<u8>,
        factory: &mut InstructionInfoFactory,
    ) -> Self {
        let info = factory.info(&instr);
        let simd_lane_behavior = classify_simd_lane_behavior(&instr);
        let is_zero_idiom = detect_zero_idiom(&instr);

        let mut explicit_reads = Vec::new();
        let mut explicit_writes = Vec::new();
        let mut implicit_reads = Vec::new();
        let mut implicit_writes = Vec::new();

        let cond_write_instr = is_cond_write_instr(&instr);
        let op_count = instr.op_count();
        for op_idx in 0..op_count {
            if instr.op_kind(op_idx) != OpKind::Register {
                continue;
            }
            let reg = instr.op_register(op_idx);
            let access = info.op_access(op_idx);
            let behavior = if op_idx == 0 && vec_info(reg).is_some() {
                simd_lane_behavior
            } else {
                SimdLaneBehavior::None
            };
            let is_cond_write = access_writes(access)
                && (access_is_cond_write(access)
                    || cond_write_instr
                    || is_partial_xchg(&instr, reg));
            let ra = RegAccess::from_iced(reg, access, behavior, is_cond_write);
            if access_reads(access) {
                explicit_reads.push(ra);
            }
            if access_writes(access) {
                explicit_writes.push(ra);
            }
        }

        for used_reg in info.used_registers() {
            let reg = used_reg.register();
            let access = used_reg.access();
            // Record implicit and memory base/index accesses even when the same
            // register also appears in a different direction as an explicit operand
            // (e.g. `mov rax, [rax]`).
            if access_reads(access) && !explicit_reads.iter().any(|r| r.reg == reg) {
                implicit_reads.push(RegAccess::from_iced(
                    reg,
                    access,
                    SimdLaneBehavior::None,
                    false,
                ));
            }
            if access_writes(access) && !explicit_writes.iter().any(|w| w.reg == reg) {
                let is_cond_write = access_is_cond_write(access)
                    || cond_write_instr
                    || is_partial_xchg(&instr, reg);
                implicit_writes.push(RegAccess::from_iced(
                    reg,
                    access,
                    SimdLaneBehavior::None,
                    is_cond_write,
                ));
            }
        }

        let mut mem_accesses = Vec::new();
        for mem in info.used_memory() {
            let dir = match mem.access() {
                OpAccess::Read | OpAccess::CondRead => MemAccessDir::Read,
                OpAccess::Write | OpAccess::CondWrite => MemAccessDir::Write,
                OpAccess::ReadWrite | OpAccess::ReadCondWrite => MemAccessDir::ReadWrite,
                OpAccess::NoMemAccess => MemAccessDir::Lea,
                OpAccess::None => continue,
            };
            let base = mem.base();
            let index = mem.index();
            let scale = mem.scale() as u8;
            let disp = mem.displacement() as i64;
            let size = instr.memory_size().size() as u8;
            let is_rip_rel = instr.is_ip_rel_memory_operand();
            let rip_target = is_rip_rel.then(|| instr.ip_rel_memory_address());
            let stack_slot = if !is_rip_rel
                && index == Register::None
                && matches!(base, Register::RSP | Register::RBP)
                && size > 0
                && dir != MemAccessDir::Lea
            {
                Some(StackSlot {
                    is_rbp: base == Register::RBP,
                    offset: disp,
                    size,
                })
            } else {
                None
            };
            mem_accesses.push(MemAccess {
                base,
                index,
                scale,
                disp,
                size,
                dir,
                is_rip_rel,
                rip_target,
                stack_slot,
                segment: mem.segment(),
            });
        }

        let flags_read = rflags_bits_to_mask(instr.rflags_read());
        let flags_write = rflags_bits_to_mask(
            instr.rflags_written() | instr.rflags_cleared() | instr.rflags_set(),
        );
        let flags_undef = rflags_bits_to_mask(instr.rflags_undefined());
        let may_trap = detect_may_trap(&instr, &mem_accesses);
        let is_barrier = detect_barrier(&instr);
        let cpuid_features = instr.cpuid_features().to_vec();
        let len = instr.len() as u8;

        Self {
            address: instr.ip(),
            bytes,
            len,
            instr,
            explicit_reads,
            explicit_writes,
            implicit_reads,
            implicit_writes,
            mem_accesses,
            flags_read,
            flags_write,
            flags_undef,
            simd_lane_behavior,
            may_trap,
            is_barrier,
            is_zero_idiom,
            cpuid_features,
            flow_control: instr.flow_control(),
        }
    }

    pub fn all_reads(&self) -> impl Iterator<Item = &RegAccess> {
        self.explicit_reads.iter().chain(self.implicit_reads.iter())
    }

    pub fn all_writes(&self) -> impl Iterator<Item = &RegAccess> {
        self.explicit_writes
            .iter()
            .chain(self.implicit_writes.iter())
    }

    pub fn has_mem_read(&self) -> bool {
        self.mem_accesses
            .iter()
            .any(|m| matches!(m.dir, MemAccessDir::Read | MemAccessDir::ReadWrite))
    }

    pub fn has_mem_write(&self) -> bool {
        self.mem_accesses
            .iter()
            .any(|m| matches!(m.dir, MemAccessDir::Write | MemAccessDir::ReadWrite))
    }
}

const fn access_reads(access: OpAccess) -> bool {
    matches!(
        access,
        OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

const fn access_writes(access: OpAccess) -> bool {
    matches!(
        access,
        OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

const fn access_is_cond_write(access: OpAccess) -> bool {
    matches!(access, OpAccess::CondWrite | OpAccess::ReadCondWrite)
}

fn is_cond_write_instr(instr: &Instruction) -> bool {
    if instr.op_mask() != Register::None {
        return true;
    }
    matches!(
        instr.mnemonic(),
        Mnemonic::Cmova
            | Mnemonic::Cmovae
            | Mnemonic::Cmovb
            | Mnemonic::Cmovbe
            | Mnemonic::Cmove
            | Mnemonic::Cmovg
            | Mnemonic::Cmovge
            | Mnemonic::Cmovl
            | Mnemonic::Cmovle
            | Mnemonic::Cmovne
            | Mnemonic::Cmovno
            | Mnemonic::Cmovnp
            | Mnemonic::Cmovns
            | Mnemonic::Cmovo
            | Mnemonic::Cmovp
            | Mnemonic::Cmovs
            | Mnemonic::Fcmovb
            | Mnemonic::Fcmovbe
            | Mnemonic::Fcmove
            | Mnemonic::Fcmovnb
            | Mnemonic::Fcmovnbe
            | Mnemonic::Fcmovne
            | Mnemonic::Fcmovnu
            | Mnemonic::Fcmovu
            | Mnemonic::Cmpxchg
            | Mnemonic::Cmpxchg8b
            | Mnemonic::Cmpxchg16b
            | Mnemonic::Maskmovq
            | Mnemonic::Maskmovdqu
            | Mnemonic::Vmaskmovdqu
            | Mnemonic::Vmaskmovps
            | Mnemonic::Vmaskmovpd
            | Mnemonic::Vpmaskmovd
            | Mnemonic::Vpmaskmovq
    )
}

fn is_partial_xchg(instr: &Instruction, reg: Register) -> bool {
    instr.mnemonic() == Mnemonic::Xchg
        && gpr_info(reg).is_some_and(|(_, mask, zext)| mask != BYTE_MASK_64 && !zext)
}

fn scalar_fp_lane_mask(mn: Mnemonic) -> Option<u8> {
    match mn {
        Mnemonic::Addss
        | Mnemonic::Subss
        | Mnemonic::Mulss
        | Mnemonic::Divss
        | Mnemonic::Sqrtss
        | Mnemonic::Minss
        | Mnemonic::Maxss
        | Mnemonic::Roundss
        | Mnemonic::Rcpss
        | Mnemonic::Rsqrtss
        | Mnemonic::Cmpss
        | Mnemonic::Cvtsi2ss
        | Mnemonic::Cvtsd2ss
        | Mnemonic::Movss
        | Mnemonic::Vaddss
        | Mnemonic::Vsubss
        | Mnemonic::Vmulss
        | Mnemonic::Vdivss
        | Mnemonic::Vsqrtss
        | Mnemonic::Vminss
        | Mnemonic::Vmaxss
        | Mnemonic::Vroundss
        | Mnemonic::Vrcpss
        | Mnemonic::Vrsqrtss
        | Mnemonic::Vcmpss
        | Mnemonic::Vcvtsi2ss
        | Mnemonic::Vcvtsd2ss
        | Mnemonic::Vmovss
        | Mnemonic::Vfmadd132ss
        | Mnemonic::Vfmadd213ss
        | Mnemonic::Vfmadd231ss
        | Mnemonic::Vfmsub132ss
        | Mnemonic::Vfmsub213ss
        | Mnemonic::Vfmsub231ss
        | Mnemonic::Vfnmadd132ss
        | Mnemonic::Vfnmadd213ss
        | Mnemonic::Vfnmadd231ss
        | Mnemonic::Vfnmsub132ss
        | Mnemonic::Vfnmsub213ss
        | Mnemonic::Vfnmsub231ss => Some(LANE_0_32),
        Mnemonic::Addsd
        | Mnemonic::Subsd
        | Mnemonic::Mulsd
        | Mnemonic::Divsd
        | Mnemonic::Sqrtsd
        | Mnemonic::Minsd
        | Mnemonic::Maxsd
        | Mnemonic::Roundsd
        | Mnemonic::Cmpsd
        | Mnemonic::Cvtsi2sd
        | Mnemonic::Cvtss2sd
        | Mnemonic::Movsd
        | Mnemonic::Vaddsd
        | Mnemonic::Vsubsd
        | Mnemonic::Vmulsd
        | Mnemonic::Vdivsd
        | Mnemonic::Vsqrtsd
        | Mnemonic::Vminsd
        | Mnemonic::Vmaxsd
        | Mnemonic::Vroundsd
        | Mnemonic::Vcmpsd
        | Mnemonic::Vcvtsi2sd
        | Mnemonic::Vcvtss2sd
        | Mnemonic::Vmovsd
        | Mnemonic::Vfmadd132sd
        | Mnemonic::Vfmadd213sd
        | Mnemonic::Vfmadd231sd
        | Mnemonic::Vfmsub132sd
        | Mnemonic::Vfmsub213sd
        | Mnemonic::Vfmsub231sd
        | Mnemonic::Vfnmadd132sd
        | Mnemonic::Vfnmadd213sd
        | Mnemonic::Vfnmadd231sd
        | Mnemonic::Vfnmsub132sd
        | Mnemonic::Vfnmsub213sd
        | Mnemonic::Vfnmsub231sd => Some(LANE_LOW_64),
        _ => None,
    }
}

fn classify_simd_lane_behavior(instr: &Instruction) -> SimdLaneBehavior {
    match instr.mnemonic() {
        Mnemonic::Vzeroupper => return SimdLaneBehavior::ZeroUpperAll,
        Mnemonic::Vzeroall => return SimdLaneBehavior::ZeroAll,
        _ => {}
    }

    if instr.op_count() == 0 || instr.op0_kind() != OpKind::Register {
        return SimdLaneBehavior::None;
    }
    let Some((_, dst_mask)) = vec_info(instr.op0_register()) else {
        return SimdLaneBehavior::None;
    };

    let enc = instr.encoding();
    let scalar_lanes = scalar_fp_lane_mask(instr.mnemonic());
    let mem_load_movs = matches!(
        instr.mnemonic(),
        Mnemonic::Movss | Mnemonic::Movsd | Mnemonic::Vmovss | Mnemonic::Vmovsd
    ) && instr.op_count() >= 2
        && instr.op1_kind() == OpKind::Memory;

    match enc {
        EncodingKind::Legacy => {
            if mem_load_movs {
                // Legacy `movss/movsd xmm, [mem]` writes low lane and zeroes rest of 128-bit XMM,
                // while preserving bits 128..511.
                let written = LANE_LOW_128;
                SimdLaneBehavior::PreserveUpper {
                    written_lanes: written,
                    preserved_lanes: LANE_UPPER_ALL,
                }
            } else if let Some(lanes) = scalar_lanes {
                SimdLaneBehavior::PreserveUpper {
                    written_lanes: lanes,
                    preserved_lanes: LANE_ALL_512 & !lanes,
                }
            } else {
                SimdLaneBehavior::PreserveUpper {
                    written_lanes: LANE_LOW_128,
                    preserved_lanes: LANE_UPPER_ALL,
                }
            }
        }
        EncodingKind::VEX | EncodingKind::XOP => {
            if dst_mask == LANE_LOW_128 {
                let written = if mem_load_movs {
                    LANE_LOW_128
                } else {
                    scalar_lanes.map_or(LANE_LOW_128, |_| LANE_LOW_128)
                };
                SimdLaneBehavior::ZeroUpper {
                    written_lanes: written,
                    zeroed_lanes: LANE_UPPER_ALL,
                }
            } else {
                SimdLaneBehavior::ZeroUpper {
                    written_lanes: LANE_ALL_256,
                    zeroed_lanes: LANE_UPPER_256_512,
                }
            }
        }
        EncodingKind::EVEX | EncodingKind::MVEX => {
            if dst_mask == LANE_ALL_512 {
                SimdLaneBehavior::FullWrite {
                    written_lanes: LANE_ALL_512,
                }
            } else if dst_mask == LANE_ALL_256 {
                SimdLaneBehavior::ZeroUpper {
                    written_lanes: LANE_ALL_256,
                    zeroed_lanes: LANE_UPPER_256_512,
                }
            } else {
                SimdLaneBehavior::ZeroUpper {
                    written_lanes: LANE_LOW_128,
                    zeroed_lanes: LANE_UPPER_ALL,
                }
            }
        }
        EncodingKind::D3NOW => SimdLaneBehavior::None,
        _ => SimdLaneBehavior::None,
    }
}

fn detect_zero_idiom(instr: &Instruction) -> bool {
    if instr.op_mask() != Register::None {
        return false;
    }
    let mn = instr.mnemonic();
    let ops = instr.op_count();
    if ops == 2 && instr.op0_kind() == OpKind::Register && instr.op1_kind() == OpKind::Register {
        let same = instr.op0_register() == instr.op1_register();
        if same {
            return matches!(
                mn,
                Mnemonic::Xor
                    | Mnemonic::Sub
                    | Mnemonic::Pxor
                    | Mnemonic::Xorps
                    | Mnemonic::Xorpd
                    | Mnemonic::Psubb
                    | Mnemonic::Psubw
                    | Mnemonic::Psubd
                    | Mnemonic::Psubq
                    | Mnemonic::Pcmpgtb
                    | Mnemonic::Pcmpgtw
                    | Mnemonic::Pcmpgtd
                    | Mnemonic::Pcmpgtq
                    | Mnemonic::Pandn
                    | Mnemonic::Andnps
                    | Mnemonic::Andnpd
            );
        }
    }
    if ops == 3
        && instr.op0_kind() == OpKind::Register
        && instr.op1_kind() == OpKind::Register
        && instr.op2_kind() == OpKind::Register
    {
        let same_src = instr.op1_register() == instr.op2_register();
        if same_src {
            return matches!(
                mn,
                Mnemonic::Vpxor
                    | Mnemonic::Vpxord
                    | Mnemonic::Vpxorq
                    | Mnemonic::Vxorps
                    | Mnemonic::Vxorpd
                    | Mnemonic::Vpsubb
                    | Mnemonic::Vpsubw
                    | Mnemonic::Vpsubd
                    | Mnemonic::Vpsubq
                    | Mnemonic::Vpcmpgtb
                    | Mnemonic::Vpcmpgtw
                    | Mnemonic::Vpcmpgtd
                    | Mnemonic::Vpcmpgtq
                    | Mnemonic::Vpandn
                    | Mnemonic::Vandnps
                    | Mnemonic::Vandnpd
            );
        }
    }
    false
}

fn detect_may_trap(instr: &Instruction, mem_accesses: &[MemAccess]) -> bool {
    if !mem_accesses
        .iter()
        .all(|m| matches!(m.dir, MemAccessDir::Lea))
        && !mem_accesses.is_empty()
    {
        return true;
    }
    matches!(
        instr.mnemonic(),
        Mnemonic::Div
            | Mnemonic::Idiv
            | Mnemonic::Int
            | Mnemonic::Int1
            | Mnemonic::Int3
            | Mnemonic::Into
            | Mnemonic::Ud0
            | Mnemonic::Ud1
            | Mnemonic::Ud2
            | Mnemonic::Syscall
            | Mnemonic::Sysenter
            | Mnemonic::Bound
    )
}

fn detect_barrier(instr: &Instruction) -> bool {
    if instr.has_lock_prefix() {
        return true;
    }
    matches!(
        instr.mnemonic(),
        Mnemonic::Mfence
            | Mnemonic::Sfence
            | Mnemonic::Lfence
            | Mnemonic::Cpuid
            | Mnemonic::Rdtsc
            | Mnemonic::Rdtscp
            | Mnemonic::Syscall
            | Mnemonic::Sysenter
            | Mnemonic::Int
            | Mnemonic::Int3
            | Mnemonic::Hlt
            | Mnemonic::Cli
            | Mnemonic::Sti
            | Mnemonic::Ldmxcsr
            | Mnemonic::Stmxcsr
            | Mnemonic::Vldmxcsr
            | Mnemonic::Vstmxcsr
            | Mnemonic::Fxrstor
            | Mnemonic::Fxrstor64
            | Mnemonic::Xrstor
            | Mnemonic::Xrstor64
            | Mnemonic::Vzeroupper
            | Mnemonic::Vzeroall
            | Mnemonic::Call
    )
}

/// Kind of dependency edge between two instructions within a basic block.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum DepKind {
    Raw,
    War,
    Waw,
    Memory,
    Flags,
    Lane,
    Control,
    Exception,
    Barrier,
}

/// Directed dependency edge (`from` must execute before `to`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct DepEdge {
    pub from: usize,
    pub to: usize,
    pub kind: DepKind,
}

/// Intra-block dependency graph over a slice of `MachineInsn`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BlockDag {
    pub insn_count: usize,
    pub edges: Vec<DepEdge>,
}

impl BlockDag {
    pub fn build(insns: &[MachineInsn]) -> Self {
        let mut edges = Vec::new();
        let n = insns.len();

        let mut push_edge = |from: usize, to: usize, kind: DepKind| {
            let edge = DepEdge { from, to, kind };
            if from < to && !edges.contains(&edge) {
                edges.push(edge);
            }
        };

        for i in 0..n {
            let a = &insns[i];
            for j in (i + 1)..n {
                let b = &insns[j];

                // Barrier dependency.
                if a.is_barrier || b.is_barrier {
                    push_edge(i, j, DepKind::Barrier);
                }

                // Control dependency.
                if a.flow_control != FlowControl::Next || b.flow_control != FlowControl::Next {
                    push_edge(i, j, DepKind::Control);
                }

                // Exception ordering.
                if a.may_trap && b.may_trap {
                    push_edge(i, j, DepKind::Exception);
                }

                // Flags dependencies (RAW / WAR / WAW consolidated under Flags).
                let a_fw = a.flags_write | a.flags_undef;
                let b_fw = b.flags_write | b.flags_undef;
                if (a_fw & b.flags_read) != 0 || (a.flags_read & b_fw) != 0 || (a_fw & b_fw) != 0 {
                    push_edge(i, j, DepKind::Flags);
                }

                // Memory aliasing dependencies.
                if memory_depends(a, b) {
                    push_edge(i, j, DepKind::Memory);
                }

                // Register RAW / WAR / WAW + SIMD lane dependencies.
                if reg_raw(a, b) {
                    push_edge(i, j, DepKind::Raw);
                }
                if reg_war(a, b) {
                    push_edge(i, j, DepKind::War);
                }
                if reg_waw(a, b) {
                    push_edge(i, j, DepKind::Waw);
                }
                if lane_depends(a, b) {
                    push_edge(i, j, DepKind::Lane);
                }
            }
        }

        Self {
            insn_count: n,
            edges,
        }
    }

    pub fn preds(&self, idx: usize) -> Vec<&DepEdge> {
        self.edges.iter().filter(|e| e.to == idx).collect()
    }

    pub fn succs(&self, idx: usize) -> Vec<&DepEdge> {
        self.edges.iter().filter(|e| e.from == idx).collect()
    }

    pub fn has_edge(&self, from: usize, to: usize, kind: DepKind) -> bool {
        self.edges
            .iter()
            .any(|e| e.from == from && e.to == to && e.kind == kind)
    }
}

fn access_overlap(a: &RegAccess, a_is_write: bool, b: &RegAccess, b_is_write: bool) -> bool {
    if let (Some((ga, ma, za)), Some((gb, mb, zb))) = (gpr_info(a.reg), gpr_info(b.reg)) {
        if ga != gb {
            return false;
        }
        let eff_a = if a_is_write && za { BYTE_MASK_64 } else { ma };
        let eff_b = if b_is_write && zb { BYTE_MASK_64 } else { mb };
        return (eff_a & eff_b) != 0;
    }
    if let (Some((va, la)), Some((vb, lb))) = (vec_info(a.reg), vec_info(b.reg)) {
        if va != vb {
            return false;
        }
        return (la & lb) != 0;
    }
    a.reg == b.reg
}

fn reg_raw(a: &MachineInsn, b: &MachineInsn) -> bool {
    for wa in a.all_writes() {
        for rb in b.all_reads() {
            if access_overlap(wa, true, rb, false) {
                return true;
            }
        }
    }
    false
}

fn reg_war(a: &MachineInsn, b: &MachineInsn) -> bool {
    for ra in a.all_reads() {
        for wb in b.all_writes() {
            if access_overlap(ra, false, wb, true) {
                return true;
            }
        }
    }
    false
}

fn reg_waw(a: &MachineInsn, b: &MachineInsn) -> bool {
    for wa in a.all_writes() {
        for wb in b.all_writes() {
            if access_overlap(wa, true, wb, true) {
                return true;
            }
        }
    }
    false
}

fn lane_depends(a: &MachineInsn, b: &MachineInsn) -> bool {
    let dst_vec_a = a
        .explicit_writes
        .first()
        .and_then(|w| vec_info(w.reg).map(|(idx, _)| idx));
    let dst_vec_b = b
        .explicit_writes
        .first()
        .and_then(|w| vec_info(w.reg).map(|(idx, _)| idx));

    let affects_all_a = matches!(
        a.simd_lane_behavior,
        SimdLaneBehavior::ZeroAll | SimdLaneBehavior::ZeroUpperAll
    );
    let affects_all_b = matches!(
        b.simd_lane_behavior,
        SimdLaneBehavior::ZeroAll | SimdLaneBehavior::ZeroUpperAll
    );

    if affects_all_a && (dst_vec_b.is_some() || b.all_reads().any(|r| vec_info(r.reg).is_some())) {
        return true;
    }
    if affects_all_b && (dst_vec_a.is_some() || a.all_reads().any(|r| vec_info(r.reg).is_some())) {
        return true;
    }

    if let (Some(va), Some(vb)) = (dst_vec_a, dst_vec_b)
        && va == vb
        && matches!(
            b.simd_lane_behavior,
            SimdLaneBehavior::PreserveUpper { .. } | SimdLaneBehavior::ZeroUpper { .. }
        )
    {
        return true;
    }

    false
}

fn memory_depends(a: &MachineInsn, b: &MachineInsn) -> bool {
    let a_write = a.has_mem_write();
    let b_write = b.has_mem_write();
    if !a_write && !b_write {
        return false;
    }
    let a_rw = a.has_mem_read() || a_write;
    let b_rw = b.has_mem_read() || b_write;
    if !a_rw || !b_rw {
        return false;
    }
    // Check if every memory access pair can be proven disjoint.
    for ma in &a.mem_accesses {
        if ma.dir == MemAccessDir::Lea {
            continue;
        }
        for mb in &b.mem_accesses {
            if mb.dir == MemAccessDir::Lea {
                continue;
            }
            if ma.dir == MemAccessDir::Read && mb.dir == MemAccessDir::Read {
                continue;
            }
            if let (Some(sa), Some(sb)) = (ma.stack_slot, mb.stack_slot)
                && sa.is_rbp == sb.is_rbp
            {
                let a_end = sa.offset.saturating_add(i64::from(sa.size));
                let b_end = sb.offset.saturating_add(i64::from(sb.size));
                if a_end <= sb.offset || b_end <= sa.offset {
                    continue;
                }
            }
            if let (Some(ta), Some(tb)) = (ma.rip_target, mb.rip_target) {
                let a_end = ta.saturating_add(u64::from(ma.size));
                let b_end = tb.saturating_add(u64::from(mb.size));
                if a_end <= tb || b_end <= ta {
                    continue;
                }
            }
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions};

    fn decode_block(bytes: &[u8], start_va: u64) -> Vec<MachineInsn> {
        let mut decoder = Decoder::with_ip(64, bytes, start_va, DecoderOptions::NONE);
        let mut factory = InstructionInfoFactory::new();
        let mut out = Vec::new();
        while decoder.can_decode() {
            let mut instr = Instruction::default();
            decoder.decode_out(&mut instr);
            let off = (instr.ip() - start_va) as usize;
            let raw = bytes[off..off + instr.len()].to_vec();
            out.push(MachineInsn::decode_with_factory(instr, raw, &mut factory));
        }
        out
    }

    #[test]
    fn gpr_partial_reg_and_zero_ext_metadata() {
        assert_eq!(gpr_info(Register::RAX), Some((0, BYTE_MASK_64, false)));
        assert_eq!(gpr_info(Register::EAX), Some((0, BYTE_MASK_32, true)));
        assert_eq!(gpr_info(Register::AX), Some((0, BYTE_MASK_16, false)));
        assert_eq!(gpr_info(Register::AL), Some((0, BYTE_MASK_8L, false)));
        assert_eq!(gpr_info(Register::AH), Some((0, BYTE_MASK_8H, false)));
        assert_eq!(gpr_info(Register::R15D), Some((15, BYTE_MASK_32, true)));
    }

    #[test]
    fn dag_detects_raw_war_waw_and_flags() {
        // mov eax, 1; add eax, ebx; mov rbx, rax
        let code = [
            0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
            0x01, 0xd8, // add eax, ebx
            0x48, 0x89, 0xc3, // mov rbx, rax
        ];
        let insns = decode_block(&code, 0x1000);
        let dag = BlockDag::build(&insns);
        // 0 writes eax, 1 reads/writes eax -> RAW + WAW
        assert!(dag.has_edge(0, 1, DepKind::Raw));
        assert!(dag.has_edge(0, 1, DepKind::Waw));
        // 1 writes eax (zero-ext to rax), 2 reads rax -> RAW
        assert!(dag.has_edge(1, 2, DepKind::Raw));
        // 1 reads ebx, 2 writes rbx -> WAR
        assert!(dag.has_edge(1, 2, DepKind::War));
        assert!(insns[1].flags_write & (EFLAGS_ZF | EFLAGS_CF | EFLAGS_OF) != 0);
    }

    #[test]
    fn disjoint_stack_slots_have_no_memory_dep() {
        // mov [rsp+8], eax; mov [rsp+16], ecx
        let code = [
            0x89, 0x44, 0x24, 0x08, // mov [rsp+8], eax
            0x89, 0x4c, 0x24, 0x10, // mov [rsp+16], ecx
        ];
        let insns = decode_block(&code, 0x1000);
        let dag = BlockDag::build(&insns);
        assert!(!dag.has_edge(0, 1, DepKind::Memory));
    }

    #[test]
    fn overlapping_stack_slots_have_memory_dep() {
        // mov [rsp+8], eax; mov [rsp+10], ecx
        let code = [
            0x89, 0x44, 0x24, 0x08, // mov [rsp+8], eax
            0x89, 0x4c, 0x24, 0x0a, // mov [rsp+10], ecx
        ];
        let insns = decode_block(&code, 0x1000);
        let dag = BlockDag::build(&insns);
        assert!(dag.has_edge(0, 1, DepKind::Memory));
    }

    #[test]
    fn sse_vs_vex_lane_behavior_and_zero_idiom() {
        // addps xmm0, xmm1 (legacy preserve upper)
        // vaddps xmm0, xmm1, xmm2 (VEX-128 zero upper)
        // vzeroupper
        // xor eax, eax
        // pxor xmm3, xmm3
        // vpxor xmm4, xmm4, xmm4
        let code = [
            0x0f, 0x58, 0xc1, // addps xmm0, xmm1
            0xc5, 0xf0, 0x58, 0xc2, // vaddps xmm0, xmm1, xmm2
            0xc5, 0xf8, 0x77, // vzeroupper
            0x31, 0xc0, // xor eax, eax
            0x66, 0x0f, 0xef, 0xdb, // pxor xmm3, xmm3
            0xc5, 0xd9, 0xef, 0xe4, // vpxor xmm4, xmm4, xmm4
        ];
        let insns = decode_block(&code, 0x1000);
        assert_eq!(
            insns[0].simd_lane_behavior,
            SimdLaneBehavior::PreserveUpper {
                written_lanes: LANE_LOW_128,
                preserved_lanes: LANE_UPPER_ALL,
            }
        );
        assert_eq!(
            insns[1].simd_lane_behavior,
            SimdLaneBehavior::ZeroUpper {
                written_lanes: LANE_LOW_128,
                zeroed_lanes: LANE_UPPER_ALL,
            }
        );
        assert_eq!(insns[2].simd_lane_behavior, SimdLaneBehavior::ZeroUpperAll);
        assert!(insns[3].is_zero_idiom);
        assert!(insns[4].is_zero_idiom);
        assert!(insns[5].is_zero_idiom);
        let dag = BlockDag::build(&insns);
        assert!(dag.has_edge(0, 1, DepKind::Lane));
        assert!(dag.has_edge(1, 2, DepKind::Lane));
    }

    #[test]
    fn scalar_sse_preserves_other_lanes() {
        // addss xmm0, xmm1
        let code = [0xf3, 0x0f, 0x58, 0xc1];
        let insns = decode_block(&code, 0x1000);
        assert_eq!(
            insns[0].simd_lane_behavior,
            SimdLaneBehavior::PreserveUpper {
                written_lanes: LANE_0_32,
                preserved_lanes: LANE_ALL_512 & !LANE_0_32,
            }
        );
    }

    #[test]
    fn memory_base_same_as_dst_reg_preserves_read() {
        // mov rax, [rax]
        let code = [0x48, 0x8b, 0x00];
        let insns = decode_block(&code, 0x1000);
        assert!(insns[0].all_writes().any(|w| w.reg == Register::RAX));
        assert!(insns[0].all_reads().any(|r| r.reg == Register::RAX));
    }

    #[test]
    fn partial_gpr_al_and_ah_do_not_overlap() {
        // mov al, 1; mov ah, 2
        let code = [0xb0, 0x01, 0xb4, 0x02];
        let insns = decode_block(&code, 0x1000);
        let dag = BlockDag::build(&insns);
        assert!(!dag.has_edge(0, 1, DepKind::Waw));
        assert!(!dag.has_edge(0, 1, DepKind::Raw));
    }

    #[test]
    fn conditional_writes_are_marked_is_cond_write() {
        // cmovne rbx, r9 (49 0f 45 d9)
        // cmpxchg [rcx], edx (0f b1 11)
        // xchg al, bl (86 d8)
        // mov rax, rbx (48 89 d8)
        // vpxord xmm0 {k1}, xmm0, xmm0 (62 f1 7d 09 ef c0)
        let code = [
            0x49, 0x0f, 0x45, 0xd9, // cmovne rbx, r9
            0x0f, 0xb1, 0x11, // cmpxchg [rcx], edx
            0x86, 0xd8, // xchg al, bl
            0x48, 0x89, 0xd8, // mov rax, rbx
            0x62, 0xf1, 0x7d, 0x09, 0xef, 0xc0, // vpxord xmm0{k1}, xmm0, xmm0
        ];
        let insns = decode_block(&code, 0x1000);
        assert!(
            insns[0]
                .explicit_writes
                .iter()
                .any(|w| w.reg == Register::RBX && w.is_cond_write)
        );
        assert!(insns[1].all_writes().all(|w| w.is_cond_write));
        assert!(insns[2].explicit_writes.iter().all(|w| w.is_cond_write));
        assert!(insns[3].explicit_writes.iter().all(|w| !w.is_cond_write));
        assert!(insns[4].explicit_writes.iter().all(|w| w.is_cond_write));
        assert!(!insns[4].is_zero_idiom);
    }
}
