//! Contract-mode FMA contraction pass: fuses `vmul{ps,pd,ss,sd}` +
//! `vadd/vsub{ps,pd,ss,sd}` (adjacent or across a basic-block DAG when the
//! intermediate multiply register is dead and sources are unmodified) into
//! `vfmadd/vfmsub/vfnmadd{132,213,231}{ps,pd,ss,sd}`.
//!
//! Strictly gated behind `OptMode::Contract`: in `OptMode::Strict`, structural
//! fusion opportunities are counted under `ExclusionReason::RequiresContractMode`
//! and zero candidates are emitted.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{Code, FlowControl, Instruction, MemoryOperand, OpKind, Register};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::{
    BlockDag, FunctionCfg, FunctionLiveness, LANE_0_32, LANE_ALL_256, LANE_LOW_64, LANE_LOW_128,
    MachineInsn, NUM_GPRS, gpr_info, vec_info,
};
use crate::optimize::cost::{compare_sequences, zen2_profitable};
use crate::optimize::model::{Candidate, ExclusionReason, OptMode, PassId, VerificationStatus};
use crate::optimize::rewrite::encoder::format_disassembly;
use crate::optimize::rewrite::{encode_instructions, relocate_rip_relative};
use crate::optimize::verify::verify_candidate;

use super::PassContext;

fn record_exclusion(exclusions: &mut BTreeMap<String, u64>, reason: ExclusionReason) {
    *exclusions.entry(reason.as_str().to_owned()).or_insert(0) += 1;
}

fn live_gpr_mask(gprs: &[u8; NUM_GPRS]) -> u16 {
    let mut mask = 0u16;
    for (idx, &bytes) in gprs.iter().enumerate() {
        if bytes != 0 {
            mask |= 1u16 << idx;
        }
    }
    mask
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FpForm {
    Ps128,
    Ps256,
    Pd128,
    Pd256,
    Ss,
    Sd,
}

impl FpForm {
    fn written_lane_mask(self) -> u8 {
        match self {
            Self::Ps128 | Self::Pd128 => LANE_LOW_128,
            Self::Ps256 | Self::Pd256 => LANE_ALL_256,
            Self::Ss => LANE_0_32,
            Self::Sd => LANE_LOW_64,
        }
    }

    fn mov_code(self) -> Code {
        match self {
            Self::Ps128 | Self::Ss => Code::VEX_Vmovaps_xmm_xmmm128,
            Self::Ps256 => Code::VEX_Vmovaps_ymm_ymmm256,
            Self::Pd128 | Self::Sd => Code::VEX_Vmovapd_xmm_xmmm128,
            Self::Pd256 => Code::VEX_Vmovapd_ymm_ymmm256,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AddSubKind {
    Add,
    Sub,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FmaOp {
    Fmadd,
    Fmsub,
    Fnmadd,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FmaOrder {
    O132,
    O213,
    O231,
}

fn classify_vmul(code: Code) -> Option<FpForm> {
    use Code::*;
    Some(match code {
        VEX_Vmulps_xmm_xmm_xmmm128 => FpForm::Ps128,
        VEX_Vmulps_ymm_ymm_ymmm256 => FpForm::Ps256,
        VEX_Vmulpd_xmm_xmm_xmmm128 => FpForm::Pd128,
        VEX_Vmulpd_ymm_ymm_ymmm256 => FpForm::Pd256,
        VEX_Vmulss_xmm_xmm_xmmm32 => FpForm::Ss,
        VEX_Vmulsd_xmm_xmm_xmmm64 => FpForm::Sd,
        _ => return None,
    })
}

fn classify_vaddsub(code: Code) -> Option<(FpForm, AddSubKind)> {
    use Code::*;
    Some(match code {
        VEX_Vaddps_xmm_xmm_xmmm128 => (FpForm::Ps128, AddSubKind::Add),
        VEX_Vaddps_ymm_ymm_ymmm256 => (FpForm::Ps256, AddSubKind::Add),
        VEX_Vaddpd_xmm_xmm_xmmm128 => (FpForm::Pd128, AddSubKind::Add),
        VEX_Vaddpd_ymm_ymm_ymmm256 => (FpForm::Pd256, AddSubKind::Add),
        VEX_Vaddss_xmm_xmm_xmmm32 => (FpForm::Ss, AddSubKind::Add),
        VEX_Vaddsd_xmm_xmm_xmmm64 => (FpForm::Sd, AddSubKind::Add),
        VEX_Vsubps_xmm_xmm_xmmm128 => (FpForm::Ps128, AddSubKind::Sub),
        VEX_Vsubps_ymm_ymm_ymmm256 => (FpForm::Ps256, AddSubKind::Sub),
        VEX_Vsubpd_xmm_xmm_xmmm128 => (FpForm::Pd128, AddSubKind::Sub),
        VEX_Vsubpd_ymm_ymm_ymmm256 => (FpForm::Pd256, AddSubKind::Sub),
        VEX_Vsubss_xmm_xmm_xmmm32 => (FpForm::Ss, AddSubKind::Sub),
        VEX_Vsubsd_xmm_xmm_xmmm64 => (FpForm::Sd, AddSubKind::Sub),
        _ => return None,
    })
}

fn fma_code(form: FpForm, op: FmaOp, order: FmaOrder) -> Code {
    use Code::*;
    match (form, op, order) {
        (FpForm::Ps128, FmaOp::Fmadd, FmaOrder::O132) => VEX_Vfmadd132ps_xmm_xmm_xmmm128,
        (FpForm::Ps128, FmaOp::Fmadd, FmaOrder::O213) => VEX_Vfmadd213ps_xmm_xmm_xmmm128,
        (FpForm::Ps128, FmaOp::Fmadd, FmaOrder::O231) => VEX_Vfmadd231ps_xmm_xmm_xmmm128,
        (FpForm::Ps256, FmaOp::Fmadd, FmaOrder::O132) => VEX_Vfmadd132ps_ymm_ymm_ymmm256,
        (FpForm::Ps256, FmaOp::Fmadd, FmaOrder::O213) => VEX_Vfmadd213ps_ymm_ymm_ymmm256,
        (FpForm::Ps256, FmaOp::Fmadd, FmaOrder::O231) => VEX_Vfmadd231ps_ymm_ymm_ymmm256,
        (FpForm::Pd128, FmaOp::Fmadd, FmaOrder::O132) => VEX_Vfmadd132pd_xmm_xmm_xmmm128,
        (FpForm::Pd128, FmaOp::Fmadd, FmaOrder::O213) => VEX_Vfmadd213pd_xmm_xmm_xmmm128,
        (FpForm::Pd128, FmaOp::Fmadd, FmaOrder::O231) => VEX_Vfmadd231pd_xmm_xmm_xmmm128,
        (FpForm::Pd256, FmaOp::Fmadd, FmaOrder::O132) => VEX_Vfmadd132pd_ymm_ymm_ymmm256,
        (FpForm::Pd256, FmaOp::Fmadd, FmaOrder::O213) => VEX_Vfmadd213pd_ymm_ymm_ymmm256,
        (FpForm::Pd256, FmaOp::Fmadd, FmaOrder::O231) => VEX_Vfmadd231pd_ymm_ymm_ymmm256,
        (FpForm::Ss, FmaOp::Fmadd, FmaOrder::O132) => VEX_Vfmadd132ss_xmm_xmm_xmmm32,
        (FpForm::Ss, FmaOp::Fmadd, FmaOrder::O213) => VEX_Vfmadd213ss_xmm_xmm_xmmm32,
        (FpForm::Ss, FmaOp::Fmadd, FmaOrder::O231) => VEX_Vfmadd231ss_xmm_xmm_xmmm32,
        (FpForm::Sd, FmaOp::Fmadd, FmaOrder::O132) => VEX_Vfmadd132sd_xmm_xmm_xmmm64,
        (FpForm::Sd, FmaOp::Fmadd, FmaOrder::O213) => VEX_Vfmadd213sd_xmm_xmm_xmmm64,
        (FpForm::Sd, FmaOp::Fmadd, FmaOrder::O231) => VEX_Vfmadd231sd_xmm_xmm_xmmm64,

        (FpForm::Ps128, FmaOp::Fmsub, FmaOrder::O132) => VEX_Vfmsub132ps_xmm_xmm_xmmm128,
        (FpForm::Ps128, FmaOp::Fmsub, FmaOrder::O213) => VEX_Vfmsub213ps_xmm_xmm_xmmm128,
        (FpForm::Ps128, FmaOp::Fmsub, FmaOrder::O231) => VEX_Vfmsub231ps_xmm_xmm_xmmm128,
        (FpForm::Ps256, FmaOp::Fmsub, FmaOrder::O132) => VEX_Vfmsub132ps_ymm_ymm_ymmm256,
        (FpForm::Ps256, FmaOp::Fmsub, FmaOrder::O213) => VEX_Vfmsub213ps_ymm_ymm_ymmm256,
        (FpForm::Ps256, FmaOp::Fmsub, FmaOrder::O231) => VEX_Vfmsub231ps_ymm_ymm_ymmm256,
        (FpForm::Pd128, FmaOp::Fmsub, FmaOrder::O132) => VEX_Vfmsub132pd_xmm_xmm_xmmm128,
        (FpForm::Pd128, FmaOp::Fmsub, FmaOrder::O213) => VEX_Vfmsub213pd_xmm_xmm_xmmm128,
        (FpForm::Pd128, FmaOp::Fmsub, FmaOrder::O231) => VEX_Vfmsub231pd_xmm_xmm_xmmm128,
        (FpForm::Pd256, FmaOp::Fmsub, FmaOrder::O132) => VEX_Vfmsub132pd_ymm_ymm_ymmm256,
        (FpForm::Pd256, FmaOp::Fmsub, FmaOrder::O213) => VEX_Vfmsub213pd_ymm_ymm_ymmm256,
        (FpForm::Pd256, FmaOp::Fmsub, FmaOrder::O231) => VEX_Vfmsub231pd_ymm_ymm_ymmm256,
        (FpForm::Ss, FmaOp::Fmsub, FmaOrder::O132) => VEX_Vfmsub132ss_xmm_xmm_xmmm32,
        (FpForm::Ss, FmaOp::Fmsub, FmaOrder::O213) => VEX_Vfmsub213ss_xmm_xmm_xmmm32,
        (FpForm::Ss, FmaOp::Fmsub, FmaOrder::O231) => VEX_Vfmsub231ss_xmm_xmm_xmmm32,
        (FpForm::Sd, FmaOp::Fmsub, FmaOrder::O132) => VEX_Vfmsub132sd_xmm_xmm_xmmm64,
        (FpForm::Sd, FmaOp::Fmsub, FmaOrder::O213) => VEX_Vfmsub213sd_xmm_xmm_xmmm64,
        (FpForm::Sd, FmaOp::Fmsub, FmaOrder::O231) => VEX_Vfmsub231sd_xmm_xmm_xmmm64,

        (FpForm::Ps128, FmaOp::Fnmadd, FmaOrder::O132) => VEX_Vfnmadd132ps_xmm_xmm_xmmm128,
        (FpForm::Ps128, FmaOp::Fnmadd, FmaOrder::O213) => VEX_Vfnmadd213ps_xmm_xmm_xmmm128,
        (FpForm::Ps128, FmaOp::Fnmadd, FmaOrder::O231) => VEX_Vfnmadd231ps_xmm_xmm_xmmm128,
        (FpForm::Ps256, FmaOp::Fnmadd, FmaOrder::O132) => VEX_Vfnmadd132ps_ymm_ymm_ymmm256,
        (FpForm::Ps256, FmaOp::Fnmadd, FmaOrder::O213) => VEX_Vfnmadd213ps_ymm_ymm_ymmm256,
        (FpForm::Ps256, FmaOp::Fnmadd, FmaOrder::O231) => VEX_Vfnmadd231ps_ymm_ymm_ymmm256,
        (FpForm::Pd128, FmaOp::Fnmadd, FmaOrder::O132) => VEX_Vfnmadd132pd_xmm_xmm_xmmm128,
        (FpForm::Pd128, FmaOp::Fnmadd, FmaOrder::O213) => VEX_Vfnmadd213pd_xmm_xmm_xmmm128,
        (FpForm::Pd128, FmaOp::Fnmadd, FmaOrder::O231) => VEX_Vfnmadd231pd_xmm_xmm_xmmm128,
        (FpForm::Pd256, FmaOp::Fnmadd, FmaOrder::O132) => VEX_Vfnmadd132pd_ymm_ymm_ymmm256,
        (FpForm::Pd256, FmaOp::Fnmadd, FmaOrder::O213) => VEX_Vfnmadd213pd_ymm_ymm_ymmm256,
        (FpForm::Pd256, FmaOp::Fnmadd, FmaOrder::O231) => VEX_Vfnmadd231pd_ymm_ymm_ymmm256,
        (FpForm::Ss, FmaOp::Fnmadd, FmaOrder::O132) => VEX_Vfnmadd132ss_xmm_xmm_xmmm32,
        (FpForm::Ss, FmaOp::Fnmadd, FmaOrder::O213) => VEX_Vfnmadd213ss_xmm_xmm_xmmm32,
        (FpForm::Ss, FmaOp::Fnmadd, FmaOrder::O231) => VEX_Vfnmadd231ss_xmm_xmm_xmmm32,
        (FpForm::Sd, FmaOp::Fnmadd, FmaOrder::O132) => VEX_Vfnmadd132sd_xmm_xmm_xmmm64,
        (FpForm::Sd, FmaOp::Fnmadd, FmaOrder::O213) => VEX_Vfnmadd213sd_xmm_xmm_xmmm64,
        (FpForm::Sd, FmaOp::Fnmadd, FmaOrder::O231) => VEX_Vfnmadd231sd_xmm_xmm_xmmm64,
    }
}

fn rule_name(form: FpForm, op: FmaOp, order: FmaOrder) -> &'static str {
    let suffix = match (form, op, order) {
        (FpForm::Ps128 | FpForm::Ps256, FmaOp::Fmadd, FmaOrder::O132) => "fma_contract_vfmadd132ps",
        (FpForm::Ps128 | FpForm::Ps256, FmaOp::Fmadd, FmaOrder::O213) => "fma_contract_vfmadd213ps",
        (FpForm::Ps128 | FpForm::Ps256, FmaOp::Fmadd, FmaOrder::O231) => "fma_contract_vfmadd231ps",
        (FpForm::Pd128 | FpForm::Pd256, FmaOp::Fmadd, FmaOrder::O132) => "fma_contract_vfmadd132pd",
        (FpForm::Pd128 | FpForm::Pd256, FmaOp::Fmadd, FmaOrder::O213) => "fma_contract_vfmadd213pd",
        (FpForm::Pd128 | FpForm::Pd256, FmaOp::Fmadd, FmaOrder::O231) => "fma_contract_vfmadd231pd",
        (FpForm::Ss, FmaOp::Fmadd, FmaOrder::O132) => "fma_contract_vfmadd132ss",
        (FpForm::Ss, FmaOp::Fmadd, FmaOrder::O213) => "fma_contract_vfmadd213ss",
        (FpForm::Ss, FmaOp::Fmadd, FmaOrder::O231) => "fma_contract_vfmadd231ss",
        (FpForm::Sd, FmaOp::Fmadd, FmaOrder::O132) => "fma_contract_vfmadd132sd",
        (FpForm::Sd, FmaOp::Fmadd, FmaOrder::O213) => "fma_contract_vfmadd213sd",
        (FpForm::Sd, FmaOp::Fmadd, FmaOrder::O231) => "fma_contract_vfmadd231sd",
        (_, FmaOp::Fmsub, _) => "fma_contract_vfmsub",
        (_, FmaOp::Fnmadd, _) => "fma_contract_vfnmadd",
    };
    suffix
}

fn memory_operand_from_insn(insn: &Instruction) -> MemoryOperand {
    if insn.is_ip_rel_memory_operand() {
        MemoryOperand::with_base_displ(Register::RIP, insn.ip_rel_memory_address() as i64)
    } else {
        MemoryOperand::new(
            insn.memory_base(),
            insn.memory_index(),
            insn.memory_index_scale(),
            insn.memory_displacement64() as i64,
            insn.memory_displ_size(),
            insn.is_broadcast(),
            insn.segment_prefix(),
        )
    }
}

fn insn_touches_vec_idx(insn: &MachineInsn, vec_idx: u8) -> bool {
    insn.all_reads()
        .chain(insn.all_writes())
        .any(|ra| vec_info(ra.reg).is_some_and(|(idx, _)| idx == vec_idx))
}

fn insn_writes_vec_idx(insn: &MachineInsn, vec_idx: u8) -> bool {
    insn.all_writes()
        .any(|ra| vec_info(ra.reg).is_some_and(|(idx, _)| idx == vec_idx))
}

fn build_fma_seq(
    form: FpForm,
    fma_op: FmaOp,
    mul_insn: &Instruction,
    add_insn: &Instruction,
    mul_is_lhs: bool,
) -> Result<(Vec<Instruction>, &'static str), String> {
    let a_reg = mul_insn.op1_register();
    let d_reg = add_insn.op0_register();
    let c_is_mem = add_insn.op2_kind() == OpKind::Memory;
    let b_is_mem = mul_insn.op2_kind() == OpKind::Memory;
    let is_scalar = matches!(form, FpForm::Ss | FpForm::Sd);

    if b_is_mem && c_is_mem {
        return Err("both mul and addsub read memory".into());
    }

    if b_is_mem {
        // mul: t = a * [m]; addsub: d = (t +/- c) or (c +/- t)
        let c_reg = if mul_is_lhs {
            add_insn.op2_register()
        } else {
            add_insn.op1_register()
        };
        let mem = memory_operand_from_insn(mul_insn);
        if d_reg == c_reg {
            let order = FmaOrder::O231;
            let insn = Instruction::with3(fma_code(form, fma_op, order), d_reg, a_reg, mem)
                .map_err(|e| e.to_string())?;
            return Ok((vec![insn], rule_name(form, fma_op, order)));
        }
        if !is_scalar && d_reg == a_reg {
            let order = FmaOrder::O132;
            let insn = Instruction::with3(fma_code(form, fma_op, order), d_reg, c_reg, mem)
                .map_err(|e| e.to_string())?;
            return Ok((vec![insn], rule_name(form, fma_op, order)));
        }
        let order = FmaOrder::O231;
        let mov = Instruction::with2(form.mov_code(), d_reg, c_reg).map_err(|e| e.to_string())?;
        let fma = Instruction::with3(fma_code(form, fma_op, order), d_reg, a_reg, mem)
            .map_err(|e| e.to_string())?;
        return Ok((vec![mov, fma], rule_name(form, fma_op, order)));
    }

    let b_reg = mul_insn.op2_register();
    if c_is_mem {
        // mul: t = a * b; addsub: d = t +/- [m]
        let mem = memory_operand_from_insn(add_insn);
        if !is_scalar && d_reg == a_reg {
            let order = FmaOrder::O213;
            let insn = Instruction::with3(fma_code(form, fma_op, order), d_reg, b_reg, mem)
                .map_err(|e| e.to_string())?;
            return Ok((vec![insn], rule_name(form, fma_op, order)));
        }
        if !is_scalar && d_reg == b_reg {
            let order = FmaOrder::O213;
            let insn = Instruction::with3(fma_code(form, fma_op, order), d_reg, a_reg, mem)
                .map_err(|e| e.to_string())?;
            return Ok((vec![insn], rule_name(form, fma_op, order)));
        }
        let order = FmaOrder::O213;
        let mov = Instruction::with2(form.mov_code(), d_reg, a_reg).map_err(|e| e.to_string())?;
        let fma = Instruction::with3(fma_code(form, fma_op, order), d_reg, b_reg, mem)
            .map_err(|e| e.to_string())?;
        return Ok((vec![mov, fma], rule_name(form, fma_op, order)));
    }

    // Both reg-reg.
    let c_reg = if mul_is_lhs {
        add_insn.op2_register()
    } else {
        add_insn.op1_register()
    };
    if d_reg == c_reg && (is_scalar && !mul_is_lhs || !is_scalar) {
        let order = FmaOrder::O231;
        let insn = Instruction::with3(fma_code(form, fma_op, order), d_reg, a_reg, b_reg)
            .map_err(|e| e.to_string())?;
        return Ok((vec![insn], rule_name(form, fma_op, order)));
    }
    if !is_scalar && d_reg == a_reg {
        let order = FmaOrder::O213;
        let insn = Instruction::with3(fma_code(form, fma_op, order), d_reg, b_reg, c_reg)
            .map_err(|e| e.to_string())?;
        return Ok((vec![insn], rule_name(form, fma_op, order)));
    }
    if !is_scalar && d_reg == b_reg {
        let order = FmaOrder::O213;
        let insn = Instruction::with3(fma_code(form, fma_op, order), d_reg, a_reg, c_reg)
            .map_err(|e| e.to_string())?;
        return Ok((vec![insn], rule_name(form, fma_op, order)));
    }

    // For scalar `d = t +/- c` with `d != a, b, c`, preserve upper lanes of `t` (which came from `a`).
    if is_scalar && !mul_is_lhs {
        let order = FmaOrder::O231;
        let mov = Instruction::with2(form.mov_code(), d_reg, c_reg).map_err(|e| e.to_string())?;
        let fma = Instruction::with3(fma_code(form, fma_op, order), d_reg, a_reg, b_reg)
            .map_err(|e| e.to_string())?;
        Ok((vec![mov, fma], rule_name(form, fma_op, order)))
    } else {
        let order = FmaOrder::O213;
        let mov = Instruction::with2(form.mov_code(), d_reg, a_reg).map_err(|e| e.to_string())?;
        let fma = Instruction::with3(fma_code(form, fma_op, order), d_reg, b_reg, c_reg)
            .map_err(|e| e.to_string())?;
        Ok((vec![mov, fma], rule_name(form, fma_op, order)))
    }
}

fn insn_writes_gpr_idx(insn: &MachineInsn, gpr_idx: u8) -> bool {
    insn.all_writes()
        .any(|ra| gpr_info(ra.reg).is_some_and(|(idx, _, _)| idx == gpr_idx))
}

fn mem_gpr_indices(insn: &Instruction) -> (Option<u8>, Option<u8>) {
    let base = if insn.memory_base() != Register::None && !insn.is_ip_rel_memory_operand() {
        gpr_info(insn.memory_base()).map(|(i, _, _)| i)
    } else {
        None
    };
    let index = if insn.memory_index() != Register::None {
        gpr_info(insn.memory_index()).map(|(i, _, _)| i)
    } else {
        None
    };
    (base, index)
}

fn can_fuse_non_adjacent(
    insns: &[MachineInsn],
    mul_idx: usize,
    add_idx: usize,
    t_idx: u8,
    a_idx: u8,
    b_idx_opt: Option<u8>,
    mul_has_mem: bool,
    mul_mem_gprs: (Option<u8>, Option<u8>),
) -> bool {
    for mid in &insns[(mul_idx + 1)..add_idx] {
        if mid.is_barrier || mid.flow_control != FlowControl::Next {
            return false;
        }
        if insn_touches_vec_idx(mid, t_idx) || insn_writes_vec_idx(mid, a_idx) {
            return false;
        }
        if let Some(b_idx) = b_idx_opt
            && insn_writes_vec_idx(mid, b_idx)
        {
            return false;
        }
        if mul_has_mem {
            if mid.has_mem_write() || mid.may_trap {
                return false;
            }
            if mul_mem_gprs.0.is_some_and(|g| insn_writes_gpr_idx(mid, g))
                || mul_mem_gprs.1.is_some_and(|g| insn_writes_gpr_idx(mid, g))
            {
                return false;
            }
        }
    }
    true
}

fn relocate_middle(
    insns: &[MachineInsn],
    mul_idx: usize,
    add_idx: usize,
    start_va: u64,
) -> Result<Vec<Instruction>, String> {
    let mut out = Vec::with_capacity(add_idx - mul_idx);
    let mut cursor = start_va;
    for mid in &insns[(mul_idx + 1)..add_idx] {
        let moved = relocate_rip_relative(&mid.instr, mid.address, cursor)?;
        let encoded = encode_instructions(&[moved], cursor)?;
        cursor = cursor
            .checked_add(encoded.len() as u64)
            .ok_or_else(|| "instruction pointer overflow".to_string())?;
        out.push(moved);
    }
    Ok(out)
}

/// Discover and verify contract-mode FMA fusions across a function.
pub fn run(
    ctx: &PassContext<'_>,
    span: &FunctionSpan,
    cfg: &FunctionCfg,
    liveness: &FunctionLiveness,
    block_insns: &[Vec<MachineInsn>],
    _block_dags: &[BlockDag],
) -> (Vec<Candidate>, BTreeMap<String, u64>) {
    let mut candidates = Vec::new();
    let mut exclusions = BTreeMap::new();

    if block_insns.is_empty() || cfg.blocks.is_empty() {
        return (candidates, exclusions);
    }

    let flat_insns: Vec<MachineInsn> = block_insns.iter().flat_map(|b| b.iter().cloned()).collect();
    let fn_rva = span.start_va.saturating_sub(ctx.image.image_base);

    for (block_id, insns) in block_insns.iter().enumerate() {
        let Some(block) = cfg.blocks.get(block_id) else {
            continue;
        };
        let block_start = block.insn_range.start;
        let mut claimed = vec![false; insns.len()];

        for mul_idx in 0..insns.len() {
            if claimed[mul_idx] {
                continue;
            }
            let mul_insn = &insns[mul_idx].instr;
            let Some(mul_form) = classify_vmul(mul_insn.code()) else {
                continue;
            };
            if mul_insn.op0_kind() != OpKind::Register || mul_insn.op1_kind() != OpKind::Register {
                continue;
            }
            let (Some((t_idx, _)), Some((a_idx, _))) = (
                vec_info(mul_insn.op0_register()),
                vec_info(mul_insn.op1_register()),
            ) else {
                continue;
            };
            let mul_has_mem = mul_insn.op2_kind() == OpKind::Memory;
            let mul_mem_gprs = if mul_has_mem {
                mem_gpr_indices(mul_insn)
            } else {
                (None, None)
            };
            let b_idx_opt = if mul_insn.op2_kind() == OpKind::Register {
                vec_info(mul_insn.op2_register()).map(|(i, _)| i)
            } else {
                None
            };

            let mut matched: Option<(usize, AddSubKind, bool)> = None;
            for add_idx in (mul_idx + 1)..insns.len() {
                if claimed[add_idx] {
                    break;
                }
                let cand = &insns[add_idx];
                if let Some((add_form, kind)) = classify_vaddsub(cand.instr.code())
                    && add_form == mul_form
                    && cand.instr.op0_kind() == OpKind::Register
                    && cand.instr.op1_kind() == OpKind::Register
                {
                    let lhs_is_t = cand.instr.op1_register() == mul_insn.op0_register();
                    let rhs_is_t = cand.instr.op2_kind() == OpKind::Register
                        && cand.instr.op2_register() == mul_insn.op0_register();
                    if lhs_is_t || rhs_is_t {
                        // Reject ambiguous `t + t`.
                        if lhs_is_t && rhs_is_t {
                            break;
                        }
                        if add_idx == mul_idx + 1
                            || can_fuse_non_adjacent(
                                insns,
                                mul_idx,
                                add_idx,
                                t_idx,
                                a_idx,
                                b_idx_opt,
                                mul_has_mem,
                                mul_mem_gprs,
                            )
                        {
                            matched = Some((add_idx, kind, lhs_is_t));
                        }
                        break;
                    }
                }
                if cand.is_barrier
                    || cand.flow_control != FlowControl::Next
                    || insn_touches_vec_idx(cand, t_idx)
                    || insn_writes_vec_idx(cand, a_idx)
                    || b_idx_opt.is_some_and(|bi| insn_writes_vec_idx(cand, bi))
                    || (mul_has_mem
                        && (cand.has_mem_write()
                            || cand.may_trap
                            || mul_mem_gprs.0.is_some_and(|g| insn_writes_gpr_idx(cand, g))
                            || mul_mem_gprs.1.is_some_and(|g| insn_writes_gpr_idx(cand, g))))
                {
                    break;
                }
            }

            let Some((add_idx, addsub_kind, mul_is_lhs)) = matched else {
                continue;
            };
            let add_insn = &insns[add_idx].instr;
            let Some((d_idx, _)) = vec_info(add_insn.op0_register()) else {
                continue;
            };

            let global_mul_idx = block_start + mul_idx;
            let global_add_idx = block_start + add_idx;
            if global_add_idx >= flat_insns.len() {
                record_exclusion(&mut exclusions, ExclusionReason::UnknownControlFlow);
                continue;
            }

            let live_after = liveness.live_after_insn(cfg, &flat_insns, block_id, global_add_idx);
            if t_idx != d_idx && live_after.is_simd_lane_live(t_idx, mul_form.written_lane_mask()) {
                record_exclusion(&mut exclusions, ExclusionReason::UpperLanesLive);
                continue;
            }

            if ctx.mode != OptMode::Contract {
                record_exclusion(&mut exclusions, ExclusionReason::RequiresContractMode);
                continue;
            }

            let start_va = insns[mul_idx].address;
            let end_va = insns[add_idx]
                .address
                .saturating_add(insns[add_idx].bytes.len() as u64);
            if ctx.targets.has_interior(start_va, end_va) {
                record_exclusion(&mut exclusions, ExclusionReason::InteriorTarget);
                continue;
            }

            let fma_op = match (addsub_kind, mul_is_lhs) {
                (AddSubKind::Add, _) => FmaOp::Fmadd,
                (AddSubKind::Sub, true) => FmaOp::Fmsub,
                (AddSubKind::Sub, false) => FmaOp::Fnmadd,
            };

            let mut repl = match relocate_middle(insns, mul_idx, add_idx, start_va) {
                Ok(m) => m,
                Err(_) => {
                    record_exclusion(&mut exclusions, ExclusionReason::RelocationProtected);
                    continue;
                }
            };
            let (fma_seq, rule_id) =
                match build_fma_seq(mul_form, fma_op, mul_insn, add_insn, mul_is_lhs) {
                    Ok(v) => v,
                    Err(_) => {
                        record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                        continue;
                    }
                };
            repl.extend(fma_seq);

            let orig: Vec<Instruction> = insns[mul_idx..=add_idx].iter().map(|m| m.instr).collect();
            let orig_bytes: Vec<u8> = insns[mul_idx..=add_idx]
                .iter()
                .flat_map(|m| m.bytes.iter().copied())
                .collect();
            let new_bytes = match encode_instructions(&repl, start_va) {
                Ok(b) => b,
                Err(_) => {
                    record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                    continue;
                }
            };
            if new_bytes.len() > orig_bytes.len() {
                record_exclusion(&mut exclusions, ExclusionReason::SizeGrowth);
                continue;
            }

            let upper_zero_mask =
                liveness.upper_known_zero_before_insn(cfg, &flat_insns, block_id, global_mul_idx);
            let live_gprs = live_gpr_mask(&live_after.gprs);
            let proof = verify_candidate(
                &orig,
                &repl,
                ctx.mode,
                rule_id,
                live_gprs,
                &live_after.simd,
                live_after.flags,
                upper_zero_mask,
                false,
            );
            if proof.status != VerificationStatus::Proven {
                record_exclusion(&mut exclusions, ExclusionReason::InsufficientProof);
                continue;
            }

            let cost_delta = compare_sequences(&orig, &repl);
            if !zen2_profitable(&cost_delta) {
                record_exclusion(&mut exclusions, ExclusionReason::NoZen2Gain);
                continue;
            }

            for flag in &mut claimed[mul_idx..=add_idx] {
                *flag = true;
            }
            let bytes_saved = orig_bytes.len() as i32 - new_bytes.len() as i32;
            let orig_asm = format_disassembly(&orig_bytes, start_va);
            let new_asm = format_disassembly(&new_bytes, start_va);
            let id = ctx.next_id.fetch_add(1, Ordering::Relaxed);

            candidates.push(Candidate {
                id,
                function_rva: fn_rva,
                start_rva: start_va.saturating_sub(ctx.image.image_base),
                end_rva: end_va.saturating_sub(ctx.image.image_base),
                pass: PassId::FmaContract,
                rule_id: rule_id.to_owned(),
                description: "Contract vmul + vadd/vsub into single-rounding FMA3 instruction"
                    .to_owned(),
                orig_bytes,
                new_bytes,
                orig_asm,
                new_asm,
                bytes_saved,
                cost_delta: Some(cost_delta),
                proof: Some(proof),
                excluded: None,
            });
        }
    }

    (candidates, exclusions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::model::{BinaryFormat, CallAbi, LoadedImage};
    use crate::optimize::analysis::{WholeImageTargets, analyze_function_liveness};
    use iced_x86::{Decoder, DecoderOptions, Encoder, InstructionInfoFactory};
    use std::collections::BTreeSet;
    use std::sync::atomic::AtomicU64;

    fn build_fixture(
        insns: &[Instruction],
    ) -> (
        LoadedImage,
        FunctionSpan,
        FunctionCfg,
        FunctionLiveness,
        Vec<Vec<MachineInsn>>,
        Vec<BlockDag>,
        WholeImageTargets,
    ) {
        let base = 0x1000u64;
        let mut encoder = Encoder::new(64);
        let mut ip = base;
        for i in insns {
            let len = encoder.encode(i, ip).expect("encode");
            ip += len as u64;
        }
        let bytes = encoder.take_buffer();
        let span = FunctionSpan {
            start_va: base,
            end_va: base + bytes.len() as u64,
            bytes: bytes.clone(),
            raw_name: Some("test_fma".into()),
            section_index: Some(0),
        };
        let wt = WholeImageTargets::from_targets(BTreeSet::new());
        let cfg = FunctionCfg::build(&span, Some(&wt));
        let mut factory = InstructionInfoFactory::new();
        let mut decoder = Decoder::with_ip(64, &bytes, base, DecoderOptions::NONE);
        let mut flat = Vec::new();
        while decoder.can_decode() {
            let instr = decoder.decode();
            let off = (instr.ip() - base) as usize;
            let raw = bytes[off..off + instr.len()].to_vec();
            flat.push(MachineInsn::decode_with_factory(instr, raw, &mut factory));
        }
        let liveness = analyze_function_liveness(&cfg, &flat, CallAbi::Win64);
        let mut block_insns = Vec::new();
        let mut block_dags = Vec::new();
        for blk in &cfg.blocks {
            let slice = flat[blk.insn_range.clone()].to_vec();
            block_dags.push(BlockDag::build(&slice));
            block_insns.push(slice);
        }
        let image = LoadedImage {
            format: BinaryFormat::Pe64,
            abi: CallAbi::Win64,
            image_base: 0x1000,
            image_size: 0x4000,
            functions: vec![span.clone()],
            ..LoadedImage::default()
        };
        (image, span, cfg, liveness, block_insns, block_dags, wt)
    }

    #[test]
    fn strict_mode_rejects_and_records_requires_contract() {
        let seq = [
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
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq);
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, excl) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert!(cands.is_empty());
        assert_eq!(
            excl.get(ExclusionReason::RequiresContractMode.as_str())
                .copied(),
            Some(1)
        );
    }

    #[test]
    fn contract_mode_fuses_vmulps_vaddps_to_vfmadd213ps_in_place() {
        // vmulps ymm0, ymm0, ymm2; vaddps ymm0, ymm0, ymm3 -> vfmadd213ps ymm0, ymm2, ymm3 (5B vs 8B)
        let seq = [
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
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
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq);
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Contract,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].pass, PassId::FmaContract);
        assert_eq!(cands[0].rule_id, "fma_contract_vfmadd213ps");
        assert_eq!(cands[0].bytes_saved, 3);
        assert_eq!(
            cands[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn contract_mode_excludes_size_growth_when_extra_move_needed() {
        // vmulps ymm0, ymm1, ymm2 (4B) + vaddps ymm0, ymm0, ymm3 (4B) = 8B
        // vmovaps ymm0, ymm1 (4B) + vfmadd213ps ymm0, ymm2, ymm3 (5B) = 9B -> SizeGrowth
        let seq = [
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
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq);
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Contract,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, excl) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert!(cands.is_empty());
        assert_eq!(
            excl.get(ExclusionReason::SizeGrowth.as_str()).copied(),
            Some(1)
        );
    }

    #[test]
    fn contract_mode_fuses_non_adjacent_across_independent_gpr() {
        let seq = [
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM1,
                Register::YMM2,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with2(Code::Add_rm64_imm8, Register::RAX, 1i32).unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
                Register::YMM1,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq);
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Contract,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].rule_id, "fma_contract_vfmadd231ps");
        assert_eq!(cands[0].bytes_saved, 3);
        assert_eq!(
            cands[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn contract_mode_rejects_live_intermediate_register() {
        // YMM6 low-128 is non-volatile in Win64 ABI, so YMM6 is live at ret.
        let seq = [
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM6,
                Register::YMM2,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
                Register::YMM6,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq);
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Contract,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, excl) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert!(cands.is_empty());
        assert_eq!(
            excl.get(ExclusionReason::UpperLanesLive.as_str()).copied(),
            Some(1)
        );
    }

    #[test]
    fn contract_mode_fuses_folded_mem_operand_to_vfmadd231ps() {
        let mem = MemoryOperand::with_base_displ(Register::RIP, 0x3000);
        let seq = [
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM1,
                Register::YMM2,
                mem,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
                Register::YMM1,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq);
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Contract,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].rule_id, "fma_contract_vfmadd231ps");
        assert!(cands[0].bytes_saved > 0);
        let dec = Decoder::with_ip(64, &cands[0].new_bytes, 0x1000, DecoderOptions::NONE).decode();
        assert_eq!(dec.code(), Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256);
        assert_eq!(dec.ip_rel_memory_address(), 0x3000);
        assert_eq!(
            cands[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }
}
