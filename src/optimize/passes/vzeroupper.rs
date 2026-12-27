//! Eliminate redundant `vzeroupper` instructions when the upper lanes
//! `[255:128]` (and `[511:256]`) of all 16 vector registers are already proven
//! `KnownZero` immediately before the instruction.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::Mnemonic;

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::{BlockDag, FunctionCfg, FunctionLiveness, MachineInsn, NUM_GPRS};
use crate::optimize::cost::{compare_sequences, zen2_profitable};
use crate::optimize::model::{Candidate, ExclusionReason, PassId, VerificationStatus};
use crate::optimize::rewrite::encode_instructions;
use crate::optimize::rewrite::encoder::format_disassembly;
use crate::optimize::verify::verify_candidate;

use super::PassContext;

const ALL_UPPER_ZERO_MASK: u16 = u16::MAX;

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

/// Discover and verify redundant `vzeroupper` eliminations across a function.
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

        for (local_idx, insn) in insns.iter().enumerate() {
            if insn.instr.mnemonic() != Mnemonic::Vzeroupper {
                continue;
            }

            let global_idx = block_start + local_idx;
            if global_idx >= flat_insns.len() {
                record_exclusion(&mut exclusions, ExclusionReason::UnknownControlFlow);
                continue;
            }

            let start_va = insn.address;
            let end_va = start_va.saturating_add(insn.bytes.len() as u64);

            if ctx.targets.has_interior(start_va, end_va) {
                record_exclusion(&mut exclusions, ExclusionReason::InteriorTarget);
                continue;
            }

            let upper_zero_mask =
                liveness.upper_known_zero_before_insn(cfg, &flat_insns, block_id, global_idx);
            if upper_zero_mask != ALL_UPPER_ZERO_MASK {
                record_exclusion(&mut exclusions, ExclusionReason::UpperLanesLive);
                continue;
            }

            let live_after = liveness.live_after_insn(cfg, &flat_insns, block_id, global_idx);
            let live_gprs = live_gpr_mask(&live_after.gprs);
            let live_simd = live_after.simd;
            let live_flags = live_after.flags;

            let orig = [insn.instr];
            let repl = [];
            let new_bytes = match encode_instructions(&repl, start_va) {
                Ok(b) => b,
                Err(_) => {
                    record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                    continue;
                }
            };
            if new_bytes.len() > insn.bytes.len() {
                record_exclusion(&mut exclusions, ExclusionReason::SizeGrowth);
                continue;
            }

            let rule_id = "vzeroupper_elim_known_zero";
            let proof = verify_candidate(
                &orig,
                &repl,
                ctx.mode,
                rule_id,
                live_gprs,
                &live_simd,
                live_flags,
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

            let orig_bytes = insn.bytes.clone();
            let bytes_saved = orig_bytes.len() as i32 - new_bytes.len() as i32;
            let orig_asm = format_disassembly(&orig_bytes, start_va);
            let new_asm = format_disassembly(&new_bytes, start_va);
            let id = ctx.next_id.fetch_add(1, Ordering::Relaxed);

            candidates.push(Candidate {
                id,
                function_rva: fn_rva,
                start_rva: start_va.saturating_sub(ctx.image.image_base),
                end_rva: end_va.saturating_sub(ctx.image.image_base),
                pass: PassId::VzeroupperElim,
                rule_id: rule_id.to_owned(),
                description:
                    "Eliminate redundant vzeroupper (all 16 YMM upper lanes already KnownZero)"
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
    use crate::optimize::model::OptMode;
    use iced_x86::{
        Code, Decoder, DecoderOptions, Encoder, Instruction, InstructionInfoFactory, Register,
    };
    use std::collections::BTreeSet;
    use std::sync::atomic::AtomicU64;

    fn build_fixture(
        insns: &[Instruction],
        targets: BTreeSet<u64>,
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
            raw_name: Some("test_vzeroupper".into()),
            section_index: Some(0),
        };
        let wt = WholeImageTargets::from_targets(targets);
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
            image_size: 0x1000,
            functions: vec![span.clone()],
            ..LoadedImage::default()
        };
        (image, span, cfg, liveness, block_insns, block_dags, wt)
    }

    #[test]
    fn eliminates_redundant_vzeroupper_after_vzeroall() {
        let seq = [
            Instruction::with(Code::VEX_Vzeroall),
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq, BTreeSet::new());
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
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].pass, PassId::VzeroupperElim);
        assert!(cands[0].new_bytes.is_empty());
        assert_eq!(cands[0].bytes_saved, 3);
        assert_eq!(
            cands[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
        assert!(excl.is_empty());
    }

    #[test]
    fn rejects_vzeroupper_with_dirty_upper_lane() {
        let seq = [
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                Register::YMM2,
            )
            .unwrap(),
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq, BTreeSet::new());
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
            excl.get(ExclusionReason::UpperLanesLive.as_str()).copied(),
            Some(1)
        );
    }

    #[test]
    fn rejects_vzeroupper_with_unknown_entry_state() {
        let seq = [
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq, BTreeSet::new());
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
            excl.get(ExclusionReason::UpperLanesLive.as_str()).copied(),
            Some(1)
        );
    }

    #[test]
    fn rejects_vzeroupper_with_interior_target() {
        let seq = [
            Instruction::with(Code::VEX_Vzeroall),
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with(Code::Retnq),
        ];
        // vzeroall is 3B at 0x1000..0x1003, vzeroupper is 3B at 0x1003..0x1006
        let targets = BTreeSet::from([0x1004u64]);
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq, targets);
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
            excl.get(ExclusionReason::InteriorTarget.as_str()).copied(),
            Some(1)
        );
    }

    #[test]
    fn eliminates_vzeroupper_after_vzeroupper_across_nops_and_vex128() {
        let seq = [
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with(Code::Nopd),
            Instruction::with2(
                Code::VEX_Vmovaps_xmm_xmmm128,
                Register::XMM0,
                Register::XMM1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM0,
                Register::XMM2,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vxorps_xmm_xmm_xmmm128,
                Register::XMM3,
                Register::XMM3,
                Register::XMM3,
            )
            .unwrap(),
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq, BTreeSet::new());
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
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].rule_id, "vzeroupper_elim_known_zero");
        assert_eq!(cands[0].bytes_saved, 3);
        assert_eq!(
            excl.get(ExclusionReason::UpperLanesLive.as_str()).copied(),
            Some(1)
        );
    }

    #[test]
    fn eliminates_vzeroupper_after_all_16_vex128_writes_and_rejects_15() {
        let xmms = [
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
            Register::XMM3,
            Register::XMM4,
            Register::XMM5,
            Register::XMM6,
            Register::XMM7,
            Register::XMM8,
            Register::XMM9,
            Register::XMM10,
            Register::XMM11,
            Register::XMM12,
            Register::XMM13,
            Register::XMM14,
            Register::XMM15,
        ];
        let mut seq: Vec<Instruction> = xmms
            .iter()
            .enumerate()
            .map(|(i, &r)| match i % 3 {
                0 => Instruction::with2(Code::VEX_Vmovaps_xmm_xmmm128, r, r).unwrap(),
                1 => Instruction::with3(Code::VEX_Vaddps_xmm_xmm_xmmm128, r, r, r).unwrap(),
                _ => Instruction::with3(Code::VEX_Vxorps_xmm_xmm_xmmm128, r, r, r).unwrap(),
            })
            .collect();
        seq.push(Instruction::with(Code::VEX_Vzeroupper));
        seq.push(Instruction::with(Code::Retnq));

        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq, BTreeSet::new());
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
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].rule_id, "vzeroupper_elim_known_zero");
        assert!(excl.is_empty());

        // Drop the 16th write so XMM15's upper lane remains Unknown.
        let mut seq15 = seq;
        seq15.remove(15);
        let (image2, span2, cfg2, liveness2, bi2, bd2, wt2) =
            build_fixture(&seq15, BTreeSet::new());
        let ctx2 = PassContext {
            image: &image2,
            targets: &wt2,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands2, excl2) = run(&ctx2, &span2, &cfg2, &liveness2, &bi2, &bd2);
        assert!(cands2.is_empty());
        assert_eq!(
            excl2.get(ExclusionReason::UpperLanesLive.as_str()).copied(),
            Some(1)
        );
    }

    #[test]
    fn rejects_vzeroupper_after_vzeroupper_separated_by_call() {
        let seq = [
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with_branch(Code::Call_rel32_64, 0x2000).unwrap(),
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq, BTreeSet::new());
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
            excl.get(ExclusionReason::UpperLanesLive.as_str()).copied(),
            Some(2)
        );
    }
}
