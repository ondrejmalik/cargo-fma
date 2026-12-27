//! Safe x86-64 instruction encoder, RIP-relative relocator, and AMD Zen 2 NOP emitter.

use iced_x86::{
    Decoder, DecoderOptions, Encoder, Formatter, Instruction, IntelFormatter, Mnemonic, OpKind,
};

/// Encode `insns` starting at `ip` and perform a mandatory round-trip decode check
/// verifying instruction count, codes, encodings, operand kinds/values, and
/// RIP-relative / branch target preservation.
pub fn encode_instructions(insns: &[Instruction], ip: u64) -> Result<Vec<u8>, String> {
    if insns.is_empty() {
        return Ok(Vec::new());
    }

    let mut encoder = Encoder::new(64);
    let mut cursor_ip = ip;
    for (idx, instr) in insns.iter().enumerate() {
        if instr.is_invalid() {
            return Err(format!("cannot encode invalid instruction at index {idx}"));
        }
        let encoded_len = encoder
            .encode(instr, cursor_ip)
            .map_err(|e| format!("encode failed at index {idx} (ip={cursor_ip:#x}): {e}"))?;
        cursor_ip = cursor_ip
            .checked_add(encoded_len as u64)
            .ok_or_else(|| format!("instruction pointer overflow at index {idx}"))?;
    }

    let bytes = encoder.take_buffer();
    verify_round_trip(insns, &bytes, ip)?;
    Ok(bytes)
}

fn verify_round_trip(expected: &[Instruction], bytes: &[u8], ip: u64) -> Result<(), String> {
    let mut decoder = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let mut decoded_count = 0usize;
    let mut consumed = 0usize;

    while decoder.can_decode() {
        let dec = decoder.decode();
        if decoded_count >= expected.len() {
            return Err(format!(
                "round-trip decode produced more instructions than expected (>{})",
                expected.len()
            ));
        }
        let orig = &expected[decoded_count];
        consumed += dec.len();

        if dec.is_invalid() {
            return Err(format!(
                "round-trip decode produced invalid instruction at index {decoded_count} (ip={:#x})",
                dec.ip()
            ));
        }
        if dec.code() != orig.code() {
            return Err(format!(
                "round-trip code mismatch at index {decoded_count}: expected {:?}, got {:?}",
                orig.code(),
                dec.code()
            ));
        }
        if dec.encoding() != orig.encoding() {
            return Err(format!(
                "round-trip encoding mismatch at index {decoded_count}: expected {:?}, got {:?}",
                orig.encoding(),
                dec.encoding()
            ));
        }
        if dec.op_count() != orig.op_count() {
            return Err(format!(
                "round-trip operand count mismatch at index {decoded_count}: expected {}, got {}",
                orig.op_count(),
                dec.op_count()
            ));
        }

        for op in 0..orig.op_count() {
            verify_operand_match(orig, &dec, op, decoded_count)?;
        }

        if orig.is_ip_rel_memory_operand()
            && dec.ip_rel_memory_address() != orig.ip_rel_memory_address()
        {
            return Err(format!(
                "round-trip RIP-relative target mismatch at index {decoded_count}: expected {:#x}, got {:#x}",
                orig.ip_rel_memory_address(),
                dec.ip_rel_memory_address()
            ));
        }

        decoded_count += 1;
    }

    if decoded_count != expected.len() {
        return Err(format!(
            "round-trip decode count mismatch: expected {}, got {decoded_count}",
            expected.len()
        ));
    }
    if consumed != bytes.len() {
        return Err(format!(
            "round-trip decode did not consume all bytes: consumed {consumed} of {}",
            bytes.len()
        ));
    }
    Ok(())
}

fn verify_operand_match(
    orig: &Instruction,
    dec: &Instruction,
    op: u32,
    idx: usize,
) -> Result<(), String> {
    let ok = orig.op_kind(op);
    let dk = dec.op_kind(op);
    if ok != dk {
        return Err(format!(
            "round-trip op{op} kind mismatch at index {idx}: expected {ok:?}, got {dk:?}"
        ));
    }
    match ok {
        OpKind::Register => {
            if orig.op_register(op) != dec.op_register(op) {
                return Err(format!(
                    "round-trip op{op} register mismatch at index {idx}: expected {:?}, got {:?}",
                    orig.op_register(op),
                    dec.op_register(op)
                ));
            }
        }
        OpKind::Memory => {
            if orig.memory_base() != dec.memory_base()
                || orig.memory_index() != dec.memory_index()
                || orig.memory_index_scale() != dec.memory_index_scale()
                || orig.memory_segment() != dec.memory_segment()
                || orig.memory_size() != dec.memory_size()
            {
                return Err(format!(
                    "round-trip memory operand structure mismatch at index {idx}"
                ));
            }
            if orig.is_ip_rel_memory_operand() {
                if orig.ip_rel_memory_address() != dec.ip_rel_memory_address() {
                    return Err(format!(
                        "round-trip RIP-relative address mismatch at index {idx}: expected {:#x}, got {:#x}",
                        orig.ip_rel_memory_address(),
                        dec.ip_rel_memory_address()
                    ));
                }
            } else if orig.memory_displacement64() != dec.memory_displacement64() {
                return Err(format!(
                    "round-trip memory displacement mismatch at index {idx}: expected {:#x}, got {:#x}",
                    orig.memory_displacement64(),
                    dec.memory_displacement64()
                ));
            }
        }
        OpKind::Immediate8 => {
            if orig.immediate8() != dec.immediate8() {
                return Err(format!("round-trip imm8 mismatch at index {idx}"));
            }
        }
        OpKind::Immediate8_2nd => {
            if orig.immediate8_2nd() != dec.immediate8_2nd() {
                return Err(format!("round-trip imm8_2nd mismatch at index {idx}"));
            }
        }
        OpKind::Immediate16 => {
            if orig.immediate16() != dec.immediate16() {
                return Err(format!("round-trip imm16 mismatch at index {idx}"));
            }
        }
        OpKind::Immediate32 => {
            if orig.immediate32() != dec.immediate32() {
                return Err(format!("round-trip imm32 mismatch at index {idx}"));
            }
        }
        OpKind::Immediate64 => {
            if orig.immediate64() != dec.immediate64() {
                return Err(format!("round-trip imm64 mismatch at index {idx}"));
            }
        }
        OpKind::Immediate8to16 => {
            if orig.immediate8to16() != dec.immediate8to16() {
                return Err(format!("round-trip imm8to16 mismatch at index {idx}"));
            }
        }
        OpKind::Immediate8to32 => {
            if orig.immediate8to32() != dec.immediate8to32() {
                return Err(format!("round-trip imm8to32 mismatch at index {idx}"));
            }
        }
        OpKind::Immediate8to64 => {
            if orig.immediate8to64() != dec.immediate8to64() {
                return Err(format!("round-trip imm8to64 mismatch at index {idx}"));
            }
        }
        OpKind::Immediate32to64 => {
            if orig.immediate32to64() != dec.immediate32to64() {
                return Err(format!("round-trip imm32to64 mismatch at index {idx}"));
            }
        }
        OpKind::NearBranch16 => {
            if orig.near_branch16() != dec.near_branch16() {
                return Err(format!("round-trip near branch16 mismatch at index {idx}"));
            }
        }
        OpKind::NearBranch32 => {
            if orig.near_branch32() != dec.near_branch32() {
                return Err(format!("round-trip near branch32 mismatch at index {idx}"));
            }
        }
        OpKind::NearBranch64 if orig.near_branch64() != dec.near_branch64() => {
            return Err(format!(
                "round-trip near branch64 mismatch at index {idx}: expected {:#x}, got {:#x}",
                orig.near_branch64(),
                dec.near_branch64()
            ));
        }
        _ => {}
    }
    Ok(())
}

/// Relocate a RIP-relative instruction from `old_ip` to `new_ip`, adjusting its
/// signed 32-bit displacement safely and rejecting out-of-range offsets.
pub fn relocate_rip_relative(
    instr: &Instruction,
    old_ip: u64,
    new_ip: u64,
) -> Result<Instruction, String> {
    if !instr.is_ip_rel_memory_operand() {
        return Ok(*instr);
    }

    let target_va = if instr.ip() == 0 && instr.len() > 0 && old_ip != 0 {
        // Instruction might carry raw relative displacement if never decoded with IP,
        // or an absolute target VA if built via iced-x86 helpers. Prefer absolute target
        // if memory_displacement64 exceeds i32 range.
        let disp64 = instr.memory_displacement64();
        if disp64 <= u32::MAX as u64 {
            // Check whether it was built as a target VA equal to ip_rel_memory_address.
            // iced-x86 stores the absolute VA in memory_displacement64 for RIP-rel operands.
            let end_ip = old_ip
                .checked_add(instr.len() as u64)
                .ok_or("old_ip + len overflow")?;
            let delta = (disp64 as i128) - (end_ip as i128);
            if delta >= i32::MIN as i128 && delta <= i32::MAX as i128 {
                disp64
            } else {
                let raw = disp64 as u32 as i32 as i128;
                let relocated = (end_ip as i128) + raw;
                u64::try_from(relocated)
                    .map_err(|_| "RIP-relative target address out of u64 range".to_string())?
            }
        } else {
            instr.ip_rel_memory_address()
        }
    } else {
        instr.ip_rel_memory_address()
    };

    let mut reloc = *instr;
    reloc.set_memory_displacement64(target_va);

    let mut encoder = Encoder::new(64);
    let encoded_len = encoder
        .encode(&reloc, new_ip)
        .map_err(|e| format!("failed to relocate RIP-relative instruction to {new_ip:#x}: {e}"))?;
    let next_ip = (new_ip as i128) + (encoded_len as i128);
    let new_disp = (target_va as i128) - next_ip;
    if new_disp < i32::MIN as i128 || new_disp > i32::MAX as i128 {
        return Err(format!(
            "RIP-relative displacement out of i32 range: target={target_va:#x}, new_ip={new_ip:#x}, disp={new_disp}"
        ));
    }

    let bytes = encoder.take_buffer();
    let mut decoder = Decoder::with_ip(64, &bytes, new_ip, DecoderOptions::NONE);
    let decoded = decoder.decode();
    if decoded.is_invalid()
        || decoded.code() != instr.code()
        || decoded.ip_rel_memory_address() != target_va
        || decoded.len() != bytes.len()
    {
        return Err(format!(
            "relocated RIP-relative verification failed at {new_ip:#x} (target={target_va:#x})"
        ));
    }
    Ok(decoded)
}

/// Standard AMD/Intel multi-byte NOP encodings (1..=11 bytes).
/// Avoids long runs of single-byte `0x90`.
const ZEN2_NOPS: [&[u8]; 11] = [
    &[0x90],                                                       // 1
    &[0x66, 0x90],                                                 // 2
    &[0x0F, 0x1F, 0x00],                                           // 3
    &[0x0F, 0x1F, 0x40, 0x00],                                     // 4
    &[0x0F, 0x1F, 0x44, 0x00, 0x00],                               // 5
    &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],                         // 6
    &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],                   // 7
    &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],             // 8
    &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],       // 9
    &[0x66, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00], // 10
    &[
        0x66, 0x66, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
    ], // 11
];

/// Emit optimal AMD Zen 2 multi-byte NOP padding of exactly `len` bytes.
pub fn emit_zen2_nops(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut rem = len;
    while rem > 0 {
        let chunk = if rem <= 11 {
            rem
        } else {
            // Keep at most one 0x66 prefix on repeated chunks and never leave
            // a trailing 1-byte 0x90 for any total length >= 2.
            9
        };
        out.extend_from_slice(ZEN2_NOPS[chunk - 1]);
        rem -= chunk;
    }
    out
}

/// Round-trip decode `bytes` and confirm every byte decodes as a valid NOP.
pub fn verify_nop_padding(bytes: &[u8]) -> Result<(), String> {
    let mut decoder = Decoder::new(64, bytes, DecoderOptions::NONE);
    let mut consumed = 0usize;
    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            return Err(format!(
                "invalid instruction in NOP padding at offset {consumed}"
            ));
        }
        if instr.mnemonic() != Mnemonic::Nop {
            return Err(format!(
                "non-NOP instruction {:?} in NOP padding at offset {consumed}",
                instr.mnemonic()
            ));
        }
        consumed += instr.len();
    }
    if consumed != bytes.len() {
        return Err(format!(
            "NOP padding decode consumed {consumed} of {} bytes",
            bytes.len()
        ));
    }
    Ok(())
}

/// Format decoded x86-64 instructions as Intel assembly lines for diff reports.
pub fn format_disassembly(bytes: &[u8], ip: u64) -> String {
    let mut decoder = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let mut formatter = IntelFormatter::new();
    let mut lines = Vec::new();
    let mut text = String::new();
    while decoder.can_decode() {
        let instr = decoder.decode();
        text.clear();
        formatter.format(&instr, &mut text);
        lines.push(format!("{:#010x}: {text}", instr.ip()));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Code, MemoryOperand, Register};

    #[test]
    fn encode_round_trip_vex_and_gpr() {
        let insns = [
            Instruction::with3(
                Code::VEX_Vaddps_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM1,
                Register::XMM2,
            )
            .unwrap(),
            Instruction::with2(Code::Xor_r32_rm32, Register::EAX, Register::EAX).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let ip = 0x0001_4000_1000;
        let bytes = encode_instructions(&insns, ip).expect("encode should succeed");
        assert!(!bytes.is_empty());

        let mut dec = Decoder::with_ip(64, &bytes, ip, DecoderOptions::NONE);
        let decoded: Vec<_> =
            std::iter::from_fn(|| dec.can_decode().then(|| dec.decode())).collect();
        assert_eq!(decoded.len(), 3);
        assert_eq!(decoded[0].code(), Code::VEX_Vaddps_xmm_xmm_xmmm128);
        assert_eq!(decoded[1].code(), Code::Xor_r32_rm32);
        assert_eq!(decoded[2].code(), Code::Retnq);
    }

    #[test]
    fn encode_preserves_rip_relative_target() {
        let target = 0x0001_4000_5000_u64;
        let mem = MemoryOperand::with_base_displ(Register::RIP, target as i64);
        let insn = Instruction::with2(Code::Mov_r64_rm64, Register::RAX, mem).unwrap();
        let bytes = encode_instructions(&[insn], 0x0001_4000_1000).expect("encode rip-rel");
        let mut dec = Decoder::with_ip(64, &bytes, 0x0001_4000_1000, DecoderOptions::NONE);
        let got = dec.decode();
        assert_eq!(got.ip_rel_memory_address(), target);
    }

    #[test]
    fn relocate_rip_relative_in_range_and_out_of_range() {
        let orig_bytes = [0x48, 0x8B, 0x05, 0xF9, 0x3F, 0x00, 0x00]; // mov rax, [rip+0x3ff9]
        let old_ip = 0x0001_4000_1000_u64;
        let mut dec = Decoder::with_ip(64, &orig_bytes, old_ip, DecoderOptions::NONE);
        let instr = dec.decode();
        let target = instr.ip_rel_memory_address();
        assert_eq!(target, 0x0001_4000_5000);

        let moved = relocate_rip_relative(&instr, old_ip, 0x0001_4000_2000).expect("in range");
        assert_eq!(moved.ip_rel_memory_address(), target);

        let far_err = relocate_rip_relative(&instr, old_ip, 0x0001_4000_1000 + 0x0001_0000_0000);
        assert!(far_err.is_err(), "out-of-range RIP-rel must fail closed");
    }

    #[test]
    fn relocate_non_rip_relative_is_identity() {
        let insn = Instruction::with2(Code::Add_r64_rm64, Register::RAX, Register::RBX).unwrap();
        let out = relocate_rip_relative(&insn, 0x1000, 0x9000).unwrap();
        assert_eq!(out, insn);
    }

    #[test]
    fn emit_zen2_nops_exact_lengths_and_valid() {
        for len in 0..=64 {
            let nops = emit_zen2_nops(len);
            assert_eq!(nops.len(), len);
            verify_nop_padding(&nops).unwrap_or_else(|e| panic!("len={len}: {e}"));
            if len >= 2 {
                // Must never emit consecutive 0x90 runs.
                assert!(
                    !nops.windows(2).any(|w| w == [0x90, 0x90]),
                    "len={len} emitted 0x90 run: {nops:02x?}"
                );
            }
        }
    }

    #[test]
    fn verify_nop_padding_rejects_non_nop() {
        assert!(verify_nop_padding(&[0xC3]).is_err());
        assert!(verify_nop_padding(&[0x90, 0xCC]).is_err());
        assert!(verify_nop_padding(&[0x0F, 0x1F]).is_err());
    }
}
