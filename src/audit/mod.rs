#[cfg_attr(
    not(test),
    expect(dead_code, reason = "G-04 wires the analysis pipeline")
)]
mod analyze;
#[expect(dead_code, reason = "G-02 implements the binary loader; G-04 wires it")]
mod loader;
#[expect(dead_code, reason = "G-02 through G-04 consume the shared audit model")]
mod model;
#[expect(dead_code, reason = "G-04 implements and wires report rendering")]
mod render;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use crate::ir::find_llvm_tool;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding {
    Legacy,
    Vex,
    Evex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimdWidth {
    Scalar, // ss / sd / sh
    W128,   // xmm (packed)
    W256,   // ymm
    W512,   // zmm
    Mask,   // k0..k7 opmask ops (VEX-encoded)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpClass {
    Fp,
    Int,
    Logic,
    Move,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FpPrecision {
    Ss,
    Sd,
    Sh,
    Ps,
    Pd,
    Ph,
}

#[derive(Debug, PartialEq, Eq)]
struct PrevMul {
    width: SimdWidth,
    precision: FpPrecision,
    dst_reg: String,
}

#[derive(Default, Debug, PartialEq, Eq)]
struct WidthStats {
    fp: u64,
    int: u64,
    logic: u64,
    mov: u64,
    reg_only: u64,
    mem_op: u64,
    legacy: u64,
    vex: u64,
    evex: u64,
}

impl WidthStats {
    fn total(&self) -> u64 {
        self.fp + self.int + self.logic + self.mov
    }

    fn record(&mut self, class: OpClass, has_mem: bool, enc: Encoding) {
        match class {
            OpClass::Fp => self.fp += 1,
            OpClass::Int => self.int += 1,
            OpClass::Logic => self.logic += 1,
            OpClass::Move => self.mov += 1,
        }
        if has_mem {
            self.mem_op += 1;
        } else {
            self.reg_only += 1;
        }
        match enc {
            Encoding::Legacy => self.legacy += 1,
            Encoding::Vex => self.vex += 1,
            Encoding::Evex => self.evex += 1,
        }
    }
}

#[derive(Default)]
struct AuditStats {
    total: u64,
    scalar: WidthStats,
    w128: WidthStats,
    w256: WidthStats,
    w512: WidthStats,
    opmask: u64,
    fma_s: u64,
    fma_128: u64,
    fma_256: u64,
    fma_512: u64,
    unfused_s: u64,
    unfused_128: u64,
    unfused_256: u64,
    unfused_512: u64,
    vzeroupper: u64,
    vhadd: u64,
    fma_counts: HashMap<String, u64>,
    prev_mul: Option<PrevMul>,
}

impl AuditStats {
    fn ingest_line(&mut self, line: &str) {
        let s = line.trim();
        if s.is_empty()
            || s.ends_with(':')
            || s.contains("file format")
            || s.starts_with("Disassembly")
        {
            self.prev_mul = None;
            return;
        }
        let Some((mut mn, mut ops, enc)) = parse_instruction_line(s) else {
            return;
        };
        if matches!(mn, "int3" | "nop") {
            self.prev_mul = None;
            return;
        }
        if matches!(mn, "data16" | "cs" | "ds" | "es" | "fs" | "gs" | "ss") {
            return;
        }
        if matches!(mn, "lock" | "rep" | "repe" | "repne") && !ops.is_empty() {
            let mut p2 = ops.splitn(2, char::is_whitespace);
            mn = p2.next().unwrap_or("");
            ops = p2.next().unwrap_or("").trim();
        }
        self.total += 1;

        if matches!(mn, "vzeroupper" | "vzeroall") {
            if mn == "vzeroupper" {
                self.vzeroupper += 1;
            }
            self.prev_mul = None;
            return;
        }

        let width = classify_simd_width(mn, ops, enc);

        if let Some(w) = width {
            if matches!(mn, "vhaddps" | "vhsubps" | "vhaddpd" | "vhsubpd") {
                self.vhadd += 1;
            }
            if is_fma(mn) {
                *self.fma_counts.entry(mn.to_string()).or_insert(0) += 1;
                match w {
                    SimdWidth::Scalar => self.fma_s += 1,
                    SimdWidth::W128 => self.fma_128 += 1,
                    SimdWidth::W256 => self.fma_256 += 1,
                    SimdWidth::W512 => self.fma_512 += 1,
                    SimdWidth::Mask => {}
                }
            }

            let op = classify_op(mn);
            let has_mem = has_mem_operand(mn, ops);
            match w {
                SimdWidth::Scalar => self.scalar.record(op, has_mem, enc),
                SimdWidth::W128 => self.w128.record(op, has_mem, enc),
                SimdWidth::W256 => self.w256.record(op, has_mem, enc),
                SimdWidth::W512 => self.w512.record(op, has_mem, enc),
                SimdWidth::Mask => self.opmask += 1,
            }
        }

        if let (Some(prev), Some(cur_width), Some(add_prec)) =
            (&self.prev_mul, width, add_sub_precision(mn))
            && prev.width == cur_width
            && prev.precision == add_prec
            && add_sub_reads_reg(mn, ops, &prev.dst_reg)
        {
            match cur_width {
                SimdWidth::Scalar => self.unfused_s += 1,
                SimdWidth::W128 => self.unfused_128 += 1,
                SimdWidth::W256 => self.unfused_256 += 1,
                SimdWidth::W512 => self.unfused_512 += 1,
                SimdWidth::Mask => {}
            }
        }

        self.prev_mul = match (width, mul_precision(mn), mul_dst_reg(ops)) {
            (Some(w), Some(precision), Some(dst_reg)) if w != SimdWidth::Mask => Some(PrevMul {
                width: w,
                precision,
                dst_reg: dst_reg.to_string(),
            }),
            _ => None,
        };
    }

    fn format_report(&self, binary: &Path, elapsed_secs: f64) -> String {
        let denom = self.total.max(1) as f64;
        let scalar_tot = self.scalar.total();
        let w128_tot = self.w128.total();
        let w256_tot = self.w256.total();
        let w512_tot = self.w512.total();
        let leg_tot = self.scalar.legacy + self.w128.legacy + self.w256.legacy + self.w512.legacy;
        let vex_tot = self.scalar.vex + self.w128.vex + self.w256.vex + self.w512.vex + self.opmask;
        let evex_tot = self.scalar.evex + self.w128.evex + self.w256.evex + self.w512.evex;
        let reg_tot =
            self.scalar.reg_only + self.w128.reg_only + self.w256.reg_only + self.w512.reg_only;
        let mem_tot = self.scalar.mem_op + self.w128.mem_op + self.w256.mem_op + self.w512.mem_op;
        let fma_tot = self.fma_s + self.fma_128 + self.fma_256 + self.fma_512;
        let fma_packed = self.fma_128 + self.fma_256 + self.fma_512;
        let ratio_str = if self.fma_s > 0 {
            format!("{:.2}:1", fma_packed as f64 / self.fma_s as f64)
        } else if fma_packed > 0 {
            "inf:1".to_string()
        } else {
            "0:0".to_string()
        };

        let mut top_fma: Vec<(&String, &u64)> = self.fma_counts.iter().collect();
        top_fma.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));

        let mut out = String::new();
        let _ = writeln!(
            out,
            "=== cargo-fma audit: {} ({:.1}s) ===",
            binary.display(),
            elapsed_secs
        );
        let _ = writeln!(out, "  Total instructions : {}", self.total);
        let _ = writeln!(
            out,
            "  Scalar FP (ss/sd)  : {scalar_tot} ({:.3}%) [fp_arith={}, mov={} | reg={}, mem={} | leg={}, vex={}, evex={}]",
            100.0 * scalar_tot as f64 / denom,
            self.scalar.fp,
            self.scalar.mov,
            self.scalar.reg_only,
            self.scalar.mem_op,
            self.scalar.legacy,
            self.scalar.vex,
            self.scalar.evex,
        );
        let _ = writeln!(
            out,
            "  128-bit (xmm)      : {w128_tot} ({:.3}%) [packed_fp={} ({:.4}%), int={}, logic={}, mov={} | reg={}, mem={} | leg={}, vex={}, evex={}]",
            100.0 * w128_tot as f64 / denom,
            self.w128.fp,
            100.0 * self.w128.fp as f64 / denom,
            self.w128.int,
            self.w128.logic,
            self.w128.mov,
            self.w128.reg_only,
            self.w128.mem_op,
            self.w128.legacy,
            self.w128.vex,
            self.w128.evex,
        );
        let _ = writeln!(
            out,
            "  256-bit (ymm)      : {w256_tot} ({:.3}%) [packed_fp={} ({:.4}%), int={}, logic={}, mov={} | reg={}, mem={} | vex={}, evex={}]",
            100.0 * w256_tot as f64 / denom,
            self.w256.fp,
            100.0 * self.w256.fp as f64 / denom,
            self.w256.int,
            self.w256.logic,
            self.w256.mov,
            self.w256.reg_only,
            self.w256.mem_op,
            self.w256.vex,
            self.w256.evex,
        );
        let _ = writeln!(
            out,
            "  512-bit (zmm)      : {w512_tot} ({:.3}%) [packed_fp={} ({:.4}%), int={}, logic={}, mov={} | reg={}, mem={} | evex={}]",
            100.0 * w512_tot as f64 / denom,
            self.w512.fp,
            100.0 * self.w512.fp as f64 / denom,
            self.w512.int,
            self.w512.logic,
            self.w512.mov,
            self.w512.reg_only,
            self.w512.mem_op,
            self.w512.evex,
        );
        let _ = writeln!(
            out,
            "  Opmask (k0-k7)     : {} ({:.3}%)",
            self.opmask,
            100.0 * self.opmask as f64 / denom,
        );
        let _ = writeln!(
            out,
            "  Encoding summary   : legacy_sse={leg_tot} ({:.4}%), vex={vex_tot} ({:.3}%), evex={evex_tot} ({:.4}%)",
            100.0 * leg_tot as f64 / denom,
            100.0 * vex_tot as f64 / denom,
            100.0 * evex_tot as f64 / denom,
        );
        let _ = writeln!(
            out,
            "  SIMD operands      : reg_only={reg_tot} ({:.3}%), mem_op={mem_tot} ({:.3}%)",
            100.0 * reg_tot as f64 / denom,
            100.0 * mem_tot as f64 / denom,
        );
        let _ = writeln!(
            out,
            "  FMA3 TOTAL         : {fma_tot} ({:.4}%) [scalar={}, 128b={}, 256b={}, 512b={}]",
            100.0 * fma_tot as f64 / denom,
            self.fma_s,
            self.fma_128,
            self.fma_256,
            self.fma_512,
        );
        let _ = writeln!(out, "  Packed:Scalar FMA  : {ratio_str}");
        let _ = writeln!(
            out,
            "  Adjacent unfused   : scalar={}, 128b={}, 256b={}, 512b={} (reg-dep mul->add/sub)",
            self.unfused_s, self.unfused_128, self.unfused_256, self.unfused_512,
        );
        let _ = writeln!(
            out,
            "  vzeroupper         : {} | vhadd/vhsub: {}",
            self.vzeroupper, self.vhadd
        );
        if !top_fma.is_empty() {
            let top_str: Vec<String> = top_fma
                .into_iter()
                .take(8)
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            let _ = writeln!(out, "  Top FMA3           : {}", top_str.join(", "));
        }
        out
    }
}

fn is_fma(mn: &str) -> bool {
    mn.starts_with("vfmadd")
        || mn.starts_with("vfmsub")
        || mn.starts_with("vfnmadd")
        || mn.starts_with("vfnmsub")
}

fn mul_precision(mn: &str) -> Option<FpPrecision> {
    match mn.strip_prefix('v').unwrap_or(mn) {
        "mulss" => Some(FpPrecision::Ss),
        "mulsd" => Some(FpPrecision::Sd),
        "mulsh" => Some(FpPrecision::Sh),
        "mulps" => Some(FpPrecision::Ps),
        "mulpd" => Some(FpPrecision::Pd),
        "mulph" => Some(FpPrecision::Ph),
        _ => None,
    }
}

fn add_sub_precision(mn: &str) -> Option<FpPrecision> {
    match mn.strip_prefix('v').unwrap_or(mn) {
        "addss" | "subss" => Some(FpPrecision::Ss),
        "addsd" | "subsd" => Some(FpPrecision::Sd),
        "addsh" | "subsh" => Some(FpPrecision::Sh),
        "addps" | "subps" | "addsubps" => Some(FpPrecision::Ps),
        "addpd" | "subpd" | "addsubpd" => Some(FpPrecision::Pd),
        "addph" | "subph" => Some(FpPrecision::Ph),
        _ => None,
    }
}

fn parse_simd_reg(operand: &str) -> Option<&str> {
    let token = operand
        .trim()
        .split(|c: char| c.is_whitespace() || c == '{')
        .next()?;
    let rest = token
        .strip_prefix("xmm")
        .or_else(|| token.strip_prefix("ymm"))
        .or_else(|| token.strip_prefix("zmm"))?;
    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
        Some(token)
    } else {
        None
    }
}

fn mul_dst_reg(ops: &str) -> Option<&str> {
    ops.split(',').next().and_then(parse_simd_reg)
}

fn add_sub_reads_reg(mn: &str, ops: &str, target_reg: &str) -> bool {
    let mut parts = ops.split(',');
    if mn.starts_with('v') {
        // VEX/EVEX 3-operand: dst, src1, src2 [, {rounding}]
        // Operand 0 is destination only; arithmetic sources are operands 1 and 2.
        let _dst = parts.next();
        let src1 = parts.next().and_then(parse_simd_reg);
        let src2 = parts.next().and_then(parse_simd_reg);
        src1.is_some_and(|r| r.eq_ignore_ascii_case(target_reg))
            || src2.is_some_and(|r| r.eq_ignore_ascii_case(target_reg))
    } else {
        // Legacy SSE 2-operand: dst (read+write), src (read)
        let dst_src1 = parts.next().and_then(parse_simd_reg);
        let src2 = parts.next().and_then(parse_simd_reg);
        dst_src1.is_some_and(|r| r.eq_ignore_ascii_case(target_reg))
            || src2.is_some_and(|r| r.eq_ignore_ascii_case(target_reg))
    }
}

fn strip_asm_comment(ops: &str) -> &str {
    ops.split(['#', ';']).next().unwrap_or(ops).trim()
}

fn has_mem_operand(mn: &str, ops: &str) -> bool {
    let base = mn.strip_prefix('v').unwrap_or(mn);
    ops.contains('[') || base == "maskmovdqu"
}

fn is_hex_byte(token: &str) -> bool {
    token.len() == 2 && token.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_instruction_line(line: &str) -> Option<(&str, &str, Encoding)> {
    let mut rest = line.trim();
    let mut encoding = Encoding::Legacy;
    let mut prefix_done = false;

    loop {
        let tok = rest.split_whitespace().next()?;
        if !is_hex_byte(tok) {
            break;
        }
        if !prefix_done {
            let b = u8::from_str_radix(tok, 16).ok()?;
            match b {
                // Segment overrides (ES/CS/SS/DS/FS/GS) and addr-size override can precede VEX/EVEX.
                0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x67 => {}
                0x62 => {
                    encoding = Encoding::Evex;
                    prefix_done = true;
                }
                0xc4 | 0xc5 => {
                    encoding = Encoding::Vex;
                    prefix_done = true;
                }
                _ => prefix_done = true,
            }
        }
        rest = rest[tok.len()..].trim_start();
    }

    let (mn, raw_ops) = match rest.find(char::is_whitespace) {
        Some(idx) => (&rest[..idx], rest[idx..].trim()),
        None if !rest.is_empty() => (rest, ""),
        None => return None,
    };
    let ops = strip_asm_comment(raw_ops);
    Some((mn, ops, encoding))
}

fn classify_simd_width(mn: &str, ops: &str, enc: Encoding) -> Option<SimdWidth> {
    if ops.contains("zmm") {
        Some(SimdWidth::W512)
    } else if ops.contains("ymm") {
        Some(SimdWidth::W256)
    } else if ops.contains("xmm") {
        let base = mn.strip_prefix('v').unwrap_or(mn);
        let is_scalar = !base.starts_with('p')
            && !base.contains("broadcast")
            && (base.ends_with("ss")
                || base.ends_with("sd")
                || base.ends_with("sh")
                || (base.starts_with("cvt")
                    && (base.contains("ss2") || base.contains("sd2") || base.contains("sh2"))));
        Some(if is_scalar {
            SimdWidth::Scalar
        } else {
            SimdWidth::W128
        })
    } else if enc == Encoding::Vex && mn.starts_with('k') {
        Some(SimdWidth::Mask)
    } else {
        None
    }
}

fn classify_op(mn: &str) -> OpClass {
    let base = mn.strip_prefix('v').unwrap_or(mn);
    if matches!(
        base,
        "andps"
            | "andpd"
            | "andnps"
            | "andnpd"
            | "orps"
            | "orpd"
            | "xorps"
            | "xorpd"
            | "testps"
            | "testpd"
            | "pand"
            | "pandn"
            | "pandd"
            | "pandq"
            | "pandnd"
            | "pandnq"
            | "por"
            | "pord"
            | "porq"
            | "pxor"
            | "pxord"
            | "pxorq"
            | "pternlogd"
            | "pternlogq"
            | "ptest"
    ) {
        OpClass::Logic
    } else if base.starts_with("mov")
        || base.starts_with("pmov")
        || base.starts_with("maskmov")
        || base.starts_with("pmaskmov")
        || base == "lddqu"
        || base.starts_with("broadcast")
        || base.starts_with("pbroadcast")
        || base.starts_with("insert")
        || base.starts_with("extract")
        || base.starts_with("pinsr")
        || base.starts_with("pextr")
        || base.starts_with("shuf")
        || base.starts_with("pshuf")
        || base.starts_with("unpck")
        || base.starts_with("punpck")
        || base.starts_with("perm")
        || base.starts_with("align")
        || base == "palignr"
        || base.starts_with("blend")
        || base.starts_with("pblend")
        || base.starts_with("gather")
        || base.starts_with("pgather")
        || base.starts_with("scatter")
        || base.starts_with("pscatter")
        || base.starts_with("compress")
        || base.starts_with("pcompress")
        || base.starts_with("expand")
        || base.starts_with("pexpand")
        || base.starts_with("pack")
    {
        OpClass::Move
    } else if base.starts_with('p')
        || base.starts_with("aes")
        || base.starts_with("sha")
        || base.starts_with("gf2p8")
        || base.starts_with("sm3")
        || base.starts_with("sm4")
        || base == "mpsadbw"
        || base == "dbpsadbw"
    {
        OpClass::Int
    } else {
        OpClass::Fp
    }
}

fn find_objdump(sysroot: &Path, host: &str) -> PathBuf {
    if let Ok(p) = find_llvm_tool(sysroot, host, "llvm-objdump") {
        return p;
    }
    PathBuf::from(if cfg!(windows) {
        "llvm-objdump.exe"
    } else {
        "llvm-objdump"
    })
}

pub fn run_audit(sysroot: &Path, host: &str, binary: &Path) -> Result<(), String> {
    if !binary.is_file() {
        return Err(format!("binary not found: {}", binary.display()));
    }
    let objdump = find_objdump(sysroot, host);
    let t0 = Instant::now();

    let mut child = Command::new(&objdump)
        .args(["-d", "--x86-asm-syntax=intel", "--no-leading-addr"])
        .arg(binary)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", objdump.display()))?;

    let stdout = child
        .stdout
        .take()
        .ok_or("failed to capture llvm-objdump stdout")?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, stdout);
    let mut line = String::with_capacity(256);
    let mut stats = AuditStats::default();

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read objdump: {e}"))?;
        if n == 0 {
            break;
        }
        stats.ingest_line(&line);
    }

    let _ = child.wait();

    print!(
        "{}",
        stats.format_report(binary, t0.elapsed().as_secs_f64())
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifies_evex_vex_and_legacy_encodings() {
        for line in [
            "62 f1 7c 08 58 c1 vaddps xmm0, xmm0, xmm1",
            "62 f1 7c 28 58 c1 vaddps ymm0, ymm0, ymm1",
            "62 f1 7c 48 58 c1 vaddps zmm0, zmm0, zmm1",
            "64 62 f1 7c 48 58 00 vaddps zmm0, zmm0, zmmword ptr fs:[rax]",
        ] {
            let (_, _, enc) = parse_instruction_line(line).unwrap();
            assert_eq!(enc, Encoding::Evex, "expected EVEX encoding: {line}");
        }

        assert_eq!(
            parse_instruction_line("c5 f8 58 c1 vaddps xmm0, xmm0, xmm1")
                .unwrap()
                .2,
            Encoding::Vex
        );
        assert_eq!(
            parse_instruction_line("c4 e2 79 a8 c1 vfmadd213ps xmm0, xmm0, xmm1")
                .unwrap()
                .2,
            Encoding::Vex
        );
        assert_eq!(
            parse_instruction_line("0f 58 c1 addps xmm0, xmm1")
                .unwrap()
                .2,
            Encoding::Legacy
        );
    }

    #[test]
    fn classifies_widths_and_excludes_non_simd_vex() {
        assert_eq!(
            classify_simd_width("vaddss", "xmm0, xmm0, xmm1", Encoding::Vex),
            Some(SimdWidth::Scalar)
        );
        assert_eq!(
            classify_simd_width("vcvttss2si", "eax, xmm0", Encoding::Vex),
            Some(SimdWidth::Scalar)
        );
        assert_eq!(
            classify_simd_width("vaddps", "xmm0, xmm0, xmm1", Encoding::Evex),
            Some(SimdWidth::W128)
        );
        assert_eq!(
            classify_simd_width("vpmaxsd", "xmm0, xmm0, xmm1", Encoding::Vex),
            Some(SimdWidth::W128)
        );
        assert_eq!(
            classify_simd_width("vaddps", "ymm0, ymm0, ymm1", Encoding::Evex),
            Some(SimdWidth::W256)
        );
        assert_eq!(
            classify_simd_width("vaddps", "zmm0, zmm0, zmm1", Encoding::Evex),
            Some(SimdWidth::W512)
        );
        assert_eq!(
            classify_simd_width("kandw", "k1, k0, k1", Encoding::Vex),
            Some(SimdWidth::Mask)
        );
        assert_eq!(
            classify_simd_width("shlx", "eax, ecx, eax", Encoding::Vex),
            None
        );
    }

    #[test]
    fn separates_bitwise_logic_move_and_orthogonal_memory_operands() {
        let mut stats = AuditStats::default();
        for line in [
            // Register-only bitwise zeroing and logic ops must land in logic + reg_only
            "c5 f8 57 c9 vxorps xmm1, xmm1, xmm1",
            "c5 f8 55 c1 vandnps xmm0, xmm0, xmm1",
            "c5 f8 56 c1 vorps xmm0, xmm0, xmm1",
            "c5 f9 ef c0 vpxor xmm0, xmm0, xmm0",
            // Bitwise mask reading memory must land in logic + mem_op, NOT packed_fp
            "c5 f8 54 05 00 00 00 00 vandps xmm0, xmm0, xmmword ptr [rip + 0x0] # 0x100 <mask>",
            // Register-only move & shuffle must land in mov + reg_only
            "c5 f8 28 c1 vmovaps xmm0, xmm1",
            "c5 f8 c6 c1 00 vshufps xmm0, xmm0, xmm1, 0x0",
            // Memory load/store move must land in mov + mem_op
            "c5 f8 28 44 24 10 vmovaps xmm0, xmmword ptr [rsp + 0x10]",
            // Packed FP arithmetic with a memory operand must count as BOTH fp AND mem_op
            "c5 fc 58 00 vaddps ymm0, ymm0, ymmword ptr [rax]",
            // Register-only instruction with brackets only inside a comment must stay reg_only
            "c5 fa 58 c1 vaddss xmm0, xmm0, xmm1 # <[f32; 4]>",
        ] {
            stats.ingest_line(line);
        }

        // 128-bit: zero packed FP arithmetic, 5 logic (4 reg + 1 mem), 3 mov (2 reg + 1 mem)
        assert_eq!(stats.w128.total(), 8);
        assert_eq!(stats.w128.fp, 0);
        assert_eq!(stats.w128.int, 0);
        assert_eq!(stats.w128.logic, 5);
        assert_eq!(stats.w128.mov, 3);
        assert_eq!(stats.w128.reg_only, 6);
        assert_eq!(stats.w128.mem_op, 2);

        // 256-bit: vaddps with memory operand counts as both packed FP and mem_op
        assert_eq!(stats.w256.total(), 1);
        assert_eq!(stats.w256.fp, 1);
        assert_eq!(stats.w256.reg_only, 0);
        assert_eq!(stats.w256.mem_op, 1);

        // Scalar: bracket in trailing comment must not trigger mem_op
        assert_eq!(stats.scalar.total(), 1);
        assert_eq!(stats.scalar.fp, 1);
        assert_eq!(stats.scalar.reg_only, 1);
        assert_eq!(stats.scalar.mem_op, 0);

        let report = stats.format_report(Path::new("transforms.obj"), 0.1);
        assert!(report.contains("128-bit (xmm)      : 8 (80.000%) [packed_fp=0 (0.0000%), int=0, logic=5, mov=3 | reg=6, mem=2 | leg=0, vex=8, evex=0]"));
        assert!(report.contains("SIMD operands      : reg_only=7 (70.000%), mem_op=3 (30.000%)"));
    }

    #[test]
    fn checks_register_dependency_for_adjacent_unfused_fma_candidates() {
        let mut stats = AuditStats::default();
        for line in [
            // True VEX scalar dependency via src1
            "c5 f2 59 c2 vmulss xmm0, xmm1, xmm2",
            "c5 fa 58 d8 vaddss xmm3, xmm0, xmm0",
            // True VEX scalar dependency via src2
            "c5 f2 59 c2 vmulss xmm0, xmm1, xmm2",
            "c5 d8 5c d8 vsubss xmm3, xmm4, xmm0",
            // False positive: independent registers
            "c5 f2 59 c2 vmulss xmm0, xmm1, xmm2",
            "c5 d8 58 dd vaddss xmm3, xmm4, xmm5",
            // False positive: VEX add overwrites mul dst without reading it
            "c5 f2 59 c2 vmulss xmm0, xmm1, xmm2",
            "c5 d8 58 c5 vaddss xmm0, xmm4, xmm5",
            // False positive: precision mismatch (ss -> sd)
            "c5 f2 59 c2 vmulss xmm0, xmm1, xmm2",
            "c5 fb 58 d8 vaddsd xmm3, xmm0, xmm0",
            // False positive: separated by symbol boundary
            "c5 f2 59 c2 vmulss xmm0, xmm1, xmm2",
            "0000000000001040 <next_fn>:",
            "c5 fa 58 c3 vaddss xmm0, xmm0, xmm3",
            // True legacy 2-operand SSE dependency via dst (read+write)
            "f3 0f 59 c1 mulss xmm0, xmm1",
            "f3 0f 58 c2 addss xmm0, xmm2",
            // True legacy 2-operand SSE dependency via src
            "f3 0f 59 c1 mulss xmm0, xmm1",
            "f3 0f 58 d0 addss xmm2, xmm0",
            // False positive: legacy 2-operand SSE with unrelated registers
            "f3 0f 59 c1 mulss xmm0, xmm1",
            "f3 0f 58 d3 addss xmm2, xmm3",
            // True EVEX 512-bit dependency with opmask decorator on mul destination
            "62 f1 7c 49 59 c1 vmulps zmm0 {k1}{z}, zmm0, zmm1",
            "62 f1 7c 48 58 d2 vaddps zmm2, zmm0, zmm2",
            // True VEX 256-bit dependency where add also reads memory in src2
            "c5 fc 59 c1 vmulps ymm0, ymm0, ymm1",
            "c5 fc 58 00 vaddps ymm0, ymm0, ymmword ptr [rax]",
            // True VEX 128-bit dependency with tab-separated objdump output and wrapped hex bytes
            "c5 f8 59 84 24 00 10\tvmulps\txmm2, xmm0, xmmword ptr [rsp + 0x1000]",
            "00 00",
            "c5 e8 58 da\tvaddps\txmm3, xmm2, xmm2",
        ] {
            stats.ingest_line(line);
        }

        assert_eq!(stats.unfused_s, 4);
        assert_eq!(stats.unfused_128, 1);
        assert_eq!(stats.unfused_256, 1);
        assert_eq!(stats.unfused_512, 1);
    }

    #[test]
    fn counts_evex_fma_and_unfused_512_bit_consistently() {
        let mut stats = AuditStats::default();
        for line in [
            "62 f2 7d 48 a8 c1 vfmadd213ps zmm0, zmm0, zmm1",
            "62 f2 7d 28 a8 c1 vfmadd213ps ymm0, ymm0, ymm1",
            "62 f2 7d 08 a9 c1 vfmadd213ss xmm0, xmm0, xmm1",
            "62 f1 7c 48 59 c1 vmulps zmm0, zmm0, zmm1",
            "62 f1 7c 48 58 c1 vaddps zmm0, zmm0, zmm1",
            "c5 f8 77 vzeroupper",
            "c5 f8 41 c9 kandw k1, k0, k1",
        ] {
            stats.ingest_line(line);
        }

        assert_eq!(stats.total, 7);
        assert_eq!(stats.fma_512, 1);
        assert_eq!(stats.fma_256, 1);
        assert_eq!(stats.fma_s, 1);
        assert_eq!(stats.unfused_512, 1);
        assert_eq!(stats.unfused_128, 0);
        assert_eq!(stats.w512.fp, 3);
        assert_eq!(stats.w512.reg_only, 3);
        assert_eq!(stats.w512.mem_op, 0);
        assert_eq!(stats.w512.evex, 3);
        assert_eq!(stats.w128.total(), 0);
        assert_eq!(stats.vzeroupper, 1);
        assert_eq!(stats.opmask, 1);
    }
}
