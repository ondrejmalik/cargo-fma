use std::collections::HashMap;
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
    Mem,
}

#[derive(Default, Debug, PartialEq, Eq)]
struct WidthStats {
    fp: u64,
    int: u64,
    mem: u64,
    legacy: u64,
    vex: u64,
    evex: u64,
}

impl WidthStats {
    fn total(&self) -> u64 {
        self.fp + self.int + self.mem
    }

    fn record(&mut self, class: OpClass, enc: Encoding) {
        match class {
            OpClass::Fp => self.fp += 1,
            OpClass::Int => self.int += 1,
            OpClass::Mem => self.mem += 1,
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
    prev_mn: String,
    prev_width: Option<SimdWidth>,
}

impl AuditStats {
    fn ingest_line(&mut self, line: &str) {
        let s = line.trim();
        if s.is_empty()
            || s.ends_with(':')
            || s.contains("file format")
            || s.starts_with("Disassembly")
        {
            return;
        }
        let Some((mut mn, mut ops, enc)) = parse_instruction_line(s) else {
            return;
        };
        if matches!(
            mn,
            "int3" | "nop" | "data16" | "cs" | "ds" | "es" | "fs" | "gs" | "ss"
        ) {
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
            self.prev_mn.clear();
            self.prev_width = None;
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
            match w {
                SimdWidth::Scalar => self.scalar.record(op, enc),
                SimdWidth::W128 => self.w128.record(op, enc),
                SimdWidth::W256 => self.w256.record(op, enc),
                SimdWidth::W512 => self.w512.record(op, enc),
                SimdWidth::Mask => self.opmask += 1,
            }
        }

        if matches!(self.prev_mn.as_str(), "vmulss" | "vmulsd")
            && matches!(mn, "vaddss" | "vsubss" | "vaddsd" | "vsubsd")
        {
            self.unfused_s += 1;
        } else if matches!(self.prev_mn.as_str(), "vmulps" | "vmulpd")
            && matches!(mn, "vaddps" | "vsubps" | "vaddpd" | "vsubpd")
        {
            match (self.prev_width, width) {
                (Some(SimdWidth::W512), Some(SimdWidth::W512)) => self.unfused_512 += 1,
                (Some(SimdWidth::W256), Some(SimdWidth::W256)) => self.unfused_256 += 1,
                (Some(SimdWidth::W128), Some(SimdWidth::W128)) => self.unfused_128 += 1,
                _ => {}
            }
        }

        self.prev_mn.clear();
        self.prev_mn.push_str(mn);
        self.prev_width = width;
    }
}

fn is_fma(mn: &str) -> bool {
    mn.starts_with("vfmadd")
        || mn.starts_with("vfmsub")
        || mn.starts_with("vfnmadd")
        || mn.starts_with("vfnmsub")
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

    let (mn, ops) = match rest.find(char::is_whitespace) {
        Some(idx) => (&rest[..idx], rest[idx..].trim()),
        None if !rest.is_empty() => (rest, ""),
        None => return None,
    };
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
            && (base.ends_with("ss") || base.ends_with("sd") || base.ends_with("sh"));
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
    if base.starts_with("mov")
        || base.starts_with("broadcast")
        || base.starts_with("pbroadcast")
        || base.starts_with("insert")
        || base.starts_with("extract")
        || base.starts_with("pxor")
        || base.starts_with("xorps")
        || base.starts_with("xorpd")
    {
        OpClass::Mem
    } else if base.starts_with('p') {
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

    let denom = stats.total.max(1) as f64;
    let scalar_tot = stats.scalar.total();
    let w128_tot = stats.w128.total();
    let w256_tot = stats.w256.total();
    let w512_tot = stats.w512.total();
    let leg_tot =
        stats.scalar.legacy + stats.w128.legacy + stats.w256.legacy + stats.w512.legacy;
    let vex_tot =
        stats.scalar.vex + stats.w128.vex + stats.w256.vex + stats.w512.vex + stats.opmask;
    let evex_tot = stats.scalar.evex + stats.w128.evex + stats.w256.evex + stats.w512.evex;
    let fma_tot = stats.fma_s + stats.fma_128 + stats.fma_256 + stats.fma_512;
    let fma_packed = stats.fma_128 + stats.fma_256 + stats.fma_512;
    let ratio_str = if stats.fma_s > 0 {
        format!("{:.2}:1", fma_packed as f64 / stats.fma_s as f64)
    } else if fma_packed > 0 {
        "inf:1".to_string()
    } else {
        "0:0".to_string()
    };

    let mut top_fma: Vec<(&String, &u64)> = stats.fma_counts.iter().collect();
    top_fma.sort_by(|a, b| b.1.cmp(a.1));

    println!(
        "=== cargo-fma audit: {} ({:.1}s) ===",
        binary.display(),
        t0.elapsed().as_secs_f64()
    );
    println!("  Total instructions : {}", stats.total);
    println!(
        "  Scalar FP (ss/sd)  : {scalar_tot} ({:.3}%) [fp={}, mem={} | leg={}, vex={}, evex={}]",
        100.0 * scalar_tot as f64 / denom,
        stats.scalar.fp,
        stats.scalar.mem,
        stats.scalar.legacy,
        stats.scalar.vex,
        stats.scalar.evex,
    );
    println!(
        "  128-bit (xmm)      : {w128_tot} ({:.3}%) [fp={}, int={}, mem={} | leg={}, vex={}, evex={}]",
        100.0 * w128_tot as f64 / denom,
        stats.w128.fp,
        stats.w128.int,
        stats.w128.mem,
        stats.w128.legacy,
        stats.w128.vex,
        stats.w128.evex,
    );
    println!(
        "  256-bit (ymm)      : {w256_tot} ({:.3}%) [fp={} ({:.4}%), int={}, mem={} | vex={}, evex={}]",
        100.0 * w256_tot as f64 / denom,
        stats.w256.fp,
        100.0 * stats.w256.fp as f64 / denom,
        stats.w256.int,
        stats.w256.mem,
        stats.w256.vex,
        stats.w256.evex,
    );
    println!(
        "  512-bit (zmm)      : {w512_tot} ({:.3}%) [fp={} ({:.4}%), int={}, mem={} | evex={}]",
        100.0 * w512_tot as f64 / denom,
        stats.w512.fp,
        100.0 * stats.w512.fp as f64 / denom,
        stats.w512.int,
        stats.w512.mem,
        stats.w512.evex,
    );
    println!(
        "  Opmask (k0-k7)     : {} ({:.3}%)",
        stats.opmask,
        100.0 * stats.opmask as f64 / denom,
    );
    println!(
        "  Encoding summary   : legacy_sse={leg_tot} ({:.4}%), vex={vex_tot} ({:.3}%), evex={evex_tot} ({:.4}%)",
        100.0 * leg_tot as f64 / denom,
        100.0 * vex_tot as f64 / denom,
        100.0 * evex_tot as f64 / denom,
    );
    println!(
        "  FMA3 TOTAL         : {fma_tot} ({:.4}%) [scalar={}, 128b={}, 256b={}, 512b={}]",
        100.0 * fma_tot as f64 / denom,
        stats.fma_s,
        stats.fma_128,
        stats.fma_256,
        stats.fma_512,
    );
    println!("  Packed:Scalar FMA  : {ratio_str}");
    println!(
        "  Adjacent unfused   : scalar={}, 128b={}, 256b={}, 512b={}",
        stats.unfused_s, stats.unfused_128, stats.unfused_256, stats.unfused_512,
    );
    println!(
        "  vzeroupper         : {} | vhadd/vhsub: {}",
        stats.vzeroupper, stats.vhadd
    );
    if !top_fma.is_empty() {
        let top_str: Vec<String> = top_fma
            .into_iter()
            .take(8)
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!("  Top FMA3           : {}", top_str.join(", "));
    }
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
        assert_eq!(stats.w512.evex, 3);
        assert_eq!(stats.w128.total(), 0);
        assert_eq!(stats.vzeroupper, 1);
        assert_eq!(stats.opmask, 1);
    }
}
