//! Fail-closed fixed-address PE64 binary rewriter, checksum updater, and SHA-256 helper.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use iced_x86::{Decoder, DecoderOptions, OpKind};
use object::LittleEndian as LE;
use object::Object as _;
use object::read::pe::{ExportTarget, PeFile64};

use super::encoder::{emit_zen2_nops, format_disassembly, verify_nop_padding};
use crate::optimize::model::{
    Candidate, ExclusionReason, OptMode, ProofEvidence, TransformPlan, VerificationStatus,
    Zen2CostDelta,
};

const PE_SIGNATURE: &[u8; 4] = b"PE\0\0";
const PE32PLUS_MAGIC: u16 = 0x020B;
const OPTIONAL_HEADER_CHECKSUM_OFFSET: usize = 64;
const COFF_HEADER_SIZE: usize = 20;
const PE_SIG_SIZE: usize = 4;

const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_REL_BASED_ABSOLUTE: u16 = 0;
const IMAGE_REL_BASED_HIGH: u16 = 1;
const IMAGE_REL_BASED_LOW: u16 = 2;
const IMAGE_REL_BASED_HIGHLOW: u16 = 3;
const IMAGE_REL_BASED_HIGHADJ: u16 = 4;
const IMAGE_REL_BASED_DIR64: u16 = 10;

const UWOP_EPILOG: u8 = 6;
const UNW_FLAG_EHANDLER: u8 = 1;
const UNW_FLAG_UHANDLER: u8 = 2;
const UNW_FLAG_CHAININFO: u8 = 4;

const LOAD_CONFIG_GUARD_CF_TABLE_OFFSET: usize = 0x80;
const LOAD_CONFIG_GUARD_CF_COUNT_OFFSET: usize = 0x88;
const LOAD_CONFIG_GUARD_FLAGS_OFFSET: usize = 0x90;
const LOAD_CONFIG_MIN_GUARD_SIZE: usize = 0x94;
const IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_SHIFT: u32 = 28;
const MAX_GFIDS_ENTRIES: usize = 1_000_000;

/// Record of a patch that passed all safety checks and was written into the output PE64.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AppliedPatchRecord {
    pub id: u64,
    pub function_rva: u64,
    pub start_rva: u64,
    pub end_rva: u64,
    pub pass: String,
    pub rule_id: String,
    pub orig_len: usize,
    pub new_len: usize,
    pub nop_pad_bytes: usize,
    pub bytes_saved: i32,
    pub orig_asm: String,
    pub new_asm: String,
    pub proof: ProofEvidence,
    pub cost_delta: Option<Zen2CostDelta>,
}

/// Record of a patch rejected by fail-closed rewriter validation.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RejectedPatchRecord {
    pub id: u64,
    pub start_rva: u64,
    pub end_rva: u64,
    pub pass: String,
    pub rule_id: String,
    pub reason: ExclusionReason,
    pub detail: String,
}

/// Provenance and audit manifest written to `<out>.opt.json`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ApplyReport {
    pub schema_version: u32,
    pub tool: String,
    pub tool_version: String,
    pub input_path: String,
    pub output_path: String,
    pub input_sha256: String,
    pub output_sha256: String,
    pub pe_checksum_before: u32,
    pub pe_checksum_after: u32,
    pub cpu: String,
    pub mode: OptMode,
    pub applied_patches: Vec<AppliedPatchRecord>,
    pub rejected_patches: Vec<RejectedPatchRecord>,
    pub total_bytes_saved: i64,
    pub total_nop_pad_bytes: usize,
}

/// Half-open protected RVA range `[start, end)`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct RvaRange {
    start: u64,
    end: u64,
}

impl RvaRange {
    fn overlaps(self, other_start: u64, other_end: u64) -> bool {
        self.start < other_end && other_start < self.end
    }
}

struct ExecSection {
    rva_start: u64,
    virtual_size: u64,
    raw_offset: usize,
    raw_size: usize,
}

struct PeSafetyModel {
    image_base: u64,
    exec_sections: Vec<ExecSection>,
    unwind_protected: Vec<RvaRange>,
    reloc_protected: Vec<RvaRange>,
    targets: BTreeSet<u64>,
}

impl PeSafetyModel {
    fn rva_to_file_offset(&self, rva: u64, len: usize) -> Result<usize, String> {
        let len_u64 = len as u64;
        let end_rva = rva
            .checked_add(len_u64)
            .ok_or_else(|| format!("RVA overflow for range {rva:#x}+{len}"))?;
        for sec in &self.exec_sections {
            let sec_end_raw = sec
                .rva_start
                .checked_add(sec.raw_size as u64)
                .ok_or("section raw end overflow")?;
            let sec_end_virt = if sec.virtual_size == 0 {
                sec_end_raw
            } else {
                sec.rva_start
                    .checked_add(sec.virtual_size)
                    .ok_or("section virtual end overflow")?
            };
            // Strictly within BOTH raw bytes and declared virtual span (reject zero-fill tail!).
            let usable_end = sec_end_raw.min(sec_end_virt);
            if rva >= sec.rva_start && end_rva <= usable_end {
                let rel = (rva - sec.rva_start) as usize;
                return sec
                    .raw_offset
                    .checked_add(rel)
                    .ok_or_else(|| format!("file offset overflow for RVA {rva:#x}"));
            }
        }
        Err(format!(
            "RVA range [{rva:#x}, {end_rva:#x}) is not strictly inside file-backed executable section raw bytes"
        ))
    }

    fn has_unwind_overlap(&self, start_rva: u64, end_rva: u64) -> bool {
        self.unwind_protected
            .iter()
            .any(|r| r.overlaps(start_rva, end_rva))
    }

    fn has_reloc_overlap(&self, start_rva: u64, end_rva: u64) -> bool {
        self.reloc_protected
            .iter()
            .any(|r| r.overlaps(start_rva, end_rva))
    }

    /// Returns true if any known control-flow/symbol/export/GFIDS target lands
    /// strictly inside `(start_rva, end_rva)`. Entry at `start_rva` itself is OK.
    fn has_interior_target(&self, start_rva: u64, end_rva: u64) -> Option<u64> {
        if end_rva <= start_rva.saturating_add(1) {
            return None;
        }
        self.targets.range((start_rva + 1)..end_rva).next().copied()
    }
}

/// Load a `TransformPlan` from JSON.
pub fn load_plan(path: &Path) -> Result<TransformPlan, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read plan {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("failed to parse plan {}: {e}", path.display()))
}

/// Save a `TransformPlan` as pretty JSON.
pub fn save_plan(path: &Path, plan: &TransformPlan) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(plan)
        .map_err(|e| format!("failed to serialize transform plan: {e}"))?;
    std::fs::write(path, json).map_err(|e| format!("failed to write plan {}: {e}", path.display()))
}

/// Refuse rewriting in-place onto the original executable.
fn ensure_distinct_paths(input_path: &Path, output_path: &Path) -> Result<(), String> {
    let canon_in = std::fs::canonicalize(input_path)
        .map_err(|e| format!("failed to canonicalize input {}: {e}", input_path.display()))?;

    let canon_out: PathBuf = if output_path.exists() {
        std::fs::canonicalize(output_path).map_err(|e| {
            format!(
                "failed to canonicalize output {}: {e}",
                output_path.display()
            )
        })?
    } else {
        let parent = output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = output_path
            .file_name()
            .ok_or_else(|| format!("output path has no file name: {}", output_path.display()))?;
        let canon_parent = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
        canon_parent.join(file_name)
    };

    let same = if cfg!(windows) {
        canon_in
            .to_string_lossy()
            .eq_ignore_ascii_case(&canon_out.to_string_lossy())
    } else {
        canon_in == canon_out
    };
    if same {
        return Err(format!(
            "refusing to overwrite input binary in-place: {}",
            input_path.display()
        ));
    }
    Ok(())
}

/// Locate the PE32+ optional header checksum field offset.
fn pe_checksum_offset(bytes: &[u8]) -> Result<usize, String> {
    if bytes.len() < 0x40 || &bytes[0..2] != b"MZ" {
        return Err("not a valid MZ/PE64 binary".into());
    }
    let e_lfanew = u32_le(bytes, 0x3C)? as usize;
    let sig_end = e_lfanew
        .checked_add(PE_SIG_SIZE)
        .ok_or("PE header offset overflow")?;
    if sig_end > bytes.len() || &bytes[e_lfanew..sig_end] != PE_SIGNATURE {
        return Err("invalid PE signature".into());
    }
    let opt_off = sig_end
        .checked_add(COFF_HEADER_SIZE)
        .ok_or("PE optional header offset overflow")?;
    let magic = u16_le(bytes, opt_off)?;
    if magic != PE32PLUS_MAGIC {
        return Err(format!("expected PE32+ magic 0x020b, got {magic:#06x}"));
    }
    let csum_off = opt_off
        .checked_add(OPTIONAL_HEADER_CHECKSUM_OFFSET)
        .ok_or("PE checksum offset overflow")?;
    if csum_off.checked_add(4).is_none_or(|end| end > bytes.len()) {
        return Err("PE optional header truncated before checksum".into());
    }
    Ok(csum_off)
}

/// Compute standard Windows PE checksum (`CheckSumMappedFile` algorithm).
pub fn compute_pe_checksum(bytes: &[u8]) -> Result<u32, String> {
    let csum_off = pe_checksum_offset(bytes)?;
    let mut sum: u64 = 0;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        let word = if i >= csum_off && i < csum_off + 4 {
            0u16
        } else if i + 1 == csum_off {
            u16::from(bytes[i])
        } else {
            u16::from_le_bytes([bytes[i], bytes[i + 1]])
        };
        sum += u64::from(word);
        sum = (sum & 0xFFFF) + (sum >> 16);
        i += 2;
    }
    if i < bytes.len() {
        let tail = if i >= csum_off && i < csum_off + 4 {
            0u16
        } else {
            u16::from(bytes[i])
        };
        sum += u64::from(tail);
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    sum = (sum & 0xFFFF) + (sum >> 16);
    let len_u32 = u32::try_from(bytes.len()).map_err(|_| "PE binary exceeds 4 GiB")?;
    Ok((sum as u32).wrapping_add(len_u32))
}

fn write_pe_checksum(bytes: &mut [u8], checksum: u32) -> Result<(), String> {
    let csum_off = pe_checksum_offset(bytes)?;
    bytes[csum_off..csum_off + 4].copy_from_slice(&checksum.to_le_bytes());
    Ok(())
}

fn read_pe_checksum(bytes: &[u8]) -> Result<u32, String> {
    let csum_off = pe_checksum_offset(bytes)?;
    u32_le(bytes, csum_off)
}

fn build_safety_model(bytes: &[u8]) -> Result<PeSafetyModel, String> {
    let pe = PeFile64::parse(bytes).map_err(|e| format!("invalid PE64 binary: {e}"))?;
    let image_base = pe.relative_address_base();
    let table = pe.section_table();

    let mut exec_sections = Vec::new();
    for sec in table.iter() {
        let chars = sec.characteristics.get(LE);
        if chars & IMAGE_SCN_MEM_EXECUTE == 0 {
            continue;
        }
        let raw_offset = sec.pointer_to_raw_data.get(LE) as usize;
        let raw_size = sec.size_of_raw_data.get(LE) as usize;
        if raw_size == 0 {
            continue;
        }
        let raw_end = raw_offset
            .checked_add(raw_size)
            .ok_or("executable section raw offset overflow")?;
        if raw_end > bytes.len() {
            return Err(format!(
                "executable section raw range [{raw_offset:#x}, {raw_end:#x}) exceeds file length {}",
                bytes.len()
            ));
        }
        exec_sections.push(ExecSection {
            rva_start: u64::from(sec.virtual_address.get(LE)),
            virtual_size: u64::from(sec.virtual_size.get(LE)),
            raw_offset,
            raw_size,
        });
    }
    if exec_sections.is_empty() {
        return Err("PE64 binary has no file-backed executable sections".into());
    }

    let mut targets = BTreeSet::new();
    let entry_rva = u64::from(
        pe.nt_headers()
            .optional_header
            .address_of_entry_point
            .get(LE),
    );
    if entry_rva != 0 {
        targets.insert(entry_rva);
    }

    if let Some(exports) = pe
        .export_table()
        .map_err(|e| format!("invalid PE export table: {e}"))?
    {
        for export in exports
            .exports()
            .map_err(|e| format!("invalid PE export entry: {e}"))?
        {
            if let ExportTarget::Address(rva) = export.target
                && rva != 0
            {
                targets.insert(u64::from(rva));
            }
        }
    }

    let unwind_protected = collect_unwind_protected(&pe, bytes, &mut targets)?;
    let reloc_protected = collect_reloc_protected(&pe, bytes)?;
    collect_gfids_targets(&pe, bytes, image_base, &mut targets)?;
    collect_direct_branch_targets(bytes, &exec_sections, image_base, &mut targets);

    Ok(PeSafetyModel {
        image_base,
        exec_sections,
        unwind_protected,
        reloc_protected,
        targets,
    })
}

fn collect_unwind_protected(
    pe: &PeFile64<'_>,
    bytes: &[u8],
    targets: &mut BTreeSet<u64>,
) -> Result<Vec<RvaRange>, String> {
    let mut protected = Vec::new();
    let Some(dir) = pe.data_directory(object::pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION) else {
        return Ok(protected);
    };
    let table = pe.section_table();
    let data = dir
        .data(bytes, &table)
        .map_err(|e| format!("invalid PE exception directory: {e}"))?;
    if data.len() % 12 != 0 {
        return Err("invalid PE .pdata directory length (not a multiple of 12)".into());
    }

    for entry in data.as_chunks::<12>().0 {
        let begin = u32_le(entry, 0)?;
        let end = u32_le(entry, 4)?;
        let unwind_rva = u32_le(entry, 8)?;
        if begin == 0 && end == 0 && unwind_rva == 0 {
            continue;
        }
        if begin >= end {
            continue;
        }
        let begin_u64 = u64::from(begin);
        let end_u64 = u64::from(end);
        targets.insert(begin_u64);

        // Indirect or unaligned unwind info: fail closed for the whole runtime function.
        if unwind_rva & 1 != 0 || unwind_rva & 3 != 0 {
            protected.push(RvaRange {
                start: begin_u64,
                end: end_u64,
            });
            continue;
        }
        let Some(info) = table.pe_data_at(bytes, unwind_rva) else {
            protected.push(RvaRange {
                start: begin_u64,
                end: end_u64,
            });
            continue;
        };
        if info.len() < 4 {
            protected.push(RvaRange {
                start: begin_u64,
                end: end_u64,
            });
            continue;
        }
        let version = info[0] & 0x07;
        let flags = info[0] >> 3;
        let prolog_size = u64::from(info[1]);
        let code_count = usize::from(info[2]);

        if !matches!(version, 1 | 2) {
            protected.push(RvaRange {
                start: begin_u64,
                end: end_u64,
            });
            continue;
        }

        if prolog_size > 0 {
            protected.push(RvaRange {
                start: begin_u64,
                end: begin_u64.saturating_add(prolog_size).min(end_u64),
            });
        }

        let codes_end = 4 + code_count * 2;
        if info.len() < codes_end {
            protected.push(RvaRange {
                start: begin_u64,
                end: end_u64,
            });
            continue;
        }

        // Protect v2 UWOP_EPILOG ranges if present.
        if version == 2 && code_count > 0 {
            let mut epilog_size: Option<u64> = None;
            let mut idx = 0usize;
            while idx < code_count {
                let code_off = info[4 + idx * 2];
                let op_byte = info[4 + idx * 2 + 1];
                let op = op_byte & 0x0F;
                let op_info = op_byte >> 4;
                if op == UWOP_EPILOG {
                    if epilog_size.is_none() {
                        let size = u64::from(code_off);
                        epilog_size = Some(size);
                        if op_info & 1 != 0 && size > 0 {
                            protected.push(RvaRange {
                                start: end_u64.saturating_sub(size).max(begin_u64),
                                end: end_u64,
                            });
                        }
                    } else if let Some(size) = epilog_size {
                        let off_from_end = (u64::from(op_info) << 8) | u64::from(code_off);
                        let ep_start = end_u64.saturating_sub(off_from_end).max(begin_u64);
                        let ep_end = ep_start.saturating_add(size).min(end_u64);
                        if ep_start < ep_end {
                            protected.push(RvaRange {
                                start: ep_start,
                                end: ep_end,
                            });
                        }
                    }
                    idx += 1;
                } else {
                    // Advance past extra slots for multi-slot unwind codes.
                    let extra = match op {
                        1 => usize::from(op_info != 0) + 1, // UWOP_ALLOC_LARGE
                        4 | 5 => 1,                         // UWOP_SAVE_NONVOL / SAVE_NONVOL_FAR
                        8 => 1,                             // UWOP_SAVE_XMM128
                        9 => 2,                             // UWOP_SAVE_XMM128_FAR
                        _ => 0,
                    };
                    idx += 1 + extra;
                }
            }
        }

        // Record exception handler RVA if present (not chained).
        let aligned_after = 4 + code_count.div_ceil(2) * 4;
        if flags & UNW_FLAG_CHAININFO == 0
            && flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) != 0
            && info.len() >= aligned_after + 4
            && let Ok(handler_rva) = u32_le(info, aligned_after)
            && handler_rva != 0
        {
            targets.insert(u64::from(handler_rva));
        }
    }
    Ok(protected)
}

fn collect_reloc_protected(pe: &PeFile64<'_>, bytes: &[u8]) -> Result<Vec<RvaRange>, String> {
    let mut protected = Vec::new();
    let Some(dir) = pe.data_directory(object::pe::IMAGE_DIRECTORY_ENTRY_BASERELOC) else {
        return Ok(protected);
    };
    let table = pe.section_table();
    let Ok(data) = dir.data(bytes, &table) else {
        return Ok(protected);
    };
    let mut cursor = 0usize;
    while cursor + 8 <= data.len() {
        let page_rva = u64::from(u32_le(data, cursor)?);
        let block_size = u32_le(data, cursor + 4)? as usize;
        if block_size < 8 || cursor + block_size > data.len() {
            return Err("invalid PE .reloc block size".into());
        }
        let mut entry_off = cursor + 8;
        let block_end = cursor + block_size;
        while entry_off + 2 <= block_end {
            let entry = u16_le(data, entry_off)?;
            entry_off += 2;
            let reloc_type = entry >> 12;
            let page_off = u64::from(entry & 0x0FFF);
            if reloc_type == IMAGE_REL_BASED_ABSOLUTE {
                continue;
            }
            let width = match reloc_type {
                IMAGE_REL_BASED_HIGH | IMAGE_REL_BASED_LOW => 2u64,
                IMAGE_REL_BASED_HIGHADJ => {
                    // Consumes one extra 16-bit parameter word.
                    entry_off = entry_off.saturating_add(2);
                    2u64
                }
                IMAGE_REL_BASED_HIGHLOW => 4u64,
                IMAGE_REL_BASED_DIR64 => 8u64,
                _ => 8u64, // Unknown reloc type: fail closed over 8 bytes.
            };
            let start = page_rva.saturating_add(page_off);
            let end = start.saturating_add(width);
            protected.push(RvaRange { start, end });
        }
        cursor = block_end;
    }
    Ok(protected)
}

fn collect_gfids_targets(
    pe: &PeFile64<'_>,
    bytes: &[u8],
    image_base: u64,
    targets: &mut BTreeSet<u64>,
) -> Result<(), String> {
    let Some(dir) = pe.data_directory(object::pe::IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG) else {
        return Ok(());
    };
    let table = pe.section_table();
    let Ok(data) = dir.data(bytes, &table) else {
        return Ok(());
    };
    if data.len() < LOAD_CONFIG_MIN_GUARD_SIZE {
        return Ok(());
    }
    let declared_size = u32_le(data, 0)? as usize;
    if declared_size < LOAD_CONFIG_MIN_GUARD_SIZE {
        return Ok(());
    }
    let table_va = u64_le(data, LOAD_CONFIG_GUARD_CF_TABLE_OFFSET)?;
    let count = u64_le(data, LOAD_CONFIG_GUARD_CF_COUNT_OFFSET)?;
    let guard_flags = u32_le(data, LOAD_CONFIG_GUARD_FLAGS_OFFSET)?;
    if table_va == 0 || count == 0 {
        return Ok(());
    }
    let Some(table_rva) = table_va
        .checked_sub(image_base)
        .and_then(|v| u32::try_from(v).ok())
    else {
        return Ok(());
    };
    let Some(gfids_data) = table.pe_data_at(bytes, table_rva) else {
        return Ok(());
    };
    let stride =
        4usize + ((guard_flags >> IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_SHIFT) & 0x0F) as usize;
    let max_count = (count as usize)
        .min(MAX_GFIDS_ENTRIES)
        .min(gfids_data.len() / stride);
    for idx in 0..max_count {
        if let Ok(rva) = u32_le(gfids_data, idx * stride)
            && rva != 0
        {
            targets.insert(u64::from(rva));
        }
    }
    Ok(())
}

fn collect_direct_branch_targets(
    bytes: &[u8],
    exec_sections: &[ExecSection],
    image_base: u64,
    targets: &mut BTreeSet<u64>,
) {
    for sec in exec_sections {
        let usable = if sec.virtual_size == 0 {
            sec.raw_size
        } else {
            sec.raw_size.min(sec.virtual_size as usize)
        };
        let slice = &bytes[sec.raw_offset..sec.raw_offset + usable];
        let base_va = image_base.saturating_add(sec.rva_start);
        let mut decoder = Decoder::with_ip(64, slice, base_va, DecoderOptions::NONE);
        while decoder.can_decode() {
            let instr = decoder.decode();
            if instr.is_invalid() {
                continue;
            }
            if matches!(
                instr.op0_kind(),
                OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
            ) {
                let target_va = instr.near_branch_target();
                if let Some(rva) = target_va.checked_sub(image_base) {
                    targets.insert(rva);
                }
            }
        }
    }
}

/// Apply a verified `TransformPlan` to `input_path`, writing the patched PE64
/// to `output_path` along with `<out>.opt.json` and `<out>.diff.txt`.
pub fn apply_plan_to_pe(
    input_path: &Path,
    output_path: &Path,
    plan: &TransformPlan,
) -> Result<ApplyReport, String> {
    ensure_distinct_paths(input_path, output_path)?;

    let orig_file = std::fs::read(input_path)
        .map_err(|e| format!("failed to read input binary {}: {e}", input_path.display()))?;
    let input_sha256 = sha256_hex(&orig_file);
    if !plan.binary_sha256.is_empty() && !plan.binary_sha256.eq_ignore_ascii_case(&input_sha256) {
        return Err(format!(
            "plan binary_sha256 mismatch: plan expects {}, input is {input_sha256}",
            plan.binary_sha256
        ));
    }

    let pe_checksum_before = read_pe_checksum(&orig_file)?;
    let safety = build_safety_model(&orig_file)?;
    let mut out_bytes = orig_file.clone();

    let mut candidates: Vec<&Candidate> = plan.patches.iter().collect();
    candidates.sort_by_key(|c| (c.start_rva, c.id));

    let mut applied_patches = Vec::new();
    let mut rejected_patches = Vec::new();
    let mut accepted_ranges: Vec<RvaRange> = Vec::new();
    let mut total_bytes_saved: i64 = 0;
    let mut total_nop_pad_bytes: usize = 0;

    for cand in candidates {
        // Proof invariant: only apply patches with Proven status.
        let proof = match &cand.proof {
            Some(p) if p.status == VerificationStatus::Proven => p.clone(),
            Some(p) => {
                rejected_patches.push(reject_record(
                    cand,
                    ExclusionReason::InsufficientProof,
                    format!("proof status is {:?}, expected Proven", p.status),
                ));
                continue;
            }
            None => {
                rejected_patches.push(reject_record(
                    cand,
                    ExclusionReason::InsufficientProof,
                    "missing proof evidence".into(),
                ));
                continue;
            }
        };

        if let Some(excl) = cand.excluded {
            rejected_patches.push(reject_record(
                cand,
                excl,
                "candidate marked excluded in plan".into(),
            ));
            continue;
        }

        if cand.orig_bytes.is_empty() {
            return Err(format!("patch id={} has empty orig_bytes", cand.id));
        }

        let orig_len = cand.orig_bytes.len();
        let patch_end = cand
            .start_rva
            .checked_add(orig_len as u64)
            .ok_or_else(|| format!("patch id={} end RVA overflow", cand.id))?;

        // Size invariant: never grow past orig_bytes.len().
        if cand.new_bytes.len() > orig_len {
            rejected_patches.push(reject_record(
                cand,
                ExclusionReason::SizeGrowth,
                format!(
                    "new_bytes ({}) exceeds orig_bytes ({orig_len})",
                    cand.new_bytes.len()
                ),
            ));
            continue;
        }

        // Strict raw executable section mapping check.
        let file_off = safety.rva_to_file_offset(cand.start_rva, orig_len)?;

        // Fail closed if bytes on disk do not match orig_bytes byte-for-byte.
        let disk_bytes = &orig_file[file_off..file_off + orig_len];
        if disk_bytes != cand.orig_bytes.as_slice() {
            return Err(format!(
                "original bytes mismatch at RVA {:#x} (patch id={}): disk differs from plan",
                cand.start_rva, cand.id
            ));
        }

        // Non-overlapping patch check.
        if accepted_ranges
            .iter()
            .any(|r| r.overlaps(cand.start_rva, patch_end))
        {
            return Err(format!(
                "overlapping patch detected at RVA [{:#x}, {patch_end:#x}) (patch id={})",
                cand.start_rva, cand.id
            ));
        }

        // Check 1: .pdata / .xdata unwind info protection.
        if safety.has_unwind_overlap(cand.start_rva, patch_end) {
            rejected_patches.push(reject_record(
                cand,
                ExclusionReason::UnwindMetadata,
                "range overlaps PE64 unwind prologue/epilogue or opaque RUNTIME_FUNCTION".into(),
            ));
            continue;
        }

        // Check 2: .reloc base relocation protection.
        if safety.has_reloc_overlap(cand.start_rva, patch_end) {
            rejected_patches.push(reject_record(
                cand,
                ExclusionReason::RelocationProtected,
                "range overlaps PE64 .reloc base relocation entry".into(),
            ));
            continue;
        }

        // Check 3: Interior branch/call/symbol/export/GFIDS target protection.
        if let Some(target_rva) = safety.has_interior_target(cand.start_rva, patch_end) {
            rejected_patches.push(reject_record(
                cand,
                ExclusionReason::InteriorTarget,
                format!("interior target at RVA {target_rva:#x} lands inside patch range"),
            ));
            continue;
        }

        // Build replacement buffer padded with optimal AMD Zen 2 multi-byte NOPs.
        let pad_len = orig_len - cand.new_bytes.len();
        let nop_pad = emit_zen2_nops(pad_len);
        verify_nop_padding(&nop_pad)?;

        let mut replacement = Vec::with_capacity(orig_len);
        replacement.extend_from_slice(&cand.new_bytes);
        replacement.extend_from_slice(&nop_pad);

        // Sanity decode the full replacement + NOP padding buffer.
        let patch_va = safety.image_base.saturating_add(cand.start_rva);
        verify_decodable(&replacement, patch_va)?;

        out_bytes[file_off..file_off + orig_len].copy_from_slice(&replacement);
        accepted_ranges.push(RvaRange {
            start: cand.start_rva,
            end: patch_end,
        });

        let saved = orig_len as i32 - cand.new_bytes.len() as i32;
        total_bytes_saved += i64::from(saved);
        total_nop_pad_bytes += pad_len;

        applied_patches.push(AppliedPatchRecord {
            id: cand.id,
            function_rva: cand.function_rva,
            start_rva: cand.start_rva,
            end_rva: patch_end,
            pass: cand.pass.as_str().to_owned(),
            rule_id: cand.rule_id.clone(),
            orig_len,
            new_len: cand.new_bytes.len(),
            nop_pad_bytes: pad_len,
            bytes_saved: saved,
            orig_asm: if cand.orig_asm.is_empty() {
                format_disassembly(&cand.orig_bytes, patch_va)
            } else {
                cand.orig_asm.clone()
            },
            new_asm: if cand.new_asm.is_empty() {
                format_disassembly(&replacement, patch_va)
            } else {
                cand.new_asm.clone()
            },
            proof,
            cost_delta: cand.cost_delta.clone(),
        });
    }

    // Zero & recompute PE optional header checksum accurately.
    write_pe_checksum(&mut out_bytes, 0)?;
    let pe_checksum_after = compute_pe_checksum(&out_bytes)?;
    write_pe_checksum(&mut out_bytes, pe_checksum_after)?;

    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create output dir {}: {e}", parent.display()))?;
    }
    std::fs::write(output_path, &out_bytes)
        .map_err(|e| format!("failed to write output {}: {e}", output_path.display()))?;

    let output_sha256 = sha256_hex(&out_bytes);
    let report = ApplyReport {
        schema_version: 1,
        tool: "cargo-fma optimize".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        input_path: input_path.display().to_string(),
        output_path: output_path.display().to_string(),
        input_sha256,
        output_sha256,
        pe_checksum_before,
        pe_checksum_after,
        cpu: plan.cpu.clone(),
        mode: plan.mode,
        applied_patches,
        rejected_patches,
        total_bytes_saved,
        total_nop_pad_bytes,
    };

    write_sidecars(output_path, &report)?;
    Ok(report)
}

fn reject_record(cand: &Candidate, reason: ExclusionReason, detail: String) -> RejectedPatchRecord {
    RejectedPatchRecord {
        id: cand.id,
        start_rva: cand.start_rva,
        end_rva: cand.end_rva,
        pass: cand.pass.as_str().to_owned(),
        rule_id: cand.rule_id.clone(),
        reason,
        detail,
    }
}

fn verify_decodable(bytes: &[u8], va: u64) -> Result<(), String> {
    let mut dec = Decoder::with_ip(64, bytes, va, DecoderOptions::NONE);
    let mut consumed = 0usize;
    while dec.can_decode() {
        let instr = dec.decode();
        if instr.is_invalid() {
            return Err(format!(
                "replacement buffer contains invalid instruction at VA {:#x}",
                instr.ip()
            ));
        }
        consumed += instr.len();
    }
    if consumed != bytes.len() {
        return Err(format!(
            "replacement buffer decode consumed {consumed} of {} bytes",
            bytes.len()
        ));
    }
    Ok(())
}

fn write_sidecars(output_path: &Path, report: &ApplyReport) -> Result<(), String> {
    let opt_json_path = PathBuf::from(format!("{}.opt.json", output_path.display()));
    let diff_txt_path = PathBuf::from(format!("{}.diff.txt", output_path.display()));

    let json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("failed to serialize apply report: {e}"))?;
    std::fs::write(&opt_json_path, json)
        .map_err(|e| format!("failed to write {}: {e}", opt_json_path.display()))?;

    let mut diff = String::new();
    use std::fmt::Write as _;
    let _ = writeln!(
        diff,
        "# cargo-fma optimize diff\n# input:  {} (sha256: {})\n# output: {} (sha256: {})\n# cpu: {}  mode: {:?}  applied: {}  rejected: {}  bytes_saved: {}  nop_pad: {}\n",
        report.input_path,
        report.input_sha256,
        report.output_path,
        report.output_sha256,
        report.cpu,
        report.mode,
        report.applied_patches.len(),
        report.rejected_patches.len(),
        report.total_bytes_saved,
        report.total_nop_pad_bytes
    );
    for p in &report.applied_patches {
        let _ = writeln!(
            diff,
            "=== PATCH #{} fn={:#x} rva={:#x}..{:#x} pass={} rule={} ({}B -> {}B + {}B nop) ===",
            p.id,
            p.function_rva,
            p.start_rva,
            p.end_rva,
            p.pass,
            p.rule_id,
            p.orig_len,
            p.new_len,
            p.nop_pad_bytes
        );
        for line in p.orig_asm.lines() {
            let _ = writeln!(diff, "- {line}");
        }
        for line in p.new_asm.lines() {
            let _ = writeln!(diff, "+ {line}");
        }
        let _ = writeln!(diff);
    }
    if !report.rejected_patches.is_empty() {
        let _ = writeln!(diff, "=== REJECTED PATCHES ===");
        for r in &report.rejected_patches {
            let _ = writeln!(
                diff,
                "! #{} rva={:#x}..{:#x} pass={} rule={} reason={:?}: {}",
                r.id, r.start_rva, r.end_rva, r.pass, r.rule_id, r.reason, r.detail
            );
        }
    }
    std::fs::write(&diff_txt_path, diff)
        .map_err(|e| format!("failed to write {}: {e}", diff_txt_path.display()))?;
    Ok(())
}

fn u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    let slice = bytes
        .get(off..off.checked_add(2).ok_or("offset overflow")?)
        .ok_or_else(|| format!("truncated u16 at offset {off:#x}"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let slice = bytes
        .get(off..off.checked_add(4).ok_or("offset overflow")?)
        .ok_or_else(|| format!("truncated u32 at offset {off:#x}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn u64_le(bytes: &[u8], off: usize) -> Result<u64, String> {
    let slice = bytes
        .get(off..off.checked_add(8).ok_or("offset overflow")?)
        .ok_or_else(|| format!("truncated u64 at offset {off:#x}"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

/// Pure-Rust FIPS 180-4 SHA-256 returning lowercase hex.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in msg.as_chunks::<64>().0 {
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    use std::fmt::Write as _;
    for word in h {
        let _ = write!(hex, "{word:08x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimize::model::PassId;
    use std::collections::BTreeMap;

    /// Build a minimal valid PE64 image with .text (at RVA 0x1000, raw 0x200),
    /// optional .pdata (at RVA 0x2000, raw 0x400), and optional .reloc (at RVA 0x3000, raw 0x600).
    fn build_synthetic_pe64(text_code: &[u8], add_pdata: bool, add_reloc: bool) -> Vec<u8> {
        let mut pe = vec![0u8; 0x800];
        // DOS header
        pe[0..2].copy_from_slice(b"MZ");
        pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());

        // PE signature + COFF header (20 bytes)
        let coff = 0x84;
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");
        pe[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
        pe[coff + 2..coff + 4].copy_from_slice(&3u16.to_le_bytes()); // 3 sections
        pe[coff + 16..coff + 18].copy_from_slice(&0xF0u16.to_le_bytes()); // SizeOfOptionalHeader
        pe[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes()); // EXECUTABLE | LARGE_ADDRESS_AWARE

        // Optional header PE32+ (0x98..0x188)
        let opt = coff + 20;
        pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+
        pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
        pe[opt + 24..opt + 32].copy_from_slice(&0x1_4000_0000u64.to_le_bytes()); // ImageBase
        pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
        pe[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment
        pe[opt + 56..opt + 60].copy_from_slice(&0x4000u32.to_le_bytes()); // SizeOfImage
        pe[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfHeaders
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

        // Data directories start at opt + 112
        let dd = opt + 112;
        if add_pdata {
            // Entry 3: Exception (.pdata)
            pe[dd + 3 * 8..dd + 3 * 8 + 4].copy_from_slice(&0x2000u32.to_le_bytes());
            pe[dd + 3 * 8 + 4..dd + 3 * 8 + 8].copy_from_slice(&12u32.to_le_bytes());
        }
        if add_reloc {
            // Entry 5: BaseReloc (.reloc)
            pe[dd + 5 * 8..dd + 5 * 8 + 4].copy_from_slice(&0x3000u32.to_le_bytes());
            pe[dd + 5 * 8 + 4..dd + 5 * 8 + 8].copy_from_slice(&12u32.to_le_bytes());
        }

        // Section headers (start at opt + 0xF0 = 0x188, 40 bytes each)
        let sh = opt + 0xF0;
        // .text
        pe[sh..sh + 5].copy_from_slice(b".text");
        pe[sh + 8..sh + 12].copy_from_slice(&0x200u32.to_le_bytes()); // VirtualSize
        pe[sh + 12..sh + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
        pe[sh + 16..sh + 20].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfRawData
        pe[sh + 20..sh + 24].copy_from_slice(&0x200u32.to_le_bytes()); // PointerToRawData
        pe[sh + 36..sh + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // RX | CODE

        // .pdata
        let sh2 = sh + 40;
        pe[sh2..sh2 + 6].copy_from_slice(b".pdata");
        pe[sh2 + 8..sh2 + 12].copy_from_slice(&0x100u32.to_le_bytes());
        pe[sh2 + 12..sh2 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        pe[sh2 + 16..sh2 + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sh2 + 20..sh2 + 24].copy_from_slice(&0x400u32.to_le_bytes());
        pe[sh2 + 36..sh2 + 40].copy_from_slice(&0x4000_0040u32.to_le_bytes());

        // .reloc
        let sh3 = sh2 + 40;
        pe[sh3..sh3 + 6].copy_from_slice(b".reloc");
        pe[sh3 + 8..sh3 + 12].copy_from_slice(&0x100u32.to_le_bytes());
        pe[sh3 + 12..sh3 + 16].copy_from_slice(&0x3000u32.to_le_bytes());
        pe[sh3 + 16..sh3 + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sh3 + 20..sh3 + 24].copy_from_slice(&0x600u32.to_le_bytes());
        pe[sh3 + 36..sh3 + 40].copy_from_slice(&0x4200_0040u32.to_le_bytes());

        // Copy .text code
        pe[0x200..0x200 + text_code.len()].copy_from_slice(text_code);

        if add_pdata {
            // RUNTIME_FUNCTION: begin=0x1000, end=0x1020, unwind=0x2010
            pe[0x400..0x404].copy_from_slice(&0x1000u32.to_le_bytes());
            pe[0x404..0x408].copy_from_slice(&0x1020u32.to_le_bytes());
            pe[0x408..0x40C].copy_from_slice(&0x2010u32.to_le_bytes());
            // UNWIND_INFO v1, size_of_prolog = 4, code_count = 0
            pe[0x410] = 1;
            pe[0x411] = 4;
            pe[0x412] = 0;
            pe[0x413] = 0;
        }

        if add_reloc {
            // One DIR64 reloc at page 0x1000, offset 0x08 (covers 0x1008..0x1010)
            pe[0x600..0x604].copy_from_slice(&0x1000u32.to_le_bytes());
            pe[0x604..0x608].copy_from_slice(&12u32.to_le_bytes());
            let entry: u16 = (IMAGE_REL_BASED_DIR64 << 12) | 0x008;
            pe[0x608..0x60A].copy_from_slice(&entry.to_le_bytes());
            pe[0x60A..0x60C].copy_from_slice(&0u16.to_le_bytes()); // pad
        }

        let csum = compute_pe_checksum(&pe).unwrap();
        write_pe_checksum(&mut pe, csum).unwrap();
        pe
    }

    fn proven_candidate(id: u64, rva: u64, orig: Vec<u8>, new: Vec<u8>) -> Candidate {
        Candidate {
            id,
            function_rva: 0x1000,
            start_rva: rva,
            end_rva: rva + orig.len() as u64,
            pass: PassId::Zeroing,
            rule_id: "mov_zero_to_xor".into(),
            description: "test patch".into(),
            orig_bytes: orig,
            new_bytes: new,
            orig_asm: "mov eax, 0".into(),
            new_asm: "xor eax, eax".into(),
            bytes_saved: 3,
            cost_delta: None,
            proof: Some(ProofEvidence {
                status: VerificationStatus::Proven,
                rule_id: "mov_zero_to_xor".into(),
                method: "symbolic".into(),
                preconditions: vec![],
                counterexample: None,
            }),
            excluded: None,
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("cargo_fma_pe_test_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn refuses_inplace_overwrite() {
        let dir = temp_dir("inplace");
        let input = dir.join("app.exe");
        let pe = build_synthetic_pe64(&[0xC3], false, false);
        std::fs::write(&input, &pe).unwrap();
        let plan = TransformPlan {
            schema_version: 1,
            binary_path: input.display().to_string(),
            binary_sha256: sha256_hex(&pe),
            cpu: "znver2".into(),
            mode: OptMode::Strict,
            patches: vec![],
            rejected_summary: BTreeMap::new(),
        };
        let err = apply_plan_to_pe(&input, &input, &plan).unwrap_err();
        assert!(err.contains("in-place"), "unexpected error: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn applies_proven_patch_pads_nops_and_writes_sidecars() {
        let dir = temp_dir("apply_ok");
        let input = dir.join("in.exe");
        let output = dir.join("out.exe");
        // mov eax, 0 (5 bytes) at RVA 0x1010; ret at 0x1015
        let mut code = vec![0x90u8; 0x20];
        code[0x10..0x15].copy_from_slice(&[0xB8, 0x00, 0x00, 0x00, 0x00]);
        code[0x15] = 0xC3;
        let pe = build_synthetic_pe64(&code, true, true);
        std::fs::write(&input, &pe).unwrap();

        let cand = proven_candidate(
            1,
            0x1010,
            vec![0xB8, 0x00, 0x00, 0x00, 0x00],
            vec![0x31, 0xC0], // xor eax, eax (2 bytes -> 3 byte NOP pad)
        );
        let plan = TransformPlan {
            schema_version: 1,
            binary_path: input.display().to_string(),
            binary_sha256: sha256_hex(&pe),
            cpu: "znver2".into(),
            mode: OptMode::Strict,
            patches: vec![cand],
            rejected_summary: BTreeMap::new(),
        };

        let report = apply_plan_to_pe(&input, &output, &plan).expect("apply should succeed");
        assert_eq!(report.applied_patches.len(), 1);
        assert_eq!(report.rejected_patches.len(), 0);
        assert_eq!(report.applied_patches[0].nop_pad_bytes, 3);
        assert_eq!(report.total_bytes_saved, 3);

        let patched = std::fs::read(&output).unwrap();
        assert_eq!(&patched[0x210..0x212], &[0x31, 0xC0]);
        assert_eq!(&patched[0x212..0x215], &[0x0F, 0x1F, 0x00]);
        assert_eq!(
            read_pe_checksum(&patched).unwrap(),
            compute_pe_checksum(&patched).unwrap()
        );
        assert!(PathBuf::from(format!("{}.opt.json", output.display())).exists());
        assert!(PathBuf::from(format!("{}.diff.txt", output.display())).exists());
        // Original untouched
        assert_eq!(std::fs::read(&input).unwrap(), pe);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_unwind_reloc_interior_target_and_unproven() {
        let dir = temp_dir("rejections");
        let input = dir.join("in.exe");
        let output = dir.join("out.exe");
        let mut code = vec![0x90u8; 0x30];
        // jmp 0x101A at 0x1020 -> creates interior target at 0x101A inside [0x1018, 0x101D)
        code[0x20] = 0xEB;
        code[0x21] = 0xF8; // rel8 = -8 -> 0x1022 - 8 = 0x101A
        let pe = build_synthetic_pe64(&code, true, true);
        std::fs::write(&input, &pe).unwrap();

        let p_unwind = proven_candidate(1, 0x1000, vec![0x90; 4], vec![0x90; 2]);
        let p_reloc = proven_candidate(2, 0x1008, vec![0x90; 4], vec![0x90; 2]);
        let p_interior = proven_candidate(3, 0x1018, vec![0x90; 5], vec![0x90; 2]);
        let mut p_unproven = proven_candidate(4, 0x1028, vec![0x90; 4], vec![0x90; 2]);
        p_unproven.proof.as_mut().unwrap().status = VerificationStatus::Unknown;
        let p_grow = proven_candidate(5, 0x102C, vec![0x90; 2], vec![0x90; 4]);

        let plan = TransformPlan {
            schema_version: 1,
            binary_path: input.display().to_string(),
            binary_sha256: sha256_hex(&pe),
            cpu: "znver2".into(),
            mode: OptMode::Strict,
            patches: vec![p_unwind, p_reloc, p_interior, p_unproven, p_grow],
            rejected_summary: BTreeMap::new(),
        };

        let report = apply_plan_to_pe(&input, &output, &plan).expect("should report rejections");
        assert!(report.applied_patches.is_empty());
        assert_eq!(report.rejected_patches.len(), 5);
        assert!(
            report
                .rejected_patches
                .iter()
                .any(|r| r.reason == ExclusionReason::UnwindMetadata)
        );
        assert!(
            report
                .rejected_patches
                .iter()
                .any(|r| r.reason == ExclusionReason::RelocationProtected)
        );
        assert!(
            report
                .rejected_patches
                .iter()
                .any(|r| r.reason == ExclusionReason::InteriorTarget)
        );
        assert!(
            report
                .rejected_patches
                .iter()
                .any(|r| r.reason == ExclusionReason::InsufficientProof)
        );
        assert!(
            report
                .rejected_patches
                .iter()
                .any(|r| r.reason == ExclusionReason::SizeGrowth)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fails_closed_on_orig_bytes_mismatch() {
        let dir = temp_dir("mismatch");
        let input = dir.join("in.exe");
        let output = dir.join("out.exe");
        let pe = build_synthetic_pe64(&[0x90; 0x20], false, false);
        std::fs::write(&input, &pe).unwrap();
        let plan = TransformPlan {
            schema_version: 1,
            binary_path: input.display().to_string(),
            binary_sha256: sha256_hex(&pe),
            cpu: "znver2".into(),
            mode: OptMode::Strict,
            patches: vec![proven_candidate(1, 0x1010, vec![0xCC, 0xCC], vec![0x90])],
            rejected_summary: BTreeMap::new(),
        };
        let err = apply_plan_to_pe(&input, &output, &plan).unwrap_err();
        assert!(err.contains("mismatch"), "unexpected error: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
