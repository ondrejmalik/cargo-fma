//! Shared data contracts for the binary loader, analyzer and report renderer.
//!
//! The four-dimensional tensor retains joint SIMD counts. ISA is tracked
//! separately for all instructions, with additional SIMD tensors per ISA for
//! exact combined ISA/SIMD filtering.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[repr(u8)]
#[serde(rename_all = "snake_case")]
pub enum SimdWidth {
    Scalar = 0,
    W128 = 1,
    W256 = 2,
    W512 = 3,
    Mask = 4,
}

impl SimdWidth {
    pub const ALL: [Self; 5] = [Self::Scalar, Self::W128, Self::W256, Self::W512, Self::Mask];

    pub const fn bit(self) -> u8 {
        1 << (self as u8)
    }

    pub const fn packed_bits(self) -> Option<u16> {
        match self {
            Self::W128 => Some(128),
            Self::W256 => Some(256),
            Self::W512 => Some(512),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[repr(u8)]
#[serde(rename_all = "snake_case")]
pub enum OpClass {
    FpArith = 0,
    IntArith = 1,
    Logic = 2,
    ZeroIdiom = 3,
    Shuffle = 4,
    Move = 5,
    CmpCvt = 6,
}

impl OpClass {
    pub const ALL: [Self; 7] = [
        Self::FpArith,
        Self::IntArith,
        Self::Logic,
        Self::ZeroIdiom,
        Self::Shuffle,
        Self::Move,
        Self::CmpCvt,
    ];

    pub const fn bit(self) -> u16 {
        1 << (self as u8)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[repr(u8)]
#[serde(rename_all = "snake_case")]
pub enum MemMode {
    RegOnly = 0,
    MemLoad = 1,
    MemStore = 2,
    StackSpill = 3,
}

impl MemMode {
    pub const ALL: [Self; 4] = [
        Self::RegOnly,
        Self::MemLoad,
        Self::MemStore,
        Self::StackSpill,
    ];

    pub const fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[repr(u8)]
#[serde(rename_all = "snake_case")]
pub enum Encoding {
    Legacy = 0,
    Vex = 1,
    Evex = 2,
}

impl Encoding {
    pub const ALL: [Self; 3] = [Self::Legacy, Self::Vex, Self::Evex];

    pub const fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[repr(u8)]
#[serde(rename_all = "snake_case")]
pub enum IsaGen {
    V1 = 0,
    V2 = 1,
    V3 = 2,
    V4 = 3,
    Ext = 4,
}

impl IsaGen {
    pub const ALL: [Self; 5] = [Self::V1, Self::V2, Self::V3, Self::V4, Self::Ext];

    pub const fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

/// Zero is a wildcard on each positive axis; exclusions apply after that
/// wildcard is expanded. Repeated selections union the bits within an axis.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct FilterSpec {
    pub widths: u8,
    pub ops: u16,
    pub negate_ops: u16,
    pub mem: u8,
    pub encs: u8,
    pub isa_gens: u8,
}

impl FilterSpec {
    pub const fn is_active(self) -> bool {
        self.has_simd_filter() || self.isa_gens != 0
    }

    pub const fn has_simd_filter(self) -> bool {
        self.widths != 0 || self.ops != 0 || self.negate_ops != 0 || self.mem != 0 || self.encs != 0
    }

    pub const fn with_width(mut self, width: SimdWidth) -> Self {
        self.widths |= width.bit();
        self
    }

    pub const fn with_op(mut self, op: OpClass) -> Self {
        self.ops |= op.bit();
        self
    }

    pub const fn without_op(mut self, op: OpClass) -> Self {
        self.negate_ops |= op.bit();
        self
    }

    pub const fn with_mem(mut self, mem: MemMode) -> Self {
        self.mem |= mem.bit();
        self
    }

    pub const fn with_encoding(mut self, encoding: Encoding) -> Self {
        self.encs |= encoding.bit();
        self
    }

    pub const fn with_isa(mut self, isa: IsaGen) -> Self {
        self.isa_gens |= isa.bit();
        self
    }

    pub const fn packed(self) -> Self {
        self.with_width(SimdWidth::W128)
            .with_width(SimdWidth::W256)
            .with_width(SimdWidth::W512)
    }

    pub const fn arith(self) -> Self {
        self.with_op(OpClass::FpArith).with_op(OpClass::IntArith)
    }

    pub const fn compute(self) -> Self {
        self.arith().with_op(OpClass::Logic)
    }

    pub const fn memory(self) -> Self {
        self.with_mem(MemMode::MemLoad)
            .with_mem(MemMode::MemStore)
            .with_mem(MemMode::StackSpill)
    }

    pub const fn no_zero(self) -> Self {
        self.without_op(OpClass::ZeroIdiom)
    }

    pub const fn no_mov(self) -> Self {
        self.without_op(OpClass::Move)
    }

    pub const fn matches_width(self, width: SimdWidth) -> bool {
        self.widths == 0 || self.widths & width.bit() != 0
    }

    pub const fn matches_op(self, op: OpClass) -> bool {
        (self.ops == 0 || self.ops & op.bit() != 0) && self.negate_ops & op.bit() == 0
    }

    pub const fn matches_mem(self, mem: MemMode) -> bool {
        self.mem == 0 || self.mem & mem.bit() != 0
    }

    pub const fn matches_encoding(self, encoding: Encoding) -> bool {
        self.encs == 0 || self.encs & encoding.bit() != 0
    }

    pub const fn matches_isa(self, isa: IsaGen) -> bool {
        self.isa_gens == 0 || self.isa_gens & isa.bit() != 0
    }

    pub const fn matches(
        self,
        width: SimdWidth,
        op: OpClass,
        mem: MemMode,
        enc: Encoding,
        isa: IsaGen,
    ) -> bool {
        self.matches_width(width)
            && self.matches_op(op)
            && self.matches_mem(mem)
            && self.matches_encoding(enc)
            && self.matches_isa(isa)
    }
}

/// 420 cells, 3,360 bytes, with direct indexing in the recording hot path.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SimdTensor(pub [[[[u64; 3]; 4]; 7]; 5]);

impl SimdTensor {
    pub fn record(&mut self, width: SimdWidth, op: OpClass, mem: MemMode, enc: Encoding) {
        self.0[width as usize][op as usize][mem as usize][enc as usize] += 1;
    }

    pub fn get(&self, width: SimdWidth, op: OpClass, mem: MemMode, enc: Encoding) -> u64 {
        self.0[width as usize][op as usize][mem as usize][enc as usize]
    }

    pub fn merge(&mut self, other: &Self) {
        // The fixed-size arrays are contiguous. Expose one slice to the
        // optimizer instead of traversing three layers of flatten iterators.
        let lhs = self
            .0
            .as_flattened_mut()
            .as_flattened_mut()
            .as_flattened_mut();
        let rhs = other.0.as_flattened().as_flattened().as_flattened();
        for (lhs, rhs) in lhs.iter_mut().zip(rhs) {
            *lhs += rhs;
        }
    }

    /// Sum the four tensor axes. The caller must select ISA buckets separately
    /// via SimdAggregate::sum; a standalone tensor has no ISA information.
    pub fn sum(&self, filter: &FilterSpec) -> Result<u64, &'static str> {
        if filter.isa_gens != 0 {
            return Err("ISA filtering requires the joint SimdAggregate");
        }
        Ok(self.sum_four_axes(filter))
    }

    fn sum_four_axes(&self, filter: &FilterSpec) -> u64 {
        let mut total = 0;
        for width in SimdWidth::ALL {
            if !filter.matches_width(width) {
                continue;
            }
            for op in OpClass::ALL {
                if !filter.matches_op(op) {
                    continue;
                }
                for mem in MemMode::ALL {
                    if !filter.matches_mem(mem) {
                        continue;
                    }
                    for enc in Encoding::ALL {
                        if filter.matches_encoding(enc) {
                            total += self.get(width, op, mem, enc);
                        }
                    }
                }
            }
        }
        total
    }
}

// Keep the fixed-size dense tensor and its JSON schema, but share the all-zero
// value for scalar-only functions. This avoids copying/allocating 3,360 bytes
// in every function report. Nonempty tensors remain contiguous dense arrays.
static EMPTY_TENSOR: SimdTensor = SimdTensor([[[[0; 3]; 4]; 7]; 5]);

fn serialize_tensor<S: serde::Serializer>(
    value: &Option<Box<SimdTensor>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    value
        .as_deref()
        .unwrap_or(&EMPTY_TENSOR)
        .serialize(serializer)
}

fn deserialize_tensor<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Box<SimdTensor>>, D::Error> {
    let value = Box::<SimdTensor>::deserialize(deserializer)?;
    Ok((*value != EMPTY_TENSOR).then_some(value))
}

/// Keep joint counts without eagerly allocating dense tensors for every
/// small function. The aggregate and ISA buckets are allocated on first use.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SimdAggregate {
    #[serde(
        serialize_with = "serialize_tensor",
        deserialize_with = "deserialize_tensor"
    )]
    tensor: Option<Box<SimdTensor>>,
    by_isa: [Option<Box<SimdTensor>>; 5],
}

impl SimdAggregate {
    pub fn record(
        &mut self,
        width: SimdWidth,
        op: OpClass,
        mem: MemMode,
        enc: Encoding,
        isa: IsaGen,
    ) {
        self.tensor
            .get_or_insert_with(Default::default)
            .record(width, op, mem, enc);
        self.by_isa[isa as usize]
            .get_or_insert_with(Default::default)
            .record(width, op, mem, enc);
    }

    pub fn tensor(&self) -> &SimdTensor {
        self.tensor.as_deref().unwrap_or(&EMPTY_TENSOR)
    }

    pub fn isa_tensor(&self, isa: IsaGen) -> Option<&SimdTensor> {
        self.by_isa[isa as usize].as_deref()
    }

    pub fn merge(&mut self, other: &Self) {
        if let Some(rhs) = &other.tensor {
            if let Some(lhs) = &mut self.tensor {
                lhs.merge(rhs);
            } else {
                self.tensor = Some(rhs.clone());
            }
        }
        for (lhs, rhs) in self.by_isa.iter_mut().zip(&other.by_isa) {
            if let Some(rhs) = rhs {
                if let Some(lhs) = lhs {
                    lhs.merge(rhs);
                } else {
                    *lhs = Some(rhs.clone());
                }
            }
        }
    }

    pub fn sum(&self, filter: &FilterSpec) -> u64 {
        if filter.isa_gens == 0 {
            self.tensor
                .as_deref()
                .map_or(0, |tensor| tensor.sum_four_axes(filter))
        } else {
            IsaGen::ALL
                .into_iter()
                .filter(|&isa| filter.matches_isa(isa))
                .filter_map(|isa| self.isa_tensor(isa))
                .map(|tensor| tensor.sum_four_axes(filter))
                .sum()
        }
    }
}

/// One exclusive maximum-feature bucket per decoded instruction, including
/// non-SIMD instructions. Extension requirements are independent of the
/// numbered ISA levels: an AES-only instruction need not imply AVX-512.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct IsaHistogram {
    counts: [u64; 5],
}

impl IsaHistogram {
    pub fn record(&mut self, isa: IsaGen) {
        self.counts[isa as usize] += 1;
    }

    pub fn count(&self, isa: IsaGen) -> u64 {
        self.counts[isa as usize]
    }

    pub fn merge(&mut self, other: &Self) {
        for (lhs, rhs) in self.counts.iter_mut().zip(other.counts) {
            *lhs += rhs;
        }
    }

    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }

    /// Only ISA filtering is meaningful for this whole-instruction histogram.
    /// A zero mask selects all generations.
    pub fn sum_isa(&self, isa_gens: u8) -> u64 {
        IsaGen::ALL
            .into_iter()
            .filter(|&isa| isa_gens == 0 || isa_gens & isa.bit() != 0)
            .map(|isa| self.count(isa))
            .sum()
    }

    /// Highest numbered ISA observed, not a proof of runtime requirements or
    /// of the safety of executing the binary on that ISA. Extension-only
    /// observations cannot establish a numbered level.
    pub fn effective_minimum_isa(&self) -> Option<IsaGen> {
        [IsaGen::V4, IsaGen::V3, IsaGen::V2, IsaGen::V1]
            .into_iter()
            .find(|&isa| self.count(isa) != 0)
    }

    pub fn has_extensions(&self) -> bool {
        self.count(IsaGen::Ext) != 0
    }

    /// Strict thresholds; count extensions in the denominator. This is a
    /// statistical hint, not evidence that the high-ISA paths are guarded.
    pub fn likely_runtime_dispatch(&self) -> bool {
        let [v1, v2, v3, v4, ext] = self.counts.map(u128::from);
        let baseline = v1 + v2;
        let high = v3 + v4;
        let total = baseline + high + ext;
        baseline * 100 > total * 90 && high > 0 && high * 100 < total * 5
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[repr(u8)]
#[serde(rename_all = "snake_case")]
pub enum FpPrecision {
    F16 = 0,
    F32 = 1,
    F64 = 2,
}

impl FpPrecision {
    pub const ALL: [Self; 3] = [Self::F16, Self::F32, Self::F64];

    pub const fn bits(self) -> u16 {
        match self {
            Self::F16 => 16,
            Self::F32 => 32,
            Self::F64 => 64,
        }
    }
}

/// Arithmetic instruction counts by precision and width. A missing precision
/// is explicit so that a lane-weighted result cannot silently undercount.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct FpPrecisionMix {
    by_width: [[u64; 3]; 4],
    unknown: [u64; 4],
}

impl FpPrecisionMix {
    pub fn record(&mut self, width: SimdWidth, precision: Option<FpPrecision>) {
        if let Some(row) = self.by_width.get_mut(width as usize) {
            if let Some(precision) = precision {
                row[precision as usize] += 1;
            } else {
                self.unknown[width as usize] += 1;
            }
        }
    }

    pub fn count(&self, width: SimdWidth, precision: FpPrecision) -> u64 {
        self.by_width
            .get(width as usize)
            .map_or(0, |row| row[precision as usize])
    }

    pub fn precision_total(&self, precision: FpPrecision) -> u64 {
        self.by_width
            .iter()
            .map(|row| row[precision as usize])
            .sum()
    }

    pub fn unknown_count(&self) -> u64 {
        self.unknown.iter().sum()
    }

    pub fn unknown_at_width(&self, width: SimdWidth) -> u64 {
        self.unknown.get(width as usize).copied().unwrap_or(0)
    }

    pub fn merge(&mut self, other: &Self) {
        for (lhs, rhs) in self
            .by_width
            .iter_mut()
            .flatten()
            .zip(other.by_width.iter().flatten())
        {
            *lhs += rhs;
        }
        for (lhs, rhs) in self.unknown.iter_mut().zip(other.unknown) {
            *lhs += rhs;
        }
    }

    pub fn scalar(&self) -> u64 {
        self.by_width[0].iter().sum::<u64>() + self.unknown[0]
    }

    pub fn packed(&self) -> u64 {
        self.by_width[1..].iter().flatten().sum::<u64>() + self.unknown[1..].iter().sum::<u64>()
    }

    /// Packed arithmetic instructions per scalar arithmetic instruction.
    /// No scalar denominator yields None (renderer can distinguish 0:0 and P:0).
    pub fn packed_scalar_ratio(&self) -> Option<f64> {
        let scalar = self.scalar();
        (scalar != 0).then(|| self.packed() as f64 / scalar as f64)
    }

    /// Nominal arithmetic lanes, not dynamic utilization or FLOPs. Count FMA
    /// once per lane. Unknown packed precision makes the total unavailable;
    /// unknown scalar precision still represents one lane.
    pub fn lane_weighted_ops(&self) -> Option<u128> {
        if self.unknown[1..].iter().any(|&count| count != 0) {
            return None;
        }
        let mut total = u128::from(self.scalar());
        for width in [SimdWidth::W128, SimdWidth::W256, SimdWidth::W512] {
            for precision in FpPrecision::ALL {
                let lanes = width.packed_bits()? / precision.bits();
                total += u128::from(self.count(width, precision)) * u128::from(lanes);
            }
        }
        Some(total)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryFormat {
    #[default]
    Unknown,
    Pe64,
    Elf,
    Coff,
    RyuJit,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallAbi {
    #[default]
    Unknown,
    Win64,
    SysV,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolOrigin {
    Native,
    Pdb,
    DbgHelp,
    RyuJit,
    #[default]
    Synthetic,
}

/// Addressed executable section; bytes are owned by the loaded image.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TextSection {
    pub name: String,
    pub start_va: u64,
    pub bytes: Vec<u8>,
}

/// Half-open executable range. Loaders assign distinct synthetic addresses
/// for overlapping COFF sections and text dumps; section_index refers to
/// LoadedImage::text_sections when a span belongs to a physical section.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FunctionSpan {
    pub start_va: u64,
    pub end_va: u64,
    pub bytes: Vec<u8>,
    pub raw_name: Option<String>,
    pub section_index: Option<usize>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LoadedImage {
    pub format: BinaryFormat,
    pub abi: CallAbi,
    pub image_base: u64,
    pub image_size: u64,
    pub text_sections: Vec<TextSection>,
    /// Sorted, non-overlapping half-open ranges in the image address space.
    pub functions: Vec<FunctionSpan>,
    pub rdata_strings: BTreeMap<u64, u64>,
    /// Section start VA to owned read-only data bytes.
    pub rdata_bytes: BTreeMap<u64, Vec<u8>>,
    pub iat_thunks: BTreeMap<u64, String>,
    pub native_symbols: BTreeMap<u64, String>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct FmaStats {
    pub scalar: u64,
    pub w128: u64,
    pub w256: u64,
    pub w512: u64,
    pub by_mnemonic: BTreeMap<String, u64>,
    /// Scalar, W128, W256, W512.
    #[serde(default)]
    pub fma3_by_width: [u64; 4],
}

impl FmaStats {
    pub fn total(&self) -> u64 {
        self.scalar + self.w128 + self.w256 + self.w512
    }

    pub fn fma3_total(&self) -> u64 {
        self.fma3_by_width.iter().sum()
    }

    pub fn merge(&mut self, other: &Self) {
        self.scalar += other.scalar;
        self.w128 += other.w128;
        self.w256 += other.w256;
        self.w512 += other.w512;
        for (count, other) in self.fma3_by_width.iter_mut().zip(other.fma3_by_width) {
            *count += other;
        }
        for (mnemonic, count) in &other.by_mnemonic {
            *self.by_mnemonic.entry(mnemonic.clone()).or_default() += count;
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct UnfusedStats {
    /// Scalar, W128, W256, W512.
    pub adjacent: [u64; 4],
    pub windowed: [u64; 4],
}

impl UnfusedStats {
    pub fn adjacent_total(&self) -> u64 {
        self.adjacent.iter().sum()
    }

    pub fn windowed_total(&self) -> u64 {
        self.windowed.iter().sum()
    }

    pub fn merge(&mut self, other: &Self) {
        for (lhs, rhs) in self.adjacent.iter_mut().zip(other.adjacent) {
            *lhs += rhs;
        }
        for (lhs, rhs) in self.windowed.iter_mut().zip(other.windowed) {
            *lhs += rhs;
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct HazardStats {
    pub sse_avx_hazards: u64,
    pub vzeroupper: u64,
    pub vzeroall: u64,
    pub div_sqrt: u64,
    pub gather_scatter: u64,
    pub horiz_ops: u64,
    pub gpr_vec_cross: u64,
    pub fp_int_cross: u64,
}

impl HazardStats {
    pub fn merge(&mut self, other: &Self) {
        self.sse_avx_hazards += other.sse_avx_hazards;
        self.vzeroupper += other.vzeroupper;
        self.vzeroall += other.vzeroall;
        self.div_sqrt += other.div_sqrt;
        self.gather_scatter += other.gather_scatter;
        self.horiz_ops += other.horiz_ops;
        self.gpr_vec_cross += other.gpr_vec_cross;
        self.fp_int_cross += other.fp_int_cross;
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RegisterPressure {
    pub peak_vec: u8,
    pub loop_peak_vec: u8,
    pub peak_gpr: u8,
    pub loop_peak_gpr: u8,
    pub peak_mask: u8,
    pub nv_gpr_used: u8,
    pub nv_xmm_used: u8,
    pub direct_spills: u64,
    pub folded_spills: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McaMetrics {
    pub mcpu: String,
    /// Actual dispatch width reported by LLVM, if available.
    #[serde(default)]
    pub dispatch_width: Option<u32>,
    /// Start RVA of the modeled region, when known by the caller.
    #[serde(default)]
    pub region_rva: Option<u64>,
    /// Whether the modeled region is a loop rather than the fallback body.
    #[serde(default)]
    pub region_is_loop: Option<bool>,
    pub ipc: f64,
    pub block_rthroughput: f64,
    pub total_uops: u64,
    pub bottleneck: Option<String>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct MatchFingerprint {
    pub rdata_string_hashes: BTreeSet<u64>,
    pub iat_calls: BTreeSet<String>,
    pub fp_const_hashes: BTreeSet<u64>,
    pub bb_count: u64,
    pub loop_count: u64,
    pub call_count: u64,
    pub insn_count: u64,
}

/// Exact classification supplied by the decoder. Precision is meaningful
/// only for FP arithmetic and can be unknown.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SimdInstruction {
    pub width: SimdWidth,
    pub op: OpClass,
    pub mem: MemMode,
    pub enc: Encoding,
    pub precision: Option<FpPrecision>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct AnalysisStats {
    pub simd: SimdAggregate,
    pub isa: IsaHistogram,
    pub fp_precision: FpPrecisionMix,
    pub fma: FmaStats,
    pub unfused: UnfusedStats,
    pub hazards: HazardStats,
}

impl AnalysisStats {
    /// Count all decoded instructions in ISA, and only SIMD instructions in
    /// the tensor. Keep FP arithmetic independent of moves/zeroing/shuffles.
    pub fn record_instruction(&mut self, isa: IsaGen, simd: Option<SimdInstruction>) {
        self.isa.record(isa);
        if let Some(simd) = simd {
            self.simd
                .record(simd.width, simd.op, simd.mem, simd.enc, isa);
            if simd.op == OpClass::FpArith {
                self.fp_precision.record(simd.width, simd.precision);
            }
        }
    }

    pub fn total_instructions(&self) -> u64 {
        self.isa.total()
    }

    /// Count all matching instructions when only ISA is selected; any SIMD
    /// criterion restricts the result to the joint SIMD contingency counts.
    pub fn filtered_instructions(&self, filter: &FilterSpec) -> u64 {
        if filter.has_simd_filter() {
            self.simd.sum(filter)
        } else {
            self.isa.sum_isa(filter.isa_gens)
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.simd.merge(&other.simd);
        self.isa.merge(&other.isa);
        self.fp_precision.merge(&other.fp_precision);
        self.fma.merge(&other.fma);
        self.unfused.merge(&other.unfused);
        self.hazards.merge(&other.hazards);
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FunctionReport {
    pub start_va: u64,
    pub end_va: u64,
    pub raw_name: String,
    pub full_name: String,
    pub short_name: String,
    pub crate_or_ns: String,
    pub symbol_origin: SymbolOrigin,
    pub stats: AnalysisStats,
    /// None means the optional analysis was not performed.
    pub pressure: Option<RegisterPressure>,
    pub mca: Option<McaMetrics>,
    pub fingerprint: Option<MatchFingerprint>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    pub binary: PathBuf,
    pub format: BinaryFormat,
    pub abi: CallAbi,
    pub image_base: u64,
    pub image_size: u64,
    pub text_bytes: u64,
    pub decode_ms: f64,
    pub stats: AnalysisStats,
    pub functions: Vec<FunctionReport>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatrixAxis {
    Width,
    Op,
    Mem,
    Enc,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SortKey {
    #[default]
    Insns,
    Filtered,
    PackedFp,
    Fma,
    Unfused,
    Spills,
    Pressure,
    Vex,
    Legacy,
    Hazards,
    FmaDelta,
    UnfusedDelta,
    PackedFpDelta,
    SpillDelta,
    InsnDelta,
    PressureDelta,
}

impl SortKey {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Insns => "insns",
            Self::Filtered => "filtered",
            Self::PackedFp => "packed-fp",
            Self::Fma => "fma",
            Self::Unfused => "unfused",
            Self::Spills => "spills",
            Self::Pressure => "pressure",
            Self::Vex => "vex",
            Self::Legacy => "legacy",
            Self::Hazards => "hazards",
            Self::FmaDelta => "fma-delta",
            Self::UnfusedDelta => "unfused-delta",
            Self::PackedFpDelta => "packed-fp-delta",
            Self::SpillDelta => "spill-delta",
            Self::InsnDelta => "insn-delta",
            Self::PressureDelta => "pressure-delta",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DbgHelpConfig {
    Auto,
    Explicit(PathBuf),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AuditConfig {
    pub filter: FilterSpec,
    pub matrix: Option<(MatrixAxis, MatrixAxis)>,
    pub fma_window: usize,
    pub sym: Option<String>,
    pub crate_prefix: Option<String>,
    #[serde(default)]
    pub sort: Option<SortKey>,
    #[serde(default)]
    pub top: Option<usize>,
    /// Request static per-function CFG and register-pressure metrics.
    /// Ordinary audits do not need to pay for this optional analysis.
    #[serde(default)]
    pub pressure: bool,
    /// Request cross-binary matching evidence and pressure metrics.
    /// Ordinary audits leave this disabled to preserve their hot path.
    #[serde(default)]
    pub diff: bool,
    #[serde(default)]
    pub by_crate: bool,
    #[serde(default)]
    pub pdb: Option<PathBuf>,
    #[serde(default)]
    pub dbghelp: Option<DbgHelpConfig>,
    #[serde(default)]
    pub dbghelp_no_map: bool,
    #[serde(default)]
    pub dbghelp_fuzzy: bool,
    #[serde(default)]
    pub mca: bool,
    #[serde(default)]
    pub mca_detail: Option<String>,
    #[serde(default = "default_mcpu")]
    pub mcpu: String,
    #[serde(default)]
    pub mca_dispatch_width: Option<u32>,
    #[serde(default)]
    pub mca_loop: Option<u64>,
    #[serde(default)]
    pub mca_all_loops: bool,
    #[serde(default)]
    pub llvm_mca: Option<PathBuf>,
    #[serde(default)]
    pub inspect: Option<String>,
    #[serde(default)]
    pub fma_obj: Option<PathBuf>,
    #[serde(default)]
    pub print_asm_cmds: bool,
    #[serde(default)]
    pub fast_mode_hint: bool,
}

fn default_mcpu() -> String {
    "znver2".into()
}

impl Default for AuditConfig {
    fn default() -> Self {
        Self {
            filter: FilterSpec::default(),
            matrix: None,
            fma_window: 8,
            sym: None,
            crate_prefix: None,
            sort: None,
            top: None,
            pressure: false,
            diff: false,
            by_crate: false,
            pdb: None,
            dbghelp: None,
            dbghelp_no_map: false,
            dbghelp_fuzzy: false,
            mca: false,
            mca_detail: None,
            mcpu: default_mcpu(),
            mca_dispatch_width: None,
            mca_loop: None,
            mca_all_loops: false,
            llvm_mca: None,
            inspect: None,
            fma_obj: None,
            print_asm_cmds: false,
            fast_mode_hint: false,
        }
    }
}

impl AuditConfig {
    pub fn diff_sort(&self) -> SortKey {
        self.sort.unwrap_or(SortKey::FmaDelta)
    }

    pub fn effective_top(&self) -> Option<usize> {
        self.top
            .or((self.pressure || self.mca || self.print_asm_cmds).then_some(5))
    }

    /// Spills and pressure are derived by the optional CFG pass, even when
    /// their values are needed only to rank functions or roll up namespaces.
    pub fn needs_pressure_analysis(&self) -> bool {
        self.diff
            || self.pressure
            || self.by_crate
            || ((self.effective_top().is_some()
                || self.inspect.is_some()
                || self.mca_detail.is_some())
                && matches!(self.sort, Some(SortKey::Spills | SortKey::Pressure)))
    }
}

#[path = "diff.rs"]
pub mod diff;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_analysis_is_opt_in_and_requires_pressure() {
        let ordinary = AuditConfig::default();
        assert!(!ordinary.diff);
        assert!(!ordinary.needs_pressure_analysis());
        let diff = AuditConfig {
            diff: true,
            ..ordinary
        };
        assert!(diff.needs_pressure_analysis());
    }

    #[test]
    fn legacy_mca_metadata_and_config_deserialize_without_new_fields() {
        let legacy = serde_json::json!({
            "mcpu": "znver2",
            "ipc": 2.0,
            "block_rthroughput": 1.0,
            "total_uops": 200,
            "bottleneck": null
        });
        let metrics: McaMetrics = serde_json::from_value(legacy).unwrap();
        assert_eq!(metrics.dispatch_width, None);
        assert_eq!(metrics.region_rva, None);
        assert_eq!(metrics.region_is_loop, None);
        let metrics = McaMetrics {
            region_rva: Some(0x1234),
            region_is_loop: Some(true),
            ..metrics
        };
        let round_trip: McaMetrics =
            serde_json::from_value(serde_json::to_value(&metrics).unwrap()).unwrap();
        assert_eq!(round_trip, metrics);
        let mut current = serde_json::to_value(AuditConfig::default()).unwrap();
        let object = current.as_object_mut().unwrap();
        for key in ["mca_dispatch_width", "mca_loop", "mca_all_loops"] {
            object.remove(key);
        }
        let config: AuditConfig = serde_json::from_value(current).unwrap();
        assert_eq!(config, AuditConfig::default());
        assert_eq!(config.mca_dispatch_width, None);
        assert_eq!(config.mca_loop, None);
        assert!(!config.mca_all_loops);
    }

    #[test]
    fn tensor_has_exact_layout_and_preserves_every_joint_cell() {
        assert_eq!(std::mem::size_of::<SimdTensor>(), 3360);
        let mut a = SimdTensor::default();
        let mut b = SimdTensor::default();
        assert_eq!(a.sum(&FilterSpec::default()), Ok(0));
        let mut index = 0;
        for width in SimdWidth::ALL {
            for op in OpClass::ALL {
                for mem in MemMode::ALL {
                    for enc in Encoding::ALL {
                        index += 1;
                        for _ in 0..index {
                            a.record(width, op, mem, enc);
                        }
                        if index & 1 == 0 {
                            b.record(width, op, mem, enc);
                        }
                    }
                }
            }
        }
        assert_eq!(index, 420);
        a.merge(&b);
        let mut expected = 0;
        let mut index = 0;
        for width in SimdWidth::ALL {
            for op in OpClass::ALL {
                for mem in MemMode::ALL {
                    for enc in Encoding::ALL {
                        index += 1;
                        let count = index + u64::from(index & 1 == 0);
                        let exact = FilterSpec::default()
                            .with_width(width)
                            .with_op(op)
                            .with_mem(mem)
                            .with_encoding(enc);
                        assert_eq!(a.get(width, op, mem, enc), count);
                        assert_eq!(a.sum(&exact), Ok(count));
                        expected += count;
                    }
                }
            }
        }
        assert_eq!(a.sum(&FilterSpec::default()), Ok(expected));
        a.merge(&SimdTensor::default());
        assert_eq!(a.sum(&FilterSpec::default()), Ok(expected));
    }

    #[test]
    fn all_filter_axis_combinations_match_an_independent_oracle() {
        let mut joint = SimdAggregate::default();
        let mut observations = Vec::new();
        for width in SimdWidth::ALL {
            for op in OpClass::ALL {
                for mem in MemMode::ALL {
                    for enc in Encoding::ALL {
                        for isa in IsaGen::ALL {
                            joint.record(width, op, mem, enc, isa);
                            observations.push((width, op, mem, enc, isa));
                        }
                    }
                }
            }
        }
        // Every combination of enabled axes, with two selected values
        // per axis and an operation exclusion overlapping the positive mask.
        for axes in 0..64 {
            let mut filter = FilterSpec::default();
            if axes & 1 != 0 {
                filter = filter
                    .with_width(SimdWidth::W128)
                    .with_width(SimdWidth::W512);
            }
            if axes & 2 != 0 {
                filter = filter.with_op(OpClass::FpArith).with_op(OpClass::Logic);
            }
            if axes & 4 != 0 {
                filter = filter
                    .with_mem(MemMode::MemLoad)
                    .with_mem(MemMode::StackSpill);
            }
            if axes & 8 != 0 {
                filter = filter
                    .with_encoding(Encoding::Vex)
                    .with_encoding(Encoding::Evex);
            }
            if axes & 16 != 0 {
                filter = filter.with_isa(IsaGen::V2).with_isa(IsaGen::V4);
            }
            if axes & 32 != 0 {
                filter = filter.without_op(OpClass::Logic).no_mov();
            }
            let expected = observations
                .iter()
                .filter(|&&(w, o, m, e, i)| {
                    (axes & 1 == 0 || matches!(w, SimdWidth::W128 | SimdWidth::W512))
                        && (axes & 2 == 0 || matches!(o, OpClass::FpArith | OpClass::Logic))
                        && (axes & 4 == 0 || matches!(m, MemMode::MemLoad | MemMode::StackSpill))
                        && (axes & 8 == 0 || matches!(e, Encoding::Vex | Encoding::Evex))
                        && (axes & 16 == 0 || matches!(i, IsaGen::V2 | IsaGen::V4))
                        && (axes & 32 == 0 || !matches!(o, OpClass::Logic | OpClass::Move))
                })
                .count() as u64;
            assert_eq!(joint.sum(&filter), expected, "axis combination {axes}");
            assert_eq!(filter.is_active(), axes != 0);
            if axes & 16 != 0 {
                assert!(joint.tensor().sum(&filter).is_err());
            } else {
                assert_eq!(joint.tensor().sum(&filter), Ok(expected));
            }
        }
    }

    #[test]
    fn presets_compose_and_exclusions_never_restore_wildcard() {
        let mut tensor = SimdTensor::default();
        for width in SimdWidth::ALL {
            for op in OpClass::ALL {
                for mem in MemMode::ALL {
                    for enc in Encoding::ALL {
                        tensor.record(width, op, mem, enc);
                    }
                }
            }
        }
        let empty = FilterSpec::default();
        assert_eq!(tensor.sum(&empty.packed()), Ok(3 * 7 * 4 * 3));
        assert_eq!(tensor.sum(&empty.arith()), Ok(5 * 2 * 4 * 3));
        assert_eq!(tensor.sum(&empty.compute()), Ok(5 * 3 * 4 * 3));
        assert_eq!(tensor.sum(&empty.memory()), Ok(5 * 7 * 3 * 3));
        assert_eq!(tensor.sum(&empty.no_zero()), Ok(5 * 6 * 4 * 3));
        assert_eq!(tensor.sum(&empty.no_mov()), Ok(5 * 6 * 4 * 3));
        assert_eq!(tensor.sum(&empty.no_mov().no_zero()), Ok(5 * 5 * 4 * 3));
        let selected = empty
            .packed()
            .arith()
            .memory()
            .with_encoding(Encoding::Evex);
        assert_eq!(tensor.sum(&selected), Ok(3 * 2 * 3));
        assert_eq!(selected, selected.packed().arith().memory());
        let none = empty.with_op(OpClass::Move).no_mov();
        assert_eq!(tensor.sum(&none), Ok(0));
        let excluded = OpClass::ALL.into_iter().fold(empty, FilterSpec::without_op);
        assert_eq!(tensor.sum(&excluded), Ok(0));
        assert!(!empty.packed().matches_width(SimdWidth::Mask));
        assert!(!empty.memory().matches_mem(MemMode::RegOnly));
        assert!(
            empty
                .with_width(SimdWidth::Scalar)
                .packed()
                .matches_width(SimdWidth::Scalar)
        );
        // Exhaust the positive and negative masks, independently of tensor order.
        for ops in 0..128 {
            for negate_ops in 0..128 {
                let spec = FilterSpec {
                    ops,
                    negate_ops,
                    ..empty
                };
                for (idx, op) in OpClass::ALL.into_iter().enumerate() {
                    let bit = 1 << idx;
                    assert_eq!(
                        spec.matches_op(op),
                        (ops == 0 || ops & bit != 0) && negate_ops & bit == 0
                    );
                }
            }
        }
    }

    #[test]
    fn empty_aggregate_retains_dense_json_and_merges_on_first_use() {
        let empty = SimdAggregate::default();
        let json = serde_json::to_value(&empty).unwrap();
        assert_eq!(
            json["tensor"],
            serde_json::to_value(SimdTensor::default()).unwrap()
        );
        assert!(empty.tensor.is_none());
        assert_eq!(
            serde_json::from_value::<SimdAggregate>(json).unwrap(),
            empty
        );
        let mut one = SimdAggregate::default();
        one.record(
            SimdWidth::W128,
            OpClass::Move,
            MemMode::MemLoad,
            Encoding::Legacy,
            IsaGen::V1,
        );
        let mut combined = empty.clone();
        combined.merge(&one);
        combined.merge(&empty);
        assert_eq!(combined, one);
        assert_eq!(
            serde_json::from_value::<SimdAggregate>(serde_json::to_value(&combined).unwrap())
                .unwrap(),
            one
        );
    }

    #[test]
    fn isa_filter_preserves_correlations_that_marginals_cannot_recover() {
        let mut a = SimdAggregate::default();
        let mut b = SimdAggregate::default();
        let mut tail = SimdAggregate::default();
        let w = SimdWidth::W128;
        let m = MemMode::RegOnly;
        let e = Encoding::Legacy;
        a.record(w, OpClass::FpArith, m, e, IsaGen::V1);
        a.record(w, OpClass::Logic, m, e, IsaGen::V3);
        b.record(w, OpClass::FpArith, m, e, IsaGen::V3);
        tail.record(w, OpClass::Logic, m, e, IsaGen::V1);
        b.merge(&tail);
        assert_eq!(a.tensor(), b.tensor());
        let isa = FilterSpec::default().with_isa(IsaGen::V3);
        assert_eq!(a.sum(&isa), b.sum(&isa));
        let fp = isa.with_op(OpClass::FpArith);
        assert_eq!(a.sum(&fp), 0);
        assert_eq!(b.sum(&fp), 1);
        assert!(a.isa_tensor(IsaGen::V4).is_none());
        assert!(a.tensor().sum(&fp).is_err());
        a.merge(&b);
        assert_eq!(a.sum(&fp), 1);
        assert_eq!(a.sum(&FilterSpec::default()), 4);
        assert_eq!(a.sum(&isa.with_isa(IsaGen::V1)), 4);
    }

    #[test]
    fn precision_and_lane_counts_exclude_non_arithmetic_and_preserve_unknowns() {
        let mut stats = AnalysisStats::default();
        let record = |stats: &mut AnalysisStats, width, op, precision| {
            stats.record_instruction(
                IsaGen::V3,
                Some(SimdInstruction {
                    width,
                    op,
                    mem: MemMode::RegOnly,
                    enc: Encoding::Vex,
                    precision,
                }),
            );
        };
        stats.record_instruction(IsaGen::V1, None);
        for width in [
            SimdWidth::Scalar,
            SimdWidth::W128,
            SimdWidth::W256,
            SimdWidth::W512,
        ] {
            for precision in FpPrecision::ALL {
                record(&mut stats, width, OpClass::FpArith, Some(precision));
            }
        }
        for op in [
            OpClass::ZeroIdiom,
            OpClass::Move,
            OpClass::Shuffle,
            OpClass::Logic,
            OpClass::IntArith,
            OpClass::CmpCvt,
        ] {
            record(&mut stats, SimdWidth::W128, op, Some(FpPrecision::F32));
        }
        assert_eq!(stats.total_instructions(), 19);
        assert_eq!(stats.simd.sum(&FilterSpec::default()), 18);
        assert_eq!(stats.filtered_instructions(&FilterSpec::default()), 19);
        let baseline = FilterSpec::default().with_isa(IsaGen::V1);
        assert_eq!(stats.filtered_instructions(&baseline), 1);
        assert_eq!(stats.filtered_instructions(&baseline.packed()), 0);
        assert_eq!(
            stats.filtered_instructions(
                &FilterSpec::default()
                    .with_isa(IsaGen::V3)
                    .with_op(OpClass::FpArith)
            ),
            12
        );
        assert_eq!(stats.fp_precision.scalar(), 3);
        assert_eq!(stats.fp_precision.packed(), 9);
        assert_eq!(stats.fp_precision.packed_scalar_ratio(), Some(3.0));
        // Each width's lanes: FP16 + FP32 + FP64 = 14, 28, 56.
        assert_eq!(stats.fp_precision.lane_weighted_ops(), Some(101));
        for precision in FpPrecision::ALL {
            assert_eq!(stats.fp_precision.precision_total(precision), 4);
        }
        let mut merged = AnalysisStats::default();
        merged.merge(&stats);
        merged.merge(&stats);
        assert_eq!(merged.total_instructions(), 38);
        assert_eq!(merged.fp_precision.lane_weighted_ops(), Some(202));
        assert_eq!(merged.fp_precision.packed_scalar_ratio(), Some(3.0));
        record(&mut stats, SimdWidth::Scalar, OpClass::FpArith, None);
        assert_eq!(stats.fp_precision.lane_weighted_ops(), Some(102));
        record(&mut stats, SimdWidth::W128, OpClass::FpArith, None);
        assert_eq!(stats.fp_precision.lane_weighted_ops(), None);
        assert_eq!(stats.fp_precision.unknown_count(), 2);

        let mut mix = FpPrecisionMix::default();
        assert_eq!(mix.packed_scalar_ratio(), None);
        assert_eq!(mix.lane_weighted_ops(), Some(0));
        mix.record(SimdWidth::W128, Some(FpPrecision::F32));
        assert_eq!(mix.packed_scalar_ratio(), None);
        assert_eq!(mix.lane_weighted_ops(), Some(4));
        let mut scalar = FpPrecisionMix::default();
        scalar.record(SimdWidth::Scalar, Some(FpPrecision::F64));
        assert_eq!(scalar.packed_scalar_ratio(), Some(0.0));
    }

    #[test]
    fn isa_histogram_dispatch_uses_strict_integer_thresholds_and_whole_binary() {
        let make = |counts: [u64; 5]| {
            let mut result = IsaHistogram::default();
            for (isa, count) in IsaGen::ALL.into_iter().zip(counts) {
                for _ in 0..count {
                    result.record(isa);
                }
            }
            result
        };
        for (counts, dispatch) in [
            ([0, 0, 0, 0, 0], false),
            ([90, 0, 1, 0, 9], false), // exactly 90%
            ([91, 0, 1, 0, 8], true),
            ([48, 47, 5, 0, 0], false), // exactly 5%
            ([48, 48, 2, 2, 0], true),
            ([100, 0, 0, 0, 0], false), // no high ISA
            ([0, 0, 0, 0, 100], false),
        ] {
            assert_eq!(
                make(counts).likely_runtime_dispatch(),
                dispatch,
                "{counts:?}"
            );
        }
        let mut isa = make([2, 3, 0, 0, 0]);
        assert_eq!(isa.effective_minimum_isa(), Some(IsaGen::V2));
        isa.merge(&make([0, 0, 1, 1, 2]));
        assert_eq!(isa.total(), 9);
        assert_eq!(isa.effective_minimum_isa(), Some(IsaGen::V4));
        assert!(isa.has_extensions());
        assert_eq!(isa.sum_isa(IsaGen::Ext.bit() | IsaGen::V3.bit()), 3);
        assert_eq!(make([0, 0, 0, 0, 1]).effective_minimum_isa(), None);
        assert_eq!(IsaHistogram::default().effective_minimum_isa(), None);
    }

    #[test]
    fn report_serialization_round_trip_and_default_config() {
        let mut report = AuditReport::default();
        report.stats.record_instruction(
            IsaGen::V2,
            Some(SimdInstruction {
                width: SimdWidth::W128,
                op: OpClass::FpArith,
                mem: MemMode::MemLoad,
                enc: Encoding::Legacy,
                precision: Some(FpPrecision::F64),
            }),
        );
        report.functions.push(FunctionReport::default());
        let json = serde_json::to_string(&report).unwrap();
        let decoded: AuditReport = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, report);
        assert_eq!(AuditConfig::default().fma_window, 8);
        assert!(!AuditConfig::default().filter.is_active());
        assert_eq!(AuditConfig::default().matrix, None);
        assert!(decoded.functions[0].pressure.is_none());
        assert!(decoded.functions[0].mca.is_none());
    }
}
