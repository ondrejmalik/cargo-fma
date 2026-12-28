//! Static machine-level IR, CFG, dependency DAG, and lane-aware liveness
//! analysis for `cargo-fma-opt`.

pub mod cfg;
pub mod dependencies;
pub mod liveness;

pub use cfg::{FunctionCfg, WholeImageTargets};
pub use dependencies::{
    BYTE_MASK_64, BlockDag, DepKind, EFLAGS_AF, EFLAGS_ARITH_MASK, EFLAGS_CF, EFLAGS_OF, EFLAGS_PF,
    EFLAGS_SF, EFLAGS_ZF, LANE_0_32, LANE_ALL_256, LANE_ALL_512, LANE_LOW_64, LANE_LOW_128,
    LANE_UPPER_ALL, MachineInsn, MemAccessDir, SimdLaneBehavior, gpr_info, rflags_bits_to_mask,
    vec_info,
};
#[cfg(test)]
pub use liveness::analyze_function_liveness;
pub use liveness::{
    FunctionLiveness, NUM_GPRS, NUM_SIMD, RegState, StackSlotKey, analyze_image_liveness,
    upper_known_zero_in_table,
};

use crate::audit::model::LoadedImage;

/// Returns `Some(true)` if `[va, va + size)` lies completely within a loaded
/// read-only data section and every byte is zero.
///
/// Returns `Some(false)` if fully within `.rdata` with at least one non-zero
/// byte, and `None` when `size == 0` or the range is not fully backed by
/// `image.rdata_bytes`.
pub fn is_rdata_all_zero(image: &LoadedImage, va: u64, size: usize) -> Option<bool> {
    if size == 0 {
        return None;
    }
    let (&sec_start, bytes) = image.rdata_bytes.range(..=va).next_back()?;
    let offset = usize::try_from(va.checked_sub(sec_start)?).ok()?;
    let end = offset.checked_add(size)?;
    let slice = bytes.get(offset..end)?;
    Some(slice.iter().all(|&b| b == 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn rdata_all_zero_checks_bounds_and_contents() {
        let mut rdata = BTreeMap::new();
        let mut bytes = vec![0u8; 32];
        bytes[20] = 1;
        rdata.insert(0x4000, bytes);
        let image = LoadedImage {
            rdata_bytes: rdata,
            ..LoadedImage::default()
        };

        assert_eq!(is_rdata_all_zero(&image, 0x4000, 16), Some(true));
        assert_eq!(is_rdata_all_zero(&image, 0x4000, 21), Some(false));
        assert_eq!(is_rdata_all_zero(&image, 0x4010, 16), Some(false));
        assert_eq!(is_rdata_all_zero(&image, 0x4018, 8), Some(true));
        assert_eq!(is_rdata_all_zero(&image, 0x4018, 16), None);
        assert_eq!(is_rdata_all_zero(&image, 0x3FFF, 4), None);
        assert_eq!(is_rdata_all_zero(&image, 0x4000, 0), None);
    }
}
