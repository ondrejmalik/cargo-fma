use super::model::{AuditConfig, AuditReport, LoadedImage};

/// Analyze a loaded image. Implementation belongs to G-03.
pub(super) fn analyze_image(
    _image: &LoadedImage,
    _config: &AuditConfig,
) -> Result<AuditReport, String> {
    Err("Audit image analysis is not implemented yet (G-03).".into())
}
