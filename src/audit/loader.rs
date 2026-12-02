use std::path::Path;

use super::model::LoadedImage;

/// Load a supported binary or RyuJIT dump. Implementation belongs to G-02.
pub(super) fn load_image(_path: &Path) -> Result<LoadedImage, String> {
    Err("Audit image loading is not implemented yet (G-02).".into())
}
