use std::path::{Path, PathBuf};

use hdf5::File;
pub(crate) use kira_spatial_io::FeatureSlices as LoadedSlices;
use kira_spatial_io::LoadConfig;

use crate::error::OrchestratorError;

pub(crate) struct FeatureSliceInput {
    pub(crate) path: PathBuf,
}

pub(crate) fn detect_feature_slice(
    path: &Path,
) -> Result<Option<FeatureSliceInput>, OrchestratorError> {
    let candidate = if path.is_dir() {
        path.join("feature_slice.h5")
    } else if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("h5"))
    {
        path.to_owned()
    } else {
        return Ok(None);
    };
    if !candidate.is_file() {
        return Ok(None);
    }
    let file = File::open(&candidate)?;
    Ok(file
        .link_exists("feature_slices")
        .then_some(FeatureSliceInput { path: candidate }))
}

pub(crate) fn load_slices(
    input: &FeatureSliceInput,
    genes: &[String],
    require_library_sizes: bool,
    memory_budget_mb: usize,
) -> Result<LoadedSlices, OrchestratorError> {
    Ok(kira_spatial_io::load_feature_slices(
        &input.path,
        genes,
        require_library_sizes,
        LoadConfig {
            memory_budget_mb,
            ..LoadConfig::default()
        },
    )?)
}
