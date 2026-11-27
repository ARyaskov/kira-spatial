use std::path::{Path, PathBuf};

use crate::error::SpatialIoError;

#[derive(Debug, Clone)]
pub(crate) struct TenxPaths {
    pub matrix_dir: PathBuf,
    pub matrix_mtx: PathBuf,
    pub barcodes_tsv: PathBuf,
    pub features_tsv: PathBuf,
    pub spatial_positions: PathBuf,
}

pub(crate) fn discover_tenx_paths(root: &Path) -> Result<TenxPaths, SpatialIoError> {
    let filtered = root.join("filtered_feature_bc_matrix");
    let raw = root.join("raw_feature_bc_matrix");
    let matrix_dir = if filtered.is_dir() {
        filtered
    } else if raw.is_dir() {
        raw
    } else {
        root.to_path_buf()
    };

    let matrix_mtx = choose_existing(&[
        matrix_dir.join("matrix.mtx"),
        matrix_dir.join("matrix.mtx.gz"),
    ])
    .ok_or_else(|| {
        SpatialIoError::UnsupportedFormat(format!(
            "missing matrix.mtx(.gz) in {}",
            matrix_dir.display()
        ))
    })?;

    let barcodes_tsv = choose_existing(&[
        matrix_dir.join("barcodes.tsv"),
        matrix_dir.join("barcodes.tsv.gz"),
    ])
    .ok_or_else(|| {
        SpatialIoError::UnsupportedFormat(format!(
            "missing barcodes.tsv(.gz) in {}",
            matrix_dir.display()
        ))
    })?;

    let features_tsv = choose_existing(&[
        matrix_dir.join("features.tsv"),
        matrix_dir.join("features.tsv.gz"),
    ])
    .ok_or_else(|| {
        if choose_existing(&[
            matrix_dir.join("genes.tsv"),
            matrix_dir.join("genes.tsv.gz"),
        ])
        .is_some()
        {
            SpatialIoError::UnsupportedFormat(
                "genes.tsv legacy layout is not supported in Stage 1".to_string(),
            )
        } else {
            SpatialIoError::UnsupportedFormat(format!(
                "missing features.tsv(.gz) in {}",
                matrix_dir.display()
            ))
        }
    })?;

    let spatial_parent = if root
        .file_name()
        .is_some_and(|name| name == "filtered_feature_bc_matrix" || name == "raw_feature_bc_matrix")
    {
        root.parent().unwrap_or(root)
    } else {
        root
    };
    let spatial_dir = spatial_parent.join("spatial");
    if !spatial_dir.is_dir() {
        return Err(SpatialIoError::UnsupportedFormat(
            "missing spatial/".to_string(),
        ));
    }

    let spatial_positions =
        super::spatial::discover_tissue_positions(&spatial_dir).ok_or_else(|| {
            SpatialIoError::UnsupportedFormat(format!(
                "missing supported tissue_positions table in {}",
                spatial_dir.display()
            ))
        })?;

    Ok(TenxPaths {
        matrix_dir,
        matrix_mtx,
        barcodes_tsv,
        features_tsv,
        spatial_positions,
    })
}

fn choose_existing(paths: &[PathBuf]) -> Option<PathBuf> {
    paths.iter().find(|p| p.is_file()).cloned()
}
