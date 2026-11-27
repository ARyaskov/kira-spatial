use std::path::{Path, PathBuf};

use kira_spatial_io::{Dataset, LoadConfig};

use crate::cli::{MatrixSelection, RunArgs};
use crate::error::OrchestratorError;
use crate::feature_slice::{FeatureSliceInput, detect_feature_slice};

pub(crate) enum Input {
    Matrix(Box<Dataset>),
    FeatureSlice(FeatureSliceInput),
}

pub(crate) fn open(args: &RunArgs) -> Result<Input, OrchestratorError> {
    let source = &args.input;
    if source.is_file() {
        if args.matrix.is_some() {
            return Err(OrchestratorError::InvalidInput(
                "--matrix selects a matrix in an input directory",
            ));
        }
        if source
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"))
        {
            if args.bin_size_um.is_some() {
                return Err(OrchestratorError::InvalidInput(
                    "the input binary already has a fixed bin size; use --bin-aggregate to coarsen",
                ));
            }
            return Ok(Input::Matrix(Box::new(Dataset::from_kira_bin_with(
                source,
                &LoadConfig {
                    memory_budget_mb: args.memory_budget_mb,
                    ..LoadConfig::default()
                },
            )?)));
        }
        if let Some(slice) = detect_feature_slice(source)? {
            if args.bin_size_um.is_some_and(|size| size != 2) {
                return Err(OrchestratorError::InvalidInput(
                    "feature_slice.h5 uses 2 µm bins; use --bin-aggregate to coarsen",
                ));
            }
            return Ok(Input::FeatureSlice(slice));
        }
        let cfg = config(source.parent(), args.bin_size_um, args.memory_budget_mb)?;
        return Ok(Input::Matrix(Box::new(Dataset::open_h5(source, cfg)?)));
    }
    if !source.is_dir() {
        return Err(OrchestratorError::InvalidInputOwned(format!(
            "input does not exist: {}",
            source.display(),
        )));
    }

    let roots = candidate_directories(source, args.bin_size_um)?;
    let selections = match args.matrix {
        Some(ref selected) => std::slice::from_ref(selected),
        None => &[MatrixSelection::Filtered, MatrixSelection::Raw],
    };
    for root in &roots {
        for selection in selections {
            let name = match selection {
                MatrixSelection::Filtered => "filtered_feature_bc_matrix",
                MatrixSelection::Raw => "raw_feature_bc_matrix",
            };
            let h5 = root.join(format!("{name}.h5"));
            if h5.is_file() {
                let cfg = config(Some(root), args.bin_size_um, args.memory_budget_mb)?;
                return Ok(Input::Matrix(Box::new(Dataset::open_h5(h5, cfg)?)));
            }
            let mex = root.join(name);
            if has_mex(&mex) {
                let cfg = config(Some(root), args.bin_size_um, args.memory_budget_mb)?;
                return Ok(Input::Matrix(Box::new(Dataset::open_10x(mex, cfg)?)));
            }
        }
        if root != source && args.matrix.is_none() && has_mex(root) {
            let cfg = config(Some(root), args.bin_size_um, args.memory_budget_mb)?;
            return Ok(Input::Matrix(Box::new(Dataset::open_10x(root, cfg)?)));
        }
    }
    if args.matrix.is_none()
        && args.bin_size_um.is_none_or(|size| size == 2)
        && let Some(slice) = detect_feature_slice(source)?
    {
        return Ok(Input::FeatureSlice(slice));
    }
    if args.matrix.is_none() && roots.first().is_some_and(|root| root == source) && has_mex(source)
    {
        let cfg = config(Some(source), args.bin_size_um, args.memory_budget_mb)?;
        return Ok(Input::Matrix(Box::new(Dataset::open_10x(source, cfg)?)));
    }
    Err(OrchestratorError::InvalidInputOwned(format!(
        "no matching Space Ranger matrix or feature slice in {}",
        source.display(),
    )))
}

fn has_mex(path: &Path) -> bool {
    ["matrix.mtx", "barcodes.tsv", "features.tsv"]
        .into_iter()
        .all(|name| path.join(name).is_file() || path.join(format!("{name}.gz")).is_file())
}

fn candidate_directories(
    root: &Path,
    requested: Option<u32>,
) -> Result<Vec<PathBuf>, OrchestratorError> {
    if let Some(size) = requested {
        validate_bin_size(size)?;
    }
    let binned = root.join("binned_outputs");
    if !binned.is_dir() {
        return Ok(vec![root.to_owned()]);
    }
    let preference = [8, 16, 2, 32, 64];
    let mut candidates = Vec::new();
    for entry in std::fs::read_dir(&binned)? {
        let path = entry?.path();
        if path.is_dir()
            && let Some(size) = kira_spatial_io::hd_bin_folder_um(&path)
            && requested.is_none_or(|requested| size == requested)
            && kira_spatial_io::hd_bin_level(size).is_some()
        {
            let rank = preference
                .iter()
                .position(|&value| value == size)
                .unwrap_or(preference.len());
            let alias_rank = if path.ends_with(format!("square_{size:03}um")) {
                0
            } else if path.ends_with(format!("bin_{size}um")) {
                1
            } else {
                2
            };
            candidates.push((rank, size, alias_rank, path));
        }
    }
    candidates.sort_unstable();
    Ok(candidates.into_iter().map(|(_, _, _, path)| path).collect())
}

fn config(
    root: Option<&Path>,
    requested: Option<u32>,
    memory_budget_mb: usize,
) -> Result<LoadConfig, OrchestratorError> {
    let inferred = root.and_then(kira_spatial_io::hd_bin_folder_um);
    if let (Some(actual), Some(requested)) = (inferred, requested)
        && actual != requested
    {
        return Err(OrchestratorError::InvalidInputOwned(format!(
            "requested {requested} µm, but the input directory is {actual} µm"
        )));
    }
    let bin_level = inferred.or(requested).map(validate_bin_size).transpose()?;
    Ok(LoadConfig {
        bin_level,
        memory_budget_mb,
        ..LoadConfig::default()
    })
}

fn validate_bin_size(size: u32) -> Result<u8, OrchestratorError> {
    kira_spatial_io::hd_bin_level(size).ok_or_else(|| {
        OrchestratorError::InvalidInputOwned(format!("unsupported Visium HD bin size {size} µm"))
    })
}
