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

    let root = select_directory(source, args.bin_size_um)?;
    let cfg = config(Some(&root), args.bin_size_um, args.memory_budget_mb)?;
    let selections = match args.matrix {
        Some(ref selected) => std::slice::from_ref(selected),
        None => &[MatrixSelection::Filtered, MatrixSelection::Raw],
    };
    for selection in selections {
        let name = match selection {
            MatrixSelection::Filtered => "filtered_feature_bc_matrix",
            MatrixSelection::Raw => "raw_feature_bc_matrix",
        };
        let h5 = root.join(format!("{name}.h5"));
        if h5.is_file() {
            return Ok(Input::Matrix(Box::new(Dataset::open_h5(h5, cfg)?)));
        }
        let mex = root.join(name);
        if mex.is_dir() {
            let dataset_root = if *selection == MatrixSelection::Filtered {
                &root
            } else {
                &mex
            };
            return Ok(Input::Matrix(Box::new(Dataset::open_10x(
                dataset_root,
                cfg,
            )?)));
        }
    }
    if args.matrix.is_none()
        && args.bin_size_um.is_none_or(|size| size == 2)
        && let Some(slice) = detect_feature_slice(source)?
    {
        return Ok(Input::FeatureSlice(slice));
    }
    if args.matrix.is_none()
        && (root.join("matrix.mtx").is_file() || root.join("matrix.mtx.gz").is_file())
    {
        return Ok(Input::Matrix(Box::new(Dataset::open_10x(root, cfg)?)));
    }
    Err(OrchestratorError::InvalidInputOwned(format!(
        "no matching Space Ranger matrix or feature slice in {}",
        root.display(),
    )))
}

fn select_directory(root: &Path, requested: Option<u32>) -> Result<PathBuf, OrchestratorError> {
    let binned = root.join("binned_outputs");
    if !binned.is_dir() {
        return Ok(root.to_owned());
    }
    if let Some(size) = requested {
        validate_bin_size(size)?;
    }
    let preference = [8, 16, 2, 32, 64];
    let sizes = requested
        .as_ref()
        .map_or(preference.as_slice(), std::slice::from_ref);
    for size in sizes {
        for name in [format!("square_{size:03}um"), format!("bin_{size}um")] {
            let path = binned.join(name);
            if path.is_dir() {
                return Ok(path);
            }
        }
    }

    let mut candidates = Vec::new();
    for entry in std::fs::read_dir(&binned)? {
        let path = entry?.path();
        if path.is_dir()
            && let Some(size) = kira_spatial_io::hd_bin_folder_um(&path)
            && requested.is_none_or(|requested| size == requested)
            && kira_spatial_io::hd_bin_level(size).is_some()
        {
            candidates.push((size, path));
        }
    }
    if let Some((_, path)) = candidates.into_iter().min() {
        return Ok(path);
    }
    Err(OrchestratorError::InvalidInputOwned(format!(
        "no matching bin size in {}",
        binned.display(),
    )))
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
