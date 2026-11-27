use std::path::{Path, PathBuf};

use hdf5::File;
#[cfg(kira_spatial_local_crates)]
pub(crate) use kira_spatial_io::FeatureSlices as LoadedSlices;
use kira_spatial_io::LoadConfig;
#[cfg(not(kira_spatial_local_crates))]
use kira_spatial_io::SpatialDomain;
#[cfg(not(kira_spatial_local_crates))]
use {hdf5::Group, hdf5::types::TypeDescriptor, kira_spatial_io::CoordSystem};

use crate::error::OrchestratorError;
#[cfg(not(kira_spatial_local_crates))]
use crate::feature_key::{FeatureKey, resolve_feature};

#[cfg(not(kira_spatial_local_crates))]
pub(crate) struct LoadedSlices {
    pub(crate) domain: SpatialDomain,
    pub(crate) values: Vec<Vec<f32>>,
    pub(crate) library_sizes: Option<Vec<f32>>,
}

pub(crate) struct FeatureSliceInput {
    pub(crate) path: PathBuf,
    #[cfg(not(kira_spatial_local_crates))]
    file: File,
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
        .then_some(FeatureSliceInput {
            path: candidate,
            #[cfg(not(kira_spatial_local_crates))]
            file,
        }))
}

#[cfg(kira_spatial_local_crates)]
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

#[cfg(not(kira_spatial_local_crates))]
pub(crate) fn load_slices(
    input: &FeatureSliceInput,
    genes: &[String],
    require_library_sizes: bool,
    memory_budget_mb: usize,
) -> Result<LoadedSlices, OrchestratorError> {
    let budget = memory_budget_mb.saturating_mul(1024 * 1024);
    let file = &input.file;
    let features = file.group("features")?;
    let names = read_string_dataset_any(&features.dataset("name")?)?;
    let read_optional = |column: &str| {
        if !features.link_exists(column) {
            return Ok(None);
        }
        let values = read_string_dataset_any(&features.dataset(column)?)?;
        if values.len() != names.len() {
            return Err(OrchestratorError::InvalidInputOwned(format!(
                "feature name and {column} columns have different lengths",
            )));
        }
        Ok(Some(values))
    };
    let ids = read_optional("id")?;
    let types = read_optional("feature_type")?;
    let keys = names.iter().enumerate().map(|(index, name)| FeatureKey {
        id: ids.as_ref().map_or("", |items| items[index].as_str()),
        name,
        feature_type: types.as_ref().map_or("", |items| items[index].as_str()),
    });
    let selected = genes
        .iter()
        .map(|query| resolve_feature(query, keys.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let slices = file.group("feature_slices")?;
    let (domain, coord_to_bin) =
        if file.link_exists("masks") && file.group("masks")?.link_exists("filtered") {
            read_tissue_mask(&file.group("masks/filtered")?, budget)?
        } else {
            // Older inputs may carry their spatial domain in a companion mapping.
            let entry = names
                .iter()
                .enumerate()
                .find(|(i, name)| {
                    slices.link_exists(&i.to_string())
                        && names.iter().position(|n| n == *name) == Some(*i)
                })
                .ok_or(OrchestratorError::InvalidInput(
                    "feature slice requires /masks/filtered or a usable companion mapping",
                ))?;
            let legacy_entries = TripletReader::new(&slices.group(&entry.0.to_string())?)?.len;
            let remaining = budget.saturating_sub(legacy_entries.saturating_mul(32));
            let legacy_budget_mb = remaining / (1024 * 1024);
            if legacy_budget_mb == 0 {
                return Err(OrchestratorError::InvalidInput(
                    "configured memory budget is too small for the legacy companion mapping",
                ));
            }
            let loaded = kira_spatial_io::load_feature_slice_gene(
                &input.path,
                entry.1,
                LoadConfig {
                    memory_budget_mb: legacy_budget_mb,
                    ..LoadConfig::default()
                },
            )?;
            let domain = loaded.spatial_domain;
            let coord_to_bin = index_domain(&domain)?;
            (domain, coord_to_bin)
        };

    let chunk = chunk_rows(
        budget,
        retained_bytes(
            domain.len(),
            selected.len() + usize::from(require_library_sizes),
        ),
    )?;
    let values = selected
        .into_iter()
        .map(|index| {
            let key = index.to_string();
            if slices.link_exists(&key) {
                read_projected(&slices.group(&key)?, &coord_to_bin, chunk)
            } else {
                // Space Ranger omits slices for known features with no UMIs.
                Ok(vec![0.0; domain.len()])
            }
        })
        .collect::<Result<Vec<_>, OrchestratorError>>()?;
    let library_sizes = if require_library_sizes {
        let group = file.group("umis/total").map_err(|_| {
        OrchestratorError::InvalidInput(
            "feature slice normalization or count QC requires /umis/total; use --normalize log1p without count QC when unavailable",
        )
    })?;
        Some(read_projected(&group, &coord_to_bin, chunk)?)
    } else {
        None
    };
    Ok(LoadedSlices {
        domain,
        values,
        library_sizes,
    })
}

#[cfg(not(kira_spatial_local_crates))]
type CoordinateIndex = Vec<((u32, u32), usize)>;

#[cfg(not(kira_spatial_local_crates))]
fn read_tissue_mask(
    group: &Group,
    budget: usize,
) -> Result<(SpatialDomain, CoordinateIndex), OrchestratorError> {
    let triplets = TripletReader::new(group)?;
    let chunk = chunk_rows(budget, retained_bytes(triplets.len, 0))?;
    let mut coordinates = Vec::new();
    triplets.for_each(chunk, |row, col, value| {
        if value != 0 {
            coordinates.push((row, col));
        }
        Ok(())
    })?;
    coordinates.sort_unstable();
    coordinates.dedup();
    let n = u32::try_from(coordinates.len())
        .map_err(|_| OrchestratorError::InvalidInput("too many tissue bins for the domain"))?;
    if n == 0 {
        return Err(OrchestratorError::InvalidInput(
            "feature slice tissue mask is empty",
        ));
    }
    let (rows, cols): (Vec<_>, Vec<_>) = coordinates.iter().copied().unzip();
    let domain = SpatialDomain::new(
        cols.iter().map(|&col| col as f32).collect(),
        rows.iter().map(|&row| row as f32).collect(),
        Some(rows),
        Some(cols),
        (0..n).collect(),
        std::iter::repeat_n(true, n as usize).collect(),
        CoordSystem::Grid,
        1,
    )?;
    let index = coordinates
        .into_iter()
        .enumerate()
        .map(|(i, coordinate)| (coordinate, i))
        .collect();
    Ok((domain, index))
}

#[cfg(not(kira_spatial_local_crates))]
fn index_domain(domain: &SpatialDomain) -> Result<CoordinateIndex, OrchestratorError> {
    let (Some(rows), Some(cols)) = (&domain.grid_row, &domain.grid_col) else {
        return Err(OrchestratorError::InvalidInput(
            "feature slice domain has no grid coordinates",
        ));
    };
    let mut index: Vec<_> = rows
        .iter()
        .copied()
        .zip(cols.iter().copied())
        .enumerate()
        .map(|(i, coordinate)| (coordinate, i))
        .collect();
    index.sort_unstable_by_key(|&(coordinate, _)| coordinate);
    if index.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(OrchestratorError::InvalidInput(
            "feature slice domain has duplicate grid coordinates",
        ));
    }
    Ok(index)
}

#[cfg(not(kira_spatial_local_crates))]
fn read_projected(
    group: &Group,
    index: &CoordinateIndex,
    chunk: usize,
) -> Result<Vec<f32>, OrchestratorError> {
    let triplets = TripletReader::new(group)?;
    let mut out = vec![0.0_f32; index.len()];
    triplets.for_each(chunk, |row, col, count| {
        if let Ok(position) = index.binary_search_by_key(&(row, col), |&(coordinate, _)| coordinate)
        {
            out[index[position].1] += count as f32;
        }
        Ok(())
    })?;
    Ok(out)
}

#[cfg(not(kira_spatial_local_crates))]
fn retained_bytes(observations: usize, fields: usize) -> usize {
    // Allow room for the domain, coordinate lookup and temporary mask construction.
    observations
        .saturating_mul(64_usize.saturating_add(fields.saturating_mul(4)))
        .saturating_add(fields.saturating_mul(std::mem::size_of::<Vec<f32>>()))
}

#[cfg(not(kira_spatial_local_crates))]
fn chunk_rows(budget: usize, retained: usize) -> Result<usize, OrchestratorError> {
    // Three u32 slices plus conversion scratch (a source slice can be u64/i64).
    let available = budget.saturating_sub(retained);
    let chunk = (available / 32).min(65_536);
    if chunk == 0 {
        return Err(OrchestratorError::InvalidInputOwned(format!(
            "feature slice requires at least {} bytes; configured budget is {budget} bytes",
            retained.saturating_add(32)
        )));
    }
    Ok(chunk)
}

#[cfg(not(kira_spatial_local_crates))]
struct TripletReader {
    datasets: [hdf5::Dataset; 3],
    len: usize,
}

#[cfg(not(kira_spatial_local_crates))]
impl TripletReader {
    fn new(group: &Group) -> Result<Self, OrchestratorError> {
        let datasets = [
            group.dataset("row")?,
            group.dataset("col")?,
            group.dataset("data")?,
        ];
        let len = datasets[0].size();
        if datasets
            .iter()
            .any(|dataset| dataset.ndim() != 1 || dataset.size() != len)
        {
            return Err(OrchestratorError::InvalidInputOwned(format!(
                "expected aligned one-dimensional row, col and data arrays in {}",
                group.name(),
            )));
        }
        Ok(Self { datasets, len })
    }

    fn for_each(
        &self,
        chunk: usize,
        mut visit: impl FnMut(u32, u32, u32) -> Result<(), OrchestratorError>,
    ) -> Result<(), OrchestratorError> {
        for start in (0..self.len).step_by(chunk) {
            let end = self.len.min(start.saturating_add(chunk));
            let rows = read_unsigned(&self.datasets[0], start..end)?;
            let cols = read_unsigned(&self.datasets[1], start..end)?;
            let data = read_unsigned(&self.datasets[2], start..end)?;
            for ((row, col), value) in rows.into_iter().zip(cols).zip(data) {
                visit(row, col, value)?;
            }
        }
        Ok(())
    }
}

#[cfg(not(kira_spatial_local_crates))]
fn read_unsigned(
    dataset: &hdf5::Dataset,
    range: std::ops::Range<usize>,
) -> Result<Vec<u32>, OrchestratorError> {
    let invalid = || {
        OrchestratorError::InvalidInputOwned(format!(
            "expected unsigned 32-bit values at {}",
            dataset.name(),
        ))
    };
    match dataset.dtype().and_then(|dtype| dtype.to_descriptor())? {
        TypeDescriptor::Unsigned(hdf5::types::IntSize::U8) => dataset
            .read_slice_1d::<u64, _>(range)?
            .into_iter()
            .map(|v| u32::try_from(v).map_err(|_| invalid()))
            .collect(),
        TypeDescriptor::Unsigned(_) => Ok(dataset
            .read_slice_1d::<u32, _>(range)?
            .into_raw_vec_and_offset()
            .0),
        TypeDescriptor::Integer(_) => dataset
            .read_slice_1d::<i64, _>(range)?
            .into_iter()
            .map(|v| u32::try_from(v).map_err(|_| invalid()))
            .collect(),
        TypeDescriptor::Boolean => Ok(dataset
            .read_slice_1d::<bool, _>(range)?
            .into_iter()
            .map(u32::from)
            .collect()),
        _ => Err(invalid()),
    }
}

#[cfg(not(kira_spatial_local_crates))]
fn read_string_dataset_any(ds: &hdf5::Dataset) -> Result<Vec<String>, OrchestratorError> {
    Ok(decode_strings(ds)?)
}

#[cfg(not(kira_spatial_local_crates))]
fn decode_strings(ds: &hdf5::Dataset) -> hdf5::Result<Vec<String>> {
    use hdf5::types::{
        FixedAscii, FixedUnicode, IntSize, TypeDescriptor, VarLenAscii, VarLenUnicode,
    };
    let descriptor = ds.dtype()?.to_descriptor()?;
    match descriptor {
        TypeDescriptor::VarLenAscii => {
            return Ok(ds
                .read_raw::<VarLenAscii>()?
                .into_iter()
                .map(|v| v.to_string())
                .collect());
        }
        TypeDescriptor::VarLenUnicode => {
            return Ok(ds
                .read_raw::<VarLenUnicode>()?
                .into_iter()
                .map(|v| v.to_string())
                .collect());
        }
        _ => (),
    }
    macro_rules! read_width {
        ($capacity:expr) => {
            match &descriptor {
                TypeDescriptor::FixedAscii(width) if *width <= $capacity => {
                    return Ok(ds
                        .read_raw::<FixedAscii<$capacity>>()?
                        .into_iter()
                        .map(|value| value.to_string())
                        .collect());
                }
                TypeDescriptor::FixedUnicode(width) if *width <= $capacity => {
                    return Ok(ds
                        .read_raw::<FixedUnicode<$capacity>>()?
                        .into_iter()
                        .map(|value| value.to_string())
                        .collect());
                }
                TypeDescriptor::FixedArray(inner, width)
                    if *width == $capacity && **inner == TypeDescriptor::Unsigned(IntSize::U1) =>
                {
                    return Ok(ds
                        .read_raw::<[u8; $capacity]>()?
                        .iter()
                        .map(|bytes| {
                            let end = bytes
                                .iter()
                                .position(|&byte| byte == 0)
                                .unwrap_or(bytes.len());
                            String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
                        })
                        .collect());
                }
                _ => (),
            }
        };
    }
    read_width!(16);
    read_width!(24);
    read_width!(32);
    read_width!(48);
    read_width!(64);
    read_width!(96);
    read_width!(128);
    read_width!(192);
    read_width!(256);
    read_width!(384);
    read_width!(512);
    read_width!(768);
    read_width!(1024);
    read_width!(1536);
    read_width!(2048);
    Err(hdf5::Error::Internal(format!(
        "unsupported string type {descriptor}"
    )))
}
