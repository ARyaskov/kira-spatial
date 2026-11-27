//! Targeted reads of Visium HD feature slices without materializing the count matrix.

use std::path::Path;

use hdf5::types::TypeDescriptor;
use hdf5::{File, Group};

use crate::input::h5::strings::read_string_dataset_any;
use crate::{CoordSystem, LoadConfig, SpatialDomain, SpatialIoError};

/// Targeted feature-slice load for a single gene from Visium HD `feature_slice.h5`.
#[derive(Debug)]
pub struct FeatureSliceGene {
    /// Canonical spatial domain sorted by grid row/col.
    pub spatial_domain: SpatialDomain,
    /// Sparse gene values scattered into `spatial_domain` order.
    pub values: Vec<f32>,
}

/// Raw feature counts and optional library sizes in a shared observation order.
#[derive(Debug)]
pub struct FeatureSlices {
    /// Canonical tissue or legacy mapping domain.
    pub domain: SpatialDomain,
    /// One observation-aligned vector for each requested feature, in request order.
    pub values: Vec<Vec<f32>>,
    /// Observation-aligned total UMIs from `/umis/total`, when requested.
    pub library_sizes: Option<Vec<f32>>,
}

/// Load a single feature from an official slice or a compatible legacy mapping.
pub fn load_feature_slice_gene(
    path: impl AsRef<Path>,
    gene_name: &str,
    config: LoadConfig,
) -> Result<FeatureSliceGene, SpatialIoError> {
    let mut loaded = load_feature_slices(path, &[gene_name.to_owned()], false, config)?;
    Ok(FeatureSliceGene {
        spatial_domain: loaded.domain,
        values: loaded.values.remove(0),
    })
}

/// Project requested identifiers and optional total UMIs onto the same domain.
pub fn load_feature_slices(
    path: impl AsRef<Path>,
    genes: &[String],
    require_library_sizes: bool,
    config: LoadConfig,
) -> Result<FeatureSlices, SpatialIoError> {
    let path = path.as_ref();
    let file = File::open(path).map_err(h5_error)?;
    let features = file.group("features").map_err(h5_error)?;
    let names = read_string_dataset_any(
        &features.dataset("name").map_err(h5_error)?,
        "/features/name",
    )?;
    let read_optional = |column: &str| {
        if !features.link_exists(column) {
            return Ok(None);
        }
        let dataset = features.dataset(column).map_err(h5_error)?;
        let values = read_string_dataset_any(&dataset, &dataset.name())?;
        if values.len() != names.len() {
            return Err(SpatialIoError::UnsupportedFormat(format!(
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
    let budget = config.memory_budget_mb.saturating_mul(1024 * 1024);
    let slices = file.group("feature_slices").map_err(h5_error)?;
    let (domain, strict_mapping) = if file.link_exists("masks")
        && file
            .group("masks")
            .map_err(h5_error)?
            .link_exists("filtered")
    {
        (
            read_tissue_mask(&file.group("masks/filtered").map_err(h5_error)?, budget)?,
            false,
        )
    } else {
        (
            domain_from_legacy_mapping(path, &config)?,
            config.validate_strict,
        )
    };
    let retained = retained_bytes(
        domain.len(),
        selected.len() + usize::from(require_library_sizes),
    );
    let chunk = chunk_rows(budget, retained)?;
    let coord_to_bin = index_domain(&domain)?;

    let values = selected
        .into_iter()
        .map(|index| {
            let key = index.to_string();
            if slices.link_exists(&key) {
                read_projected(
                    &slices.group(&key).map_err(h5_error)?,
                    &coord_to_bin,
                    strict_mapping,
                    chunk,
                )
            } else {
                // Space Ranger omits slices for known features with no UMIs.
                Ok(vec![0.0; domain.len()])
            }
        })
        .collect::<Result<Vec<_>, SpatialIoError>>()?;
    let library_sizes = if require_library_sizes {
        let group = file.group("umis/total").map_err(|_| {
            invalid_input("feature slice normalization or count QC requires /umis/total")
        })?;
        Some(read_projected(
            &group,
            &coord_to_bin,
            strict_mapping,
            chunk,
        )?)
    } else {
        None
    };
    Ok(FeatureSlices {
        domain,
        values,
        library_sizes,
    })
}

type CoordinateIndex = Vec<((u32, u32), usize)>;

fn read_tissue_mask(group: &Group, budget: usize) -> Result<SpatialDomain, SpatialIoError> {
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
        .map_err(|_| invalid_input("too many tissue bins for the domain"))?;
    if n == 0 {
        return Err(invalid_input("feature slice tissue mask is empty"));
    }
    let (rows, cols): (Vec<_>, Vec<_>) = coordinates.iter().copied().unzip();
    SpatialDomain::new(
        cols.iter().map(|&col| col as f32).collect(),
        rows.iter().map(|&row| row as f32).collect(),
        Some(rows),
        Some(cols),
        (0..n).collect(),
        std::iter::repeat_n(true, n as usize).collect(),
        CoordSystem::Grid,
        1,
    )
}

fn index_domain(domain: &SpatialDomain) -> Result<CoordinateIndex, SpatialIoError> {
    let (Some(rows), Some(cols)) = (&domain.grid_row, &domain.grid_col) else {
        return Err(invalid_input(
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
        return Err(invalid_input(
            "feature slice domain has duplicate grid coordinates",
        ));
    }
    Ok(index)
}

fn read_projected(
    group: &Group,
    index: &CoordinateIndex,
    strict_mapping: bool,
    chunk: usize,
) -> Result<Vec<f32>, SpatialIoError> {
    let triplets = TripletReader::new(group)?;
    let mut out = vec![0.0_f32; index.len()];
    triplets.for_each(chunk, |row, col, count| {
        if let Ok(position) = index.binary_search_by_key(&(row, col), |&(coordinate, _)| coordinate)
        {
            out[index[position].1] += count as f32;
        } else if strict_mapping {
            return Err(SpatialIoError::DimensionMismatch(format!(
                "feature slice coordinate ({row}, {col}) is missing from the companion mapping"
            )));
        }
        Ok(())
    })?;
    Ok(out)
}

fn retained_bytes(observations: usize, fields: usize) -> usize {
    // Allow room for the domain, coordinate lookup and temporary mask construction.
    observations
        .saturating_mul(64_usize.saturating_add(fields.saturating_mul(4)))
        .saturating_add(fields.saturating_mul(std::mem::size_of::<Vec<f32>>()))
}

fn chunk_rows(budget: usize, retained: usize) -> Result<usize, SpatialIoError> {
    // Three u32 slices plus conversion scratch (a source slice can be u64/i64).
    let available = budget.saturating_sub(retained);
    let chunk = (available / 32).min(65_536);
    if chunk == 0 {
        return Err(SpatialIoError::MemoryLimitExceeded(format!(
            "feature slice requires at least {} bytes; configured budget is {budget} bytes",
            retained.saturating_add(32)
        )));
    }
    Ok(chunk)
}

struct TripletReader {
    datasets: [hdf5::Dataset; 3],
    len: usize,
}

impl TripletReader {
    fn new(group: &Group) -> Result<Self, SpatialIoError> {
        let datasets = [
            group.dataset("row").map_err(h5_error)?,
            group.dataset("col").map_err(h5_error)?,
            group.dataset("data").map_err(h5_error)?,
        ];
        let len = datasets[0].size();
        if datasets
            .iter()
            .any(|dataset| dataset.ndim() != 1 || dataset.size() != len)
        {
            return Err(SpatialIoError::UnsupportedFormat(format!(
                "expected aligned one-dimensional row, col and data arrays in {}",
                group.name(),
            )));
        }
        Ok(Self { datasets, len })
    }

    fn for_each(
        &self,
        chunk: usize,
        mut visit: impl FnMut(u32, u32, u32) -> Result<(), SpatialIoError>,
    ) -> Result<(), SpatialIoError> {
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

fn read_unsigned(
    dataset: &hdf5::Dataset,
    range: std::ops::Range<usize>,
) -> Result<Vec<u32>, SpatialIoError> {
    let invalid = || {
        SpatialIoError::UnsupportedFormat(format!(
            "expected unsigned 32-bit values at {}",
            dataset.name(),
        ))
    };
    match dataset
        .dtype()
        .and_then(|dtype| dtype.to_descriptor())
        .map_err(h5_error)?
    {
        TypeDescriptor::Unsigned(hdf5::types::IntSize::U8) => dataset
            .read_slice_1d::<u64, _>(range)
            .map_err(h5_error)?
            .into_iter()
            .map(|v| u32::try_from(v).map_err(|_| invalid()))
            .collect(),
        TypeDescriptor::Unsigned(_) => Ok(dataset
            .read_slice_1d::<u32, _>(range)
            .map_err(h5_error)?
            .into_raw_vec_and_offset()
            .0),
        TypeDescriptor::Integer(_) => dataset
            .read_slice_1d::<i64, _>(range)
            .map_err(h5_error)?
            .into_iter()
            .map(|v| u32::try_from(v).map_err(|_| invalid()))
            .collect(),
        TypeDescriptor::Boolean => Ok(dataset
            .read_slice_1d::<bool, _>(range)
            .map_err(h5_error)?
            .into_iter()
            .map(u32::from)
            .collect()),
        _ => Err(invalid()),
    }
}

fn invalid_input(message: &str) -> SpatialIoError {
    SpatialIoError::UnsupportedFormat(message.to_owned())
}

fn h5_error(error: hdf5::Error) -> SpatialIoError {
    SpatialIoError::UnsupportedFormat(error.to_string())
}

#[cfg(feature = "parquet")]
fn domain_from_legacy_mapping(
    path: &Path,
    config: &LoadConfig,
) -> Result<SpatialDomain, SpatialIoError> {
    use crate::determinism::sort::sort_bins;
    use crate::input::h5::discover::{SpatialInput, discover_h5_paths};
    use crate::input::parquet::barcode_mapping::load_barcode_mapping_parquet;
    use crate::input::parquet::spatial_mapping::load_spatial_domain_from_mapping_table;

    let paths = discover_h5_paths(path)?;
    let SpatialInput::Parquet(path) = paths.spatial_input else {
        return Err(invalid_input(
            "feature slice requires /masks/filtered or barcode_mappings.parquet",
        ));
    };
    let (table, _) = load_barcode_mapping_parquet(&path, config)?;
    let mut domain = load_spatial_domain_from_mapping_table(&table, config)?;
    sort_bins(&mut domain)?;
    Ok(domain)
}

#[cfg(not(feature = "parquet"))]
fn domain_from_legacy_mapping(_: &Path, _: &LoadConfig) -> Result<SpatialDomain, SpatialIoError> {
    Err(invalid_input(
        "feature slice requires /masks/filtered or the parquet feature for a companion mapping",
    ))
}

#[derive(Clone, Copy)]
struct FeatureKey<'a> {
    id: &'a str,
    name: &'a str,
    feature_type: &'a str,
}

fn resolve_feature<'a>(
    query: &str,
    features: impl Iterator<Item = FeatureKey<'a>> + Clone,
) -> Result<usize, SpatialIoError> {
    let by_id = matching_feature(query, features.clone(), |feature| feature.id == query)?;
    if let Some(index) = by_id {
        return Ok(index);
    }
    if let Some((feature_type, id)) = query.split_once(':')
        && let Some(index) = matching_feature(query, features.clone(), |feature| {
            feature.feature_type == feature_type && feature.id == id
        })?
    {
        return Ok(index);
    }
    matching_feature(query, features, |feature| feature.name == query)?
        .ok_or_else(|| SpatialIoError::UnsupportedFormat(format!("feature not found: {query}")))
}

fn matching_feature<'a>(
    query: &str,
    features: impl Iterator<Item = FeatureKey<'a>>,
    matches: impl Fn(FeatureKey<'a>) -> bool,
) -> Result<Option<usize>, SpatialIoError> {
    let mut found = features
        .enumerate()
        .filter(|&(_, feature)| matches(feature));
    let Some((index, first)) = found.next() else {
        return Ok(None);
    };
    let Some((_, second)) = found.next() else {
        return Ok(Some(index));
    };
    let candidates = [first, second]
        .into_iter()
        .chain(found.map(|(_, feature)| feature))
        .map(|key| format!("{}:{}", key.feature_type, key.id))
        .collect::<Vec<_>>()
        .join(", ");
    Err(SpatialIoError::UnsupportedFormat(format!(
        "ambiguous feature {query:?}; select a unique feature ID or type:ID ({candidates})"
    )))
}
