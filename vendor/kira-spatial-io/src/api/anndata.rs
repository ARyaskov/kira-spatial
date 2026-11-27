//! AnnData HDF5 export for observations-by-features spatial matrices.

use std::collections::HashSet;
use std::path::Path;

use hdf5::types::VarLenUnicode;
use hdf5::{Dataset as H5Dataset, File, Group, H5Type, Location};

use crate::{CoordSystem, Dataset, Indptr, SpatialIoError};

/// Write an H5AD file containing the source CSR, observation and feature
/// metadata, tissue membership, and full-resolution spatial coordinates.
pub fn write_h5ad(path: impl AsRef<Path>, dataset: &Dataset) -> Result<(), SpatialIoError> {
    let matrix = dataset.expression_csr();
    let domain = dataset.spatial_domain();
    let features = &dataset.features().rows;
    let observed = dataset.observation_barcodes().ok_or_else(|| {
        SpatialIoError::UnsupportedFormat(
            "H5AD export requires original observation barcodes".to_owned(),
        )
    })?;
    if matrix.n_bins as usize != observed.len()
        || observed.len() != domain.len()
        || matrix.n_genes as usize != features.len()
        || matrix.n_genes > i32::MAX as u32
        || matrix.indptr.len() != observed.len() + 1
        || matrix.indptr.first() != Some(0)
        || matrix.indptr.last() != Some(matrix.data.len() as u64)
        || matrix.data.len() != matrix.indices.len()
        || matrix.indices.iter().any(|&i| i >= matrix.n_genes)
        || matrix.data.iter().any(|v| !v.is_finite())
    {
        return Err(SpatialIoError::InvalidCsr(
            "invalid matrix for H5AD export".to_owned(),
        ));
    }
    let mut totals = Vec::with_capacity(observed.len());
    for row in 0..observed.len() {
        let start = matrix.indptr.get(row);
        let end = matrix.indptr.get(row + 1);
        if start > end || end > matrix.data.len() as u64 {
            return Err(SpatialIoError::InvalidCsr(
                "invalid row offsets for H5AD".to_owned(),
            ));
        }
        totals.push(
            matrix.data[start as usize..end as usize]
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>(),
        );
    }
    let path = path.as_ref();
    write_h5ad_contents(path, dataset, observed, &totals)
        .map_err(|error| SpatialIoError::UnsupportedFormat(format!("{}: {error}", path.display())))
}

fn write_h5ad_contents(
    path: &Path,
    dataset: &Dataset,
    barcodes: &[String],
    totals: &[f64],
) -> hdf5::Result<()> {
    let file = File::create_excl(path)?;
    encoding(&file, "anndata", "0.1.0")?;
    let matrix = dataset.expression_csr();
    let domain = dataset.spatial_domain();

    let x = file.create_group("X")?;
    encoding(&x, "csr_matrix", "0.1.0")?;
    x.new_attr_builder()
        .with_data(&[i64::from(matrix.n_bins), i64::from(matrix.n_genes)])
        .create("shape")?;
    array(&x, "data", &matrix.data)?;
    x.new_dataset::<i32>()
        .shape(matrix.indices.len())
        .create("indices")?
        .write_raw(&matrix.indices)?;
    let ptr = x
        .new_dataset::<i64>()
        .shape(matrix.indptr.len())
        .create("indptr")?;
    match &matrix.indptr {
        Indptr::U32(values) => ptr.write_raw(values)?,
        Indptr::U64(values) => ptr.write_raw(values)?,
    }

    let obs = file.create_group("obs")?;
    let mut obs_columns = vec!["in_tissue", "total_counts"];
    if domain.grid_row.is_some() {
        obs_columns.push("array_row");
    }
    if domain.grid_col.is_some() {
        obs_columns.push("array_col");
    }
    dataframe(&obs, &obs_columns)?;
    strings(&obs, "_index", barcodes.iter().map(String::as_str))?;
    let mask: Vec<_> = domain.tissue_mask.iter().map(|bit| *bit).collect();
    array(&obs, "in_tissue", &mask)?;
    array(&obs, "total_counts", totals)?;
    if let Some(rows) = &domain.grid_row {
        array(&obs, "array_row", rows)?;
    }
    if let Some(cols) = &domain.grid_col {
        array(&obs, "array_col", cols)?;
    }

    let var = file.create_group("var")?;
    let features = &dataset.features().rows;
    dataframe(&var, &["feature_id", "gene_symbol", "feature_type"])?;
    let mut keys = HashSet::with_capacity(features.len());
    let use_ids = features
        .iter()
        .all(|f| !f.feature_id.is_empty() && keys.insert(&f.feature_id));
    if use_ids {
        strings(
            &var,
            "_index",
            features.iter().map(|f| f.feature_id.as_str()),
        )?;
    } else {
        let indices: Vec<_> = features.iter().map(|f| f.gene_id.to_string()).collect();
        strings(&var, "_index", indices.iter().map(String::as_str))?;
    }
    strings(
        &var,
        "feature_id",
        features.iter().map(|f| f.feature_id.as_str()),
    )?;
    strings(
        &var,
        "gene_symbol",
        features.iter().map(|f| f.gene_name.as_str()),
    )?;
    strings(
        &var,
        "feature_type",
        features.iter().map(|f| f.feature_type.as_str()),
    )?;

    let obsm = file.create_group("obsm")?;
    encoding(&obsm, "dict", "0.1.0")?;
    let coords: Vec<f32> = domain
        .x
        .iter()
        .zip(&domain.y)
        .flat_map(|(&x, &y)| [x, y])
        .collect();
    let xy = obsm
        .new_dataset::<f32>()
        .shape([domain.len(), 2])
        .create("spatial")?;
    xy.write_raw(&coords)?;
    encoding(&xy, "array", "0.2.0")?;

    let uns = file.create_group("uns")?;
    encoding(&uns, "dict", "0.1.0")?;
    let coordinate_system = match domain.coord_system {
        CoordSystem::Grid => "lattice",
        CoordSystem::Pixel => "full-resolution-pixel",
        CoordSystem::Micron => "micrometer",
    };
    let coord = uns
        .new_dataset::<VarLenUnicode>()
        .shape(())
        .create("kira_coordinate_system")?;
    coord.write_scalar(&unicode(coordinate_system)?)?;
    encoding(&coord, "string", "0.2.0")?;
    let level = uns.new_dataset::<u8>().shape(()).create("kira_bin_level")?;
    level.write_scalar(&domain.bin_level)?;
    encoding(&level, "numeric-scalar", "0.2.0")?;
    file.flush()?;
    Ok(())
}

fn unicode(value: &str) -> hdf5::Result<VarLenUnicode> {
    value
        .parse()
        .map_err(|error: hdf5::types::StringError| hdf5::Error::Internal(error.to_string()))
}

fn string_attr(target: &Location, name: &str, value: &str) -> hdf5::Result<()> {
    target
        .new_attr::<VarLenUnicode>()
        .shape(())
        .create(name)?
        .write_scalar(&unicode(value)?)
}

fn encoding(target: &Location, name: &str, version: &str) -> hdf5::Result<()> {
    string_attr(target, "encoding-type", name)?;
    string_attr(target, "encoding-version", version)
}

fn dataframe(group: &Group, columns: &[&str]) -> hdf5::Result<()> {
    encoding(group, "dataframe", "0.2.0")?;
    string_attr(group, "_index", "_index")?;
    let columns = columns
        .iter()
        .map(|name| unicode(name))
        .collect::<Result<Vec<_>, _>>()?;
    group
        .new_attr_builder()
        .with_data(&columns)
        .create("column-order")?;
    Ok(())
}

fn strings<'a>(
    group: &Group,
    name: &str,
    values: impl Iterator<Item = &'a str>,
) -> hdf5::Result<()> {
    let values = values.map(unicode).collect::<Result<Vec<_>, _>>()?;
    let array = group
        .new_dataset_builder()
        .with_data(&values)
        .create(name)?;
    encoding(&array, "string-array", "0.2.0")
}

fn array<T: H5Type>(group: &Group, name: &str, values: &[T]) -> hdf5::Result<H5Dataset> {
    let array = group.new_dataset_builder().with_data(values).create(name)?;
    encoding(&array, "array", "0.2.0")?;
    Ok(array)
}
