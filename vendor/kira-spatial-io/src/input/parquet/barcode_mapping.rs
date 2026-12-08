use std::cmp::Ordering;
use std::fs::File;
use std::path::Path;

use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, LargeBinaryArray, LargeStringArray,
    PrimitiveArray, StringArray, StringViewArray,
    types::{
        ArrowPrimitiveType, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type,
        UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    },
};
use arrow_schema::DataType;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::config::LoadConfig;
use crate::determinism::float::ensure_f32_finite_nonneg;
use crate::error::SpatialIoError;
use crate::input::tenx::mtx::ensure_budget;
use crate::model::mapping::{BarcodeMappingRow, BarcodeMappingTable};

const MAPPING_ROW_ESTIMATE_BYTES: u64 = 160;

#[derive(Clone, Debug)]
pub(crate) struct MappingSummary {
    pub row_count: u64,
    pub has_cell_id: bool,
    pub has_grid: bool,
    pub has_xy: bool,
    pub mapping_has_duplicates: bool,
}

pub(crate) fn load_barcode_mapping_parquet(
    path: &Path,
    cfg: &LoadConfig,
) -> Result<(BarcodeMappingTable, MappingSummary), SpatialIoError> {
    let file = File::open(path)?;
    let parse_error =
        |error| SpatialIoError::UnsupportedFormat(format!("{}: {error}", path.display()));
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(parse_error)?;
    let columns = builder
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect::<Vec<_>>();
    let selected = discover_columns(&columns)?;

    let mut rows = Vec::new();
    let reader = builder.build().map_err(parse_error)?;

    for batch in reader {
        let batch = batch.map_err(|error| {
            SpatialIoError::UnsupportedFormat(format!("{}: {error}", path.display()))
        })?;

        for row_idx in 0..batch.num_rows() {
            let barcode =
                read_required_string(batch.columns()[selected.barcode].as_ref(), row_idx)?;
            let string_at = |column: Option<usize>| {
                column
                    .map(|index| read_optional_string(batch.columns()[index].as_ref(), row_idx))
                    .transpose()
                    .map(Option::flatten)
            };
            let flag_at = |column: Option<usize>, name| {
                column
                    .map(|index| read_optional_flag(batch.columns()[index].as_ref(), row_idx, name))
                    .transpose()
                    .map(Option::flatten)
            };
            let (cell_id, cell_label) = match selected.cell_id {
                Some(i) => read_cell_identifier(batch.columns()[i].as_ref(), row_idx)?,
                None => (None, None),
            };
            let mut x = selected
                .x
                .map(|i| read_optional_f32(batch.columns()[i].as_ref(), row_idx, "x"))
                .transpose()?
                .flatten();
            let mut y = selected
                .y
                .map(|i| read_optional_f32(batch.columns()[i].as_ref(), row_idx, "y"))
                .transpose()?
                .flatten();

            let mut grid_row = selected
                .grid_row
                .map(|i| read_optional_u32(batch.columns()[i].as_ref(), row_idx, "grid_row"))
                .transpose()?
                .flatten();
            let mut grid_col = selected
                .grid_col
                .map(|i| read_optional_u32(batch.columns()[i].as_ref(), row_idx, "grid_col"))
                .transpose()?
                .flatten();

            if (grid_row.is_none() || grid_col.is_none())
                && let Some((r, c)) = parse_square_barcode_coords(&barcode)
            {
                if grid_row.is_none() {
                    grid_row = Some(r);
                }
                if grid_col.is_none() {
                    grid_col = Some(c);
                }
                if x.is_none() {
                    x = Some(c as f32);
                }
                if y.is_none() {
                    y = Some(r as f32);
                }
            }

            rows.push(BarcodeMappingRow {
                barcode,
                cell_id,
                cell_label,
                square_008um: string_at(selected.square_008um)?,
                square_016um: string_at(selected.square_016um)?,
                in_nucleus: flag_at(selected.in_nucleus, "in_nucleus")?,
                in_cell: flag_at(selected.in_cell, "in_cell")?,
                grid_row,
                grid_col,
                x,
                y,
            });
        }

        let estimated = (rows.len() as u64)
            .checked_mul(MAPPING_ROW_ESTIMATE_BYTES)
            .ok_or_else(|| {
                SpatialIoError::MemoryLimitExceeded("parquet mapping size overflow".to_string())
            })?;
        ensure_budget(estimated, cfg, "parquet mapping too large")?;
    }

    rows.sort_unstable_by(compare_mapping_rows);

    let mapping_has_duplicates = rows.windows(2).any(|w| w[0].barcode == w[1].barcode);
    let summary = MappingSummary {
        row_count: rows.len() as u64,
        has_cell_id: rows
            .iter()
            .any(|r| r.cell_id.is_some() || r.cell_label.is_some()),
        has_grid: rows
            .iter()
            .any(|r| r.grid_row.is_some() && r.grid_col.is_some()),
        has_xy: rows.iter().any(|r| r.x.is_some() && r.y.is_some()),
        mapping_has_duplicates,
    };

    Ok((BarcodeMappingTable::new(rows), summary))
}

#[derive(Debug, Clone, Copy)]
struct SelectedColumns {
    barcode: usize,
    cell_id: Option<usize>,
    square_008um: Option<usize>,
    square_016um: Option<usize>,
    in_nucleus: Option<usize>,
    in_cell: Option<usize>,
    grid_row: Option<usize>,
    grid_col: Option<usize>,
    x: Option<usize>,
    y: Option<usize>,
}

fn discover_columns(column_names: &[&str]) -> Result<SelectedColumns, SpatialIoError> {
    let normalized = column_names
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect::<Vec<_>>();

    let barcode = find_first(
        &normalized,
        &[
            "square_002um",
            "barcode",
            "barcodes",
            "square_008um",
            "square_016um",
        ],
    )
    .ok_or_else(|| {
        SpatialIoError::UnsupportedFormat(
            "parquet barcode mapping missing required columns".to_string(),
        )
    })?;

    let cell_id = find_first(
        &normalized,
        &[
            "cell_id",
            "cell",
            "segmentation_label",
            "segmentation_id",
            "label",
        ],
    );

    let grid_row = find_first(
        &normalized,
        &["grid_row", "array_row", "row", "bin_row", "bin_y"],
    );
    let grid_col = find_first(
        &normalized,
        &["grid_col", "array_col", "col", "bin_col", "bin_x"],
    );

    let x = find_first(
        &normalized,
        &["x", "pxl_col_in_fullres", "pixel_x", "coord_x"],
    );
    let y = find_first(
        &normalized,
        &["y", "pxl_row_in_fullres", "pixel_y", "coord_y"],
    );

    let has_required_mapping = cell_id.is_some()
        || (grid_row.is_some() && grid_col.is_some())
        || (x.is_some() && y.is_some());

    if !has_required_mapping {
        return Err(SpatialIoError::UnsupportedFormat(
            "parquet barcode mapping missing required columns".to_string(),
        ));
    }

    Ok(SelectedColumns {
        barcode,
        cell_id,
        square_008um: find_first(&normalized, &["square_008um"]),
        square_016um: find_first(&normalized, &["square_016um"]),
        in_nucleus: find_first(&normalized, &["in_nucleus"]),
        in_cell: find_first(&normalized, &["in_cell"]),
        grid_row,
        grid_col,
        x,
        y,
    })
}

fn parse_square_barcode_coords(value: &str) -> Option<(u32, u32)> {
    // Example: s_008um_00012_00345-1
    if !value.starts_with("s_") && !value.starts_with("S_") {
        return None;
    }
    let mut parts = value.split('_');
    let _prefix = parts.next()?;
    let _bin = parts.next()?;
    let row = parts.next()?;
    let col_with_suffix = parts.next()?;
    let col = col_with_suffix.split('-').next()?;

    let r = row.parse::<u32>().ok()?;
    let c = col.parse::<u32>().ok()?;
    Some((r, c))
}

fn find_first(normalized: &[String], candidates: &[&str]) -> Option<usize> {
    candidates
        .iter()
        .find_map(|candidate| normalized.iter().position(|name| name == candidate))
}

pub(super) fn read_required_string(
    array: &dyn Array,
    row_idx: usize,
) -> Result<String, SpatialIoError> {
    let value = read_optional_string(array, row_idx)?.ok_or_else(|| {
        SpatialIoError::UnsupportedFormat("parquet barcode contains null value".to_string())
    })?;
    if value.is_empty() {
        return Err(SpatialIoError::UnsupportedFormat(
            "parquet barcode contains empty value".to_string(),
        ));
    }
    Ok(value)
}

fn read_optional_string(
    array: &dyn Array,
    row_idx: usize,
) -> Result<Option<String>, SpatialIoError> {
    if array.is_null(row_idx) {
        return Ok(None);
    }

    let array_any = array.as_any();
    let bytes = if let Some(values) = array_any.downcast_ref::<StringArray>() {
        return Ok(Some(values.value(row_idx).to_owned()));
    } else if let Some(values) = array_any.downcast_ref::<LargeStringArray>() {
        return Ok(Some(values.value(row_idx).to_owned()));
    } else if let Some(values) = array_any.downcast_ref::<StringViewArray>() {
        return Ok(Some(values.value(row_idx).to_owned()));
    } else if let Some(values) = array_any.downcast_ref::<BinaryArray>() {
        values.value(row_idx)
    } else if let Some(values) = array_any.downcast_ref::<LargeBinaryArray>() {
        values.value(row_idx)
    } else if let Some(values) = array_any.downcast_ref::<BinaryViewArray>() {
        values.value(row_idx)
    } else {
        return Err(SpatialIoError::UnsupportedFormat(format!(
            "unsupported parquet string column type: {:?}",
            array.data_type()
        )));
    };
    std::str::from_utf8(bytes)
        .map(|value| Some(value.to_owned()))
        .map_err(|_| {
            SpatialIoError::UnsupportedFormat(
                "parquet barcode column is not valid UTF-8".to_string(),
            )
        })
}

fn read_cell_identifier(
    array: &dyn Array,
    row: usize,
) -> Result<(Option<u64>, Option<String>), SpatialIoError> {
    match array.data_type() {
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView => {
            let label = read_optional_string(array, row)?;
            let numeric = label
                .as_deref()
                .and_then(|label| label.strip_prefix("cellid_").unwrap_or(label).parse().ok());
            Ok((numeric, label))
        }
        _ => Ok((read_optional_u64(array, row, "cell_id")?, None)),
    }
}

fn read_optional_flag(
    array: &dyn Array,
    row: usize,
    name: &str,
) -> Result<Option<bool>, SpatialIoError> {
    if array.is_null(row) {
        return Ok(None);
    }
    if let Some(flags) = array.as_any().downcast_ref::<BooleanArray>() {
        return Ok(Some(flags.value(row)));
    }
    match read_optional_u64(array, row, name)? {
        Some(0) => Ok(Some(false)),
        Some(1) => Ok(Some(true)),
        _ => Err(SpatialIoError::UnsupportedFormat(format!(
            "invalid binary flag {name}"
        ))),
    }
}

fn read_optional_u64(
    array: &dyn Array,
    row_idx: usize,
    column: &str,
) -> Result<Option<u64>, SpatialIoError> {
    if array.is_null(row_idx) {
        return Ok(None);
    }

    let value =
        match array.data_type() {
            DataType::UInt8 => read_primitive::<UInt8Type>(array, row_idx).map(u64::from),
            DataType::UInt16 => read_primitive::<UInt16Type>(array, row_idx).map(u64::from),
            DataType::UInt32 => read_primitive::<UInt32Type>(array, row_idx).map(u64::from),
            DataType::UInt64 => read_primitive::<UInt64Type>(array, row_idx),
            DataType::Int8 => read_primitive::<Int8Type>(array, row_idx)
                .and_then(|value| u64::try_from(value).ok()),
            DataType::Int16 => read_primitive::<Int16Type>(array, row_idx)
                .and_then(|value| u64::try_from(value).ok()),
            DataType::Int32 => read_primitive::<Int32Type>(array, row_idx)
                .and_then(|value| u64::try_from(value).ok()),
            DataType::Int64 => read_primitive::<Int64Type>(array, row_idx)
                .and_then(|value| u64::try_from(value).ok()),
            _ => None,
        }
        .ok_or_else(|| {
            SpatialIoError::UnsupportedFormat(format!(
                "unsupported parquet numeric column for {}: {:?}",
                column,
                array.data_type()
            ))
        })?;

    Ok(Some(value))
}

pub(super) fn read_optional_u32(
    array: &dyn Array,
    row_idx: usize,
    column: &str,
) -> Result<Option<u32>, SpatialIoError> {
    let value = read_optional_u64(array, row_idx, column)?;
    match value {
        Some(v) => {
            let value_u32 = u32::try_from(v).map_err(|_| {
                SpatialIoError::UnsupportedFormat(format!(
                    "{} value out of range for u32: {}",
                    column, v
                ))
            })?;
            Ok(Some(value_u32))
        }
        None => Ok(None),
    }
}

pub(super) fn read_optional_f32(
    array: &dyn Array,
    row_idx: usize,
    column: &str,
) -> Result<Option<f32>, SpatialIoError> {
    if array.is_null(row_idx) {
        return Ok(None);
    }

    let value = match array.data_type() {
        DataType::Float32 => read_primitive::<Float32Type>(array, row_idx),
        DataType::Float64 => read_primitive::<Float64Type>(array, row_idx).map(|v| v as f32),
        DataType::UInt8 => read_primitive::<UInt8Type>(array, row_idx).map(|v| v as f32),
        DataType::UInt16 => read_primitive::<UInt16Type>(array, row_idx).map(|v| v as f32),
        DataType::UInt32 => read_primitive::<UInt32Type>(array, row_idx).map(|v| v as f32),
        DataType::UInt64 => read_primitive::<UInt64Type>(array, row_idx).map(|v| v as f32),
        DataType::Int8 => read_primitive::<Int8Type>(array, row_idx).map(|v| v as f32),
        DataType::Int16 => read_primitive::<Int16Type>(array, row_idx).map(|v| v as f32),
        DataType::Int32 => read_primitive::<Int32Type>(array, row_idx).map(|v| v as f32),
        DataType::Int64 => read_primitive::<Int64Type>(array, row_idx).map(|v| v as f32),
        _ => None,
    }
    .ok_or_else(|| {
        SpatialIoError::UnsupportedFormat(format!(
            "unsupported parquet numeric column for {}: {:?}",
            column,
            array.data_type()
        ))
    })?;

    ensure_f32_finite_nonneg(value)?;
    Ok(Some(value))
}

fn read_primitive<T: ArrowPrimitiveType>(array: &dyn Array, row_idx: usize) -> Option<T::Native> {
    array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .map(|a| a.value(row_idx))
}

fn compare_mapping_rows(a: &BarcodeMappingRow, b: &BarcodeMappingRow) -> Ordering {
    a.barcode
        .cmp(&b.barcode)
        .then_with(|| cmp_option_ord(&a.grid_row, &b.grid_row))
        .then_with(|| cmp_option_ord(&a.grid_col, &b.grid_col))
        .then_with(|| cmp_option_ord(&a.cell_id, &b.cell_id))
        .then_with(|| a.cell_label.cmp(&b.cell_label))
        .then_with(|| a.square_008um.cmp(&b.square_008um))
        .then_with(|| a.square_016um.cmp(&b.square_016um))
        .then_with(|| a.in_nucleus.cmp(&b.in_nucleus))
        .then_with(|| a.in_cell.cmp(&b.in_cell))
        .then_with(|| cmp_option_f32(&a.x, &b.x))
        .then_with(|| cmp_option_f32(&a.y, &b.y))
}

fn cmp_option_ord<T: Ord>(a: &Option<T>, b: &Option<T>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.cmp(y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn cmp_option_f32(a: &Option<f32>, b: &Option<f32>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.total_cmp(y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}
