use std::fs::File;
use std::path::Path;

use arrow_array::BooleanArray;
use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};

use super::barcode_mapping::{read_optional_f32, read_optional_u32, read_required_string};
use crate::error::{IoPathExt, SpatialIoError};
use crate::input::tenx::spatial::TissuePosition;

pub(crate) fn visit_positions(
    path: &Path,
    visit: &mut impl FnMut(&str, TissuePosition) -> Result<(), SpatialIoError>,
) -> Result<(), SpatialIoError> {
    let parse_error =
        |error| SpatialIoError::UnsupportedFormat(format!("{}: {error}", path.display()));
    let file = File::open(path).io_path(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(parse_error)?;
    const COLUMNS: [&str; 6] = [
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_col_in_fullres",
        "pxl_row_in_fullres",
    ];
    let indices = COLUMNS
        .map(|name| {
            builder.schema().index_of(name).map_err(|_| {
                SpatialIoError::UnsupportedFormat(format!(
                    "{}: missing column {name}",
                    path.display()
                ))
            })
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let mask = ProjectionMask::roots(builder.parquet_schema(), indices);
    let reader = builder
        .with_projection(mask)
        .with_batch_size(65_536)
        .build()
        .map_err(parse_error)?;

    for batch in reader {
        let batch = batch.map_err(|error| {
            SpatialIoError::UnsupportedFormat(format!("{}: {error}", path.display()))
        })?;
        let columns = COLUMNS
            .map(|name| {
                batch.column_by_name(name).ok_or_else(|| {
                    SpatialIoError::UnsupportedFormat(format!(
                        "{}: missing column {name}",
                        path.display()
                    ))
                })
            })
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        for index in 0..batch.num_rows() {
            let barcode = read_required_string(columns[0].as_ref(), index)?;
            let in_tissue = &columns[1];
            let missing = |name| {
                SpatialIoError::UnsupportedFormat(format!(
                    "{}: missing {name} for barcode {barcode}",
                    path.display(),
                ))
            };
            let in_tissue = if in_tissue.is_null(index) {
                return Err(missing("in_tissue"));
            } else if let Some(flags) = in_tissue.as_any().downcast_ref::<BooleanArray>() {
                u8::from(flags.value(index))
            } else {
                let value = read_optional_u32(in_tissue.as_ref(), index, "in_tissue")?
                    .ok_or_else(|| missing("in_tissue"))?;
                u8::try_from(value).map_err(|_| {
                    SpatialIoError::UnsupportedFormat(format!("invalid in_tissue value {value}"))
                })?
            };
            let row = read_optional_u32(columns[2].as_ref(), index, "array_row")?
                .ok_or_else(|| missing("array_row"))?;
            let col = read_optional_u32(columns[3].as_ref(), index, "array_col")?
                .ok_or_else(|| missing("array_col"))?;
            let x = read_optional_f32(columns[4].as_ref(), index, "pxl_col_in_fullres")?
                .ok_or_else(|| missing("pxl_col_in_fullres"))?;
            let y = read_optional_f32(columns[5].as_ref(), index, "pxl_row_in_fullres")?
                .ok_or_else(|| missing("pxl_row_in_fullres"))?;
            visit(
                &barcode,
                TissuePosition {
                    row,
                    col,
                    x,
                    y,
                    in_tissue,
                },
            )?;
        }
    }
    Ok(())
}
