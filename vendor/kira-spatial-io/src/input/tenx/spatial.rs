//! Readers for Visium tissue position tables.

use std::collections::HashMap;
use std::io::BufRead;
use std::path::{Path, PathBuf};

use bitvec::vec::BitVec;

use crate::config::LoadConfig;
use crate::error::{IoPathExt, SpatialIoError};
use crate::input::util::open_text_maybe_gz;
use crate::model::coord::CoordSystem;
use crate::model::spatial_domain::SpatialDomain;

pub(crate) fn discover_tissue_positions(spatial_dir: &Path) -> Option<PathBuf> {
    [
        #[cfg(feature = "parquet")]
        "tissue_positions.parquet",
        "tissue_positions.csv",
        "tissue_positions_list.csv",
    ]
    .into_iter()
    .map(|name| spatial_dir.join(name))
    .find(|path| path.is_file())
}

pub(crate) struct TissuePosition {
    pub(crate) row: u32,
    pub(crate) col: u32,
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) in_tissue: u8,
}

pub fn load_spatial_domain(
    path: &Path,
    barcodes: &[String],
    cfg: &LoadConfig,
) -> Result<(SpatialDomain, Option<&'static str>), SpatialIoError> {
    let mut barcode_to_idx = HashMap::with_capacity(barcodes.len());
    for (idx, barcode) in barcodes.iter().enumerate() {
        if barcode_to_idx.insert(barcode.as_str(), idx).is_some() {
            return Err(SpatialIoError::DimensionMismatch(format!(
                "duplicate matrix barcode: {barcode}"
            )));
        }
    }

    let n = barcodes.len();
    let mut x = vec![0.0_f32; n];
    let mut y = vec![0.0_f32; n];
    let mut grid_row = vec![0_u32; n];
    let mut grid_col = vec![0_u32; n];
    let mut tissue_mask = BitVec::repeat(false, n);
    let mut seen = vec![false; n];

    let mut staggered = true;
    let mut observed_parities = 0_u8;
    let mut record = |barcode: &str, position: TissuePosition| {
        observed_parities |= 1 << (position.row & 1);
        staggered &= (position.row ^ position.col) & 1 == 0;
        let Some(&idx) = barcode_to_idx.get(barcode) else {
            return Ok(());
        };
        if seen[idx] && cfg.validate_strict {
            return Err(SpatialIoError::DimensionMismatch(format!(
                "{}: duplicate coordinates for barcode: {barcode}",
                path.display()
            )));
        }
        if position.in_tissue > 1 || !position.x.is_finite() || !position.y.is_finite() {
            return Err(SpatialIoError::UnsupportedFormat(format!(
                "{}: invalid tissue flag or coordinates for barcode: {barcode}",
                path.display()
            )));
        }
        x[idx] = position.x;
        y[idx] = position.y;
        grid_row[idx] = position.row;
        grid_col[idx] = position.col;
        tissue_mask.set(idx, position.in_tissue == 1);
        seen[idx] = true;
        Ok(())
    };

    #[cfg(feature = "parquet")]
    if path.extension().is_some_and(|ext| ext == "parquet") {
        crate::input::parquet::tissue_positions::visit_positions(path, &mut record)?;
    } else {
        visit_csv_positions(path, &mut record)?;
    }
    #[cfg(not(feature = "parquet"))]
    visit_csv_positions(path, &mut record)?;

    if cfg.validate_strict
        && let Some((missing_idx, _)) = seen.iter().enumerate().find(|(_, is_seen)| !**is_seen)
    {
        return Err(SpatialIoError::DimensionMismatch(format!(
            "missing coordinates for barcode: {}",
            barcodes[missing_idx]
        )));
    }

    let bin_id: Vec<u32> = (0..(n as u32)).collect();
    let topology = if cfg.bin_level.unwrap_or(0) > 0 || !staggered {
        Some("square")
    } else if observed_parities == 3 {
        Some("visium_hex")
    } else {
        None
    };
    let domain = SpatialDomain::new(
        x,
        y,
        Some(grid_row),
        Some(grid_col),
        bin_id,
        tissue_mask,
        CoordSystem::Pixel,
        cfg.bin_level.unwrap_or(0),
    )?;
    Ok((domain, topology))
}

fn visit_csv_positions(
    path: &Path,
    visit: &mut impl FnMut(&str, TissuePosition) -> Result<(), SpatialIoError>,
) -> Result<(), SpatialIoError> {
    let reader = open_text_maybe_gz(path)?;
    let mut first_record = true;
    for (lineno, line) in reader.lines().enumerate() {
        let line = line.io_path(path)?;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }

        let mut cols = trimmed.split(',');
        let barcode = cols.next().unwrap_or("");
        let c1 = cols.next().unwrap_or("");
        let c2 = cols.next().unwrap_or("");
        let c3 = cols.next().unwrap_or("");
        let c4 = cols.next().unwrap_or("");
        let c5 = cols.next().unwrap_or("");
        if c5.is_empty() {
            return Err(SpatialIoError::UnsupportedFormat(format!(
                "{}: row {} has fewer than 6 columns",
                path.display(),
                lineno + 1
            )));
        }

        if first_record {
            first_record = false;
            if barcode == "barcode" {
                continue;
            }
        }

        visit(
            barcode,
            TissuePosition {
                in_tissue: parse_u8(c1, "in_tissue", path, lineno)?,
                row: parse_u32(c2, "array_row", path, lineno)?,
                col: parse_u32(c3, "array_col", path, lineno)?,
                x: parse_f32(c5, "pxl_col_in_fullres", path, lineno)?,
                y: parse_f32(c4, "pxl_row_in_fullres", path, lineno)?,
            },
        )?;
    }
    Ok(())
}

fn parse_u8(s: &str, field: &str, path: &Path, lineno: usize) -> Result<u8, SpatialIoError> {
    s.parse::<u8>().map_err(|_| {
        SpatialIoError::UnsupportedFormat(format!(
            "{}: invalid {field} at line {}: {s}",
            path.display(),
            lineno + 1
        ))
    })
}

fn parse_u32(s: &str, field: &str, path: &Path, lineno: usize) -> Result<u32, SpatialIoError> {
    s.parse::<u32>().map_err(|_| {
        SpatialIoError::UnsupportedFormat(format!(
            "{}: invalid {field} at line {}: {s}",
            path.display(),
            lineno + 1
        ))
    })
}

fn parse_f32(s: &str, field: &str, path: &Path, lineno: usize) -> Result<f32, SpatialIoError> {
    s.parse::<f32>().map_err(|_| {
        SpatialIoError::UnsupportedFormat(format!(
            "{}: invalid {field} at line {}: {s}",
            path.display(),
            lineno + 1
        ))
    })
}
