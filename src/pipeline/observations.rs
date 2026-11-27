use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use kira_spatial_core::GridIndex;
use kira_spatial_io::{CoordSystem, SpatialDomain};

use crate::cli::RunArgs;
use crate::error::OrchestratorError;

use super::grid::{AnalysisIndex, GridMapping};
use super::load::LoadedSignal;
use super::stats::forward_offsets;

pub(super) const OBSERVATIONS: &str = "observations.tsv";
pub(super) const SOURCES: &str = "observation_sources.tsv";

pub(super) fn coordinate_units(domain: &SpatialDomain) -> &'static str {
    match domain.coord_system {
        CoordSystem::Grid => "grid-index",
        CoordSystem::Pixel => "full-resolution-pixel",
        CoordSystem::Micron => "micrometer",
    }
}

pub(super) fn write_sources(
    directory: &Path,
    domain: &SpatialDomain,
    barcodes: Option<&[String]>,
    coarse: &GridMapping,
    assignment: &[u32],
) -> Result<(), OrchestratorError> {
    let mut writer = BufWriter::new(File::create(directory.join(SOURCES))?);
    writeln!(
        writer,
        "source_id\tbarcode\tarray_row\tarray_col\tsource_x\tsource_y\tin_tissue\tanalysis_id"
    )?;
    let rows = domain
        .grid_row
        .as_deref()
        .expect("grid validated before aggregation");
    let cols = domain
        .grid_col
        .as_deref()
        .expect("grid validated before aggregation");
    for (bin, &target) in assignment.iter().enumerate() {
        let barcode = barcodes.map(|values| values[bin].as_str());
        let (row, col) = (rows[bin], cols[bin]);
        write_id(&mut writer, barcode, row, col)?;
        write!(writer, "\t")?;
        write_text(&mut writer, barcode.unwrap_or(""))?;
        let (target_row, target_col, _) = coarse.cell_at_observation(target as usize);
        writeln!(
            writer,
            "\t{row}\t{col}\t{}\t{}\t{}\tbin:{target_row}:{target_col}",
            domain.x[bin], domain.y[bin], domain.tissue_mask[bin]
        )?;
    }
    writer.flush()?;
    Ok(())
}

pub(super) fn write_observations(
    args: &RunArgs,
    loaded: &LoadedSignal,
    source: &SpatialDomain,
    barcodes: Option<&[String]>,
    valid: &[bool],
    index: Option<&AnalysisIndex>,
    panel: &[f32],
) -> Result<(), OrchestratorError> {
    let grid = &loaded.grid;
    let native = args.bin_aggregate == 1;
    let mut writer = BufWriter::new(File::create(args.out_dir.join(OBSERVATIONS))?);
    write!(
        writer,
        "analysis_id\tbarcode\tarray_row\tarray_col\traster_row\traster_col\tanalysis_x\tanalysis_y\
         \tsource_x\tsource_y\tvalid\tsurface_signal\tlocal_moran_z\tlocal_moran_q\tmoran_cluster\
         \tgetis_gstar_z\tgetis_gstar_q\tbivariate_moran_z\tbivariate_moran_q\tdomain"
    )?;
    for (gene, _) in &loaded.per_gene_signal_dense {
        write!(writer, "\t")?;
        write_text(&mut writer, &format!("signal:{gene}"))?;
    }
    writeln!(writer)?;

    let index = index.map(|index| &index.grid);
    let stat_offsets = index
        .filter(|_| loaded.stats.is_some())
        .map(|index| forward_offsets(index, grid.lattice, 1))
        .unwrap_or_default();
    let coloc = loaded.coloc.as_ref().and_then(|coloc| coloc.local.as_ref());
    let coloc_offsets = index
        .filter(|_| coloc.is_some())
        .map(|index| forward_offsets(index, grid.lattice, args.neighbor_radius.max(1)))
        .unwrap_or_default();
    let (mut n_valid, mut sum, mut sum_sq) = (0, 0.0_f64, 0.0_f64);
    if loaded.stats.is_some() {
        for (&included, &value) in valid.iter().zip(panel) {
            if included {
                let value = f64::from(value);
                n_valid += 1;
                sum += value;
                sum_sq += value * value;
            }
        }
    }
    let n = f64::from(n_valid);
    let getis_sd = (sum_sq / n - (sum / n).powi(2)).max(0.0).sqrt();
    let eps = kira_spatial_core::SpatialStatsConfig::default().eps;

    for (bin, &included) in valid.iter().enumerate() {
        let (array_row, array_col, cell) = grid.cell_at_observation(bin);
        let (row, col) = (cell / grid.nx, cell % grid.nx);
        let xy = grid.hex_locations.as_ref().map_or_else(
            || {
                [
                    grid.origin_x + col as f32 * grid.cell_step,
                    grid.origin_y + row as f32 * grid.cell_step,
                ]
            },
            |hex| hex.coordinates[bin].1,
        );
        let barcode = barcodes
            .filter(|_| native)
            .map(|values| values[bin].as_str());
        write_id(&mut writer, barcode, array_row, array_col)?;
        write!(writer, "\t")?;
        write_text(&mut writer, barcode.unwrap_or(""))?;
        write!(
            writer,
            "\t{array_row}\t{array_col}\t{row}\t{col}\t{}\t{}",
            xy[0], xy[1]
        )?;
        write_value(&mut writer, native.then(|| source.x[bin]))?;
        write_value(&mut writer, native.then(|| source.y[bin]))?;
        write!(writer, "\t{included}")?;
        write_value(&mut writer, included.then_some(loaded.signal_dense[cell]))?;

        let degree = if let Some(index) = index.filter(|_| included && loaded.stats.is_some()) {
            neighbors(index, col as u32, row as u32, &stat_offsets).count()
        } else {
            0
        };
        let local_moran = loaded
            .stats
            .as_ref()
            .and_then(|stats| stats.local_moran.as_ref())
            .filter(|_| included && degree > 0);
        write_value(&mut writer, local_moran.map(|moran| moran.z[cell]))?;
        write_value(&mut writer, local_moran.map(|moran| moran.q[cell]))?;
        let cluster = match loaded
            .stats
            .as_ref()
            .and_then(|stats| stats.moran_clusters.as_ref())
        {
            Some(classes) if local_moran.is_some() => match classes[cell] as u8 {
                1 => "HH",
                2 => "LL",
                3 => "HL",
                4 => "LH",
                _ => "",
            },
            _ => "",
        };
        write!(writer, "\t{cluster}")?;

        let w = (degree + 1) as f64;
        let getis = loaded.stats.as_ref().filter(|_| {
            included && n_valid >= 3 && getis_sd * ((n * w - w * w) / (n - 1.0)).sqrt() > eps
        });
        write_value(&mut writer, getis.map(|stats| stats.getis_z[cell]))?;
        write_value(&mut writer, getis.map(|stats| stats.getis_q[cell]))?;

        let coloc = coloc.filter(|_| {
            included
                && index.is_some_and(|index| {
                    neighbors(index, col as u32, row as u32, &coloc_offsets)
                        .next()
                        .is_some()
                })
        });
        write_value(&mut writer, coloc.map(|local| local.z[cell]))?;
        write_value(&mut writer, coloc.map(|local| local.q[cell]))?;

        write!(writer, "\t")?;
        if let Some(domains) = &loaded.domains {
            let label = domains.labels_plus1[cell] as u32;
            if included && label > 0 {
                write!(writer, "{}", label - 1)?;
            }
        }
        for (_, signal) in &loaded.per_gene_signal_dense {
            write_value(&mut writer, included.then_some(signal[cell]))?;
        }
        writeln!(writer)?;
    }
    writer.flush()?;
    Ok(())
}

fn neighbors<'a>(
    index: &'a GridIndex,
    col: u32,
    row: u32,
    offsets: &'a [(i64, i64)],
) -> impl Iterator<Item = u32> + 'a {
    offsets
        .iter()
        .flat_map(|&(x, y)| [(x, y), (-x, -y)])
        .filter_map(move |(x, y)| {
            let x = u32::try_from(i64::from(col) + x).ok()?;
            let y = u32::try_from(i64::from(row) + y).ok()?;
            index.bin_at(x, y)
        })
}

fn write_id(writer: &mut impl Write, barcode: Option<&str>, row: u32, col: u32) -> io::Result<()> {
    match barcode {
        Some(barcode) => write_text(writer, barcode),
        None => write!(writer, "bin:{row}:{col}"),
    }
}

fn write_text(writer: &mut impl Write, text: &str) -> io::Result<()> {
    if text.contains(['\t', '\n', '\r', '"']) {
        write!(writer, "\"{}\"", text.replace('"', "\"\""))
    } else {
        write!(writer, "{text}")
    }
}

fn write_value(writer: &mut impl Write, value: Option<f32>) -> io::Result<()> {
    write!(writer, "\t")?;
    if let Some(value) = value.filter(|value| value.is_finite()) {
        write!(writer, "{value}")?;
    }
    Ok(())
}
