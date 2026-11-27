use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use serde_json::{Value, json};

use crate::cli::RunArgs;
use crate::error::OrchestratorError;
use crate::input::Input;
use crate::pipeline::grid::GridMapping;

pub(crate) fn describe_input(requested: &Path, input: &Input) -> Value {
    match input {
        Input::Matrix(dataset) => {
            let core = dataset.metadata_core();
            let hash = (core.dataset_hash != [0; 16]).then(|| {
                core.dataset_hash
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            });
            json!({
                "requested": requested.to_string_lossy(),
                "format": core.source_format,
                "dataset": core.dataset_name,
                "dataset_hash": hash,
                "bin_level": core.bin_level,
                "bin_size_um": kira_spatial_io::hd_bin_size_um(core.bin_level),
                "observations": core.n_bins,
                "features": core.n_genes,
                "source": dataset.metadata_json().get("source"),
            })
        }
        Input::FeatureSlice(slice) => {
            let metadata = fs::metadata(&slice.path).ok();
            let length = metadata.as_ref().map(fs::Metadata::len);
            let timestamp = metadata
                .and_then(|m| m.modified().ok())
                .and_then(|stamp| stamp.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|duration| duration.as_secs_f64());
            json!({
                "requested": requested.to_string_lossy(),
                "format": "visium-hd-feature-slice",
                "bin_size_um": 2,
                "path": slice.path.to_string_lossy(),
                "size_bytes": length,
                "modified_unix_seconds": timestamp,
            })
        }
    }
}

/// Hash the observation-aligned data before normalization and coarsening.
pub(crate) fn analysis_input_digest(
    domain: &kira_spatial_io::SpatialDomain,
    fields: &[Vec<f32>],
    totals: Option<&[f32]>,
) -> String {
    use kira_spatial_io::CoordSystem;
    let mut hash = blake3::Hasher::new();
    hash.update(b"kira-spatial/analysis-input/v1");
    let coord_system = match domain.coord_system {
        CoordSystem::Grid => b"grid".as_slice(),
        CoordSystem::Pixel => b"pixel".as_slice(),
        CoordSystem::Micron => b"micron".as_slice(),
    };
    hash.update(&(coord_system.len() as u64).to_le_bytes());
    hash.update(coord_system);
    hash.update(&[domain.bin_level]);
    hash.update(&(domain.len() as u64).to_le_bytes());
    let mut mask_buffer = [0_u8; 1024];
    for chunk in domain.tissue_mask.chunks(mask_buffer.len()) {
        for (target, value) in mask_buffer.iter_mut().zip(chunk) {
            *target = u8::from(*value);
        }
        hash.update(&mask_buffer[..chunk.len()]);
    }
    hash_words(&mut hash, domain.x.iter().map(|v| v.to_bits()));
    hash_words(&mut hash, domain.y.iter().map(|v| v.to_bits()));
    for axis in [&domain.grid_row, &domain.grid_col] {
        hash.update(&[u8::from(axis.is_some())]);
        if let Some(axis) = axis {
            hash_words(&mut hash, axis.iter().copied());
        }
    }
    hash.update(&(fields.len() as u64).to_le_bytes());
    for field in fields {
        hash_words(&mut hash, field.iter().map(|v| v.to_bits()));
    }
    hash.update(&[u8::from(totals.is_some())]);
    if let Some(totals) = totals {
        hash_words(&mut hash, totals.iter().map(|v| v.to_bits()));
    }
    format!("blake3:{}", hash.finalize().to_hex())
}

fn hash_words(hash: &mut blake3::Hasher, values: impl ExactSizeIterator<Item = u32>) {
    hash.update(&(values.len() as u64).to_le_bytes());
    let mut buffer = [0_u8; 4096];
    let mut used = 0;
    for word in values {
        buffer[used..used + 4].copy_from_slice(&word.to_le_bytes());
        used += 4;
        if used == buffer.len() {
            hash.update(&buffer);
            used = 0;
        }
    }
    hash.update(&buffer[..used]);
}

pub(crate) fn write_run(
    destination: &Path,
    artifact_dir: &str,
    args: &RunArgs,
    grid: &GridMapping,
    source: Value,
    contour_levels: &[f32],
    files: &[String],
) -> Result<(), OrchestratorError> {
    let build: Value = serde_json::from_str(include_str!(concat!(
        env!("OUT_DIR"),
        "/build-provenance.json"
    )))?;
    let report = json!({
        "version": "kira-spatial/run/v2",
        "producer_version": env!("CARGO_PKG_VERSION"),
        "build": build,
        "input": source,
        "parameters": args,
        "grid": {
            "nx": grid.nx, "ny": grid.ny,
            "origin_x": grid.origin_x, "origin_y": grid.origin_y,
            "cell_step": grid.cell_step,
            "lattice": grid.lattice.name(),
            "units": if grid.physical_scale { "micrometer" } else { "grid-index" },
        },
        "contour_levels": contour_levels,
        "artifact_dir": artifact_dir,
        "files": files,
    });
    let mut file = tempfile::NamedTempFile::new_in(destination)?;
    {
        let mut writer = BufWriter::new(file.as_file_mut());
        serde_json::to_writer_pretty(&mut writer, &report)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    file.persist(destination.join("run.json"))
        .map_err(|error| error.error)?;
    Ok(())
}
