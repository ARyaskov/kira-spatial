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
                "path": slice.path.to_string_lossy(),
                "size_bytes": length,
                "modified_unix_seconds": timestamp,
            })
        }
    }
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
    let report = json!({
        "version": "kira-spatial/run/v2",
        "producer_version": env!("CARGO_PKG_VERSION"),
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
