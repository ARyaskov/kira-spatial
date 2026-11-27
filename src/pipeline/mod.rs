mod grid;
mod load;
mod manifest;
mod normalize;
mod observations;
mod render;
mod signal;
pub(crate) mod stats;

use std::fs::create_dir_all;
use std::time::Instant;

use crate::cli::RunArgs;
use crate::error::OrchestratorError;
use crate::image_render::write_signal_webps;
use crate::input::Input;
use load::{compute_signal_dense_from_dataset, compute_signal_dense_from_feature_slice};
use render::render_outputs;

pub(crate) use grid::GridMapping;
pub(crate) use signal::{build_height_spec, normalize_for_contours, percentile_from_sorted};

pub(crate) fn run_pipeline(mut args: RunArgs) -> Result<(), OrchestratorError> {
    let t_total = Instant::now();
    if args.genes.is_empty() {
        return Err(OrchestratorError::InvalidInput(
            "at least one gene is required in --genes",
        ));
    }

    if !args.quantize_grid.is_finite() || args.quantize_grid <= 0.0 {
        return Err(OrchestratorError::InvalidInput(
            "quantize_grid must be finite and > 0",
        ));
    }
    if !args.laplacian_sigma.is_finite() || args.laplacian_sigma < 0.0 {
        return Err(OrchestratorError::InvalidInput(
            "laplacian_sigma must be finite and >= 0",
        ));
    }

    if !args.min_counts.is_finite() || args.min_counts < 0.0 {
        return Err(OrchestratorError::InvalidInput(
            "min_counts must be finite and >= 0",
        ));
    }

    if args.normalize == crate::cli::NormalizeMode::CpmLog1p
        && (!args.target_sum.is_finite() || args.target_sum <= 0.0)
    {
        return Err(OrchestratorError::InvalidInput(
            "target_sum must be finite and > 0",
        ));
    }

    let destination = args.out_dir.clone();
    let runs = destination.join("runs");
    create_dir_all(&runs)?;
    let generation = tempfile::Builder::new().prefix("run-").tempdir_in(&runs)?;
    args.out_dir = generation.path().to_owned();

    let t_load_signal = Instant::now();
    let input = crate::input::open(&args)?;
    let mut source = manifest::describe_input(&args.input, &input);
    let loaded = match input {
        Input::FeatureSlice(input) => compute_signal_dense_from_feature_slice(&args, &input)?,
        Input::Matrix(dataset) => compute_signal_dense_from_dataset(&args, &dataset)?,
    };
    let load::LoadedSignal {
        analysis_input_digest,
        source_xy_units,
        grid,
        signal_dense,
        per_gene_signal_dense,
        stats,
        domains,
        coloc,
    } = loaded;
    source["analysis_input_digest"] = analysis_input_digest.into();
    source["source_xy_units"] = source_xy_units.into();
    log_timing("load+signal", t_load_signal);

    let t_webp = Instant::now();
    let mut files = write_signal_webps(&args, &grid, &per_gene_signal_dense, &signal_dense)?;
    files.extend(manifest::write_coordinate_table(&args.out_dir, &grid)?);
    if args.export_observations {
        files.push(observations::OBSERVATIONS.to_owned());
        if args.bin_aggregate > 1 {
            files.push(observations::SOURCES.to_owned());
        }
    }
    log_timing("per_gene_webps", t_webp);

    if let Some(stats) = &stats {
        let t_stats = Instant::now();
        files.extend(
            crate::image_render::write_spatial_stats_outputs(&args, stats)?
                .into_iter()
                .map(str::to_owned),
        );
        log_timing("spatial_stats_outputs", t_stats);
    }
    if let Some(domains) = &domains {
        let t_dom = Instant::now();
        crate::image_render::write_domains_outputs(&args, domains)?;
        files.extend(["domains.json", "domains.webp"].map(str::to_owned));
        log_timing("domains_outputs", t_dom);
    }
    if let Some(coloc) = &coloc {
        let t_col = Instant::now();
        files.extend(
            crate::image_render::write_colocalize_outputs(&args, coloc)?
                .into_iter()
                .map(str::to_owned),
        );
        log_timing("colocalize_outputs", t_col);
    }

    let contour_levels = if args.extended {
        let (rendered, levels) = render_outputs(&args, &grid, &signal_dense)?;
        files.extend(rendered);
        levels
    } else {
        Vec::new()
    };
    let artifact_dir = format!(
        "runs/{}",
        args.out_dir
            .file_name()
            .expect("generation name")
            .to_string_lossy()
    );
    manifest::write_run(
        &destination,
        &artifact_dir,
        &args,
        &grid,
        source,
        &contour_levels,
        &files,
    )?;
    let _ = generation.keep();
    log_timing("run_pipeline_total", t_total);
    Ok(())
}

pub(crate) fn log_timing(label: &str, start: Instant) {
    eprintln!("[timing] {} {:?}", label, start.elapsed());
}
