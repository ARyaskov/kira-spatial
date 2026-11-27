mod hex;

use std::time::Instant;

use kira_spatial_3d::{
    BufferOptions, ContourMetaInput, ContourSet, ExportBundleOptions, FloatFmt, HeightMapSpec,
    HeightmapOptions, Mesh, Quantize, ScalarField, Spatial3dMetadata, SpatialDomain, StitchOptions,
    TsvOptions, build_heightmap_mesh_mapped, build_heightmap_mesh_to_k3d, build_heights,
    compute_ridge_metrics, extract_contours, fmt_f32, save_metadata_json, save_polylines_json,
    save_polylines_tsv, save_ridge_metrics_json, save_ridge_metrics_tsv, stitch_contours,
};

use crate::cli::RunArgs;
use crate::error::OrchestratorError;
use crate::pipeline::grid::GridMapping;
use crate::pipeline::log_timing;
use crate::pipeline::signal::{
    build_height_spec, median_or_default, normalize_for_contours, percentile_from_sorted,
};

pub(crate) fn render_outputs(
    args: &RunArgs,
    grid: &GridMapping,
    signal_dense: &[f32],
    contour_levels: &[f32],
) -> Result<Vec<String>, OrchestratorError> {
    let t_total = Instant::now();
    let height_spec = build_height_spec(args)?;
    if let Some(locations) = &grid.hex_locations {
        return hex::render(
            args,
            grid.nx,
            locations,
            signal_dense,
            contour_levels,
            height_spec,
        );
    }
    let mesh_domain = SpatialDomain::new(
        grid.nx,
        grid.ny,
        grid.origin_x,
        grid.origin_y,
        grid.cell_step,
        grid.cell_step,
    )?;

    let dense_field = ScalarField::new(mesh_domain, signal_dense)?;
    let t_mesh = Instant::now();
    let stream_masked = cfg!(kira_spatial_local_crates);
    if !args.write_obj_ply && (stream_masked || signal_dense.iter().all(|value| value.is_finite()))
    {
        let mut heights = build_heights(&dense_field, height_spec)?;
        for (height, &signal) in heights.iter_mut().zip(signal_dense) {
            if !signal.is_finite() {
                *height = f32::NAN;
            } else if !height.is_finite() {
                return Err(OrchestratorError::InvalidInput(
                    "height transform overflowed",
                ));
            }
        }
        build_heightmap_mesh_to_k3d(
            &ScalarField::new(mesh_domain, &heights)?,
            HeightmapOptions {
                z_scale: 1.0,
                z_offset: 0.0,
                compute: height_spec.compute,
            },
            args.out_dir.join("mesh"),
            BufferOptions {
                write_normals: true,
            },
        )?;
        log_timing("mesh_stream_k3d", t_mesh);
    } else {
        let mut mesh = build_heightmap_mesh_mapped(&dense_field, height_spec)?;
        retain_observed_cells(&mut mesh, signal_dense);
        log_timing("mesh_build", t_mesh);

        let t_export = Instant::now();
        export_mesh(args, &mesh)?;
        log_timing("mesh_export_bundle", t_export);
    }

    let mut files = mesh_files(args);
    let contour_enabled = !args.no_contours && !contour_levels.is_empty();
    if contour_enabled {
        let t_contours = Instant::now();
        let normed = normalize_for_contours(signal_dense, height_spec);
        let normed_field = ScalarField::new(mesh_domain, &normed)?;
        let multi = extract_contours(&normed_field, contour_levels)?;
        files.extend(export_contours(args, multi.contours, height_spec)?);
        log_timing("contour_pipeline", t_contours);
    }

    let contour_meta = contour_enabled.then_some(ContourMetaInput {
        levels: contour_levels,
        quantize: Quantize {
            grid: args.quantize_grid,
        },
    });
    let metadata = Spatial3dMetadata::from_specs(mesh_domain, height_spec, contour_meta);
    save_metadata_json(&metadata, args.out_dir.join("metadata.json"))?;

    files.push("metadata.json".to_owned());
    log_timing("render_outputs_total", t_total);
    Ok(files)
}

fn export_mesh(args: &RunArgs, mesh: &Mesh) -> Result<(), OrchestratorError> {
    kira_spatial_3d::export_bundle(
        &args.out_dir,
        Some(mesh),
        None,
        None,
        None,
        ExportBundleOptions {
            float: FloatFmt {
                decimals: args.float_decimals,
            },
            write_obj: args.write_obj_ply,
            write_ply: args.write_obj_ply,
            obj_normals: true,
            ply_normals: true,
            write_k3d: true,
        },
    )?;
    Ok(())
}

fn mesh_files(args: &RunArgs) -> Vec<String> {
    let mut files = vec!["mesh.k3d.bin".to_owned(), "mesh.k3d.json".to_owned()];
    if args.write_obj_ply {
        files.extend(["surface.obj".to_owned(), "surface.ply".to_owned()]);
    }
    files
}

fn export_contours(
    args: &RunArgs,
    sets: impl IntoIterator<Item = ContourSet>,
    height_spec: HeightMapSpec,
) -> Result<Vec<String>, OrchestratorError> {
    let mut files = Vec::new();
    let float_fmt = FloatFmt {
        decimals: args.float_decimals,
    };

    for (ordinal, set) in sets.into_iter().enumerate() {
        let mut poly = stitch_contours(
            &set,
            StitchOptions {
                quantize: Quantize {
                    grid: args.quantize_grid,
                },
            },
        )?;
        let metrics = compute_ridge_metrics(&poly);
        let surface_z = height_spec.z_offset + height_spec.z_scale * set.level;
        for line in &mut poly.polylines {
            line.level = surface_z;
        }

        let label = fmt_f32(set.level, float_fmt);
        let level_tag = format!("{ordinal:04}-{label}");
        let poly_json = format!("polylines.level_{level_tag}.json");
        let poly_tsv = format!("polylines.level_{level_tag}.tsv");
        let metrics_json = format!("contour_metrics.level_{level_tag}.json");
        let metrics_tsv = format!("contour_metrics.level_{level_tag}.tsv");

        save_polylines_json(&poly, args.out_dir.join(&poly_json))?;
        save_polylines_tsv(
            &poly,
            args.out_dir.join(&poly_tsv),
            TsvOptions { float: float_fmt },
        )?;
        save_ridge_metrics_json(&metrics, args.out_dir.join(&metrics_json))?;
        save_ridge_metrics_tsv(
            &metrics,
            args.out_dir.join(&metrics_tsv),
            TsvOptions { float: float_fmt },
        )?;

        files.push(poly_json);
        files.push(poly_tsv);
        files.push(metrics_json);
        files.push(metrics_tsv);
    }

    Ok(files)
}

fn retain_observed_cells(mesh: &mut Mesh, signal: &[f32]) {
    if signal.iter().all(|value| value.is_finite()) {
        return;
    }
    // Heightmap cells consist of two consecutive triangles. Keep both only
    // when all four source samples exist, matching marching squares.
    let mut retained = 0;
    for start in (0..mesh.indices.len()).step_by(6) {
        if mesh.indices[start..start + 6]
            .iter()
            .all(|&vertex| signal[vertex as usize].is_finite())
        {
            mesh.indices.copy_within(start..start + 6, retained);
            retained += 6;
        }
    }
    mesh.indices.truncate(retained);
}

pub(crate) fn resolve_contour_levels(
    args: &RunArgs,
    per_gene_signal_dense: &[(String, Vec<f32>)],
) -> Result<Vec<f32>, OrchestratorError> {
    let raw = args.contour_levels.trim();
    if raw.eq_ignore_ascii_case("auto") {
        return resolve_auto_contour_levels(args, per_gene_signal_dense);
    }
    if raw.is_empty() {
        return Ok(Vec::new());
    }

    let mut levels = Vec::<f32>::new();
    for part in raw.split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        let parsed = token.parse::<f32>().map_err(|_| {
            OrchestratorError::InvalidInputOwned(format!("invalid contour level value: {token}"))
        })?;
        if !parsed.is_finite() {
            return Err(OrchestratorError::InvalidInput(
                "all contour levels must be finite",
            ));
        }
        levels.push(parsed);
    }
    if levels.is_empty() {
        return Err(OrchestratorError::InvalidInput(
            "contour levels are empty; use \"auto\" or provide numeric values",
        ));
    }
    levels.sort_by(f32::total_cmp);
    levels.dedup_by(|a, b| (*a - *b).abs() <= 1e-6);
    Ok(levels)
}

pub(crate) fn resolve_auto_contour_levels(
    args: &RunArgs,
    per_gene_signal_dense: &[(String, Vec<f32>)],
) -> Result<Vec<f32>, OrchestratorError> {
    let height_spec = build_height_spec(args)?;
    let mut p70 = Vec::<f32>::new();
    let mut p80 = Vec::<f32>::new();
    let mut p90 = Vec::<f32>::new();

    for (_, signal_dense) in per_gene_signal_dense {
        let normed = normalize_for_contours(signal_dense, height_spec);
        let mut finite_pos = normed
            .into_iter()
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect::<Vec<_>>();
        if finite_pos.is_empty() {
            finite_pos = signal_dense
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .collect::<Vec<_>>();
        }
        if finite_pos.is_empty() {
            continue;
        }
        finite_pos.sort_by(f32::total_cmp);
        p70.push(percentile_from_sorted(&finite_pos, 70.0));
        p80.push(percentile_from_sorted(&finite_pos, 80.0));
        p90.push(percentile_from_sorted(&finite_pos, 90.0));
    }

    let mut levels = vec![
        median_or_default(&mut p70, 0.2),
        median_or_default(&mut p80, 0.4),
        median_or_default(&mut p90, 0.6),
    ];
    if levels.iter().all(|v| !v.is_finite() || *v <= 0.0) {
        levels = vec![0.2, 0.4, 0.6];
    }
    levels.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    levels.dedup_by(|a, b| (*a - *b).abs() <= 1e-6);
    eprintln!(
        "[timing] contour_levels_auto levels={}",
        levels
            .iter()
            .map(|v| format!("{v:.6}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    Ok(levels)
}
