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
use crate::pipeline::signal::{build_height_spec, normalize_for_contours, percentile_from_sorted};

pub(crate) fn render_outputs(
    args: &RunArgs,
    grid: &GridMapping,
    signal_dense: &[f32],
) -> Result<(Vec<String>, Vec<f32>), OrchestratorError> {
    let t_total = Instant::now();
    let height_spec = build_height_spec(args)?;
    let normalized = (!args.no_contours || grid.hex_locations.is_some())
        .then(|| normalize_for_contours(signal_dense, height_spec));
    let levels = if args.no_contours {
        Vec::new()
    } else {
        resolve_contour_levels(
            &args.contour_levels,
            normalized.as_deref().unwrap_or_default(),
        )?
    };
    if let Some(locations) = &grid.hex_locations {
        let files = hex::render(
            args,
            grid.nx,
            locations,
            normalized.as_deref().unwrap_or_default(),
            &levels,
            height_spec,
        )?;
        return Ok((files, levels));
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
    if let Some(normed) = normalized.as_deref().filter(|_| !levels.is_empty()) {
        let t_contours = Instant::now();
        let normed_field = ScalarField::new(mesh_domain, normed)?;
        let multi = extract_contours(&normed_field, &levels)?;
        files.extend(export_contours(args, multi.contours, height_spec)?);
        log_timing("contour_pipeline", t_contours);
    }

    let contour_meta = (!levels.is_empty()).then_some(ContourMetaInput {
        levels: &levels,
        quantize: Quantize {
            grid: args.quantize_grid,
        },
    });
    let metadata = Spatial3dMetadata::from_specs(mesh_domain, height_spec, contour_meta);
    save_metadata_json(&metadata, args.out_dir.join("metadata.json"))?;

    files.push("metadata.json".to_owned());
    log_timing("render_outputs_total", t_total);
    Ok((files, levels))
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

fn resolve_contour_levels(raw: &str, normalized: &[f32]) -> Result<Vec<f32>, OrchestratorError> {
    let raw = raw.trim();
    if raw.eq_ignore_ascii_case("auto") {
        return Ok(resolve_auto_contour_levels(normalized));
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

fn resolve_auto_contour_levels(normalized: &[f32]) -> Vec<f32> {
    let mut finite: Vec<_> = normalized
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    finite.sort_unstable_by(f32::total_cmp);
    let (Some(&min), Some(&max)) = (finite.first(), finite.last()) else {
        return Vec::new();
    };
    let mut levels: Vec<_> = [70.0, 80.0, 90.0]
        .into_iter()
        .map(|p| percentile_from_sorted(&finite, p))
        .filter(|&level| level > min && level < max)
        .collect();
    levels.dedup();
    if levels.is_empty() && min < max {
        let midpoint = min.midpoint(max);
        levels.push(if midpoint > min { midpoint } else { max });
    }
    levels
}
