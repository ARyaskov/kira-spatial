use std::collections::HashSet;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use image::ExtendedColorType;
use image::codecs::webp::WebPEncoder;

use crate::cli::{HeightModeArg, LaplacianVizMode, RunArgs, SignalKind};
use crate::error::OrchestratorError;
use crate::pipeline::stats::{ColocalizeArtifacts, DomainArtifacts, SpatialStatsArtifacts};
use crate::pipeline::{
    GridMapping, build_height_spec, normalize_for_contours, percentile_from_sorted,
};

pub(crate) fn write_signal_webps(
    args: &RunArgs,
    grid: &GridMapping,
    per_gene_signal_dense: &[(String, Vec<f32>)],
    surface: &[f32],
) -> Result<Vec<String>, OrchestratorError> {
    let width = u32::try_from(grid.nx)
        .map_err(|_| OrchestratorError::InvalidInput("image width does not fit u32"))?;
    let height = u32::try_from(grid.ny)
        .map_err(|_| OrchestratorError::InvalidInput("image height does not fit u32"))?;
    let height_spec = build_height_spec(args)?;

    let mut names = HashSet::with_capacity(per_gene_signal_dense.len());
    let mut files = Vec::with_capacity(per_gene_signal_dense.len());
    let pair = (args.signal == SignalKind::CrossGradient).then_some(("pair", surface));
    let images = pair.into_iter().chain(
        per_gene_signal_dense
            .iter()
            .map(|(name, values)| (name.as_str(), values.as_slice())),
    );
    for (gene, signal_dense) in images {
        if signal_dense.len() != grid.nx * grid.ny {
            return Err(OrchestratorError::InvalidInput(
                "per-gene signal length does not match grid shape",
            ));
        }
        let signal_for_image = if args.signal == SignalKind::Laplacian && args.laplacian_sigma > 0.0
        {
            gaussian_blur_2d(signal_dense, grid.nx, grid.ny, args.laplacian_sigma)
        } else {
            signal_dense.to_vec()
        };

        let mut mapped = normalize_for_contours(&signal_for_image, height_spec);
        for value in &mut mapped {
            *value = height_spec.z_offset + height_spec.z_scale * *value;
        }
        let (vmin, vmax) = robust_range(&mapped, 0.5, 99.5);
        let denom = (vmax - vmin).max(1e-6);
        let mut t_map = vec![0.0_f32; grid.nx * grid.ny];
        for (i, &v) in mapped.iter().enumerate() {
            t_map[i] = if v.is_finite() {
                ((v - vmin) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        let flat_mapped = denom <= 1e-6 || t_map.iter().all(|&t| t <= 1e-6);
        if flat_mapped {
            t_map = sparse_positive_unit_map(signal_dense, args.height_mode);
            eprintln!(
                "[timing] gene_webp_sparse_fallback gene={} active={}",
                gene,
                t_map.iter().any(|&t| t > 0.0)
            );
        }
        let nnz = t_map.iter().filter(|&&t| t > 0.0).count();
        let sparse_ratio = nnz as f32 / (t_map.len().max(1) as f32);
        if sparse_ratio < 0.05 {
            let dilated = max_filter_radius(&t_map, grid.nx, grid.ny, 3);
            t_map = box_blur3x3(&dilated, grid.nx, grid.ny);
        }
        let (shade_values, shade_vmin, shade_denom): (Vec<f32>, f32, f32) = if flat_mapped {
            (t_map.clone(), 0.0, 1.0)
        } else {
            (mapped, vmin, denom)
        };
        let mut lap_scale = 1.0_f32;
        if args.signal == SignalKind::Laplacian {
            let mut abs_vals = signal_for_image
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .map(f32::abs)
                .filter(|v| *v > 0.0)
                .collect::<Vec<_>>();
            if !abs_vals.is_empty() {
                abs_vals.sort_by(f32::total_cmp);
                lap_scale = percentile_from_sorted(&abs_vals, 99.5).max(1e-6);
            }
        }
        let lap_edge_eps = (lap_scale * 0.01).max(1e-6);

        let mut rgb = vec![0_u8; grid.nx * grid.ny * 3];
        let light = normalize3([0.5, 0.8, 0.3]);
        let view_dir = [0.0_f32, 0.0, 1.0];
        let slope_p90 =
            estimate_slope_p90(&shade_values, grid.nx, grid.ny, shade_vmin, shade_denom);
        let slope_gain = (0.22 / slope_p90.max(1e-4)).clamp(1.0, 80.0);
        let z_exag = (args.z_scale.max(1e-3) * 0.20 * slope_gain).clamp(0.5, 4096.0);
        eprintln!(
            "[timing] gene_webp_shading gene={} slope_p90={:.6} z_exag={:.3}",
            gene, slope_p90, z_exag
        );
        for y in 0..grid.ny {
            for x in 0..grid.nx {
                let i = y * grid.nx + x;
                if !signal_for_image[i].is_finite() {
                    rgb[i * 3..i * 3 + 3].copy_from_slice(&[20, 20, 24]);
                    continue;
                }
                let t = t_map[i];
                let zero_cross = args.signal == SignalKind::Laplacian
                    && args.laplacian_viz != LaplacianVizMode::Diverging
                    && has_zero_crossing(&signal_for_image, grid.nx, grid.ny, x, y, lap_edge_eps);
                let base = if args.signal == SignalKind::Laplacian {
                    match args.laplacian_viz {
                        LaplacianVizMode::ZeroCrossings => {
                            if zero_cross {
                                [0.95, 0.96, 0.99]
                            } else {
                                [0.10, 0.11, 0.13]
                            }
                        }
                        LaplacianVizMode::Diverging | LaplacianVizMode::Both => {
                            let s = (signal_for_image[i] / lap_scale).clamp(-1.0, 1.0);
                            let mut c = laplacian_diverging_colormap(s, t);
                            if args.laplacian_viz == LaplacianVizMode::Both && zero_cross {
                                c = lerp3(c, [0.98, 0.98, 1.0], 0.55);
                            }
                            c
                        }
                    }
                } else {
                    let t_vis = ((1.0 + 40.0 * t).ln() / (1.0 + 40.0_f32).ln()).clamp(0.0, 1.0);
                    viewer_colormap_f32(t_vis, 0.9)
                };
                let h_l = normalized_height_at(
                    &shade_values,
                    grid.nx,
                    grid.ny,
                    x.saturating_sub(1),
                    y,
                    shade_vmin,
                    shade_denom,
                );
                let h_r = normalized_height_at(
                    &shade_values,
                    grid.nx,
                    grid.ny,
                    (x + 1).min(grid.nx.saturating_sub(1)),
                    y,
                    shade_vmin,
                    shade_denom,
                );
                let h_d = normalized_height_at(
                    &shade_values,
                    grid.nx,
                    grid.ny,
                    x,
                    y.saturating_sub(1),
                    shade_vmin,
                    shade_denom,
                );
                let h_u = normalized_height_at(
                    &shade_values,
                    grid.nx,
                    grid.ny,
                    x,
                    (y + 1).min(grid.ny.saturating_sub(1)),
                    shade_vmin,
                    shade_denom,
                );
                let dzdx = (h_r - h_l) * z_exag;
                let dzdy = (h_u - h_d) * z_exag;
                let n = normalize3([-dzdx, -dzdy, 1.0]);

                let lambert = dot3(n, light).max(0.0);
                let half_vec = normalize3([
                    light[0] + view_dir[0],
                    light[1] + view_dir[1],
                    light[2] + view_dir[2],
                ]);
                let spec = dot3(n, half_vec).max(0.0).powf(32.0) * 0.18;
                let fresnel = (1.0 - dot3(n, view_dir).max(0.0)).powf(3.0) * 0.2;
                let shade = if args.signal == SignalKind::Laplacian
                    && args.laplacian_viz == LaplacianVizMode::ZeroCrossings
                {
                    1.0
                } else {
                    (0.16 + lambert * 1.45 + spec * 1.1 + fresnel * 0.6).clamp(0.0, 2.2)
                };

                let lit = [
                    (base[0] * shade).clamp(0.0, 1.0),
                    (base[1] * shade).clamp(0.0, 1.0),
                    (base[2] * shade).clamp(0.0, 1.0),
                ];
                let off = i * 3;
                rgb[off] = (lit[0] * 255.0).clamp(0.0, 255.0).round() as u8;
                rgb[off + 1] = (lit[1] * 255.0).clamp(0.0, 255.0).round() as u8;
                rgb[off + 2] = (lit[2] * 255.0).clamp(0.0, 255.0).round() as u8;
            }
        }

        let stem = sanitize_gene_filename(gene);
        let mut file = if pair.is_some() {
            "pair.webp".to_owned()
        } else {
            format!("gene.{stem}.webp")
        };
        let mut suffix = 2;
        while !names.insert(file.clone()) {
            file = format!("gene.{stem}.{suffix}.webp");
            suffix += 1;
        }
        save_lossless_webp(&args.out_dir.join(&file), &rgb, width, height)?;
        files.push(file);
    }
    Ok(files)
}

fn save_lossless_webp(
    path: &Path,
    rgb: &[u8],
    width: u32,
    height: u32,
) -> Result<(), OrchestratorError> {
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let encoder = WebPEncoder::new_lossless(writer);
    encoder.encode(rgb, width, height, ExtendedColorType::Rgb8)?;
    Ok(())
}

fn sanitize_gene_filename(gene: &str) -> String {
    let mut out = String::with_capacity(gene.len());
    for ch in gene.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "gene".to_string()
    } else {
        out
    }
}

fn viewer_colormap_f32(t_in: f32, gamma: f32) -> [f32; 3] {
    let t = t_in.clamp(0.0, 1.0).powf(gamma.max(0.05));
    let c0 = [0.12_f32, 0.19, 0.72];
    let c1 = [0.11_f32, 0.72, 0.71];
    let c2 = [0.97_f32, 0.90, 0.23];
    let c3 = [0.86_f32, 0.12, 0.14];
    if t < 0.33 {
        lerp3(c0, c1, t / 0.33)
    } else if t < 0.66 {
        lerp3(c1, c2, (t - 0.33) / 0.33)
    } else {
        lerp3(c2, c3, (t - 0.66) / 0.34)
    }
}

fn laplacian_diverging_colormap(signed_norm: f32, amp: f32) -> [f32; 3] {
    let s = signed_norm.clamp(-1.0, 1.0);
    let a = s.abs().powf(0.85);
    let amp_gain = (0.35 + 0.65 * amp.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let neutral = [0.44_f32, 0.45, 0.48];
    let neg = [0.12_f32, 0.37, 0.94];
    let pos = [0.95_f32, 0.22, 0.18];
    let target = if s < 0.0 { neg } else { pos };
    lerp3(neutral, target, (a * amp_gain).clamp(0.0, 1.0))
}

fn has_zero_crossing(field: &[f32], nx: usize, ny: usize, x: usize, y: usize, eps: f32) -> bool {
    if nx == 0 || ny == 0 {
        return false;
    }
    let i = y * nx + x;
    let c = field[i];
    if !c.is_finite() {
        return false;
    }
    let check_neighbor = |xx: usize, yy: usize| -> bool {
        let n = field[yy * nx + xx];
        n.is_finite() && ((c > eps && n < -eps) || (c < -eps && n > eps))
    };
    let xl = x.saturating_sub(1);
    let xr = (x + 1).min(nx.saturating_sub(1));
    let yd = y.saturating_sub(1);
    let yu = (y + 1).min(ny.saturating_sub(1));
    check_neighbor(xl, y) || check_neighbor(xr, y) || check_neighbor(x, yd) || check_neighbor(x, yu)
}

fn gaussian_blur_2d(src: &[f32], nx: usize, ny: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 || nx == 0 || ny == 0 || src.is_empty() {
        return src.to_vec();
    }
    let radius = ((sigma * 3.0).ceil() as usize).min(nx.max(ny));
    if radius == 0 {
        return src.to_vec();
    }
    let mut kernel = Vec::<f32>::with_capacity(radius * 2 + 1);
    let mut sum = 0.0_f32;
    for k in 0..=(radius * 2) {
        let dx = (k as isize - radius as isize) as f32;
        let w = (-0.5 * (dx / sigma).powi(2)).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum.max(1e-12);
    }

    // Separable convolution of both the observed values and their support.
    let mut tmp = vec![(0.0_f32, 0.0_f32); src.len()];
    for y in 0..ny {
        for x in 0..nx {
            let mut sum = 0.0_f32;
            let mut support = 0.0_f32;
            for (k, &weight) in kernel.iter().enumerate() {
                let off = k as isize - radius as isize;
                let xx = (x as isize + off).clamp(0, nx as isize - 1) as usize;
                let value = src[y * nx + xx];
                if value.is_finite() {
                    sum += value * weight;
                    support += weight;
                }
            }
            tmp[y * nx + x] = (sum, support);
        }
    }

    let mut out = vec![f32::NAN; src.len()];
    for y in 0..ny {
        for x in 0..nx {
            let index = y * nx + x;
            if !src[index].is_finite() {
                continue;
            }
            let mut sum = 0.0_f32;
            let mut support = 0.0_f32;
            for (k, &weight) in kernel.iter().enumerate() {
                let off = k as isize - radius as isize;
                let yy = (y as isize + off).clamp(0, ny as isize - 1) as usize;
                let (row_sum, row_support) = tmp[yy * nx + x];
                sum += row_sum * weight;
                support += row_support * weight;
            }
            out[index] = sum / support;
        }
    }
    out
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let s = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * s,
        a[1] + (b[1] - a[1]) * s,
        a[2] + (b[2] - a[2]) * s,
    ]
}

fn normalized_height_at(
    mapped: &[f32],
    nx: usize,
    ny: usize,
    x: usize,
    y: usize,
    vmin: f32,
    denom: f32,
) -> f32 {
    let xx = x.min(nx.saturating_sub(1));
    let yy = y.min(ny.saturating_sub(1));
    let v = mapped[yy * nx + xx];
    if v.is_finite() {
        ((v - vmin) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn estimate_slope_p90(mapped: &[f32], nx: usize, ny: usize, vmin: f32, denom: f32) -> f32 {
    if nx == 0 || ny == 0 {
        return 0.0;
    }
    let mut mags = Vec::<f32>::with_capacity(nx.saturating_mul(ny));
    for y in 0..ny {
        for x in 0..nx {
            let h_l = normalized_height_at(mapped, nx, ny, x.saturating_sub(1), y, vmin, denom);
            let h_r = normalized_height_at(
                mapped,
                nx,
                ny,
                (x + 1).min(nx.saturating_sub(1)),
                y,
                vmin,
                denom,
            );
            let h_d = normalized_height_at(mapped, nx, ny, x, y.saturating_sub(1), vmin, denom);
            let h_u = normalized_height_at(
                mapped,
                nx,
                ny,
                x,
                (y + 1).min(ny.saturating_sub(1)),
                vmin,
                denom,
            );
            let dx = h_r - h_l;
            let dy = h_u - h_d;
            mags.push((dx * dx + dy * dy).sqrt());
        }
    }
    if mags.is_empty() {
        return 0.0;
    }
    mags.sort_by(f32::total_cmp);
    percentile_from_sorted(&mags, 90.0)
}

fn max_filter_radius(src: &[f32], nx: usize, ny: usize, radius: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; src.len()];
    for y in 0..ny {
        for x in 0..nx {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(nx.saturating_sub(1));
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(ny.saturating_sub(1));
            let mut m = 0.0_f32;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    m = m.max(src[yy * nx + xx]);
                }
            }
            out[y * nx + x] = m;
        }
    }
    out
}

fn box_blur3x3(src: &[f32], nx: usize, ny: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; src.len()];
    for y in 0..ny {
        for x in 0..nx {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(ny.saturating_sub(1));
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(nx.saturating_sub(1));
            let mut sum = 0.0_f32;
            let mut n = 0_u32;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    sum += src[yy * nx + xx];
                    n += 1;
                }
            }
            out[y * nx + x] = if n > 0 { sum / n as f32 } else { 0.0 };
        }
    }
    out
}

fn robust_range(values: &[f32], lo_pct: f32, hi_pct: f32) -> (f32, f32) {
    let mut finite = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect::<Vec<_>>();
    if finite.is_empty() {
        return (0.0, 1.0);
    }
    finite.sort_by(f32::total_cmp);
    let n = finite.len();
    let lo_i = ((lo_pct.clamp(0.0, 100.0) / 100.0) * (n.saturating_sub(1) as f32)).round() as usize;
    let hi_i = ((hi_pct.clamp(0.0, 100.0) / 100.0) * (n.saturating_sub(1) as f32)).round() as usize;
    let lo = finite[lo_i.min(n - 1)];
    let hi = finite[hi_i.min(n - 1)].max(lo + 1e-6);
    (lo, hi)
}

fn sparse_positive_unit_map(values: &[f32], mode: HeightModeArg) -> Vec<f32> {
    let transformed: Vec<f32> = values
        .iter()
        .copied()
        .map(|v| {
            if !v.is_finite() {
                return 0.0;
            }
            let base = match mode {
                HeightModeArg::Raw | HeightModeArg::Signed => v,
                HeightModeArg::Abs => v.abs(),
            };
            if base.is_finite() && base > 0.0 {
                base
            } else {
                0.0
            }
        })
        .collect();

    let mut nz = transformed
        .iter()
        .copied()
        .filter(|v| *v > 0.0 && v.is_finite())
        .collect::<Vec<_>>();
    if nz.is_empty() {
        return vec![0.0; values.len()];
    }
    nz.sort_by(f32::total_cmp);
    let lo = percentile_from_sorted(&nz, 5.0);
    let hi = percentile_from_sorted(&nz, 99.5).max(lo + 1e-6);
    let scale = (hi - lo).max(1e-6);
    transformed
        .into_iter()
        .map(|v| {
            if v > 0.0 {
                ((v - lo) / scale).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect()
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

// ---------------------------------------------------------------------------
// Spatial-statistics and spatial-domain artifact rendering
// ---------------------------------------------------------------------------

pub(crate) fn write_spatial_stats_outputs(
    args: &RunArgs,
    stats: &SpatialStatsArtifacts,
) -> Result<Vec<&'static str>, OrchestratorError> {
    let width = u32::try_from(stats.nx)
        .map_err(|_| OrchestratorError::InvalidInput("stats image width does not fit u32"))?;
    let height = u32::try_from(stats.ny)
        .map_err(|_| OrchestratorError::InvalidInput("stats image height does not fit u32"))?;

    let json = serde_json::to_string_pretty(&stats.global)?;
    std::fs::write(args.out_dir.join("spatial_stats.json"), json)?;

    let z_getis = render_diverging(&stats.getis_z, stats.nx, stats.ny);
    save_lossless_webp(
        &args.out_dir.join("spatial.getis_gstar_z.webp"),
        &z_getis,
        width,
        height,
    )?;

    // Significant hot/cold spots: Getis-Ord z sign gated by BH-q < 0.05.
    let hotspots = render_significant(&stats.getis_z, &stats.getis_q, stats.nx, stats.ny, 0.05);
    save_lossless_webp(
        &args.out_dir.join("spatial.getis_hotspots.webp"),
        &hotspots,
        width,
        height,
    )?;

    let mut files = vec![
        "spatial_stats.json",
        "spatial.getis_gstar_z.webp",
        "spatial.getis_hotspots.webp",
    ];
    if let Some(local) = &stats.local_moran {
        let z_moran = render_diverging(&local.z, stats.nx, stats.ny);
        save_lossless_webp(
            &args.out_dir.join("spatial.local_moran_z.webp"),
            &z_moran,
            width,
            height,
        )?;

        files.push("spatial.local_moran_z.webp");
    }
    if let Some(classes) = &stats.moran_clusters {
        let palette = [
            [41, 41, 46],
            [230, 41, 31],
            [31, 107, 237],
            [247, 157, 43],
            [125, 73, 181],
        ];
        let rgb: Vec<_> = classes
            .iter()
            .flat_map(|&class| palette[class as usize])
            .collect();
        save_lossless_webp(
            &args.out_dir.join("spatial.local_moran_clusters.webp"),
            &rgb,
            width,
            height,
        )?;
        files.push("spatial.local_moran_clusters.webp");
    }

    let inference = match (
        stats.global.global_moran_p_value,
        stats.global.global_moran_z_score,
    ) {
        (Some(p), Some(z)) => format!("p = {p:.4}, z = {z:.3}"),
        _ => "permutation inference unavailable".to_owned(),
    };
    eprintln!(
        "[stats] global Moran's I = {} ({inference}); Geary's C = {}; locally significant bins (q<0.05) = {}",
        stats
            .global
            .global_moran_i
            .map_or_else(|| "undefined".to_owned(), |v| format!("{v:.4}")),
        stats
            .global
            .global_geary_c
            .map_or_else(|| "undefined".to_owned(), |v| format!("{v:.4}")),
        stats.global.n_local_significant_q05,
    );
    Ok(files)
}

pub(crate) fn write_domains_outputs(
    args: &RunArgs,
    dom: &DomainArtifacts,
) -> Result<(), OrchestratorError> {
    let width = u32::try_from(dom.nx)
        .map_err(|_| OrchestratorError::InvalidInput("domain image width does not fit u32"))?;
    let height = u32::try_from(dom.ny)
        .map_err(|_| OrchestratorError::InvalidInput("domain image height does not fit u32"))?;

    let json = serde_json::to_string_pretty(&dom.summary)?;
    std::fs::write(args.out_dir.join("domains.json"), json)?;

    let rgb = render_labels(&dom.labels_plus1, dom.nx, dom.ny);
    save_lossless_webp(&args.out_dir.join("domains.webp"), &rgb, width, height)?;

    eprintln!(
        "[domains] {} domains (modularity = {:.4}, passes = {}, resolution = {:.2})",
        dom.summary.n_communities,
        dom.summary.modularity,
        dom.summary.passes,
        dom.summary.resolution
    );
    Ok(())
}

pub(crate) fn write_colocalize_outputs(
    args: &RunArgs,
    coloc: &ColocalizeArtifacts,
) -> Result<Vec<&'static str>, OrchestratorError> {
    let width = u32::try_from(coloc.nx)
        .map_err(|_| OrchestratorError::InvalidInput("coloc image width does not fit u32"))?;
    let height = u32::try_from(coloc.ny)
        .map_err(|_| OrchestratorError::InvalidInput("coloc image height does not fit u32"))?;

    let json = serde_json::to_string_pretty(&coloc.summary)?;
    std::fs::write(args.out_dir.join("colocalize.json"), json)?;

    let mut files = vec!["colocalize.json"];
    if let Some(local) = &coloc.local {
        // Local bivariate-Moran z (red = local co-clustering, blue = local segregation).
        let z = render_diverging(&local.z, coloc.nx, coloc.ny);
        save_lossless_webp(
            &args.out_dir.join("colocalize.local_z.webp"),
            &z,
            width,
            height,
        )?;

        // Significant local deviation from the permutation null (BH-q < 0.05).
        let sig = render_significant(&local.z, &local.q, coloc.nx, coloc.ny, 0.05);
        save_lossless_webp(
            &args.out_dir.join("colocalize.significant.webp"),
            &sig,
            width,
            height,
        )?;

        files.extend(["colocalize.local_z.webp", "colocalize.significant.webp"]);
    }

    let inference = match (coloc.summary.global_p_value, coloc.summary.global_z_score) {
        (Some(p), Some(z)) => format!("p = {p:.4}, z = {z:.3}"),
        _ => "permutation inference unavailable".to_owned(),
    };
    eprintln!(
        "[colocalize] {} vs {}: bivariate Moran = {} ({inference}), local BH-q<0.05 bins = {}",
        coloc.summary.gene_a,
        coloc.summary.gene_b,
        coloc
            .summary
            .global_bivariate_moran_r
            .map_or_else(|| "undefined".to_owned(), |v| format!("{v:.4}")),
        coloc.summary.n_local_significant_q05,
    );
    Ok(files)
}

/// Symmetric blue–white–red diverging colormap of a z-score field. Cells that
/// are exactly 0 (empty/no-data after scatter) render as neutral grey.
fn render_diverging(dense: &[f32], nx: usize, ny: usize) -> Vec<u8> {
    let mut absvals = dense
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v != 0.0)
        .map(f32::abs)
        .collect::<Vec<_>>();
    let scale = if absvals.is_empty() {
        1.0
    } else {
        absvals.sort_by(f32::total_cmp);
        percentile_from_sorted(&absvals, 99.0).max(1e-6)
    };
    let neg = [0.13_f32, 0.40, 0.92];
    let mid = [0.96_f32, 0.96, 0.96];
    let pos = [0.86_f32, 0.15, 0.13];
    let bg = [0.10_f32, 0.10, 0.12];

    let mut rgb = vec![0_u8; nx * ny * 3];
    for (i, &v) in dense[..nx * ny].iter().enumerate() {
        let c = if !v.is_finite() || v == 0.0 {
            bg
        } else {
            let t = (v / scale).clamp(-1.0, 1.0);
            if t < 0.0 {
                lerp3(mid, neg, -t)
            } else {
                lerp3(mid, pos, t)
            }
        };
        let off = i * 3;
        rgb[off] = (c[0] * 255.0).clamp(0.0, 255.0).round() as u8;
        rgb[off + 1] = (c[1] * 255.0).clamp(0.0, 255.0).round() as u8;
        rgb[off + 2] = (c[2] * 255.0).clamp(0.0, 255.0).round() as u8;
    }
    rgb
}

/// Hot (z>0) / cold (z<0) spots that pass the BH-q threshold; non-significant
/// or empty cells render as dark grey.
fn render_significant(z: &[f32], q: &[f32], nx: usize, ny: usize, q_thresh: f32) -> Vec<u8> {
    let hot = [0.90_f32, 0.16, 0.12];
    let cold = [0.12_f32, 0.42, 0.93];
    let ns = [0.16_f32, 0.16, 0.18];
    let mut rgb = vec![0_u8; nx * ny * 3];
    for i in 0..nx * ny {
        let zi = z[i];
        let qi = q[i];
        let c = if zi.is_finite() && zi != 0.0 && qi.is_finite() && qi < q_thresh {
            if zi > 0.0 { hot } else { cold }
        } else {
            ns
        };
        let off = i * 3;
        rgb[off] = (c[0] * 255.0).round() as u8;
        rgb[off + 1] = (c[1] * 255.0).round() as u8;
        rgb[off + 2] = (c[2] * 255.0).round() as u8;
    }
    rgb
}

/// Categorical label colours; label 0 (background/empty) renders dark.
fn render_labels(labels_plus1: &[f32], nx: usize, ny: usize) -> Vec<u8> {
    let bg = [0.08_f32, 0.08, 0.10];
    let mut rgb = vec![0_u8; nx * ny * 3];
    for (i, &label) in labels_plus1[..nx * ny].iter().enumerate() {
        let lbl = label.round() as i64;
        let c = if lbl <= 0 {
            bg
        } else {
            categorical_color((lbl - 1) as u32)
        };
        let off = i * 3;
        rgb[off] = (c[0] * 255.0).round() as u8;
        rgb[off + 1] = (c[1] * 255.0).round() as u8;
        rgb[off + 2] = (c[2] * 255.0).round() as u8;
    }
    rgb
}

/// Deterministic distinct colour per category via golden-ratio hue spacing.
fn categorical_color(idx: u32) -> [f32; 3] {
    let golden = 0.618_034_f32;
    let hue = (idx as f32 * golden).fract();
    hsv_to_rgb(hue, 0.62, 0.92)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match (i as i32).rem_euclid(6) {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}
