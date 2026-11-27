use kira_spatial_3d::{
    ComputeBackend, ComputeConfig, HeightMapSpec, HeightMode, Normalization, NormalizeOptions,
    normalize,
};
use kira_spatial_core as kcore;
use rayon::prelude::*;

use crate::cli::{HeightModeArg, NormalizationArg, RunArgs, SignalKind};
use crate::error::OrchestratorError;

fn sanitize(v: f32) -> f32 {
    if v.is_finite() {
        if v == 0.0 { 0.0 } else { v }
    } else {
        0.0
    }
}

/// LoG-style pre-smoothing for noise-sensitive second-order operators. Returns
/// `None` when `sigma <= 0` so the caller can use the original field without an
/// extra allocation; otherwise a Gaussian-smoothed copy (std `sigma` cells).
fn maybe_presmooth<'a>(
    field: &kcore::Field<'a>,
    grid: &kcore::GridIndex,
    sigma: f32,
) -> Result<Option<kcore::Field<'a>>, OrchestratorError> {
    if sigma.is_finite() && sigma > 0.0 {
        Ok(Some(field.gaussian_smooth(grid, sigma, false)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn percentile_from_sorted(sorted: &[f32], pct: f32) -> f32 {
    // Linear interpolation between adjacent ranks — must match
    // `kira-spatial-3d::Normalization::Percentile` (NumPy default) so auto
    // contour-level seeds align with the 3d crate's own percentile pipeline.
    if sorted.is_empty() {
        return f32::NAN;
    }
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let rank = (pct.clamp(0.0, 100.0) / 100.0) * (n - 1) as f32;
    let k_lo = rank.floor() as usize;
    let k_hi = (k_lo + 1).min(n - 1);
    let frac = rank - k_lo as f32;
    let low = sorted[k_lo];
    let high = sorted[k_hi];
    low + frac * (high - low)
}

pub(crate) fn median_or_default(values: &mut [f32], default: f32) -> f32 {
    if values.is_empty() {
        return default;
    }
    values.sort_by(f32::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

pub(crate) fn build_height_spec(args: &RunArgs) -> Result<HeightMapSpec, OrchestratorError> {
    if !args.z_scale.is_finite() || !args.z_offset.is_finite() {
        return Err(OrchestratorError::InvalidInput(
            "height scale and offset must be finite",
        ));
    }
    let compute = if args.scalar {
        ComputeConfig {
            backend: ComputeBackend::Scalar,
        }
    } else {
        ComputeConfig::default()
    };
    Ok(HeightMapSpec {
        mode: map_height_mode(args.height_mode),
        normalization: map_normalization(args)?,
        z_scale: args.z_scale,
        z_offset: args.z_offset,
        compute,
    })
}
pub(crate) fn find_gene_id(
    features: &[kira_spatial_io::FeatureRow],
    gene: &str,
) -> Result<u32, OrchestratorError> {
    let index = crate::feature_key::resolve_feature(
        gene,
        features
            .iter()
            .map(|feature| crate::feature_key::FeatureKey {
                id: &feature.feature_id,
                name: &feature.gene_name,
                feature_type: &feature.feature_type,
            }),
    )?;
    Ok(features[index].gene_id)
}

use super::grid::{AnalysisIndex, Lattice, hex_neighbors};

pub(crate) fn scale_spatial_signal(kind: SignalKind, step: f32, signal: &mut [f32]) {
    let scale = match kind {
        SignalKind::Gradient | SignalKind::GradMag | SignalKind::Curvature => step.recip(),
        SignalKind::Laplacian
        | SignalKind::Divergence
        | SignalKind::Curl
        | SignalKind::HessianRidge
        | SignalKind::HessianValley
        | SignalKind::CrossGradient => (step * step).recip(),
        SignalKind::DistanceTransform => step,
        // Scale-normalized LoG (gamma = 1), coherence, labels and counts
        // retain their output units under an isotropic change of cell pitch.
        _ => return,
    };
    if scale != 1.0 {
        for value in signal {
            *value *= scale;
        }
    }
}

pub(crate) fn compute_signal(
    signal: SignalKind,
    analysis: Option<&AnalysisIndex>,
    lattice: Lattice,
    gene_field: &kcore::Field<'_>,
    other_field: Option<&kcore::Field<'_>>,
    pre_smooth_sigma: f32,
    fractal_window: u32,
) -> Result<Vec<f32>, OrchestratorError> {
    if signal == SignalKind::Raw {
        return Ok(gene_field
            .values()
            .par_iter()
            .copied()
            .map(sanitize)
            .collect());
    }
    let AnalysisIndex { grid, tiles: plan } = analysis.ok_or(OrchestratorError::InvalidInput(
        "spatial signal requires a grid index",
    ))?;
    if lattice == Lattice::VisiumHex {
        return hex_signal(signal, grid, gene_field, other_field);
    }
    match signal {
        SignalKind::Raw => unreachable!("raw signal handled before grid setup"),
        SignalKind::Gradient | SignalKind::GradMag => {
            let grad = gene_field.gradient(
                grid,
                plan,
                kcore::GradientConfig::default(),
                kcore::OpsConfig::default(),
            )?;

            Ok((0..gene_field.len())
                .into_par_iter()
                .map(|i| {
                    let gx = grad.gx.values()[i];
                    let gy = grad.gy.values()[i];
                    let m = (gx.mul_add(gx, gy * gy)).sqrt();
                    sanitize(m)
                })
                .collect())
        }
        SignalKind::Laplacian => {
            let smoothed = maybe_presmooth(gene_field, grid, pre_smooth_sigma)?;
            let base = smoothed.as_ref().unwrap_or(gene_field);
            let lap = base.laplacian(
                grid,
                plan,
                kcore::LaplacianConfig::default(),
                kcore::OpsConfig::default(),
            )?;
            Ok(lap.values().par_iter().copied().map(sanitize).collect())
        }
        SignalKind::StructureTensor => {
            let st = gene_field.structure_tensor(
                grid,
                plan,
                kcore::StructureTensorConfig::default(),
                kcore::OpsConfig::default(),
            )?;
            Ok(st
                .coherence
                .values()
                .par_iter()
                .copied()
                .map(sanitize)
                .collect())
        }
        SignalKind::Divergence => {
            let smoothed = maybe_presmooth(gene_field, grid, pre_smooth_sigma)?;
            let base = smoothed.as_ref().unwrap_or(gene_field);
            let div = base.divergence_of_gradient(
                grid,
                plan,
                kcore::EdgeMode::OneSided,
                kcore::OpsConfig::default(),
            )?;
            Ok(div.values().par_iter().copied().map(sanitize).collect())
        }
        SignalKind::Curl => {
            let curl = gene_field.curl_of_gradient(
                grid,
                plan,
                kcore::EdgeMode::OneSided,
                kcore::OpsConfig::default(),
            )?;
            Ok(curl.values().par_iter().copied().map(sanitize).collect())
        }
        SignalKind::DistanceTransform => {
            let dt = gene_field.distance_transform(
                grid,
                kcore::DistanceThreshold::Quantile(0.5),
                false,
            )?;
            Ok(dt.values().par_iter().copied().map(sanitize).collect())
        }
        SignalKind::Curvature => {
            let smoothed = maybe_presmooth(gene_field, grid, pre_smooth_sigma)?;
            let base = smoothed.as_ref().unwrap_or(gene_field);
            let curv = base.boundary_curvature(
                grid,
                plan,
                kcore::EdgeMode::OneSided,
                1e-6,
                kcore::OpsConfig::default(),
            )?;
            Ok(curv.values().par_iter().copied().map(sanitize).collect())
        }
        SignalKind::HessianRidge | SignalKind::HessianValley => {
            let feature = match signal {
                SignalKind::HessianRidge => kcore::HessianFeature::Ridge,
                SignalKind::HessianValley => kcore::HessianFeature::Valley,
                _ => unreachable!(),
            };
            let smoothed = maybe_presmooth(gene_field, grid, pre_smooth_sigma)?;
            let base = smoothed.as_ref().unwrap_or(gene_field);
            let h = base.hessian_feature(
                grid,
                plan,
                kcore::HessianConfig {
                    edge_mode: kcore::EdgeMode::OneSided,
                    feature,
                },
                kcore::OpsConfig::default(),
            )?;
            Ok(h.values().par_iter().copied().map(sanitize).collect())
        }
        SignalKind::FractalDimension => {
            let frac = gene_field.fractal_dimension(
                grid,
                kcore::FractalDimensionConfig {
                    threshold: kcore::DistanceThreshold::Quantile(0.5),
                    include_masked: false,
                    window: if fractal_window > 0 {
                        Some(fractal_window)
                    } else {
                        None
                    },
                },
            )?;
            Ok(frac
                .field
                .values()
                .par_iter()
                .copied()
                .map(sanitize)
                .collect())
        }
        SignalKind::Skeletonization => {
            let sk = gene_field.skeletonize(
                grid,
                kcore::SkeletonConfig {
                    threshold: kcore::DistanceThreshold::Quantile(0.5),
                    include_masked: false,
                    ..kcore::SkeletonConfig::default()
                },
            )?;
            Ok(sk
                .image
                .values()
                .par_iter()
                .copied()
                .map(sanitize)
                .collect())
        }
        SignalKind::Diffusion => {
            let out = gene_field.diffuse(
                grid,
                plan,
                kcore::DiffusionConfig {
                    alpha: 0.2,
                    steps: 8,
                    edge_mode: kcore::EdgeMode::OneSided,
                    include_masked: false,
                },
            )?;
            Ok(out.values().par_iter().copied().map(sanitize).collect())
        }
        SignalKind::MultiscaleLog => {
            let log = gene_field.multiscale_log(
                grid,
                plan,
                &[1, 2, 4, 8],
                kcore::MultiScaleLogConfig::default(),
            )?;
            let mut out = vec![0.0_f32; gene_field.len()];
            for (i, dst) in out.iter_mut().enumerate() {
                let mut best = 0.0_f32;
                for resp in &log.responses {
                    let v = resp.values()[i].abs();
                    if v > best {
                        best = v;
                    }
                }
                *dst = sanitize(best);
            }
            Ok(out)
        }
        SignalKind::CrossGradient => {
            let other = other_field.ok_or(OrchestratorError::InvalidInput(
                "cross-gradient requires two fields (provide at least two values in --genes)",
            ))?;
            let cg = gene_field.cross_gradient(
                other,
                grid,
                plan,
                kcore::EdgeMode::OneSided,
                kcore::OpsConfig::default(),
            )?;
            Ok(cg.values().par_iter().copied().map(sanitize).collect())
        }
    }
}

fn hex_signal(
    kind: SignalKind,
    grid: &kcore::GridIndex,
    field: &kcore::Field<'_>,
    other: Option<&kcore::Field<'_>>,
) -> Result<Vec<f32>, OrchestratorError> {
    if !matches!(
        kind,
        SignalKind::Gradient | SignalKind::GradMag | SignalKind::CrossGradient
    ) {
        return Err(OrchestratorError::InvalidInput(
            "this signal requires a square lattice; Visium hex supports raw, gradient and cross-gradient",
        ));
    }
    if kind == SignalKind::CrossGradient && other.is_none() {
        return Err(OrchestratorError::InvalidInput(
            "cross-gradient requires two fields",
        ));
    }
    (0..field.len())
        .into_par_iter()
        .map(|i| {
            if !grid.bin_is_valid(i as u32) {
                return Ok(0.0);
            }
            let neighbors = hex_neighbors(grid, i as u32)?;
            let (gx, gy) = hex_gradient(field.values(), i, neighbors);
            let signal = if let Some(other) = other {
                let (hx, hy) = hex_gradient(other.values(), i, neighbors);
                (gx * hy - gy * hx).abs()
            } else {
                gx.hypot(gy)
            };
            Ok(sanitize(signal as f32))
        })
        .collect()
}

fn hex_gradient(
    values: &[f32],
    center: usize,
    neighbors: [(Option<u32>, i32, i32); 6],
) -> (f64, f64) {
    // Least-squares derivative in spot-pitch units on a staggered array.
    let (mut xx, mut xy, mut yy, mut bx, mut by) = (0.0_f64, 0.0, 0.0, 0.0, 0.0);
    let center = f64::from(values[center]);
    for (neighbor, dx, dy) in neighbors {
        if let Some(neighbor) = neighbor {
            let x = f64::from(dx) * 0.5;
            let y = f64::from(dy) * (3.0_f64.sqrt() * 0.5);
            let delta = f64::from(values[neighbor as usize]) - center;
            xx += x * x;
            xy += x * y;
            yy += y * y;
            bx += x * delta;
            by += y * delta;
        }
    }
    let determinant = xx * yy - xy * xy;
    if determinant > 1e-12 {
        (
            (yy * bx - xy * by) / determinant,
            (xx * by - xy * bx) / determinant,
        )
    } else if xx + yy > 0.0 {
        (bx / (xx + yy), by / (xx + yy))
    } else {
        (0.0, 0.0)
    }
}

pub(crate) fn normalize_for_contours(signal_dense: &[f32], spec: HeightMapSpec) -> Vec<f32> {
    let transformed: Vec<f32> = signal_dense
        .par_iter()
        .map(|&v| {
            if !v.is_finite() {
                return f32::NAN;
            }
            // HeightMode is #[non_exhaustive]; only Abs transforms here.
            match spec.mode {
                HeightMode::Abs => v.abs(),
                _ => v,
            }
        })
        .collect();

    let mut normalized = normalize(
        &transformed,
        NormalizeOptions {
            policy: spec.normalization,
        },
    );
    for (value, &source) in normalized.iter_mut().zip(signal_dense) {
        if !source.is_finite() {
            *value = f32::NAN;
        }
    }
    normalized
}

fn map_height_mode(mode: HeightModeArg) -> HeightMode {
    match mode {
        HeightModeArg::Raw => HeightMode::Raw,
        HeightModeArg::Abs => HeightMode::Abs,
        HeightModeArg::Signed => HeightMode::Signed,
    }
}

fn map_normalization(args: &RunArgs) -> Result<Normalization, OrchestratorError> {
    let policy = match args.normalization {
        NormalizationArg::None => Normalization::None,
        NormalizationArg::Minmax => Normalization::MinMax { clip: None },
        NormalizationArg::Robustz => Normalization::RobustZ { clip_z: None },
        NormalizationArg::Percentile => {
            if !args.percentile_lo.is_finite() || !args.percentile_hi.is_finite() {
                return Err(OrchestratorError::InvalidInput(
                    "percentile_lo/percentile_hi must be finite",
                ));
            }
            if !(0.0..=100.0).contains(&args.percentile_lo)
                || !(0.0..=100.0).contains(&args.percentile_hi)
                || args.percentile_lo >= args.percentile_hi
            {
                return Err(OrchestratorError::InvalidInput(
                    "percentile bounds must satisfy 0<=lo<hi<=100",
                ));
            }
            Normalization::Percentile {
                lo: args.percentile_lo,
                hi: args.percentile_hi,
            }
        }
    };
    kira_spatial_3d::validate_normalization(&policy)?;
    Ok(policy)
}

#[cfg(test)]
mod tests {
    use super::{compute_signal, scale_spatial_signal};
    use crate::cli::SignalKind;
    use crate::pipeline::grid::{AnalysisIndex, Lattice};
    use kira_spatial_core::{Field, GridSpec, SpatialDomain};

    #[test]
    fn linear_gradient_is_invariant_to_hd_bin_pitch() {
        let domain = SpatialDomain::new_quantized(
            vec![0, 1, 2],
            vec![0, 0, 0],
            None,
            Some(GridSpec::new(0, 0, 1, 3, 1).unwrap()),
        )
        .unwrap();
        let index = AnalysisIndex::new(&domain).unwrap();
        for step in [2.0, 8.0, 16.0] {
            let expression = Field::new(&domain, vec![0.0, step, step * 2.0]).unwrap();
            let mut gradient = compute_signal(
                SignalKind::GradMag,
                Some(&index),
                Lattice::Square,
                &expression,
                None,
                0.0,
                0,
            )
            .unwrap();
            scale_spatial_signal(SignalKind::GradMag, step, &mut gradient);
            assert_eq!(gradient[1], 1.0);
        }
    }
}
