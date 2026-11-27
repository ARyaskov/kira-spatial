use crate::CoreResult;
use crate::field::Field;
use crate::field::FieldValue;
use crate::field::ops::{
    OpsConfig, StructureTensorConfig, StructureTensorField, axis_gradient, f64_to_value,
    neighbor_value, validate_grid_compat, value_to_f64,
};
use crate::index::GridIndex;
use crate::tile::TilePlan;

pub(crate) fn compute_structure_tensor<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    cfg: StructureTensorConfig,
    ops_cfg: OpsConfig,
) -> CoreResult<StructureTensorField<'a>> {
    validate_grid_compat(field, grid)?;
    let _ = tile_plan.iter_tiles(grid)?;

    let n = field.len();
    let include_masked = ops_cfg.include_masked;

    // Pass 1: gradient outer-product components J = ∇f ∇fᵀ per bin.
    let mut jxx = vec![0.0_f64; n];
    let mut jxy = vec![0.0_f64; n];
    let mut jyy = vec![0.0_f64; n];
    for idx in 0..n {
        if !include_masked && !field.domain().is_valid(idx) {
            continue;
        }
        let bin_id = idx as u32;
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        let gx = gx as i32;
        let gy = gy as i32;
        let c = value_to_f64(field.values()[idx]);

        let l = neighbor_value(field, grid, gx - 1, gy, include_masked);
        let r = neighbor_value(field, grid, gx + 1, gy, include_masked);
        let u = neighbor_value(field, grid, gx, gy - 1, include_masked);
        let d = neighbor_value(field, grid, gx, gy + 1, include_masked);

        let fx = axis_gradient(c, l, r, cfg.edge_mode);
        let fy = axis_gradient(c, u, d, cfg.edge_mode);
        jxx[idx] = fx * fx;
        jxy[idx] = fx * fy;
        jyy[idx] = fy * fy;
    }

    // Pass 2: integrate the tensor components over a Gaussian neighbourhood.
    // Without this the outer product is rank-1 (coherence ≡ 1); the averaging
    // is what produces a rank-2 tensor that carries orientation coherence.
    if cfg.integration_sigma.is_finite() && cfg.integration_sigma > 0.0 {
        let kernel = gaussian_kernel(cfg.integration_sigma as f64);
        let radius = (kernel.len() / 2) as i32;
        jxx = smooth_separable(&jxx, grid, &kernel, radius, include_masked)?;
        jxy = smooth_separable(&jxy, grid, &kernel, radius, include_masked)?;
        jyy = smooth_separable(&jyy, grid, &kernel, radius, include_masked)?;
    }

    // Pass 3: eigendecomposition of the (integrated) symmetric 2×2 tensor.
    let mut coherence = vec![f64_to_value(0.0); n];
    let mut orientation = vec![f64_to_value(0.0); n];
    let mut lambda1 = vec![f64_to_value(0.0); n];
    let mut lambda2 = vec![f64_to_value(0.0); n];
    let eps = cfg.eps as f64;
    for idx in 0..n {
        if !include_masked && !field.domain().is_valid(idx) {
            continue;
        }
        let a = jxx[idx];
        let b = jxy[idx];
        let c = jyy[idx];
        let tr = a + c;
        let disc = ((a - c) * (a - c) + 4.0 * b * b).sqrt();
        let l1 = 0.5 * (tr + disc);
        let l2 = 0.5 * (tr - disc);
        let coh = (l1 - l2) / (l1 + l2 + eps);
        let theta = 0.5 * (2.0 * b).atan2(a - c);
        coherence[idx] = f64_to_value(coh.clamp(0.0, 1.0));
        orientation[idx] = f64_to_value(theta);
        lambda1[idx] = f64_to_value(l1);
        lambda2[idx] = f64_to_value(l2);
    }

    Ok(StructureTensorField {
        coherence: Field::new_unchecked(field.domain(), coherence)?,
        orientation: Field::new_unchecked(field.domain(), orientation)?,
        lambda1: if cfg.emit_eigenvalues {
            Some(Field::new_unchecked(field.domain(), lambda1)?)
        } else {
            None
        },
        lambda2: if cfg.emit_eigenvalues {
            Some(Field::new_unchecked(field.domain(), lambda2)?)
        } else {
            None
        },
    })
}

/// Normalized 1-D Gaussian kernel with radius `ceil(3σ)`.
pub(crate) fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    let radius = (3.0 * sigma).ceil().max(1.0) as i32;
    let two_s2 = 2.0 * sigma * sigma;
    let mut k = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0_f64;
    for d in -radius..=radius {
        let w = (-(d as f64 * d as f64) / two_s2).exp();
        k.push(w);
        sum += w;
    }
    if sum > 0.0 {
        for w in &mut k {
            *w /= sum;
        }
    }
    k
}

/// Separable Gaussian blur over the (sparse, possibly masked) grid with
/// per-output renormalization (normalized convolution): only in-bounds, in-mask
/// neighbours contribute and the weights are renormalized by their used sum, so
/// no spurious zeros are injected at boundaries or holes. Deterministic.
pub(crate) fn smooth_separable(
    values: &[f64],
    grid: &GridIndex,
    kernel: &[f64],
    radius: i32,
    include_masked: bool,
) -> CoreResult<Vec<f64>> {
    let n = values.len();

    let pass = |src: &[f64], horizontal: bool| -> CoreResult<Vec<f64>> {
        let mut out = vec![0.0_f64; n];
        for bin in 0..n as u32 {
            let idx = bin as usize;
            if !include_masked && !grid.bin_is_valid(bin) {
                out[idx] = src[idx];
                continue;
            }
            let (gx, gy) = grid.grid_coord_of_bin(bin)?;
            let gx = gx as i32;
            let gy = gy as i32;
            let mut acc = 0.0_f64;
            let mut wsum = 0.0_f64;
            for (ki, d) in (-radius..=radius).enumerate() {
                let (nx, ny) = if horizontal {
                    (gx + d, gy)
                } else {
                    (gx, gy + d)
                };
                if let Some(nb) = grid.bin_at_with_mask(nx, ny, include_masked) {
                    let w = kernel[ki];
                    acc += w * src[nb as usize];
                    wsum += w;
                }
            }
            out[idx] = if wsum > 0.0 { acc / wsum } else { src[idx] };
        }
        Ok(out)
    };

    let horiz = pass(values, true)?;
    pass(&horiz, false)
}

// Retained for callers needing a single-pixel evaluation (legacy / tests).
#[allow(dead_code)]
#[inline]
fn structure_tensor_at(
    field: &Field<'_>,
    grid: &GridIndex,
    idx: usize,
    cfg: StructureTensorConfig,
    include_masked: bool,
) -> CoreResult<(FieldValue, FieldValue, FieldValue, FieldValue)> {
    if !include_masked && !field.domain().is_valid(idx) {
        let z = f64_to_value(0.0);
        return Ok((z, z, z, z));
    }
    let bin_id = idx as u32;
    let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
    let gx = gx as i32;
    let gy = gy as i32;
    let c = value_to_f64(field.values()[idx]);

    let l = neighbor_value(field, grid, gx - 1, gy, include_masked);
    let r = neighbor_value(field, grid, gx + 1, gy, include_masked);
    let u = neighbor_value(field, grid, gx, gy - 1, include_masked);
    let d = neighbor_value(field, grid, gx, gy + 1, include_masked);

    let fx = axis_gradient(c, l, r, cfg.edge_mode);
    let fy = axis_gradient(c, u, d, cfg.edge_mode);

    let jxx = fx * fx;
    let jxy = fx * fy;
    let jyy = fy * fy;

    let tr = jxx + jyy;
    let disc = ((jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy).sqrt();
    let l1 = 0.5 * (tr + disc);
    let l2 = 0.5 * (tr - disc);
    let coh = (l1 - l2) / (l1 + l2 + cfg.eps as f64);
    let theta = 0.5 * (2.0 * jxy).atan2(jxx - jyy);

    Ok((
        f64_to_value(coh.clamp(0.0, 1.0)),
        f64_to_value(theta),
        f64_to_value(l1),
        f64_to_value(l2),
    ))
}
