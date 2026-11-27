use crate::CoreResult;
use crate::field::Field;
use crate::field::ops::{
    EdgeMode, OpsConfig, axis_gradient, ensure_same_domain_len, f64_to_value, fallback_value,
    neighbor_from_values, neighbor_value, validate_grid_compat, value_to_f64,
};
use crate::index::GridIndex;
use crate::tile::TilePlan;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// `curl(∇f) ≡ 0` analytically — the returned field is only the `O(h²)` stencil
/// truncation residual (a discretization-artifact detector), not a physical
/// quantity. See [`crate::Field::curl_of_gradient`]. For real vorticity, use
/// [`compute_curl_from_vector`] on an independent vector field.
pub(crate) fn compute_curl_of_gradient<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    edge_mode: EdgeMode,
    ops_cfg: OpsConfig,
) -> CoreResult<Field<'a>> {
    validate_grid_compat(field, grid)?;
    let _ = tile_plan.iter_tiles(grid)?;

    let n = field.len();
    let mut gx_vals = vec![0.0_f64; n];
    let mut gy_vals = vec![0.0_f64; n];
    let include_masked = ops_cfg.include_masked;

    #[cfg(feature = "parallel")]
    {
        gx_vals
            .par_iter_mut()
            .zip(gy_vals.par_iter_mut())
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .try_for_each(|(idx, (gxv, gyv))| -> CoreResult<()> {
                let (a, b) = grad_at(field, grid, idx, edge_mode, include_masked)?;
                *gxv = a;
                *gyv = b;
                Ok(())
            })?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (idx, (gxv, gyv)) in gx_vals.iter_mut().zip(gy_vals.iter_mut()).enumerate() {
            let (a, b) = grad_at(field, grid, idx, edge_mode, include_masked)?;
            *gxv = a;
            *gyv = b;
        }
    }

    compute_curl_from_vector_arrays(field, grid, &gx_vals, &gy_vals, edge_mode, ops_cfg)
}

pub(crate) fn compute_curl_from_vector<'a>(
    x_comp: &Field<'a>,
    y_comp: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    edge_mode: EdgeMode,
    ops_cfg: OpsConfig,
) -> CoreResult<Field<'a>> {
    let mut ws = crate::Workspace::new();
    compute_curl_from_vector_with_workspace(
        x_comp, y_comp, grid, tile_plan, edge_mode, ops_cfg, &mut ws,
    )
}

pub(crate) fn compute_curl_from_vector_with_workspace<'a>(
    x_comp: &Field<'a>,
    y_comp: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    edge_mode: EdgeMode,
    ops_cfg: OpsConfig,
    ws: &mut crate::Workspace,
) -> CoreResult<Field<'a>> {
    ensure_same_domain_len(x_comp, y_comp, "vector field component length")?;
    validate_grid_compat(x_comp, grid)?;
    validate_grid_compat(y_comp, grid)?;
    let _ = tile_plan.iter_tiles(grid)?;

    let n = x_comp.len();
    let mut vx = ws.rent_f64(n);
    let mut vy = ws.rent_f64(n);
    for i in 0..n {
        vx[i] = value_to_f64(x_comp.values()[i]);
        vy[i] = value_to_f64(y_comp.values()[i]);
    }

    let result = compute_curl_from_vector_arrays(x_comp, grid, &vx, &vy, edge_mode, ops_cfg);
    ws.return_f64(vx);
    ws.return_f64(vy);
    result
}

fn compute_curl_from_vector_arrays<'a>(
    domain_field: &Field<'a>,
    grid: &GridIndex,
    vx: &[f64],
    vy: &[f64],
    edge_mode: EdgeMode,
    ops_cfg: OpsConfig,
) -> CoreResult<Field<'a>> {
    let n = domain_field.len();
    let mut out = vec![f64_to_value(0.0); n];
    let include_masked = ops_cfg.include_masked;

    #[cfg(feature = "parallel")]
    {
        out.par_iter_mut()
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .try_for_each(|(idx, slot)| -> CoreResult<()> {
                *slot = curl_at(domain_field, grid, idx, vx, vy, edge_mode, include_masked)?;
                Ok(())
            })?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (idx, slot) in out.iter_mut().enumerate() {
            *slot = curl_at(domain_field, grid, idx, vx, vy, edge_mode, include_masked)?;
        }
    }

    Field::new_unchecked(domain_field.domain(), out)
}

#[inline]
fn grad_at(
    field: &Field<'_>,
    grid: &GridIndex,
    idx: usize,
    edge_mode: EdgeMode,
    include_masked: bool,
) -> CoreResult<(f64, f64)> {
    if !include_masked && !field.domain().is_valid(idx) {
        return Ok((0.0, 0.0));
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
    Ok((
        axis_gradient(c, l, r, edge_mode),
        axis_gradient(c, u, d, edge_mode),
    ))
}

#[inline]
fn curl_at(
    domain_field: &Field<'_>,
    grid: &GridIndex,
    idx: usize,
    vx: &[f64],
    vy: &[f64],
    edge_mode: EdgeMode,
    include_masked: bool,
) -> CoreResult<crate::field::FieldValue> {
    if !include_masked && !domain_field.domain().is_valid(idx) {
        return Ok(f64_to_value(0.0));
    }
    let bin_id = idx as u32;
    let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
    let gx = gx as i32;
    let gy = gy as i32;
    let cx = vx[idx];
    let cy = vy[idx];

    let vy_l = neighbor_from_values(vy, grid, gx - 1, gy, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cy));
    let vy_r = neighbor_from_values(vy, grid, gx + 1, gy, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cy));
    let vx_u = neighbor_from_values(vx, grid, gx, gy - 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cx));
    let vx_d = neighbor_from_values(vx, grid, gx, gy + 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cx));

    let dvy_dx = 0.5 * (vy_r - vy_l);
    let dvx_dy = 0.5 * (vx_d - vx_u);
    Ok(f64_to_value(dvy_dx - dvx_dy))
}
