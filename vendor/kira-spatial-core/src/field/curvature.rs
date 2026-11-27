use crate::CoreResult;
use crate::field::Field;
use crate::field::ops::{
    EdgeMode, OpsConfig, axis_gradient, f64_to_value, fallback_value, neighbor_from_values,
    neighbor_value, validate_grid_compat, value_to_f64,
};
use crate::index::GridIndex;
use crate::tile::TilePlan;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(crate) fn compute_boundary_curvature<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    edge_mode: EdgeMode,
    eps: f32,
    ops_cfg: OpsConfig,
) -> CoreResult<Field<'a>> {
    validate_grid_compat(field, grid)?;
    let _ = tile_plan.iter_tiles(grid)?;

    let n = field.len();
    let mut gx = vec![0.0_f64; n];
    let mut gy = vec![0.0_f64; n];
    let include_masked = ops_cfg.include_masked;

    #[cfg(feature = "parallel")]
    {
        gx.par_iter_mut()
            .zip(gy.par_iter_mut())
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .try_for_each(|(idx, (gx_slot, gy_slot))| -> CoreResult<()> {
                let (gxv, gyv) = grad_components_at(field, grid, idx, edge_mode, include_masked)?;
                *gx_slot = gxv;
                *gy_slot = gyv;
                Ok(())
            })?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (idx, (gx_slot, gy_slot)) in gx.iter_mut().zip(gy.iter_mut()).enumerate() {
            let (gxv, gyv) = grad_components_at(field, grid, idx, edge_mode, include_masked)?;
            *gx_slot = gxv;
            *gy_slot = gyv;
        }
    }

    let mut nx = vec![0.0_f64; n];
    let mut ny = vec![0.0_f64; n];
    let eps = eps as f64;
    #[cfg(feature = "parallel")]
    {
        nx.par_iter_mut()
            .zip(ny.par_iter_mut())
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .for_each(|(i, (nx_slot, ny_slot))| {
                if !include_masked && !field.domain().is_valid(i) {
                    return;
                }
                let norm = (gx[i] * gx[i] + gy[i] * gy[i] + eps).sqrt();
                *nx_slot = gx[i] / norm;
                *ny_slot = gy[i] / norm;
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..n {
            if !include_masked && !field.domain().is_valid(i) {
                continue;
            }
            let norm = (gx[i] * gx[i] + gy[i] * gy[i] + eps).sqrt();
            nx[i] = gx[i] / norm;
            ny[i] = gy[i] / norm;
        }
    }

    let mut out = vec![f64_to_value(0.0); n];
    #[cfg(feature = "parallel")]
    {
        out.par_iter_mut()
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .try_for_each(|(idx, slot)| -> CoreResult<()> {
                *slot = curvature_at(grid, idx, &nx, &ny, edge_mode, include_masked, field)?;
                Ok(())
            })?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (idx, slot) in out.iter_mut().enumerate() {
            *slot = curvature_at(grid, idx, &nx, &ny, edge_mode, include_masked, field)?;
        }
    }

    Field::new_unchecked(field.domain(), out)
}

#[inline]
fn grad_components_at(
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
    let (x, y) = grid.grid_coord_of_bin(bin_id)?;
    let x = x as i32;
    let y = y as i32;
    let c = value_to_f64(field.values()[idx]);

    let l = neighbor_value(field, grid, x - 1, y, include_masked);
    let r = neighbor_value(field, grid, x + 1, y, include_masked);
    let u = neighbor_value(field, grid, x, y - 1, include_masked);
    let d = neighbor_value(field, grid, x, y + 1, include_masked);

    Ok((
        axis_gradient(c, l, r, edge_mode),
        axis_gradient(c, u, d, edge_mode),
    ))
}

#[inline]
fn curvature_at(
    grid: &GridIndex,
    idx: usize,
    nx: &[f64],
    ny: &[f64],
    edge_mode: EdgeMode,
    include_masked: bool,
    field: &Field<'_>,
) -> CoreResult<crate::field::FieldValue> {
    if !include_masked && !field.domain().is_valid(idx) {
        return Ok(f64_to_value(0.0));
    }
    let bin_id = idx as u32;
    let (x, y) = grid.grid_coord_of_bin(bin_id)?;
    let x = x as i32;
    let y = y as i32;
    let cx = nx[idx];
    let cy = ny[idx];

    let nx_l = neighbor_from_values(nx, grid, x - 1, y, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cx));
    let nx_r = neighbor_from_values(nx, grid, x + 1, y, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cx));
    let ny_u = neighbor_from_values(ny, grid, x, y - 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cy));
    let ny_d = neighbor_from_values(ny, grid, x, y + 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cy));

    let dnx_dx = 0.5 * (nx_r - nx_l);
    let dny_dy = 0.5 * (ny_d - ny_u);
    Ok(f64_to_value(dnx_dx + dny_dy))
}
