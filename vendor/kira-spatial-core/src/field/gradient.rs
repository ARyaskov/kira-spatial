use crate::CoreResult;
use crate::field::Field;
use crate::field::FieldValue;
use crate::field::ops::{
    EdgeMode, GradientConfig, GradientField, OpsConfig, f64_to_value, neighbor_value,
    validate_grid_compat, value_to_f64,
};
use crate::index::GridIndex;
use crate::tile::TilePlan;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(crate) fn compute_gradient<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    cfg: GradientConfig,
    ops_cfg: OpsConfig,
) -> CoreResult<GradientField<'a>> {
    validate_grid_compat(field, grid)?;
    let _ = tile_plan.iter_tiles(grid)?;

    let n = field.len();
    let mut gx_out = vec![f64_to_value(0.0); n];
    let mut gy_out = vec![f64_to_value(0.0); n];
    let include_masked = ops_cfg.include_masked;

    #[cfg(feature = "parallel")]
    {
        gx_out
            .par_iter_mut()
            .zip(gy_out.par_iter_mut())
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .try_for_each(|(idx, (gx_slot, gy_slot))| -> CoreResult<()> {
                let (gxv, gyv) = gradient_at(field, grid, idx, cfg.edge_mode, include_masked)?;
                *gx_slot = gxv;
                *gy_slot = gyv;
                Ok(())
            })?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (idx, (gx_slot, gy_slot)) in gx_out.iter_mut().zip(gy_out.iter_mut()).enumerate() {
            let (gxv, gyv) = gradient_at(field, grid, idx, cfg.edge_mode, include_masked)?;
            *gx_slot = gxv;
            *gy_slot = gyv;
        }
    }

    Ok(GradientField {
        gx: Field::new_unchecked(field.domain(), gx_out)?,
        gy: Field::new_unchecked(field.domain(), gy_out)?,
    })
}

#[inline]
fn gradient_at(
    field: &Field<'_>,
    grid: &GridIndex,
    idx: usize,
    edge_mode: EdgeMode,
    include_masked: bool,
) -> CoreResult<(FieldValue, FieldValue)> {
    if !include_masked && !field.domain().is_valid(idx) {
        return Ok((f64_to_value(0.0), f64_to_value(0.0)));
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

    let grad_x = compute_axis_gradient(c, l, r, edge_mode);
    let grad_y = compute_axis_gradient(c, u, d, edge_mode);
    Ok((f64_to_value(grad_x), f64_to_value(grad_y)))
}

#[inline]
fn compute_axis_gradient(
    center: f64,
    lo: Option<f64>,
    hi: Option<f64>,
    edge_mode: EdgeMode,
) -> f64 {
    match (lo, hi) {
        (Some(l), Some(r)) => 0.5 * (r - l),
        (Some(l), None) => match edge_mode {
            EdgeMode::OneSided => center - l,
            EdgeMode::Neumann => 0.5 * (center - l),
            EdgeMode::Dirichlet => -0.5 * l,
        },
        (None, Some(r)) => match edge_mode {
            EdgeMode::OneSided => r - center,
            EdgeMode::Neumann => 0.5 * (r - center),
            EdgeMode::Dirichlet => 0.5 * r,
        },
        (None, None) => 0.0,
    }
}
