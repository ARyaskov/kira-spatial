use crate::CoreResult;
use crate::field::Field;
use crate::field::FieldValue;
use crate::field::ops::{
    HessianConfig, HessianFeature, OpsConfig, f64_to_value, fallback_value, neighbor_value,
    validate_grid_compat, value_to_f64,
};
use crate::index::GridIndex;
use crate::tile::TilePlan;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(crate) fn compute_hessian_feature<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    cfg: HessianConfig,
    ops_cfg: OpsConfig,
) -> CoreResult<Field<'a>> {
    validate_grid_compat(field, grid)?;
    let _ = tile_plan.iter_tiles(grid)?;

    let n = field.len();
    let mut out = vec![f64_to_value(0.0); n];
    let include_masked = ops_cfg.include_masked;

    #[cfg(feature = "parallel")]
    {
        out.par_iter_mut()
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .try_for_each(|(idx, slot)| -> CoreResult<()> {
                *slot = hessian_at(field, grid, idx, cfg, include_masked)?;
                Ok(())
            })?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (idx, slot) in out.iter_mut().enumerate() {
            *slot = hessian_at(field, grid, idx, cfg, include_masked)?;
        }
    }

    Field::new_unchecked(field.domain(), out)
}

#[inline]
fn hessian_at(
    field: &Field<'_>,
    grid: &GridIndex,
    idx: usize,
    cfg: HessianConfig,
    include_masked: bool,
) -> CoreResult<FieldValue> {
    if !include_masked && !field.domain().is_valid(idx) {
        return Ok(f64_to_value(0.0));
    }
    let bin_id = idx as u32;
    let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
    let gx = gx as i32;
    let gy = gy as i32;
    let c = value_to_f64(field.values()[idx]);

    let l = neighbor_value(field, grid, gx - 1, gy, include_masked)
        .unwrap_or_else(|| fallback_value(cfg.edge_mode, c));
    let r = neighbor_value(field, grid, gx + 1, gy, include_masked)
        .unwrap_or_else(|| fallback_value(cfg.edge_mode, c));
    let u = neighbor_value(field, grid, gx, gy - 1, include_masked)
        .unwrap_or_else(|| fallback_value(cfg.edge_mode, c));
    let d = neighbor_value(field, grid, gx, gy + 1, include_masked)
        .unwrap_or_else(|| fallback_value(cfg.edge_mode, c));

    let ul = neighbor_value(field, grid, gx - 1, gy - 1, include_masked)
        .unwrap_or_else(|| fallback_value(cfg.edge_mode, c));
    let ur = neighbor_value(field, grid, gx + 1, gy - 1, include_masked)
        .unwrap_or_else(|| fallback_value(cfg.edge_mode, c));
    let dl = neighbor_value(field, grid, gx - 1, gy + 1, include_masked)
        .unwrap_or_else(|| fallback_value(cfg.edge_mode, c));
    let dr = neighbor_value(field, grid, gx + 1, gy + 1, include_masked)
        .unwrap_or_else(|| fallback_value(cfg.edge_mode, c));

    let dxx = l - 2.0 * c + r;
    let dyy = u - 2.0 * c + d;
    let dxy = (ur - ul - dr + dl) * 0.25;

    // Hessian eigenvalues in sorted order: l1 >= l2.
    let tr = dxx + dyy;
    let det = dxx.mul_add(dyy, -(dxy * dxy));
    let disc = (tr.mul_add(tr, -4.0 * det)).max(0.0).sqrt();
    let l1 = 0.5 * (tr + disc);
    let l2 = 0.5 * (tr - disc);

    let score = match cfg.feature {
        HessianFeature::Ridge => (-l2).max(0.0),
        HessianFeature::Valley => l1.max(0.0),
    };
    Ok(f64_to_value(score))
}
