use crate::CoreResult;
use crate::field::Field;
use crate::field::ops::{
    EdgeMode, OpsConfig, axis_gradient, ensure_same_domain_len, f64_to_value, neighbor_value,
    validate_grid_compat, value_to_f64,
};
use crate::index::GridIndex;
use crate::tile::TilePlan;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(crate) fn compute_cross_gradient<'a>(
    left: &Field<'a>,
    right: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    edge_mode: EdgeMode,
    ops_cfg: OpsConfig,
) -> CoreResult<Field<'a>> {
    ensure_same_domain_len(left, right, "cross-gradient field length")?;
    validate_grid_compat(left, grid)?;
    let _ = tile_plan.iter_tiles(grid)?;

    let n = left.len();
    let mut fx = vec![0.0_f64; n];
    let mut fy = vec![0.0_f64; n];
    let mut gx = vec![0.0_f64; n];
    let mut gy = vec![0.0_f64; n];
    let include_masked = ops_cfg.include_masked;

    #[cfg(feature = "parallel")]
    {
        fx.par_iter_mut()
            .zip(fy.par_iter_mut())
            .zip(gx.par_iter_mut())
            .zip(gy.par_iter_mut())
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .try_for_each(|(idx, (((fxs, fys), gxs), gys))| -> CoreResult<()> {
                let (lfx, lfy, lgx, lgy) =
                    pair_grad_at(left, right, grid, idx, edge_mode, include_masked)?;
                *fxs = lfx;
                *fys = lfy;
                *gxs = lgx;
                *gys = lgy;
                Ok(())
            })?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        for idx in 0..n {
            let (lfx, lfy, lgx, lgy) =
                pair_grad_at(left, right, grid, idx, edge_mode, include_masked)?;
            fx[idx] = lfx;
            fy[idx] = lfy;
            gx[idx] = lgx;
            gy[idx] = lgy;
        }
    }

    let mut out = vec![f64_to_value(0.0); n];
    #[cfg(feature = "parallel")]
    {
        out.par_iter_mut()
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .for_each(|(i, slot)| {
                if !include_masked && !left.domain().is_valid(i) {
                    return;
                }
                let cross = (fx[i] * gy[i] - fy[i] * gx[i]).abs();
                *slot = f64_to_value(cross);
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..n {
            if !include_masked && !left.domain().is_valid(i) {
                continue;
            }
            let cross = (fx[i] * gy[i] - fy[i] * gx[i]).abs();
            out[i] = f64_to_value(cross);
        }
    }

    Field::new_unchecked(left.domain(), out)
}

#[inline]
fn pair_grad_at(
    left: &Field<'_>,
    right: &Field<'_>,
    grid: &GridIndex,
    idx: usize,
    edge_mode: EdgeMode,
    include_masked: bool,
) -> CoreResult<(f64, f64, f64, f64)> {
    if !include_masked && !left.domain().is_valid(idx) {
        return Ok((0.0, 0.0, 0.0, 0.0));
    }
    let bin_id = idx as u32;
    let (x, y) = grid.grid_coord_of_bin(bin_id)?;
    let x = x as i32;
    let y = y as i32;

    let lc = value_to_f64(left.values()[idx]);
    let rc = value_to_f64(right.values()[idx]);

    let ll = neighbor_value(left, grid, x - 1, y, include_masked);
    let lr = neighbor_value(left, grid, x + 1, y, include_masked);
    let lu = neighbor_value(left, grid, x, y - 1, include_masked);
    let ld = neighbor_value(left, grid, x, y + 1, include_masked);

    let rl = neighbor_value(right, grid, x - 1, y, include_masked);
    let rr = neighbor_value(right, grid, x + 1, y, include_masked);
    let ru = neighbor_value(right, grid, x, y - 1, include_masked);
    let rd = neighbor_value(right, grid, x, y + 1, include_masked);

    Ok((
        axis_gradient(lc, ll, lr, edge_mode),
        axis_gradient(lc, lu, ld, edge_mode),
        axis_gradient(rc, rl, rr, edge_mode),
        axis_gradient(rc, ru, rd, edge_mode),
    ))
}
