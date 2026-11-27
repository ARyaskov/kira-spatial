use crate::CoreResult;
use crate::field::Field;
use crate::field::FieldValue;
use crate::field::ops::{
    OpsConfig, WindowConfig, WindowMetric, f64_to_value, validate_grid_compat,
};
use crate::index::GridIndex;
use crate::tile::TilePlan;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(crate) fn compute_window_metric<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    cfg: WindowConfig,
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
                *slot = window_at(field, grid, idx, cfg, include_masked)?;
                Ok(())
            })?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (idx, slot) in out.iter_mut().enumerate() {
            *slot = window_at(field, grid, idx, cfg, include_masked)?;
        }
    }

    Field::new_unchecked(field.domain(), out)
}

#[inline]
fn window_at(
    field: &Field<'_>,
    grid: &GridIndex,
    idx: usize,
    cfg: WindowConfig,
    include_masked: bool,
) -> CoreResult<FieldValue> {
    if !include_masked && !field.domain().is_valid(idx) {
        return Ok(f64_to_value(0.0));
    }
    let bin_id = idx as u32;
    let (cgx, cgy) = grid.grid_coord_of_bin(bin_id)?;
    let cgx = cgx as i32;
    let cgy = cgy as i32;
    let r2 = i64::from(cfg.r_cells) * i64::from(cfg.r_cells);

    let mut count: u64 = 0;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut sum_sq = 0.0_f64;

    for cand in grid.iter_radius(bin_id, cfg.r_cells, true) {
        let cidx = cand as usize;
        if !include_masked && !field.domain().is_valid(cidx) {
            continue;
        }

        if cfg.euclidean {
            let (ngx, ngy) = grid.grid_coord_of_bin(cand)?;
            let dx = ngx as i32 - cgx;
            let dy = ngy as i32 - cgy;
            let d2 = i64::from(dx) * i64::from(dx) + i64::from(dy) * i64::from(dy);
            if d2 > r2 {
                continue;
            }
        }

        let x = field.values()[cidx] as f64;
        count += 1;
        let delta = x - mean;
        mean += delta / count as f64;
        let delta2 = x - mean;
        m2 += delta * delta2;
        sum_sq += x * x;
    }

    let v = if count == 0 {
        0.0
    } else {
        match cfg.metric {
            WindowMetric::Mean => mean,
            WindowMetric::Variance => m2 / count as f64,
            WindowMetric::Energy => sum_sq / count as f64,
        }
    };
    Ok(f64_to_value(v))
}
