use crate::diffusion::DiffusionConfig;
use crate::field::Field;
use crate::{CoreResult, EdgeMode, GridIndex, TilePlan};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub fn diffuse_grid<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    cfg: DiffusionConfig,
) -> CoreResult<Field<'a>> {
    cfg.validate()?;

    let n = field.len();
    let mut current = vec![0.0_f64; n];
    let mut next = vec![0.0_f64; n];
    let mut lap = vec![0.0_f64; n];

    for i in 0..n {
        current[i] = field.values()[i] as f64;
        if !cfg.include_masked && !field.domain().is_valid(i) {
            current[i] = 0.0;
        }
    }

    if cfg.steps == 0 {
        return field_from_f64(field, current);
    }

    let alpha = cfg.alpha as f64;

    for _ in 0..cfg.steps {
        compute_laplacian_into(
            &current,
            &mut lap,
            field,
            grid,
            tile_plan,
            cfg.edge_mode,
            cfg.include_masked,
        )?;

        #[cfg(feature = "parallel")]
        {
            next.par_iter_mut()
                .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
                .enumerate()
                .for_each(|(i, out)| {
                    if !cfg.include_masked && !field.domain().is_valid(i) {
                        *out = 0.0;
                    } else {
                        *out = current[i] + alpha * lap[i];
                    }
                });
        }
        #[cfg(not(feature = "parallel"))]
        {
            for i in 0..n {
                if !cfg.include_masked && !field.domain().is_valid(i) {
                    next[i] = 0.0;
                } else {
                    next[i] = current[i] + alpha * lap[i];
                }
            }
        }

        std::mem::swap(&mut current, &mut next);
    }

    field_from_f64(field, current)
}

pub(crate) fn compute_laplacian_into(
    current: &[f64],
    out_lap: &mut [f64],
    field: &Field<'_>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    edge_mode: EdgeMode,
    include_masked: bool,
) -> CoreResult<()> {
    #[cfg(feature = "parallel")]
    {
        // Validate tile plan up-front to match the serial path's failure mode.
        let _tiles: Vec<_> = tile_plan.iter_tiles(grid)?.collect();

        out_lap
            .par_iter_mut()
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .try_for_each(|(idx, lap)| -> CoreResult<()> {
                if !include_masked && !field.domain().is_valid(idx) {
                    *lap = 0.0;
                    return Ok(());
                }
                let bin_id = idx as u32;
                let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
                let gx = gx as i32;
                let gy = gy as i32;
                let c = current[idx];

                let l = neighbor(current, grid, gx - 1, gy, include_masked)
                    .unwrap_or_else(|| fallback(edge_mode, c));
                let r = neighbor(current, grid, gx + 1, gy, include_masked)
                    .unwrap_or_else(|| fallback(edge_mode, c));
                let u = neighbor(current, grid, gx, gy - 1, include_masked)
                    .unwrap_or_else(|| fallback(edge_mode, c));
                let d = neighbor(current, grid, gx, gy + 1, include_masked)
                    .unwrap_or_else(|| fallback(edge_mode, c));
                *lap = (l + r + u + d) - 4.0 * c;
                Ok(())
            })?;
        Ok(())
    }

    #[cfg(not(feature = "parallel"))]
    {
        for tile in tile_plan.iter_tiles(grid)? {
            for bin_id in grid.iter_tile_bins(tile, true) {
                let idx = bin_id as usize;
                if !include_masked && !field.domain().is_valid(idx) {
                    out_lap[idx] = 0.0;
                    continue;
                }

                let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
                let gx = gx as i32;
                let gy = gy as i32;
                let c = current[idx];

                let l = neighbor(current, grid, gx - 1, gy, include_masked)
                    .unwrap_or_else(|| fallback(edge_mode, c));
                let r = neighbor(current, grid, gx + 1, gy, include_masked)
                    .unwrap_or_else(|| fallback(edge_mode, c));
                let u = neighbor(current, grid, gx, gy - 1, include_masked)
                    .unwrap_or_else(|| fallback(edge_mode, c));
                let d = neighbor(current, grid, gx, gy + 1, include_masked)
                    .unwrap_or_else(|| fallback(edge_mode, c));

                out_lap[idx] = (l + r + u + d) - 4.0 * c;
            }
        }
        Ok(())
    }
}

fn neighbor(
    values: &[f64],
    grid: &GridIndex,
    gx: i32,
    gy: i32,
    include_masked: bool,
) -> Option<f64> {
    let bin = grid.bin_at_with_mask(gx, gy, include_masked)?;
    values.get(bin as usize).copied()
}

fn fallback(mode: EdgeMode, center: f64) -> f64 {
    match mode {
        EdgeMode::Dirichlet => 0.0,
        EdgeMode::OneSided | EdgeMode::Neumann => center,
    }
}

pub(crate) fn field_from_f64<'a>(field: &Field<'a>, values: Vec<f64>) -> CoreResult<Field<'a>> {
    let out: Vec<crate::field::FieldValue> = values
        .into_iter()
        .map(|v| v as crate::field::FieldValue)
        .collect();
    Field::new_unchecked(field.domain(), out)
}
