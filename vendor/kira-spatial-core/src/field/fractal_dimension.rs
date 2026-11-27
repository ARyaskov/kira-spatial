use crate::field::Field;
use crate::field::ops::{
    FractalDimensionConfig, FractalDimensionResult, boundary_from_mask, f64_to_value,
    resolve_threshold, threshold_mask, validate_grid_compat,
};
use crate::{CoreResult, GridIndex};

pub(crate) fn compute_fractal_dimension<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    cfg: FractalDimensionConfig,
) -> CoreResult<FractalDimensionResult<'a>> {
    validate_grid_compat(field, grid)?;

    let threshold = resolve_threshold(field, cfg.threshold, cfg.include_masked)?;
    let region = threshold_mask(field, threshold, cfg.include_masked);
    let boundary = boundary_from_mask(&region, grid, cfg.include_masked);

    let spec = grid.spec();
    let width = spec.width as usize;
    let height = spec.height as usize;

    let mut boundary_grid = vec![0_u8; width * height];
    for bin_id in 0..grid.n_bins() {
        let idx = bin_id as usize;
        if boundary[idx] == 0 {
            continue;
        }
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        boundary_grid[(gy as usize) * width + (gx as usize)] = 1;
    }

    // Summed-area table over boundary mask — O(1) box-occupancy queries.
    let sw = width + 1;
    let sh = height + 1;
    let mut sat = vec![0_u32; sw * sh];
    for y in 0..height {
        let row_in = y * width;
        let row_out = (y + 1) * sw;
        let prev = y * sw;
        for x in 0..width {
            let v = boundary_grid[row_in + x] as u32;
            sat[row_out + x + 1] = v + sat[row_out + x] + sat[prev + x + 1] - sat[prev + x];
        }
    }

    // Global box-counting dimension over the whole boundary (always reported).
    let dimension = box_count_dim_rect(&sat, sw, 0, width, 0, height);

    let mut out = vec![f64_to_value(0.0); field.len()];
    match cfg.window {
        // Local sliding-window dimension: spatially-informative per-bin field.
        Some(radius) => {
            let r = radius as i32;
            for bin_id in 0..grid.n_bins() {
                let idx = bin_id as usize;
                if !cfg.include_masked && !field.domain().is_valid(idx) {
                    continue;
                }
                let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
                let gx = gx as i32;
                let gy = gy as i32;
                let x0 = (gx - r).max(0) as usize;
                let y0 = (gy - r).max(0) as usize;
                let x1 = ((gx + r + 1).min(width as i32)) as usize;
                let y1 = ((gy + r + 1).min(height as i32)) as usize;
                let d = box_count_dim_rect(&sat, sw, x0, x1, y0, y1);
                out[idx] = f64_to_value(if d.is_finite() {
                    d.clamp(0.0, 2.0)
                } else {
                    0.0
                });
            }
        }
        // Legacy: broadcast the single global dimension to every valid bin.
        None => {
            for (i, dst) in out.iter_mut().enumerate() {
                if cfg.include_masked || field.domain().is_valid(i) {
                    *dst = f64_to_value(dimension);
                }
            }
        }
    }

    Ok(FractalDimensionResult {
        dimension,
        field: Field::new(field.domain(), out)?,
    })
}

/// Box-counting fractal dimension over an axis-aligned grid rectangle
/// `[x0,x1) × [y0,y1)` using the prebuilt boundary summed-area table `sat`
/// (stride `sw`). Returns the slope of `ln(count)` vs `ln(1/box_size)` over
/// power-of-two box sizes, or `0.0` if fewer than two non-empty scales exist.
fn box_count_dim_rect(sat: &[u32], sw: usize, x0: usize, x1: usize, y0: usize, y1: usize) -> f64 {
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let box_count = |bx: usize, by: usize, xe: usize, ye: usize| -> u32 {
        sat[ye * sw + xe] + sat[by * sw + bx] - sat[by * sw + xe] - sat[ye * sw + bx]
    };

    let w = x1 - x0;
    let h = y1 - y0;
    let max_size = w.min(h);

    let mut xs = Vec::<f64>::new();
    let mut ys = Vec::<f64>::new();
    let mut box_size = 1_usize;
    loop {
        let mut count = 0_u64;
        let mut by = y0;
        while by < y1 {
            let ye = (by + box_size).min(y1);
            let mut bx = x0;
            while bx < x1 {
                let xe = (bx + box_size).min(x1);
                if box_count(bx, by, xe, ye) > 0 {
                    count += 1;
                }
                bx += box_size;
            }
            by += box_size;
        }
        if count > 0 {
            xs.push((1.0 / box_size as f64).ln());
            ys.push((count as f64).ln());
        }
        if box_size > max_size / 2 {
            break;
        }
        box_size *= 2;
    }

    linear_regression_slope(&xs, &ys).unwrap_or(0.0)
}

fn linear_regression_slope(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.len() != ys.len() || xs.len() < 2 {
        return None;
    }

    let mut n = 0_u64;
    let mut mean_x = 0.0_f64;
    let mut mean_y = 0.0_f64;
    let mut cov = 0.0_f64;
    let mut var_x = 0.0_f64;

    for (&x, &y) in xs.iter().zip(ys.iter()) {
        n += 1;
        let dx = x - mean_x;
        mean_x += dx / n as f64;
        let dy = y - mean_y;
        mean_y += dy / n as f64;

        cov += dx * (y - mean_y);
        var_x += dx * (x - mean_x);
    }

    if var_x == 0.0 {
        None
    } else {
        Some(cov / var_x)
    }
}
