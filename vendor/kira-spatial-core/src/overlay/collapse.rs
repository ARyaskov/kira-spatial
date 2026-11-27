use crate::field::Field;
use crate::{CoreError, CoreResult, GridIndex};

pub fn collapse_proximity_index(
    instability: &Field,
    grid: &GridIndex,
    r_cells: u32,
    d0: f64,
) -> CoreResult<f64> {
    if !d0.is_finite() || d0 <= 0.0 {
        return Err(CoreError::InvalidValue {
            what: "collapse_proximity_index d0 must be finite and > 0",
        });
    }
    if instability.len() != grid.n_bins() as usize {
        return Err(CoreError::LengthMismatch {
            what: "instability/grid bin count",
            expected: instability.len(),
            got: grid.n_bins() as usize,
        });
    }

    let mut sum_global = 0.0_f64;
    let mut count_global = 0_u64;

    for i in 0..instability.len() {
        if !instability.domain().is_valid(i) {
            continue;
        }

        let bin_id = i as u32;
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        let gx = gx as i32;
        let gy = gy as i32;

        let mut weighted = 0.0_f64;
        let mut sum_w = 0.0_f64;

        for j in grid.iter_radius(bin_id, r_cells, true) {
            let j_idx = j as usize;
            if !instability.domain().is_valid(j_idx) {
                continue;
            }

            let (jx, jy) = grid.grid_coord_of_bin(j)?;
            let dx = jx as i32 - gx;
            let dy = jy as i32 - gy;
            let dist =
                ((i64::from(dx) * i64::from(dx) + i64::from(dy) * i64::from(dy)) as f64).sqrt();

            let w = 1.0 / dist.max(d0);
            let val = instability.values()[j_idx] as f64;
            weighted += w * val;
            sum_w += w;
        }

        let cpi_i = if sum_w <= crate::numeric::DIV_EPSILON_F64 {
            0.0
        } else {
            weighted / sum_w
        };

        sum_global += cpi_i;
        count_global += 1;
    }

    Ok(if count_global == 0 {
        0.0
    } else {
        sum_global / count_global as f64
    })
}
