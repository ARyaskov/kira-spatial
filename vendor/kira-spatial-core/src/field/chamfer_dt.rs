//! Chamfer 3-4 distance transform: 2-pass integer approximation of Euclidean DT (≈2% error).

use crate::field::Field;
use crate::field::ops::{
    DistanceThreshold, boundary_from_mask, f64_to_value, resolve_threshold, threshold_mask,
    validate_grid_compat,
};
use crate::{CoreResult, GridIndex};

const ORTHO: u32 = 3;
const DIAG: u32 = 4;
const UNREACHABLE: u32 = u32::MAX / 2;

pub(crate) fn compute_chamfer_distance_transform<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    threshold: DistanceThreshold,
    include_masked: bool,
) -> CoreResult<Field<'a>> {
    validate_grid_compat(field, grid)?;
    let thr = resolve_threshold(field, threshold, include_masked)?;
    let region = threshold_mask(field, thr, include_masked);
    let boundary = boundary_from_mask(&region, grid, include_masked);

    let spec = grid.spec();
    let width = spec.width as usize;
    let height = spec.height as usize;

    let mut d = vec![UNREACHABLE; width * height];
    for bin_id in 0..grid.n_bins() {
        let idx = bin_id as usize;
        if !include_masked && !field.domain().is_valid(idx) {
            continue;
        }
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        if boundary[idx] == 1 {
            d[(gy as usize) * width + (gx as usize)] = 0;
        }
    }

    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let mut best = d[i];
            if y > 0 {
                if x > 0 {
                    best = best.min(d[(y - 1) * width + (x - 1)].saturating_add(DIAG));
                }
                best = best.min(d[(y - 1) * width + x].saturating_add(ORTHO));
                if x + 1 < width {
                    best = best.min(d[(y - 1) * width + (x + 1)].saturating_add(DIAG));
                }
            }
            if x > 0 {
                best = best.min(d[y * width + (x - 1)].saturating_add(ORTHO));
            }
            d[i] = best;
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let i = y * width + x;
            let mut best = d[i];
            if y + 1 < height {
                if x + 1 < width {
                    best = best.min(d[(y + 1) * width + (x + 1)].saturating_add(DIAG));
                }
                best = best.min(d[(y + 1) * width + x].saturating_add(ORTHO));
                if x > 0 {
                    best = best.min(d[(y + 1) * width + (x - 1)].saturating_add(DIAG));
                }
            }
            if x + 1 < width {
                best = best.min(d[y * width + (x + 1)].saturating_add(ORTHO));
            }
            d[i] = best;
        }
    }

    // Chamfer-3-4 yields distance in thirds-of-ortho-step; rescale to domain units.
    let step = spec.step as f64 / 3.0;
    let mut out = vec![f64_to_value(0.0); field.len()];
    for bin_id in 0..grid.n_bins() {
        let idx = bin_id as usize;
        if !include_masked && !field.domain().is_valid(idx) {
            continue;
        }
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        let cell = (gy as usize) * width + (gx as usize);
        let raw = d[cell];
        out[idx] = if raw >= UNREACHABLE {
            f64_to_value(0.0)
        } else {
            f64_to_value(raw as f64 * step)
        };
    }
    Field::new_unchecked(field.domain(), out)
}
