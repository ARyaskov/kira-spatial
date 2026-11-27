//! Differential Box-Counting (Sarkar & Chaudhuri 1994) fractal dimension on grey-level fields.

use crate::field::Field;
use crate::field::ops::{f64_to_value, validate_grid_compat};
use crate::{CoreError, CoreResult, GridIndex};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DbcFractalConfig {
    pub value_step: f32,
    pub include_masked: bool,
}

impl Default for DbcFractalConfig {
    fn default() -> Self {
        Self {
            value_step: 1.0,
            include_masked: false,
        }
    }
}

impl DbcFractalConfig {
    pub fn with_value_step(mut self, s: f32) -> Self {
        self.value_step = s;
        self
    }
    pub fn with_include_masked(mut self, im: bool) -> Self {
        self.include_masked = im;
        self
    }

    pub fn validate(&self) -> CoreResult<()> {
        if !self.value_step.is_finite() || self.value_step <= 0.0 {
            return Err(CoreError::InvalidValue {
                what: "DBC value_step must be finite and > 0",
            });
        }
        Ok(())
    }

    pub fn auto_value_step(field: &Field<'_>, grid: &GridIndex) -> Option<f32> {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for v in field.values() {
            let v = *v as f64;
            if v.is_finite() {
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
            }
        }
        if !min.is_finite() || max <= min {
            return None;
        }
        let spec = grid.spec();
        let side = (spec.width.max(spec.height)) as f64;
        Some(((max - min) / side).max(f64::EPSILON) as f32)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DbcFractalResult {
    pub dimension: f64,
}

pub fn compute_dbc_fractal_dimension(
    field: &Field<'_>,
    grid: &GridIndex,
    cfg: DbcFractalConfig,
) -> CoreResult<DbcFractalResult> {
    validate_grid_compat(field, grid)?;
    cfg.validate()?;

    let spec = grid.spec();
    let width = spec.width as usize;
    let height = spec.height as usize;

    let mut grid_values = vec![f32::NAN; width * height];
    for bin_id in 0..grid.n_bins() {
        let idx = bin_id as usize;
        if !cfg.include_masked && !field.domain().is_valid(idx) {
            continue;
        }
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        grid_values[(gy as usize) * width + (gx as usize)] = field.values()[idx] as f32;
    }

    let value_step = cfg.value_step as f64;
    let mut xs = Vec::<f64>::new();
    let mut ys = Vec::<f64>::new();

    let mut box_size = 2_usize;
    let max_size = width.min(height);
    while box_size <= max_size {
        let mut n_r_sum: u64 = 0;
        let mut by = 0_usize;
        while by < height {
            let y_end = (by + box_size).min(height);
            let mut bx = 0_usize;
            while bx < width {
                let x_end = (bx + box_size).min(width);
                let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
                for y in by..y_end {
                    for x in bx..x_end {
                        let v = grid_values[y * width + x];
                        if v.is_finite() {
                            let v = v as f64;
                            if v < min {
                                min = v;
                            }
                            if v > max {
                                max = v;
                            }
                        }
                    }
                }
                if max > min {
                    let n_r = ((max - min) / value_step).floor() as u64 + 1;
                    n_r_sum += n_r;
                }
                bx += box_size;
            }
            by += box_size;
        }
        if n_r_sum > 0 {
            xs.push((1.0 / box_size as f64).ln());
            ys.push((n_r_sum as f64).ln());
        }
        if box_size > max_size / 2 {
            break;
        }
        box_size *= 2;
    }

    let slope = linear_regression_slope(&xs, &ys).unwrap_or(0.0);
    Ok(DbcFractalResult {
        dimension: slope.clamp(1.0, 3.0),
    })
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

#[allow(dead_code)]
pub(crate) fn dbc_to_field<'a>(
    field: &Field<'a>,
    result: DbcFractalResult,
) -> CoreResult<Field<'a>> {
    let out: Vec<crate::field::FieldValue> = (0..field.len())
        .map(|i| {
            if field.domain().is_valid(i) {
                f64_to_value(result.dimension)
            } else {
                f64_to_value(0.0)
            }
        })
        .collect();
    Field::new_unchecked(field.domain(), out)
}
