//! 2-D Gabor filter (Gabor) — Gaussian-modulated cosine for oriented texture analysis.

use crate::field::Field;
use crate::field::FieldValue;
use crate::field::ops::{f64_to_value, validate_grid_compat};
use crate::{CoreError, CoreResult, GridIndex};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GaborConfig {
    pub sigma: f32,
    pub lambda: f32,
    pub theta: f32,
    pub psi: f32,
    pub gamma: f32,
    pub include_masked: bool,
}

impl Default for GaborConfig {
    fn default() -> Self {
        Self {
            sigma: 2.0,
            lambda: 4.0,
            theta: 0.0,
            psi: 0.0,
            gamma: 1.0,
            include_masked: false,
        }
    }
}

impl GaborConfig {
    pub fn with_sigma(mut self, sigma: f32) -> Self {
        self.sigma = sigma;
        self
    }
    pub fn with_lambda(mut self, lambda: f32) -> Self {
        self.lambda = lambda;
        self
    }
    pub fn with_theta(mut self, theta: f32) -> Self {
        self.theta = theta;
        self
    }
    pub fn with_psi(mut self, psi: f32) -> Self {
        self.psi = psi;
        self
    }
    pub fn with_gamma(mut self, gamma: f32) -> Self {
        self.gamma = gamma;
        self
    }
    pub fn with_include_masked(mut self, im: bool) -> Self {
        self.include_masked = im;
        self
    }

    pub fn validate(&self) -> CoreResult<()> {
        for (v, what) in [
            (self.sigma, "gabor.sigma must be finite and > 0"),
            (self.lambda, "gabor.lambda must be finite and > 0"),
            (self.gamma, "gabor.gamma must be finite and > 0"),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(CoreError::InvalidValue { what });
            }
        }
        if !self.theta.is_finite() || !self.psi.is_finite() {
            return Err(CoreError::InvalidValue {
                what: "gabor.theta / gabor.psi must be finite",
            });
        }
        Ok(())
    }
}

pub fn compute_gabor<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    cfg: GaborConfig,
) -> CoreResult<Field<'a>> {
    validate_grid_compat(field, grid)?;
    cfg.validate()?;

    // 3σ captures ≥99% of the envelope.
    let sigma = cfg.sigma as f64;
    let half = (3.0 * sigma).ceil() as i32;
    let kernel = build_kernel(half, &cfg);

    let n = field.len();
    let mut out = vec![f64_to_value(0.0); n];
    let include_masked = cfg.include_masked;

    #[cfg(feature = "parallel")]
    {
        out.par_iter_mut()
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .try_for_each(|(idx, slot)| -> CoreResult<()> {
                *slot = convolve_at(idx, field, grid, &kernel, half, include_masked)?;
                Ok(())
            })?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (idx, slot) in out.iter_mut().enumerate() {
            *slot = convolve_at(idx, field, grid, &kernel, half, include_masked)?;
        }
    }

    Field::new_unchecked(field.domain(), out)
}

fn build_kernel(half: i32, cfg: &GaborConfig) -> Vec<f64> {
    let sigma = cfg.sigma as f64;
    let lambda = cfg.lambda as f64;
    let theta = cfg.theta as f64;
    let psi = cfg.psi as f64;
    let gamma = cfg.gamma as f64;
    let size = (2 * half + 1) as usize;
    let mut k = vec![0.0_f64; size * size];
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let two_sigma_sq = 2.0 * sigma * sigma;
    let two_pi_over_lambda = 2.0 * std::f64::consts::PI / lambda;
    for j in -half..=half {
        for i in -half..=half {
            let xp = (i as f64) * cos_t + (j as f64) * sin_t;
            let yp = -(i as f64) * sin_t + (j as f64) * cos_t;
            let envelope = (-(xp * xp + gamma * gamma * yp * yp) / two_sigma_sq).exp();
            let carrier = (two_pi_over_lambda * xp + psi).cos();
            let row = (j + half) as usize;
            let col = (i + half) as usize;
            k[row * size + col] = envelope * carrier;
        }
    }
    k
}

#[inline]
fn convolve_at(
    idx: usize,
    field: &Field<'_>,
    grid: &GridIndex,
    kernel: &[f64],
    half: i32,
    include_masked: bool,
) -> CoreResult<FieldValue> {
    if !include_masked && !field.domain().is_valid(idx) {
        return Ok(f64_to_value(0.0));
    }
    let bin_id = idx as u32;
    let (cx, cy) = grid.grid_coord_of_bin(bin_id)?;
    let cx = cx as i32;
    let cy = cy as i32;
    let size = (2 * half + 1) as usize;

    let mut acc = 0.0_f64;
    for j in -half..=half {
        let row = (j + half) as usize;
        for i in -half..=half {
            let nx = cx + i;
            let ny = cy + j;
            let v = grid
                .bin_at_with_mask(nx, ny, include_masked)
                .and_then(|nb| field.values().get(nb as usize).copied().map(|x| x as f64))
                .unwrap_or(0.0);
            let col = (i + half) as usize;
            acc += v * kernel[row * size + col];
        }
    }
    Ok(f64_to_value(acc))
}
