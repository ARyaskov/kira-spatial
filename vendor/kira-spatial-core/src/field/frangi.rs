//! Frangi vesselness filter (Frangi et al., 1998) — multi-scale Hessian eigenvalue analysis.

use crate::diffusion::{DiffusionConfig, diffuse_grid};
use crate::field::Field;
use crate::field::FieldValue;
use crate::field::ops::{
    EdgeMode, clone_field, f64_to_value, fallback_value, neighbor_value, validate_grid_compat,
    value_to_f64,
};
use crate::{CoreError, CoreResult, GridIndex, TilePlan};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FrangiConfig {
    pub beta: f32,
    pub c: f32,
    pub diffusion_alpha: f32,
    pub bright_on_dark: bool,
    pub edge_mode: EdgeMode,
    pub include_masked: bool,
}

impl Default for FrangiConfig {
    fn default() -> Self {
        Self {
            beta: 0.5,
            c: 0.5,
            diffusion_alpha: 0.2,
            bright_on_dark: true,
            edge_mode: EdgeMode::OneSided,
            include_masked: false,
        }
    }
}

impl FrangiConfig {
    pub fn with_beta(mut self, beta: f32) -> Self {
        self.beta = beta;
        self
    }
    pub fn with_c(mut self, c: f32) -> Self {
        self.c = c;
        self
    }
    pub fn with_diffusion_alpha(mut self, a: f32) -> Self {
        self.diffusion_alpha = a;
        self
    }
    pub fn with_bright_on_dark(mut self, b: bool) -> Self {
        self.bright_on_dark = b;
        self
    }
    pub fn with_edge_mode(mut self, m: EdgeMode) -> Self {
        self.edge_mode = m;
        self
    }
    pub fn with_include_masked(mut self, im: bool) -> Self {
        self.include_masked = im;
        self
    }

    pub fn validate(&self) -> CoreResult<()> {
        if !(self.beta.is_finite() && self.beta > 0.0) {
            return Err(CoreError::InvalidValue {
                what: "frangi.beta must be finite and > 0",
            });
        }
        if !(self.c.is_finite() && self.c > 0.0) {
            return Err(CoreError::InvalidValue {
                what: "frangi.c must be finite and > 0",
            });
        }
        if !(self.diffusion_alpha.is_finite()
            && self.diffusion_alpha > 0.0
            && self.diffusion_alpha <= 0.25)
        {
            return Err(CoreError::InvalidValue {
                what: "frangi.diffusion_alpha must be in (0, 0.25]",
            });
        }
        Ok(())
    }
}

pub fn compute_frangi_vesselness<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    sigmas: &[u32],
    cfg: FrangiConfig,
) -> CoreResult<Field<'a>> {
    validate_grid_compat(field, grid)?;
    cfg.validate()?;
    if sigmas.is_empty() {
        return Err(CoreError::InvalidValue {
            what: "frangi sigmas must be non-empty",
        });
    }

    let mut sorted = sigmas.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    let n = field.len();
    let mut max_v = vec![0.0_f64; n];

    let beta_sq = (cfg.beta as f64).powi(2);
    let c_sq = (cfg.c as f64).powi(2);

    for &sigma in &sorted {
        let steps = sigma.checked_mul(sigma).ok_or(CoreError::InvalidValue {
            what: "frangi sigma² overflow",
        })?;

        let smooth = if steps == 0 {
            clone_field(field)?
        } else {
            diffuse_grid(
                field,
                grid,
                tile_plan,
                DiffusionConfig {
                    alpha: cfg.diffusion_alpha,
                    steps,
                    edge_mode: cfg.edge_mode,
                    include_masked: cfg.include_masked,
                },
            )?
        };

        let v_per_pixel = compute_vesselness_at_scale(
            &smooth,
            grid,
            cfg.edge_mode,
            cfg.include_masked,
            beta_sq,
            c_sq,
            cfg.bright_on_dark,
        )?;

        for i in 0..n {
            if v_per_pixel[i] > max_v[i] {
                max_v[i] = v_per_pixel[i];
            }
        }
    }

    let out: Vec<FieldValue> = max_v.into_iter().map(f64_to_value).collect();
    Field::new_unchecked(field.domain(), out)
}

#[allow(clippy::too_many_arguments)]
fn compute_vesselness_at_scale(
    field: &Field<'_>,
    grid: &GridIndex,
    edge_mode: EdgeMode,
    include_masked: bool,
    beta_sq: f64,
    c_sq: f64,
    bright_on_dark: bool,
) -> CoreResult<Vec<f64>> {
    let n = field.len();
    let mut out = vec![0.0_f64; n];

    #[cfg(feature = "parallel")]
    {
        out.par_iter_mut()
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .try_for_each(|(idx, slot)| -> CoreResult<()> {
                *slot = vesselness_at(
                    field,
                    grid,
                    idx,
                    edge_mode,
                    include_masked,
                    beta_sq,
                    c_sq,
                    bright_on_dark,
                )?;
                Ok(())
            })?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (idx, slot) in out.iter_mut().enumerate() {
            *slot = vesselness_at(
                field,
                grid,
                idx,
                edge_mode,
                include_masked,
                beta_sq,
                c_sq,
                bright_on_dark,
            )?;
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn vesselness_at(
    field: &Field<'_>,
    grid: &GridIndex,
    idx: usize,
    edge_mode: EdgeMode,
    include_masked: bool,
    beta_sq: f64,
    c_sq: f64,
    bright_on_dark: bool,
) -> CoreResult<f64> {
    if !include_masked && !field.domain().is_valid(idx) {
        return Ok(0.0);
    }
    let bin_id = idx as u32;
    let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
    let gx = gx as i32;
    let gy = gy as i32;
    let c = value_to_f64(field.values()[idx]);

    let l = neighbor_value(field, grid, gx - 1, gy, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, c));
    let r = neighbor_value(field, grid, gx + 1, gy, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, c));
    let u = neighbor_value(field, grid, gx, gy - 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, c));
    let d = neighbor_value(field, grid, gx, gy + 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, c));
    let ul = neighbor_value(field, grid, gx - 1, gy - 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, c));
    let ur = neighbor_value(field, grid, gx + 1, gy - 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, c));
    let dl = neighbor_value(field, grid, gx - 1, gy + 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, c));
    let dr = neighbor_value(field, grid, gx + 1, gy + 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, c));

    let ixx = l - 2.0 * c + r;
    let iyy = u - 2.0 * c + d;
    let ixy = (ur - ul - dr + dl) * 0.25;

    let tr = ixx + iyy;
    let det = ixx * iyy - ixy * ixy;
    let disc = (tr * tr - 4.0 * det).max(0.0).sqrt();
    let lam_a = 0.5 * (tr + disc);
    let lam_b = 0.5 * (tr - disc);

    // |λ1| ≤ |λ2|.
    let (lam1, lam2) = if lam_a.abs() <= lam_b.abs() {
        (lam_a, lam_b)
    } else {
        (lam_b, lam_a)
    };

    // Bright vessels: λ2 < 0; dark: λ2 > 0.
    if (bright_on_dark && lam2 > 0.0) || (!bright_on_dark && lam2 < 0.0) {
        return Ok(0.0);
    }
    if lam2 == 0.0 {
        return Ok(0.0);
    }

    let rb_sq = (lam1 / lam2).powi(2);
    let s_sq = lam1 * lam1 + lam2 * lam2;
    let v = (-rb_sq / (2.0 * beta_sq)).exp() * (1.0 - (-s_sq / (2.0 * c_sq)).exp());
    Ok(v)
}
