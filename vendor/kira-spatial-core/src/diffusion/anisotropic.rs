//! Perona–Malik anisotropic diffusion (1990) — edge-preserving smoothing.

use crate::field::Field;
use crate::{CoreError, CoreResult, GridIndex};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[non_exhaustive]
pub enum Conductance {
    Exponential,
    Inverse,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AnisotropicConfig {
    pub lambda: f32,
    pub k: f32,
    pub steps: u32,
    pub conductance: Conductance,
    pub include_masked: bool,
}

impl Default for AnisotropicConfig {
    fn default() -> Self {
        Self {
            lambda: 0.2,
            k: 0.1,
            steps: 1,
            conductance: Conductance::Exponential,
            include_masked: false,
        }
    }
}

impl AnisotropicConfig {
    pub fn with_lambda(mut self, lambda: f32) -> Self {
        self.lambda = lambda;
        self
    }
    pub fn with_k(mut self, k: f32) -> Self {
        self.k = k;
        self
    }
    pub fn with_steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }
    pub fn with_conductance(mut self, c: Conductance) -> Self {
        self.conductance = c;
        self
    }
    pub fn with_include_masked(mut self, include_masked: bool) -> Self {
        self.include_masked = include_masked;
        self
    }

    pub fn validate(&self) -> CoreResult<()> {
        if !self.lambda.is_finite() || self.lambda <= 0.0 {
            return Err(CoreError::InvalidValue {
                what: "anisotropic.lambda must be finite and > 0",
            });
        }
        if self.lambda > 0.25 {
            return Err(CoreError::InvalidValue {
                what: "anisotropic.lambda must be <= 0.25 for stability",
            });
        }
        if !self.k.is_finite() || self.k <= 0.0 {
            return Err(CoreError::InvalidValue {
                what: "anisotropic.k must be finite and > 0",
            });
        }
        Ok(())
    }
}

pub fn diffuse_anisotropic<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    cfg: AnisotropicConfig,
) -> CoreResult<Field<'a>> {
    cfg.validate()?;
    if field.len() != grid.n_bins() as usize {
        return Err(CoreError::LengthMismatch {
            what: "field/grid bin count",
            expected: field.len(),
            got: grid.n_bins() as usize,
        });
    }

    let n = field.len();
    let mut current = vec![0.0_f64; n];
    for i in 0..n {
        current[i] = field.values()[i] as f64;
        if !cfg.include_masked && !field.domain().is_valid(i) {
            current[i] = 0.0;
        }
    }
    let mut next = current.clone();

    let lambda = cfg.lambda as f64;
    let k = cfg.k as f64;
    let k_sq = k * k;
    let cond_kind = cfg.conductance;

    for _ in 0..cfg.steps {
        #[cfg(feature = "parallel")]
        {
            next.par_iter_mut()
                .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
                .enumerate()
                .try_for_each(|(idx, slot)| -> CoreResult<()> {
                    *slot = step_at(
                        idx,
                        &current,
                        grid,
                        field,
                        cfg.include_masked,
                        lambda,
                        k_sq,
                        cond_kind,
                    )?;
                    Ok(())
                })?;
        }
        #[cfg(not(feature = "parallel"))]
        {
            for (idx, slot) in next.iter_mut().enumerate() {
                *slot = step_at(
                    idx,
                    &current,
                    grid,
                    field,
                    cfg.include_masked,
                    lambda,
                    k_sq,
                    cond_kind,
                )?;
            }
        }
        std::mem::swap(&mut current, &mut next);
    }

    let out: Vec<crate::field::FieldValue> = current
        .into_iter()
        .map(|v| v as crate::field::FieldValue)
        .collect();
    Field::new_unchecked(field.domain(), out)
}

#[inline]
fn step_at(
    idx: usize,
    current: &[f64],
    grid: &GridIndex,
    field: &Field<'_>,
    include_masked: bool,
    lambda: f64,
    k_sq: f64,
    cond: Conductance,
) -> CoreResult<f64> {
    if !include_masked && !field.domain().is_valid(idx) {
        return Ok(0.0);
    }
    let bin_id = idx as u32;
    let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
    let gx = gx as i32;
    let gy = gy as i32;
    let c = current[idx];

    let neighbour = |ngx: i32, ngy: i32| -> f64 {
        grid.bin_at_with_mask(ngx, ngy, include_masked)
            .and_then(|b| current.get(b as usize).copied())
            .unwrap_or(c)
    };
    let dn = neighbour(gx, gy - 1) - c;
    let ds = neighbour(gx, gy + 1) - c;
    let de = neighbour(gx + 1, gy) - c;
    let dw = neighbour(gx - 1, gy) - c;

    let g = |s: f64| -> f64 {
        match cond {
            Conductance::Exponential => (-s * s / k_sq).exp(),
            Conductance::Inverse => 1.0 / (1.0 + s * s / k_sq),
        }
    };
    let cn = g(dn);
    let cs = g(ds);
    let ce = g(de);
    let cw = g(dw);

    Ok(c + lambda * (cn * dn + cs * ds + ce * de + cw * dw))
}
