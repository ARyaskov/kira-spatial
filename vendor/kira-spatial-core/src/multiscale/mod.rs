use crate::diffusion::{DiffusionConfig, diffuse_grid};
use crate::field::{EdgeMode, Field, GradientConfig, OpsConfig};
use crate::{CoreResult, GridIndex, TilePlan};
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct ScaleSignature {
    pub scales: Vec<u32>,
    pub variance: Vec<f64>,
    pub gradient_energy: Vec<f64>,
}

pub fn compute_scale_signature<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    alpha: f32,
    scales: &[u32],
) -> CoreResult<ScaleSignature> {
    let mut scales_sorted = scales.to_vec();
    scales_sorted.sort_unstable();
    scales_sorted.dedup();

    let mut variance = Vec::with_capacity(scales_sorted.len());
    let mut grad_energy = Vec::with_capacity(scales_sorted.len());

    let mut current = field_from_existing(field)?;
    let mut done_steps = 0_u32;

    for &s in &scales_sorted {
        if s < done_steps {
            continue;
        }
        let delta = s - done_steps;
        if delta > 0 {
            current = diffuse_grid(
                &current,
                grid,
                tile_plan,
                DiffusionConfig {
                    alpha,
                    steps: delta,
                    edge_mode: EdgeMode::OneSided,
                    include_masked: false,
                },
            )?;
            done_steps = s;
        }

        variance.push(variance_welford(&current, false));
        let grad = current.gradient(
            grid,
            tile_plan,
            GradientConfig {
                edge_mode: EdgeMode::OneSided,
            },
            OpsConfig {
                include_masked: false,
            },
        )?;
        grad_energy.push(gradient_energy_mean(&grad.gx, &grad.gy, false));
    }

    Ok(ScaleSignature {
        scales: scales_sorted,
        variance,
        gradient_energy: grad_energy,
    })
}

fn field_from_existing<'a>(f: &Field<'a>) -> CoreResult<Field<'a>> {
    let values: Vec<crate::field::FieldValue> = f.values().to_vec();
    Field::new(f.domain(), values)
}

fn variance_welford(field: &Field<'_>, include_masked: bool) -> f64 {
    let mut n = 0_u64;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;

    for i in 0..field.len() {
        if !include_masked && !field.domain().is_valid(i) {
            continue;
        }
        let x = field.values()[i] as f64;
        n += 1;
        let delta = x - mean;
        mean += delta / n as f64;
        let delta2 = x - mean;
        m2 += delta * delta2;
    }

    if n == 0 { 0.0 } else { m2 / n as f64 }
}

fn gradient_energy_mean(gx: &Field<'_>, gy: &Field<'_>, include_masked: bool) -> f64 {
    let mut n = 0_u64;
    let mut acc = 0.0_f64;
    for i in 0..gx.len() {
        if !include_masked && !gx.domain().is_valid(i) {
            continue;
        }
        let vx = gx.values()[i] as f64;
        let vy = gy.values()[i] as f64;
        acc += vx * vx + vy * vy;
        n += 1;
    }
    if n == 0 { 0.0 } else { acc / n as f64 }
}
