use crate::boundary::{BoundaryConfig, BoundaryResult, ThresholdMode};
use crate::diffusion::{DiffusionConfig, diffuse_grid};
use crate::field::{EdgeMode, GradientConfig, OpsConfig};
use crate::{CoreError, CoreResult, Field, GridIndex, TilePlan};

pub(crate) fn detect_boundary<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    cfg: BoundaryConfig,
) -> CoreResult<(BoundaryResult<'a>, Vec<f32>)> {
    if field.len() != grid.n_bins() as usize {
        return Err(CoreError::LengthMismatch {
            what: "field/grid length",
            expected: field.len(),
            got: grid.n_bins() as usize,
        });
    }

    let smooth = if cfg.smooth_steps == 0 {
        clone_field(field)?
    } else {
        diffuse_grid(
            field,
            grid,
            tile_plan,
            DiffusionConfig {
                alpha: cfg.smooth_alpha,
                steps: cfg.smooth_steps,
                edge_mode: EdgeMode::OneSided,
                include_masked: cfg.include_masked,
            },
        )?
    };

    let grad = smooth.gradient(
        grid,
        tile_plan,
        GradientConfig {
            edge_mode: EdgeMode::OneSided,
        },
        OpsConfig {
            include_masked: cfg.include_masked,
        },
    )?;

    let mut mag = vec![0.0_f32; field.len()];
    for (i, out) in mag.iter_mut().enumerate() {
        if !cfg.include_masked && !field.domain().is_valid(i) {
            *out = 0.0;
            continue;
        }
        let gx = grad.gx.values()[i] as f64;
        let gy = grad.gy.values()[i] as f64;
        *out = (gx * gx + gy * gy).sqrt() as f32;
    }

    let threshold = resolve_threshold(&mag, field, cfg.threshold, cfg.include_masked)?;

    let mut mask = vec![0_u8; field.len()];
    for i in 0..field.len() {
        if !cfg.include_masked && !field.domain().is_valid(i) {
            mask[i] = 0;
        } else {
            mask[i] = u8::from(mag[i] >= threshold);
        }
    }

    let (labels, n_components) =
        crate::boundary::cc::label_components(grid, &mask, cfg.connectivity_8)?;

    Ok((
        BoundaryResult {
            mask,
            labels,
            n_components,
            domain: field.domain(),
        },
        mag,
    ))
}

fn resolve_threshold(
    mag: &[f32],
    field: &Field<'_>,
    mode: ThresholdMode,
    include_masked: bool,
) -> CoreResult<f32> {
    match mode {
        ThresholdMode::Absolute(v) => {
            if !v.is_finite() || v < 0.0 {
                return Err(CoreError::InvalidValue {
                    what: "absolute threshold must be finite and >= 0",
                });
            }
            Ok(v)
        }
        ThresholdMode::Quantile(q) => {
            if !q.is_finite() || !(0.0..=1.0).contains(&q) {
                return Err(CoreError::InvalidValue {
                    what: "quantile must be in [0,1]",
                });
            }

            let mut vals = Vec::<f32>::with_capacity(mag.len());
            for (i, &v) in mag.iter().enumerate() {
                if !include_masked && !field.domain().is_valid(i) {
                    continue;
                }
                vals.push(v);
            }
            if vals.is_empty() {
                return Ok(0.0);
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            let idx = ((q as f64) * ((vals.len() - 1) as f64)).floor() as usize;
            Ok(vals[idx])
        }
    }
}

fn clone_field<'a>(field: &Field<'a>) -> CoreResult<Field<'a>> {
    let values: Vec<crate::field::FieldValue> = field.values().to_vec();
    Field::new_unchecked(field.domain(), values)
}
