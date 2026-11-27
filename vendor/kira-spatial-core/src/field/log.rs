use crate::diffusion::{DiffusionConfig, diffuse_grid};
use crate::field::Field;
use crate::field::FieldValue;
use crate::field::ops::{
    MultiScaleLogConfig, MultiScaleLogResult, OpsConfig, clone_field, f64_to_value,
    validate_grid_compat, value_to_f64,
};
use crate::{CoreError, CoreResult, GridIndex, TilePlan};

/// Multiscale Laplacian-of-Gaussian (LoG) blob response.
///
/// Each requested `sigma` (in grid cells) is realized by explicit heat diffusion
/// whose step count is chosen so the achieved Gaussian std matches `sigma`:
/// after `k` forward-Euler steps with rate `α` the variance is `2·α·k` cells²,
/// so `k = round(σ² / (2α))`. The LoG response is then γ-scale-normalized
/// (multiplied by `σ^{2γ}`, Lindeberg 1998) so blob responses are comparable
/// across scales — without this the raw Laplacian is biased toward fine scales.
pub(crate) fn compute_multiscale_log<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    sigmas: &[u32],
    cfg: MultiScaleLogConfig,
) -> CoreResult<MultiScaleLogResult<'a>> {
    validate_grid_compat(field, grid)?;

    if sigmas.is_empty() {
        return Err(CoreError::InvalidValue {
            what: "LoG sigmas must be non-empty",
        });
    }
    if !cfg.alpha.is_finite() || cfg.alpha <= 0.0 || cfg.alpha > 0.25 {
        return Err(CoreError::InvalidValue {
            what: "LoG alpha must be finite in (0, 0.25]",
        });
    }
    if !cfg.gamma.is_finite() || cfg.gamma < 0.0 {
        return Err(CoreError::InvalidValue {
            what: "LoG gamma must be finite and >= 0",
        });
    }

    let mut sorted = sigmas.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    let alpha = cfg.alpha as f64;
    let mut responses = Vec::<Field<'a>>::with_capacity(sorted.len());
    for &sigma in &sorted {
        let sigma_f = sigma as f64;
        // Steps to realize a Gaussian of std == sigma cells under explicit diffusion.
        let steps = if sigma == 0 {
            0
        } else {
            (sigma_f * sigma_f / (2.0 * alpha)).round().max(1.0) as u32
        };

        let smooth = if steps == 0 {
            clone_field(field)?
        } else {
            diffuse_grid(
                field,
                grid,
                tile_plan,
                DiffusionConfig {
                    alpha: cfg.alpha,
                    steps,
                    edge_mode: cfg.edge_mode,
                    include_masked: cfg.include_masked,
                },
            )?
        };

        let lap = crate::field::divergence::compute_divergence_of_gradient(
            &smooth,
            grid,
            tile_plan,
            cfg.edge_mode,
            OpsConfig {
                include_masked: cfg.include_masked,
            },
        )?;

        // γ-normalization: multiply by σ^{2γ} so responses are scale-comparable.
        let response = if cfg.scale_normalize && sigma != 0 {
            let factor = sigma_f.powf(2.0 * cfg.gamma as f64);
            let scaled: Vec<FieldValue> = lap
                .values()
                .iter()
                .map(|&v| f64_to_value(value_to_f64(v) * factor))
                .collect();
            Field::new_unchecked(field.domain(), scaled)?
        } else if cfg.scale_normalize {
            // σ == 0: scale-normalized LoG of the unsmoothed field is identically 0.
            Field::new_unchecked(field.domain(), vec![f64_to_value(0.0); field.len()])?
        } else {
            lap
        };
        responses.push(response);
    }

    Ok(MultiScaleLogResult {
        sigmas: sorted,
        responses,
    })
}
