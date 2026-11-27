//! Per-bin expression normalization and panel aggregation.

use crate::cli::{NormalizeMode, PanelMode};
use crate::error::OrchestratorError;

/// Numerically safe `ln(1 + max(v, 0))` — counts are non-negative; guards NaN/Inf.
#[inline]
fn log1p_nonneg(v: f32) -> f32 {
    let x = if v.is_finite() { v.max(0.0) } else { 0.0 };
    x.ln_1p()
}

/// Transform a gene using library sizes aligned to its analysis bins.
pub(crate) fn normalize_gene(
    values: &mut [f32],
    libsize: Option<&[f32]>,
    mode: NormalizeMode,
    target_sum: f32,
) -> Result<(), OrchestratorError> {
    match mode {
        NormalizeMode::None => {}
        NormalizeMode::Log1p => {
            for value in values {
                *value = log1p_nonneg(*value);
            }
        }
        NormalizeMode::CpmLog1p => {
            let libsize = libsize
                .filter(|counts| counts.len() == values.len())
                .ok_or(OrchestratorError::InvalidInput(
                    "library-size normalization requires total UMI counts aligned with the expression bins",
                ))?;
            for (value, &total) in values.iter_mut().zip(libsize) {
                let scaled = if total > 0.0 && total.is_finite() && value.is_finite() {
                    f64::from(value.max(0.0)) * f64::from(target_sum) / f64::from(total)
                } else {
                    0.0
                };
                *value = scaled.ln_1p() as f32;
            }
        }
    }
    Ok(())
}

/// Aggregate already-normalized per-gene fields into a single field.
///
/// A single gene passes through unchanged. Multi-gene panels use either a plain
/// sum or the mean of gene-wise z-scores (default). `valid` marks bins
/// included in the module-score statistics; its length must match each field.
pub(crate) fn aggregate_panel(
    per_gene: &[Vec<f32>],
    valid: &[bool],
    mode: PanelMode,
) -> Result<Vec<f32>, OrchestratorError> {
    if per_gene.is_empty() {
        return Err(OrchestratorError::InvalidInput(
            "panel aggregation requires at least one gene",
        ));
    }
    if per_gene.len() == 1 {
        return Ok(per_gene[0].clone());
    }
    match mode {
        PanelMode::Sum => {
            let n = per_gene[0].len();
            let mut out = vec![0.0_f32; n];
            for gene in per_gene {
                if gene.len() != n {
                    return Err(OrchestratorError::InvalidInput(
                        "per-gene field length mismatch in panel sum",
                    ));
                }
                for (o, &v) in out.iter_mut().zip(gene.iter()) {
                    *o += v;
                }
            }
            Ok(out)
        }
        PanelMode::MeanZscore => {
            let refs: Vec<&[f32]> = per_gene.iter().map(|v| v.as_slice()).collect();
            Ok(kira_spatial_field::module_score(&refs, valid)?)
        }
    }
}
