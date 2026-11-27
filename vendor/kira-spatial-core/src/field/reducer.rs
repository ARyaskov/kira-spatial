use crate::numeric::DIV_EPSILON_F64;
use crate::{CoreError, CoreResult};

pub fn sum_f64(values: &[f32]) -> f64 {
    crate::simd::window_sum::sum(values)
}

pub fn mean_f64(sum: f64, count: usize) -> f64 {
    if count == 0 { 0.0 } else { sum / count as f64 }
}

pub fn weighted_mean_f64(values: &[f32], weights: &[f64]) -> CoreResult<f64> {
    if values.len() != weights.len() {
        return Err(CoreError::LengthMismatch {
            what: "weighted_mean values/weights",
            expected: values.len(),
            got: weights.len(),
        });
    }

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&v, &w) in values.iter().zip(weights.iter()) {
        num += (v as f64) * w;
        den += w;
    }

    if den.abs() <= DIV_EPSILON_F64 {
        Ok(0.0)
    } else {
        Ok(num / den)
    }
}

pub fn trimmed_mean_f64(values: &mut [f32], trim_frac: f32) -> CoreResult<f64> {
    if !(0.0..0.5).contains(&trim_frac) {
        return Err(CoreError::InvalidValue {
            what: "trim_frac must be in [0, 0.5)",
        });
    }

    if values.is_empty() {
        return Ok(0.0);
    }

    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    let k = ((n as f64) * (trim_frac as f64)).floor() as usize;
    if k.saturating_mul(2) >= n {
        return Ok(0.0);
    }

    let kept = &values[k..(n - k)];
    Ok(mean_f64(sum_f64(kept), kept.len()))
}
