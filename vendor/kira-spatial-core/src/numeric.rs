use crate::{CoreError, CoreResult};
use serde::{Deserialize, Serialize};
use std::fmt;

pub const DETERMINISTIC_F64_PRECISION: usize = 12;
pub const DIV_EPSILON_F64: f64 = 1.0e-12;

pub fn ensure_finite_f32(value: f32, what: &'static str) -> CoreResult<f32> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(CoreError::InvalidValue { what })
    }
}

pub fn ensure_finite_f64(value: f64, what: &'static str) -> CoreResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(CoreError::InvalidValue { what })
    }
}

pub fn format_f64(x: f64) -> CoreResult<String> {
    ensure_finite_f64(x, "format_f64 input")?;
    Ok(format!("{x:.DETERMINISTIC_F64_PRECISION$e}"))
}

pub struct Format64(pub f64);

impl fmt::Display for Format64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.0.is_finite() {
            return Err(fmt::Error);
        }
        write!(f, "{:.*e}", DETERMINISTIC_F64_PRECISION, self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quantizer {
    scale: f64,
}

impl Quantizer {
    pub fn new(scale: f64) -> CoreResult<Self> {
        ensure_finite_f64(scale, "quantizer scale")?;
        if scale <= 0.0 {
            return Err(CoreError::InvalidValue {
                what: "quantizer scale must be > 0",
            });
        }
        Ok(Self { scale })
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    pub fn quantize(&self, v: f64) -> CoreResult<i32> {
        ensure_finite_f64(v, "quantize input")?;
        let scaled = v * self.scale;
        ensure_finite_f64(scaled, "quantized scaled value")?;

        let rounded = scaled.round();
        if rounded < i32::MIN as f64 || rounded > i32::MAX as f64 {
            return Err(CoreError::InvalidValue {
                what: "quantized value out of i32 range",
            });
        }
        Ok(rounded as i32)
    }

    pub fn quantize_xy(&self, x: f64, y: f64) -> CoreResult<(i32, i32)> {
        Ok((self.quantize(x)?, self.quantize(y)?))
    }

    pub fn dequantize(&self, q: i32) -> f64 {
        (q as f64) / self.scale
    }

    pub fn dequantize_xy(&self, qx: i32, qy: i32) -> (f64, f64) {
        (self.dequantize(qx), self.dequantize(qy))
    }
}
