use crate::numeric::Quantizer;
use crate::{CoreError, CoreResult};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridSpec {
    pub origin_x: i32,
    pub origin_y: i32,
    pub step: i32,
    pub width: u32,
    pub height: u32,
}

impl GridSpec {
    pub fn new(
        origin_x: i32,
        origin_y: i32,
        step: i32,
        width: u32,
        height: u32,
    ) -> CoreResult<Self> {
        if step <= 0 {
            return Err(CoreError::InvalidValue {
                what: "grid.step must be > 0",
            });
        }
        if width == 0 || height == 0 {
            return Err(CoreError::InvalidValue {
                what: "grid dimensions must be > 0",
            });
        }
        Ok(Self {
            origin_x,
            origin_y,
            step,
            width,
            height,
        })
    }

    pub fn bounds_half_open(&self) -> CoreResult<(i32, i32, i32, i32)> {
        let width_i32 = i32::try_from(self.width).map_err(|_| CoreError::InvalidValue {
            what: "grid width does not fit in i32",
        })?;
        let height_i32 = i32::try_from(self.height).map_err(|_| CoreError::InvalidValue {
            what: "grid height does not fit in i32",
        })?;
        let span_x = width_i32
            .checked_mul(self.step)
            .ok_or(CoreError::InvalidValue {
                what: "grid x-span overflows i32",
            })?;
        let span_y = height_i32
            .checked_mul(self.step)
            .ok_or(CoreError::InvalidValue {
                what: "grid y-span overflows i32",
            })?;
        let max_x = self
            .origin_x
            .checked_add(span_x)
            .ok_or(CoreError::InvalidValue {
                what: "grid max_x overflows i32",
            })?;
        let max_y = self
            .origin_y
            .checked_add(span_y)
            .ok_or(CoreError::InvalidValue {
                what: "grid max_y overflows i32",
            })?;
        Ok((self.origin_x, self.origin_y, max_x, max_y))
    }
}

#[derive(Debug, Clone)]
pub struct SpatialDomain {
    x_q: Vec<i32>,
    y_q: Vec<i32>,
    mask: Option<Vec<u8>>,
    grid: Option<GridSpec>,
}

impl SpatialDomain {
    pub fn new_quantized(
        x_q: Vec<i32>,
        y_q: Vec<i32>,
        mask: Option<Vec<u8>>,
        grid: Option<GridSpec>,
    ) -> CoreResult<Self> {
        if x_q.len() != y_q.len() {
            return Err(CoreError::LengthMismatch {
                what: "x_q/y_q",
                expected: x_q.len(),
                got: y_q.len(),
            });
        }
        if let Some(mask_ref) = &mask
            && mask_ref.len() != x_q.len()
        {
            return Err(CoreError::LengthMismatch {
                what: "mask",
                expected: x_q.len(),
                got: mask_ref.len(),
            });
        }
        if let Some(mask_ref) = &mask
            && !mask_ref.iter().all(|&m| m <= 1)
        {
            return Err(CoreError::InvalidValue {
                what: "mask values must be 0/1",
            });
        }
        Ok(Self {
            x_q,
            y_q,
            mask,
            grid,
        })
    }

    pub fn from_f64(
        x: &[f64],
        y: &[f64],
        quantizer: Quantizer,
        mask: Option<Vec<u8>>,
        grid: Option<GridSpec>,
    ) -> CoreResult<Self> {
        if x.len() != y.len() {
            return Err(CoreError::LengthMismatch {
                what: "x/y",
                expected: x.len(),
                got: y.len(),
            });
        }

        let mut x_q = Vec::with_capacity(x.len());
        let mut y_q = Vec::with_capacity(y.len());
        for i in 0..x.len() {
            let (qx, qy) = quantizer.quantize_xy(x[i], y[i])?;
            x_q.push(qx);
            y_q.push(qy);
        }

        Self::new_quantized(x_q, y_q, mask, grid)
    }

    pub fn len(&self) -> usize {
        self.x_q.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x_q.is_empty()
    }

    pub fn coord_q(&self, i: usize) -> CoreResult<(i32, i32)> {
        if i >= self.len() {
            return Err(CoreError::OutOfBounds {
                what: "SpatialDomain::coord_q",
                idx: i,
                len: self.len(),
            });
        }
        Ok((self.x_q[i], self.y_q[i]))
    }

    pub fn is_valid(&self, i: usize) -> bool {
        debug_assert!(
            i < self.len(),
            "SpatialDomain::is_valid index {} out of bounds (len = {})",
            i,
            self.len()
        );
        if i >= self.len() {
            return false;
        }
        self.mask.as_ref().is_none_or(|m| m[i] == 1)
    }

    pub fn is_valid_checked(&self, i: usize) -> CoreResult<bool> {
        if i >= self.len() {
            return Err(CoreError::OutOfBounds {
                what: "SpatialDomain::is_valid_checked",
                idx: i,
                len: self.len(),
            });
        }
        Ok(self.mask.as_ref().is_none_or(|m| m[i] == 1))
    }

    pub fn grid(&self) -> Option<GridSpec> {
        self.grid
    }
}
