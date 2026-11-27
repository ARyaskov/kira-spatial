//! Chunk-streaming source abstraction for out-of-core field consumers.

use crate::field::FieldValue;
use crate::{CoreError, CoreResult, SpatialDomain};

pub trait FieldSource {
    fn domain(&self) -> &SpatialDomain;
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn chunk_count(&self) -> usize;

    fn with_chunks<F>(&self, f: F) -> CoreResult<()>
    where
        F: FnMut(usize, &[FieldValue]) -> CoreResult<()>;
}

pub struct InMemoryFieldSource<'a, 'f> {
    pub field: &'f crate::field::Field<'a>,
    pub chunk_size: usize,
}

impl<'a, 'f> InMemoryFieldSource<'a, 'f> {
    pub fn new(field: &'f crate::field::Field<'a>, chunk_size: usize) -> CoreResult<Self> {
        if chunk_size == 0 {
            return Err(CoreError::InvalidValue {
                what: "InMemoryFieldSource chunk_size must be > 0",
            });
        }
        Ok(Self { field, chunk_size })
    }
}

impl<'a, 'f> FieldSource for InMemoryFieldSource<'a, 'f> {
    fn domain(&self) -> &SpatialDomain {
        self.field.domain()
    }
    fn len(&self) -> usize {
        self.field.len()
    }
    fn chunk_count(&self) -> usize {
        if self.chunk_size == 0 {
            return 0;
        }
        self.field.len().div_ceil(self.chunk_size)
    }
    fn with_chunks<F>(&self, mut f: F) -> CoreResult<()>
    where
        F: FnMut(usize, &[FieldValue]) -> CoreResult<()>,
    {
        for (i, chunk) in self.field.values().chunks(self.chunk_size).enumerate() {
            f(i * self.chunk_size, chunk)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FieldStats {
    pub count: u64,
    pub mean: f64,
    pub variance: f64,
    pub min: f64,
    pub max: f64,
}

pub fn compute_streaming_stats<S: FieldSource>(source: &S) -> CoreResult<FieldStats> {
    let mut count: u64 = 0;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;

    source.with_chunks(|_offset, chunk| {
        for &v in chunk {
            let x = v as f64;
            count += 1;
            let delta = x - mean;
            mean += delta / count as f64;
            let delta2 = x - mean;
            m2 += delta * delta2;
            if x < min {
                min = x;
            }
            if x > max {
                max = x;
            }
        }
        Ok(())
    })?;

    let variance = if count > 0 { m2 / count as f64 } else { 0.0 };
    if count == 0 {
        min = 0.0;
        max = 0.0;
    }

    Ok(FieldStats {
        count,
        mean: if count > 0 { mean } else { 0.0 },
        variance,
        min,
        max,
    })
}
