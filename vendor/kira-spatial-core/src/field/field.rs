use crate::domain::SpatialDomain;
#[cfg(not(feature = "f64_fields"))]
use crate::numeric::ensure_finite_f32;
#[cfg(feature = "f64_fields")]
use crate::numeric::ensure_finite_f64;
use crate::{CoreError, CoreResult};
use std::sync::Arc;

#[cfg(feature = "f64_fields")]
pub type FieldValue = f64;

#[cfg(not(feature = "f64_fields"))]
pub type FieldValue = f32;

#[derive(Debug)]
pub struct Field<'a> {
    values: Arc<Vec<FieldValue>>,
    domain: &'a SpatialDomain,
}

impl<'a> Field<'a> {
    pub fn new(domain: &'a SpatialDomain, values: Vec<FieldValue>) -> CoreResult<Self> {
        if values.len() != domain.len() {
            return Err(CoreError::LengthMismatch {
                what: "field.values",
                expected: domain.len(),
                got: values.len(),
            });
        }

        #[cfg(feature = "f64_fields")]
        {
            for &v in &values {
                ensure_finite_f64(v, "field value")?;
            }
        }

        #[cfg(not(feature = "f64_fields"))]
        {
            for &v in &values {
                ensure_finite_f32(v, "field value")?;
            }
        }

        Ok(Self {
            values: Arc::new(values),
            domain,
        })
    }

    pub fn from_arc(domain: &'a SpatialDomain, values: Arc<Vec<FieldValue>>) -> CoreResult<Self> {
        if values.len() != domain.len() {
            return Err(CoreError::LengthMismatch {
                what: "field.values",
                expected: domain.len(),
                got: values.len(),
            });
        }

        #[cfg(feature = "f64_fields")]
        {
            for &v in values.iter() {
                ensure_finite_f64(v, "field value")?;
            }
        }
        #[cfg(not(feature = "f64_fields"))]
        {
            for &v in values.iter() {
                ensure_finite_f32(v, "field value")?;
            }
        }

        Ok(Self { values, domain })
    }

    #[cfg(not(feature = "f64_fields"))]
    pub fn from_arc_f32(domain: &'a SpatialDomain, values: Arc<Vec<f32>>) -> CoreResult<Self> {
        Self::from_arc(domain, values)
    }

    #[cfg(feature = "f64_fields")]
    pub fn from_arc_f32(domain: &'a SpatialDomain, values: Arc<Vec<f32>>) -> CoreResult<Self> {
        let converted: Vec<f64> = values.iter().map(|&v| v as f64).collect();
        Self::new(domain, converted)
    }

    // Skips finiteness scan; for operator outputs derived from finite inputs via finite-preserving math.
    pub(crate) fn new_unchecked(
        domain: &'a SpatialDomain,
        values: Vec<FieldValue>,
    ) -> CoreResult<Self> {
        if values.len() != domain.len() {
            return Err(CoreError::LengthMismatch {
                what: "field.values",
                expected: domain.len(),
                got: values.len(),
            });
        }

        #[cfg(debug_assertions)]
        {
            for &v in &values {
                debug_assert!(
                    (v as f64).is_finite(),
                    "Field::new_unchecked received non-finite value"
                );
            }
        }

        Ok(Self {
            values: Arc::new(values),
            domain,
        })
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn values(&self) -> &[FieldValue] {
        &self.values
    }

    pub fn values_mut(&mut self) -> &mut [FieldValue] {
        let vec_ref: &mut Vec<FieldValue> = Arc::make_mut(&mut self.values);
        vec_ref.as_mut_slice()
    }

    pub fn into_values(self) -> Vec<FieldValue> {
        Arc::try_unwrap(self.values).unwrap_or_else(|arc| (*arc).clone())
    }

    pub fn values_arc(&self) -> Arc<Vec<FieldValue>> {
        Arc::clone(&self.values)
    }

    pub fn chunks(&self, chunk_size: usize) -> std::slice::Chunks<'_, FieldValue> {
        self.values.chunks(chunk_size)
    }

    pub fn chunks_with_offsets(
        &self,
        chunk_size: usize,
    ) -> impl Iterator<Item = (usize, &[FieldValue])> {
        self.values
            .chunks(chunk_size)
            .enumerate()
            .map(move |(i, slice)| (i * chunk_size, slice))
    }

    pub fn domain(&self) -> &'a SpatialDomain {
        self.domain
    }
}
