//! mmap-backed read-only field storage. The only unsafe-using module in the crate.

#![allow(unsafe_code)]

use crate::field::Field;
use crate::{CoreError, CoreResult, SpatialDomain};
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

pub struct MmapField<'a> {
    mmap: Arc<Mmap>,
    domain: &'a SpatialDomain,
}

impl<'a> MmapField<'a> {
    pub fn open_f32(domain: &'a SpatialDomain, path: &Path) -> CoreResult<Self> {
        let file = File::open(path).map_err(|_| CoreError::Unsupported {
            what: "MmapField: cannot open input file",
        })?;
        // SAFETY: caller guarantees the file is not mutated while the mapping is alive.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|_| CoreError::Unsupported {
                what: "MmapField: mmap failed",
            })?
        };

        Self::from_mmap(domain, mmap)
    }

    pub fn from_mmap(domain: &'a SpatialDomain, mmap: Mmap) -> CoreResult<Self> {
        let expected = domain.len().checked_mul(std::mem::size_of::<f32>()).ok_or(
            CoreError::InvalidValue {
                what: "MmapField: domain length overflows byte count",
            },
        )?;
        if mmap.len() != expected {
            return Err(CoreError::LengthMismatch {
                what: "MmapField byte length",
                expected,
                got: mmap.len(),
            });
        }

        let bytes: &[u8] = &mmap[..];
        let values: &[f32] =
            bytemuck::try_cast_slice(bytes).map_err(|_| CoreError::Unsupported {
                what: "MmapField: file bytes not 4-byte aligned for f32",
            })?;

        for &v in values {
            if !v.is_finite() {
                return Err(CoreError::InvalidValue {
                    what: "MmapField: non-finite value in mmap region",
                });
            }
        }

        Ok(Self {
            mmap: Arc::new(mmap),
            domain,
        })
    }

    pub fn values(&self) -> &[f32] {
        bytemuck::cast_slice(&self.mmap[..])
    }

    pub fn len(&self) -> usize {
        self.values().len()
    }

    pub fn is_empty(&self) -> bool {
        self.values().is_empty()
    }

    pub fn domain(&self) -> &'a SpatialDomain {
        self.domain
    }

    pub fn to_field(&self) -> CoreResult<Field<'a>> {
        let values: Vec<f32> = self.values().to_vec();
        Field::from_arc_f32(self.domain, Arc::new(values))
    }
}
