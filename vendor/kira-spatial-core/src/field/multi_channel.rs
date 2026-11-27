//! Multi-channel field wrapper over N parallel `Field`s sharing one domain.

use crate::field::Field;
use crate::{CoreError, CoreResult, SpatialDomain};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(Debug)]
pub struct MultiField<'a> {
    channels: Vec<Field<'a>>,
    domain: &'a SpatialDomain,
}

impl<'a> MultiField<'a> {
    pub fn new(channels: Vec<Field<'a>>) -> CoreResult<Self> {
        let first = channels.first().ok_or(CoreError::InvalidValue {
            what: "MultiField requires at least one channel",
        })?;
        let domain = first.domain();
        let len = first.len();
        for (i, ch) in channels.iter().enumerate().skip(1) {
            if !std::ptr::eq(ch.domain(), domain) {
                return Err(CoreError::InvalidValue {
                    what: "MultiField channels must share the same SpatialDomain",
                });
            }
            if ch.len() != len {
                return Err(CoreError::LengthMismatch {
                    what: "MultiField channel length",
                    expected: len,
                    got: ch.len(),
                });
            }
            let _ = i;
        }
        Ok(Self { channels, domain })
    }

    pub fn channels(&self) -> &[Field<'a>] {
        &self.channels
    }

    pub fn channels_mut(&mut self) -> &mut [Field<'a>] {
        &mut self.channels
    }

    pub fn into_channels(self) -> Vec<Field<'a>> {
        self.channels
    }

    pub fn n_channels(&self) -> usize {
        self.channels.len()
    }

    pub fn len(&self) -> usize {
        self.channels.first().map(|c| c.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    pub fn domain(&self) -> &'a SpatialDomain {
        self.domain
    }

    pub fn map_per_channel<T, F>(&self, op: F) -> CoreResult<Vec<T>>
    where
        F: Fn(&Field<'a>) -> CoreResult<T> + Sync,
        T: Send,
    {
        #[cfg(feature = "parallel")]
        {
            self.channels.par_iter().map(&op).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            self.channels.iter().map(&op).collect()
        }
    }
}
