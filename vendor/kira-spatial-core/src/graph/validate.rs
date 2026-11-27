use crate::graph::CsrGraph;
use crate::{CoreError, CoreResult};

impl CsrGraph {
    pub fn validate(&self) -> CoreResult<()> {
        let n = self.n as usize;
        if self.indptr.len() != n + 1 {
            return Err(CoreError::LengthMismatch {
                what: "csr.indptr",
                expected: n + 1,
                got: self.indptr.len(),
            });
        }
        if self.indptr.first().copied().unwrap_or(1) != 0 {
            return Err(CoreError::InvalidValue {
                what: "csr.indptr[0] must be 0",
            });
        }

        for w in self.indptr.windows(2) {
            if w[0] > w[1] {
                return Err(CoreError::InvalidValue {
                    what: "csr.indptr must be non-decreasing",
                });
            }
        }

        if self.indptr[n] as usize != self.indices.len() {
            return Err(CoreError::LengthMismatch {
                what: "csr.indices length",
                expected: self.indptr[n] as usize,
                got: self.indices.len(),
            });
        }

        for i in 0..self.n {
            let (start, end) = self.row_range(i)?;
            let row = &self.indices[start..end];
            for &nbr in row {
                if nbr >= self.n {
                    return Err(CoreError::InvalidValue {
                        what: "csr neighbor index out of range",
                    });
                }
            }
            for pair in row.windows(2) {
                if pair[0] >= pair[1] {
                    return Err(CoreError::InvalidValue {
                        what: "csr row neighbors must be strictly ascending",
                    });
                }
            }
        }

        if let Some(weights) = &self.weights {
            if weights.len() != self.indices.len() {
                return Err(CoreError::LengthMismatch {
                    what: "csr.weights length",
                    expected: self.indices.len(),
                    got: weights.len(),
                });
            }
            for &w in weights {
                if !w.is_finite() {
                    return Err(CoreError::InvalidValue {
                        what: "csr weights must be finite",
                    });
                }
            }
        }

        Ok(())
    }
}
