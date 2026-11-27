use crate::{CoreError, CoreResult};

pub trait BinMajorCsr {
    fn n_bins(&self) -> u32;
    fn n_genes(&self) -> u32;
    fn indptr(&self) -> &[u32];
    fn indices(&self) -> &[u32];
    fn data(&self) -> &[f32];
}

#[derive(Debug, Clone, Copy)]
pub struct GeneIndexView<'a> {
    pub indptr: &'a [u32],
    pub bins: &'a [u32],
    pub data: &'a [f32],
}

pub trait GeneIndex {
    fn gene_index(&self) -> Option<GeneIndexView<'_>> {
        None
    }
}

pub fn validate_bin_major_csr(csr: &impl BinMajorCsr) -> CoreResult<()> {
    let n_bins = csr.n_bins() as usize;
    let n_genes = csr.n_genes();
    let indptr = csr.indptr();
    let indices = csr.indices();
    let data = csr.data();

    if indptr.len() != n_bins + 1 {
        return Err(CoreError::LengthMismatch {
            what: "expr.bin_major.indptr",
            expected: n_bins + 1,
            got: indptr.len(),
        });
    }
    if indptr.first().copied().unwrap_or(1) != 0 {
        return Err(CoreError::InvalidValue {
            what: "expr.bin_major.indptr[0] must be 0",
        });
    }
    for w in indptr.windows(2) {
        if w[0] > w[1] {
            return Err(CoreError::InvalidValue {
                what: "expr.bin_major.indptr must be non-decreasing",
            });
        }
    }

    let nnz = indptr[n_bins] as usize;
    if nnz != indices.len() {
        return Err(CoreError::LengthMismatch {
            what: "expr.bin_major.indices",
            expected: nnz,
            got: indices.len(),
        });
    }
    if nnz != data.len() {
        return Err(CoreError::LengthMismatch {
            what: "expr.bin_major.data",
            expected: nnz,
            got: data.len(),
        });
    }

    for &g in indices {
        if g >= n_genes {
            return Err(CoreError::InvalidValue {
                what: "expr.bin_major.gene index out of range",
            });
        }
    }
    for &v in data {
        if !v.is_finite() {
            return Err(CoreError::InvalidValue {
                what: "expr.bin_major.data must be finite",
            });
        }
    }

    Ok(())
}

pub fn validate_gene_index(csr: &(impl BinMajorCsr + GeneIndex)) -> CoreResult<()> {
    let Some(view) = csr.gene_index() else {
        return Ok(());
    };

    let n_genes = csr.n_genes() as usize;
    let n_bins = csr.n_bins();

    if view.indptr.len() != n_genes + 1 {
        return Err(CoreError::LengthMismatch {
            what: "expr.gene_index.indptr",
            expected: n_genes + 1,
            got: view.indptr.len(),
        });
    }
    if view.indptr.first().copied().unwrap_or(1) != 0 {
        return Err(CoreError::InvalidValue {
            what: "expr.gene_index.indptr[0] must be 0",
        });
    }
    for w in view.indptr.windows(2) {
        if w[0] > w[1] {
            return Err(CoreError::InvalidValue {
                what: "expr.gene_index.indptr must be non-decreasing",
            });
        }
    }

    let nnz = view.indptr[n_genes] as usize;
    if nnz != view.bins.len() {
        return Err(CoreError::LengthMismatch {
            what: "expr.gene_index.bins",
            expected: nnz,
            got: view.bins.len(),
        });
    }
    if nnz != view.data.len() {
        return Err(CoreError::LengthMismatch {
            what: "expr.gene_index.data",
            expected: nnz,
            got: view.data.len(),
        });
    }

    for &b in view.bins {
        if b >= n_bins {
            return Err(CoreError::InvalidValue {
                what: "expr.gene_index.bin out of range",
            });
        }
    }
    for &v in view.data {
        if !v.is_finite() {
            return Err(CoreError::InvalidValue {
                what: "expr.gene_index.data must be finite",
            });
        }
    }

    Ok(())
}
