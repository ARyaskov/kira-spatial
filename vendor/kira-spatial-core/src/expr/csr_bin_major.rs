use crate::expr::{BinMajorCsr, GeneIndex, GeneIndexView};

#[derive(Clone, Copy, Debug)]
pub struct BinMajorCsrView<'a> {
    n_bins: u32,
    n_genes: u32,
    indptr: &'a [u32],
    indices: &'a [u32],
    data: &'a [f32],
    gene_index: Option<GeneIndexView<'a>>,
}

impl<'a> BinMajorCsrView<'a> {
    pub fn new(
        n_bins: u32,
        n_genes: u32,
        indptr: &'a [u32],
        indices: &'a [u32],
        data: &'a [f32],
    ) -> Self {
        Self {
            n_bins,
            n_genes,
            indptr,
            indices,
            data,
            gene_index: None,
        }
    }

    pub fn with_gene_index(
        mut self,
        gene_indptr: &'a [u32],
        gene_bins: &'a [u32],
        gene_data: &'a [f32],
    ) -> Self {
        self.gene_index = Some(GeneIndexView {
            indptr: gene_indptr,
            bins: gene_bins,
            data: gene_data,
        });
        self
    }
}

impl BinMajorCsr for BinMajorCsrView<'_> {
    fn n_bins(&self) -> u32 {
        self.n_bins
    }

    fn n_genes(&self) -> u32 {
        self.n_genes
    }

    fn indptr(&self) -> &[u32] {
        self.indptr
    }

    fn indices(&self) -> &[u32] {
        self.indices
    }

    fn data(&self) -> &[f32] {
        self.data
    }
}

impl GeneIndex for BinMajorCsrView<'_> {
    fn gene_index(&self) -> Option<GeneIndexView<'_>> {
        self.gene_index
    }
}
