mod csr_bin_major;
mod traits;

pub use csr_bin_major::BinMajorCsrView;
pub use traits::{
    BinMajorCsr, GeneIndex, GeneIndexView, validate_bin_major_csr, validate_gene_index,
};
