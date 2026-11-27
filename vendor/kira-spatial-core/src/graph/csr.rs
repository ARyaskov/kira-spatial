use crate::{CoreError, CoreResult};

#[derive(Debug, Clone)]
pub struct CsrGraph {
    pub n: u32,
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub weights: Option<Vec<f32>>,
    pub directed: bool,
}

impl CsrGraph {
    pub fn row_range(&self, i: u32) -> CoreResult<(usize, usize)> {
        if i >= self.n {
            return Err(CoreError::OutOfBounds {
                what: "CsrGraph::row_range",
                idx: i as usize,
                len: self.n as usize,
            });
        }
        let start = self.indptr[i as usize] as usize;
        let end = self.indptr[i as usize + 1] as usize;
        Ok((start, end))
    }

    pub fn neighbors(&self, i: u32) -> CoreResult<&[u32]> {
        let (start, end) = self.row_range(i)?;
        Ok(&self.indices[start..end])
    }

    pub fn neighbors_with_weights(&self, i: u32) -> CoreResult<(&[u32], Option<&[f32]>)> {
        let (start, end) = self.row_range(i)?;
        let neighbors = &self.indices[start..end];
        let weights = self.weights.as_ref().map(|w| &w[start..end]);
        Ok((neighbors, weights))
    }

    pub fn empty(n: u32, directed: bool) -> Self {
        Self {
            n,
            indptr: vec![0; n as usize + 1],
            indices: Vec::new(),
            weights: None,
            directed,
        }
    }

    pub fn with_structure(
        n: u32,
        indptr: Vec<u32>,
        indices: Vec<u32>,
        directed: bool,
    ) -> CoreResult<Self> {
        let graph = Self {
            n,
            indptr,
            indices,
            weights: None,
            directed,
        };
        graph.validate()?;
        Ok(graph)
    }

    pub fn with_weights(mut self, weights: Vec<f32>) -> CoreResult<Self> {
        self.weights = Some(weights);
        self.validate()?;
        Ok(self)
    }
}
