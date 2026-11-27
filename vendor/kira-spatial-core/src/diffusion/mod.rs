mod anisotropic;
mod graph;
mod grid;

use crate::{CoreError, CoreResult, EdgeMode};
use serde::{Deserialize, Serialize};

pub use anisotropic::{AnisotropicConfig, Conductance, diffuse_anisotropic};
pub use graph::diffuse_graph;
pub use grid::diffuse_grid;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DiffusionConfig {
    pub alpha: f32,
    pub steps: u32,
    pub edge_mode: EdgeMode,
    pub include_masked: bool,
}

impl Default for DiffusionConfig {
    fn default() -> Self {
        Self {
            alpha: 0.2,
            steps: 1,
            edge_mode: EdgeMode::OneSided,
            include_masked: false,
        }
    }
}

impl DiffusionConfig {
    pub fn validate(&self) -> CoreResult<()> {
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(CoreError::InvalidValue {
                what: "diffusion alpha must be finite and > 0",
            });
        }
        if self.alpha > 0.25 {
            return Err(CoreError::InvalidValue {
                what: "diffusion alpha must be <= 0.25 for explicit stencil-5 stability",
            });
        }
        Ok(())
    }

    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }
    pub fn with_steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }
    pub fn with_edge_mode(mut self, edge_mode: EdgeMode) -> Self {
        self.edge_mode = edge_mode;
        self
    }
    pub fn with_include_masked(mut self, include_masked: bool) -> Self {
        self.include_masked = include_masked;
        self
    }
}
