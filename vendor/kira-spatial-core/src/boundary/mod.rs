mod cc;
mod detect;
mod metrics;

use crate::field::Field;
use crate::{CoreResult, GridIndex, SpatialDomain, TilePlan};
use serde::{Deserialize, Serialize};

pub use metrics::{
    BoundaryMetrics, ComponentStats, compute_boundary_metrics, compute_component_stats,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ThresholdMode {
    Absolute(f32),
    Quantile(f32),
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BoundaryConfig {
    pub smooth_steps: u32,
    pub smooth_alpha: f32,
    pub threshold: ThresholdMode,
    pub include_masked: bool,
    pub connectivity_8: bool,
}

#[derive(Debug)]
pub struct BoundaryResult<'a> {
    pub mask: Vec<u8>,
    pub labels: Vec<u32>,
    pub n_components: u32,
    pub domain: &'a SpatialDomain,
}

pub struct Boundary;

impl Boundary {
    pub fn detect<'a>(
        field: &Field<'a>,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        cfg: BoundaryConfig,
    ) -> CoreResult<(BoundaryResult<'a>, BoundaryMetrics)> {
        let (result, mag) = detect::detect_boundary(field, grid, tile_plan, cfg)?;
        let metrics = metrics::compute_boundary_metrics(&result, &mag)?;
        Ok((result, metrics))
    }
}
