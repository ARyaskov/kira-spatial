// `deny` not `forbid`: gated `interop::mmap_io` opts back in for `memmap2`.
#![deny(unsafe_code)]

mod boundary;
mod cache;
mod cluster;
mod diffusion;
pub mod domain;
mod error;
mod expr;
mod field;
mod geometry;
mod graph;
mod index;
pub mod interop;
mod multiscale;
mod numeric;
mod overlay;
mod pipeline;
mod simd;
mod stats;
mod tile;
mod workspace;

pub use crate::boundary::{
    Boundary, BoundaryConfig, BoundaryMetrics, BoundaryResult, ComponentStats, ThresholdMode,
    compute_boundary_metrics, compute_component_stats,
};
pub use crate::cluster::{BACKGROUND_LABEL, DomainConfig, DomainResult, detect_domains};
pub use crate::diffusion::{
    AnisotropicConfig, Conductance, DiffusionConfig, diffuse_anisotropic, diffuse_graph,
    diffuse_grid,
};
pub use crate::domain::{GridSpec, SpatialDomain};
pub use crate::error::{CoreError, CoreResult, CoreResultExt};
pub use crate::expr::{
    BinMajorCsr, BinMajorCsrView, GeneIndex, GeneIndexView, validate_bin_major_csr,
    validate_gene_index,
};
pub use crate::field::{
    DbcFractalConfig, DbcFractalResult, DistanceThreshold, EdgeMode, Field, FieldValue, FillMode,
    FractalDimensionConfig, FractalDimensionResult, FrangiConfig, GaborConfig, GeneFieldConfig,
    GradientConfig, GradientField, HessianConfig, HessianFeature, LaplacianConfig,
    LaplacianStencil, MultiScaleLogConfig, MultiScaleLogResult, OpsConfig, PanelFieldConfig,
    PanelReduce, SkeletonAlgorithm, SkeletonConfig, SkeletonEdge, SkeletonGraph, SkeletonNode,
    SkeletonResult, SpatialOperator, StructureTensorConfig, StructureTensorField, WindowConfig,
    WindowMetric, build_gene_field, build_gene_field_cached,
    build_gene_field_cached_with_gene_index, build_gene_field_with_gene_index, build_panel_field,
    build_panel_field_cached, build_panel_field_cached_with_gene_index,
    build_panel_field_with_gene_index, build_panel_fields_batch, compute_dbc_fractal_dimension,
    compute_frangi_vesselness, compute_gabor, map_fields_batch,
};
pub use crate::field::{
    FieldSource, FieldStats, InMemoryFieldSource, MultiField, WATERSHED, WatershedConfig,
    WatershedResult, compute_streaming_stats, compute_watershed,
};
pub use crate::geometry::{DistanceMetric, Point2f, Point2i, RectI, dist_f64, dist2_i32};
pub use crate::graph::{
    CsrGraph, GridAdjacency, WeightConfig, WeightModel, attach_weights, attach_weights_owned,
    build_grid_adjacency, build_knn_graph_grid, build_radius_graph_grid, make_symmetric_union,
};
pub use crate::index::{GridIndex, Tile, WindowIter};
pub use crate::multiscale::{ScaleSignature, compute_scale_signature};
pub use crate::numeric::{Format64, Quantizer, format_f64};
pub use crate::overlay::{collapse_proximity_index, spatial_smoothness_index};
pub use crate::pipeline::{
    Pipeline, PipelineContext, PipelineStep, PipelineValue, write_metrics_json,
};
pub use crate::simd::{simd_available, use_simd};
pub use crate::stats::{
    BivariateMoranResult, GetisOrdGResult, GetisOrdGStarResult, MoranInferenceConfig,
    MoranInferenceResult, MoranPermutationScope, NeighborMode, SpatialStatsConfig,
    SpatialStatsResult, benjamini_hochberg, compute_bivariate_moran_inference,
    compute_bivariate_moran_inference_csr, compute_bivariate_moran_inference_scoped,
    compute_getis_ord_g, compute_getis_ord_gstar_local, compute_moran_inference,
    compute_moran_inference_scoped, compute_spatial_stats, compute_spatial_stats_csr,
};
pub use crate::tile::{TileIter, TileOrder, TilePlan};
pub use crate::workspace::Workspace;
pub use cache::{FieldCache, hash_panel_key};
