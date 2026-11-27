use crate::diffusion::DiffusionConfig;
use crate::field::{Field, FieldValue};
use crate::index::GridIndex;
use crate::tile::TilePlan;
use crate::{CoreError, CoreResult};
use serde::{Deserialize, Serialize};

// Below this size, rayon work-stealing overhead dominates — fall back to sequential.
#[cfg(feature = "parallel")]
pub(crate) const PAR_MIN_CHUNK: usize = 4096;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct OpsConfig {
    pub include_masked: bool,
}

impl Default for OpsConfig {
    fn default() -> Self {
        Self {
            include_masked: false,
        }
    }
}

impl OpsConfig {
    pub fn with_include_masked(mut self, im: bool) -> Self {
        self.include_masked = im;
        self
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum EdgeMode {
    OneSided,
    Neumann,
    Dirichlet,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GradientConfig {
    pub edge_mode: EdgeMode,
}

impl Default for GradientConfig {
    fn default() -> Self {
        Self {
            edge_mode: EdgeMode::OneSided,
        }
    }
}

impl GradientConfig {
    pub fn with_edge_mode(mut self, m: EdgeMode) -> Self {
        self.edge_mode = m;
        self
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum LaplacianStencil {
    Stencil5,
    Stencil9,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct LaplacianConfig {
    pub stencil: LaplacianStencil,
    pub edge_mode: EdgeMode,
}

impl Default for LaplacianConfig {
    fn default() -> Self {
        Self {
            stencil: LaplacianStencil::Stencil5,
            edge_mode: EdgeMode::OneSided,
        }
    }
}

impl LaplacianConfig {
    pub fn with_stencil(mut self, s: LaplacianStencil) -> Self {
        self.stencil = s;
        self
    }
    pub fn with_edge_mode(mut self, m: EdgeMode) -> Self {
        self.edge_mode = m;
        self
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum HessianFeature {
    Ridge,
    Valley,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct HessianConfig {
    pub edge_mode: EdgeMode,
    pub feature: HessianFeature,
}

impl Default for HessianConfig {
    fn default() -> Self {
        Self {
            edge_mode: EdgeMode::OneSided,
            feature: HessianFeature::Ridge,
        }
    }
}

impl HessianConfig {
    pub fn with_edge_mode(mut self, m: EdgeMode) -> Self {
        self.edge_mode = m;
        self
    }
    pub fn with_feature(mut self, f: HessianFeature) -> Self {
        self.feature = f;
        self
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum WindowMetric {
    Mean,
    Variance,
    Energy,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct WindowConfig {
    pub r_cells: u32,
    pub metric: WindowMetric,
    pub euclidean: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct StructureTensorConfig {
    pub edge_mode: EdgeMode,
    pub eps: f32,
    pub emit_eigenvalues: bool,
    /// Gaussian integration scale (in grid cells) applied to the gradient
    /// outer-product components `J = ∇f ∇fᵀ` before eigendecomposition.
    ///
    /// This neighbourhood averaging is what makes the structure tensor encode
    /// orientation *coherence* (Förstner/Bigün). With `0.0` the operator is the
    /// legacy pointwise form, where `J` is rank-1 and coherence is identically
    /// `1` wherever the gradient is non-zero — kept only for backward
    /// compatibility. The default integrates over ~a 3×3–5×5 neighbourhood.
    pub integration_sigma: f32,
}

impl Default for StructureTensorConfig {
    fn default() -> Self {
        Self {
            edge_mode: EdgeMode::OneSided,
            eps: 1e-6,
            emit_eigenvalues: false,
            integration_sigma: 1.5,
        }
    }
}

impl StructureTensorConfig {
    pub fn with_integration_sigma(mut self, sigma: f32) -> Self {
        self.integration_sigma = sigma;
        self
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DistanceThreshold {
    Absolute(f32),
    Quantile(f32),
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FractalDimensionConfig {
    pub threshold: DistanceThreshold,
    pub include_masked: bool,
    /// Local sliding-window radius (in cells). When `Some(r)`, a per-bin
    /// box-counting dimension is estimated over the `(2r+1)²` neighbourhood so
    /// the output field is spatially informative. When `None` (default), a
    /// single global dimension is computed and broadcast to every bin (legacy).
    /// `result.dimension` is always the global estimate regardless of this flag.
    pub window: Option<u32>,
}

impl Default for FractalDimensionConfig {
    fn default() -> Self {
        Self {
            threshold: DistanceThreshold::Quantile(0.5),
            include_masked: false,
            window: None,
        }
    }
}

impl FractalDimensionConfig {
    pub fn with_window(mut self, radius: u32) -> Self {
        self.window = Some(radius);
        self
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[non_exhaustive]
pub enum SkeletonAlgorithm {
    ZhangSuen,
    GuoHall,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SkeletonConfig {
    pub threshold: DistanceThreshold,
    pub include_masked: bool,
    pub algorithm: SkeletonAlgorithm,
}

impl Default for SkeletonConfig {
    fn default() -> Self {
        Self {
            threshold: DistanceThreshold::Quantile(0.5),
            include_masked: false,
            algorithm: SkeletonAlgorithm::ZhangSuen,
        }
    }
}

#[derive(Debug)]
pub struct GradientField<'a> {
    pub gx: Field<'a>,
    pub gy: Field<'a>,
}

#[derive(Debug)]
pub struct StructureTensorField<'a> {
    pub coherence: Field<'a>,
    pub orientation: Field<'a>,
    pub lambda1: Option<Field<'a>>,
    pub lambda2: Option<Field<'a>>,
}

#[derive(Debug)]
pub struct FractalDimensionResult<'a> {
    pub dimension: f64,
    pub field: Field<'a>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkeletonNode {
    pub bin_id: u32,
    pub degree: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkeletonEdge {
    pub from: u32,
    pub to: u32,
    pub length: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkeletonGraph {
    pub nodes: Vec<SkeletonNode>,
    pub edges: Vec<SkeletonEdge>,
    pub branch_count: u32,
    pub total_branch_length: f64,
    pub network_density: f64,
}

impl SkeletonGraph {
    pub fn to_csr(&self) -> CoreResult<crate::CsrGraph> {
        let n_nodes = self.nodes.len();
        let mut node_of_bin: std::collections::HashMap<u32, u32> =
            std::collections::HashMap::with_capacity(n_nodes);
        for (i, node) in self.nodes.iter().enumerate() {
            node_of_bin.insert(node.bin_id, i as u32);
        }

        let mut buckets: Vec<Vec<u32>> = (0..n_nodes).map(|_| Vec::new()).collect();
        for e in &self.edges {
            let (Some(&u), Some(&v)) = (node_of_bin.get(&e.from), node_of_bin.get(&e.to)) else {
                continue;
            };
            if u == v {
                buckets[u as usize].push(v);
            } else {
                buckets[u as usize].push(v);
                buckets[v as usize].push(u);
            }
        }

        let mut indptr = Vec::with_capacity(n_nodes + 1);
        indptr.push(0_u32);
        let mut indices = Vec::new();
        for bucket in buckets.iter_mut() {
            bucket.sort_unstable();
            bucket.dedup();
            indices.extend_from_slice(bucket);
            indptr.push(indices.len() as u32);
        }

        crate::CsrGraph::with_structure(n_nodes as u32, indptr, indices, false)
    }
}

#[derive(Debug)]
pub struct SkeletonResult<'a> {
    pub image: Field<'a>,
    pub graph: SkeletonGraph,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct MultiScaleLogConfig {
    pub alpha: f32,
    pub include_masked: bool,
    pub edge_mode: EdgeMode,
    /// Lindeberg scale-normalization exponent γ. The LoG response is multiplied
    /// by `σ^{2γ}` so blob responses are comparable across scales. Default `1.0`.
    pub gamma: f32,
    /// Apply the `σ^{2γ}` scale-normalization. Default `true`. Set `false` for
    /// the legacy un-normalized (fine-scale-biased) response.
    pub scale_normalize: bool,
}

impl Default for MultiScaleLogConfig {
    fn default() -> Self {
        Self {
            alpha: 0.2,
            include_masked: false,
            edge_mode: EdgeMode::OneSided,
            gamma: 1.0,
            scale_normalize: true,
        }
    }
}

#[derive(Debug)]
pub struct MultiScaleLogResult<'a> {
    pub sigmas: Vec<u32>,
    pub responses: Vec<Field<'a>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum SpatialOperator {
    Gradient,
    Laplacian,
    StructureTensor,
    Divergence,
    Curl,
    DistanceTransform,
    Curvature,
    FractalDimension,
    Skeletonization,
    Diffusion,
    MultiScaleLog,
    CrossGradient,
}

impl SpatialOperator {
    pub fn as_flag(self) -> &'static str {
        match self {
            Self::Gradient => "gradient",
            Self::Laplacian => "laplacian",
            Self::StructureTensor => "structure-tensor",
            Self::Divergence => "divergence",
            Self::Curl => "curl",
            Self::DistanceTransform => "distance-transform",
            Self::Curvature => "curvature",
            Self::FractalDimension => "fractal-dimension",
            Self::Skeletonization => "skeletonization",
            Self::Diffusion => "diffusion",
            Self::MultiScaleLog => "multiscale-log",
            Self::CrossGradient => "cross-gradient",
        }
    }
}

impl core::str::FromStr for SpatialOperator {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let op = match value {
            "gradient" => Self::Gradient,
            "laplacian" => Self::Laplacian,
            "structure-tensor" => Self::StructureTensor,
            "divergence" => Self::Divergence,
            "curl" => Self::Curl,
            "distance-transform" => Self::DistanceTransform,
            "curvature" => Self::Curvature,
            "fractal-dimension" => Self::FractalDimension,
            "skeletonization" => Self::Skeletonization,
            "diffusion" => Self::Diffusion,
            "multiscale-log" => Self::MultiScaleLog,
            "cross-gradient" => Self::CrossGradient,
            _ => {
                return Err(CoreError::InvalidValue {
                    what: "unknown spatial operator",
                });
            }
        };
        Ok(op)
    }
}

impl<'a> Field<'a> {
    pub fn gradient(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        cfg: GradientConfig,
        ops_cfg: OpsConfig,
    ) -> CoreResult<GradientField<'a>> {
        crate::field::gradient::compute_gradient(self, grid, tile_plan, cfg, ops_cfg)
    }

    pub fn laplacian(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        cfg: LaplacianConfig,
        ops_cfg: OpsConfig,
    ) -> CoreResult<Field<'a>> {
        crate::field::laplacian::compute_laplacian(self, grid, tile_plan, cfg, ops_cfg)
    }

    /// Mask-aware separable Gaussian blur (std `sigma`, in grid cells) via
    /// normalized convolution. Intended as a LoG-style pre-smoothing step before
    /// noise-sensitive second-order operators (Laplacian, Hessian, curvature) on
    /// sparse/zero-inflated fields. `sigma <= 0` returns a copy unchanged.
    pub fn gaussian_smooth(
        &self,
        grid: &GridIndex,
        sigma: f32,
        include_masked: bool,
    ) -> CoreResult<Field<'a>> {
        validate_grid_compat(self, grid)?;
        if !sigma.is_finite() || sigma <= 0.0 {
            return clone_field(self);
        }
        let n = self.len();
        let mut vals = vec![0.0_f64; n];
        for (i, slot) in vals.iter_mut().enumerate() {
            if include_masked || self.domain().is_valid(i) {
                *slot = value_to_f64(self.values()[i]);
            }
        }
        let kernel = crate::field::structure_tensor::gaussian_kernel(sigma as f64);
        let radius = (kernel.len() / 2) as i32;
        let smoothed = crate::field::structure_tensor::smooth_separable(
            &vals,
            grid,
            &kernel,
            radius,
            include_masked,
        )?;
        let out: Vec<FieldValue> = smoothed.into_iter().map(f64_to_value).collect();
        Field::new_unchecked(self.domain(), out)
    }

    pub fn window(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        cfg: WindowConfig,
        ops_cfg: OpsConfig,
    ) -> CoreResult<Field<'a>> {
        crate::field::window::compute_window_metric(self, grid, tile_plan, cfg, ops_cfg)
    }

    pub fn hessian_feature(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        cfg: HessianConfig,
        ops_cfg: OpsConfig,
    ) -> CoreResult<Field<'a>> {
        crate::field::hessian::compute_hessian_feature(self, grid, tile_plan, cfg, ops_cfg)
    }

    pub fn structure_tensor(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        cfg: StructureTensorConfig,
        ops_cfg: OpsConfig,
    ) -> CoreResult<StructureTensorField<'a>> {
        crate::field::structure_tensor::compute_structure_tensor(
            self, grid, tile_plan, cfg, ops_cfg,
        )
    }

    /// Divergence of the gradient of a scalar field.
    ///
    /// **Mathematical identity:** `div(∇f) ≡ ∇²f`, i.e. this is *exactly the
    /// Laplacian* (it delegates to [`Field::laplacian`] with `Stencil5`). It is
    /// retained for API symmetry, but exposing it as an analysis "operator"
    /// distinct from `laplacian` is misleading — they are bit-identical. For a
    /// genuine divergence of an independent vector field, build a
    /// [`GradientField`] (or two component fields) and call
    /// [`GradientField::divergence`].
    pub fn divergence_of_gradient(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        edge_mode: EdgeMode,
        ops_cfg: OpsConfig,
    ) -> CoreResult<Field<'a>> {
        crate::field::divergence::compute_divergence_of_gradient(
            self, grid, tile_plan, edge_mode, ops_cfg,
        )
    }

    /// Curl of the gradient of a scalar field.
    ///
    /// **Mathematical identity:** `curl(∇f) ≡ 0` in the continuum. The discrete
    /// output is therefore *not* a physical quantity — it is purely the `O(h²)`
    /// truncation residual between the central-difference gradient and curl
    /// stencils (a discretization-noise / artifact detector), not a meaningful
    /// field feature. For a real vorticity operator, apply
    /// [`GradientField::curl`] to an *independent* vector field rather than to
    /// the gradient of a scalar.
    pub fn curl_of_gradient(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        edge_mode: EdgeMode,
        ops_cfg: OpsConfig,
    ) -> CoreResult<Field<'a>> {
        crate::field::curl::compute_curl_of_gradient(self, grid, tile_plan, edge_mode, ops_cfg)
    }

    pub fn distance_transform(
        &self,
        grid: &GridIndex,
        threshold: DistanceThreshold,
        include_masked: bool,
    ) -> CoreResult<Field<'a>> {
        crate::field::distance_transform::compute_distance_transform(
            self,
            grid,
            threshold,
            include_masked,
        )
    }

    pub fn chamfer_distance_transform(
        &self,
        grid: &GridIndex,
        threshold: DistanceThreshold,
        include_masked: bool,
    ) -> CoreResult<Field<'a>> {
        crate::field::chamfer_dt::compute_chamfer_distance_transform(
            self,
            grid,
            threshold,
            include_masked,
        )
    }

    pub fn boundary_curvature(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        edge_mode: EdgeMode,
        eps: f32,
        ops_cfg: OpsConfig,
    ) -> CoreResult<Field<'a>> {
        crate::field::curvature::compute_boundary_curvature(
            self, grid, tile_plan, edge_mode, eps, ops_cfg,
        )
    }

    pub fn fractal_dimension(
        &self,
        grid: &GridIndex,
        cfg: FractalDimensionConfig,
    ) -> CoreResult<FractalDimensionResult<'a>> {
        crate::field::fractal_dimension::compute_fractal_dimension(self, grid, cfg)
    }

    pub fn skeletonize(
        &self,
        grid: &GridIndex,
        cfg: SkeletonConfig,
    ) -> CoreResult<SkeletonResult<'a>> {
        crate::field::skeletonization::compute_skeletonization(self, grid, cfg)
    }

    pub fn diffuse(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        cfg: DiffusionConfig,
    ) -> CoreResult<Field<'a>> {
        crate::field::diffusion_op::compute_diffusion(self, grid, tile_plan, cfg)
    }

    pub fn multiscale_log(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        sigmas: &[u32],
        cfg: MultiScaleLogConfig,
    ) -> CoreResult<MultiScaleLogResult<'a>> {
        crate::field::log::compute_multiscale_log(self, grid, tile_plan, sigmas, cfg)
    }

    pub fn cross_gradient(
        &self,
        other: &Field<'a>,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        edge_mode: EdgeMode,
        ops_cfg: OpsConfig,
    ) -> CoreResult<Field<'a>> {
        crate::field::cross_gradient::compute_cross_gradient(
            self, other, grid, tile_plan, edge_mode, ops_cfg,
        )
    }
}

impl<'a> GradientField<'a> {
    pub fn divergence(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        edge_mode: EdgeMode,
        ops_cfg: OpsConfig,
    ) -> CoreResult<Field<'a>> {
        crate::field::divergence::compute_divergence_from_vector(
            &self.gx, &self.gy, grid, tile_plan, edge_mode, ops_cfg,
        )
    }

    pub fn divergence_with_workspace(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        edge_mode: EdgeMode,
        ops_cfg: OpsConfig,
        ws: &mut crate::Workspace,
    ) -> CoreResult<Field<'a>> {
        crate::field::divergence::compute_divergence_from_vector_with_workspace(
            &self.gx, &self.gy, grid, tile_plan, edge_mode, ops_cfg, ws,
        )
    }

    pub fn curl(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        edge_mode: EdgeMode,
        ops_cfg: OpsConfig,
    ) -> CoreResult<Field<'a>> {
        crate::field::curl::compute_curl_from_vector(
            &self.gx, &self.gy, grid, tile_plan, edge_mode, ops_cfg,
        )
    }

    pub fn curl_with_workspace(
        &self,
        grid: &GridIndex,
        tile_plan: &TilePlan,
        edge_mode: EdgeMode,
        ops_cfg: OpsConfig,
        ws: &mut crate::Workspace,
    ) -> CoreResult<Field<'a>> {
        crate::field::curl::compute_curl_from_vector_with_workspace(
            &self.gx, &self.gy, grid, tile_plan, edge_mode, ops_cfg, ws,
        )
    }
}

pub fn map_fields_batch<'a, T, F>(fields: &[&Field<'a>], op: F) -> CoreResult<Vec<T>>
where
    F: Fn(&Field<'a>) -> CoreResult<T> + Sync,
    T: Send,
{
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        fields.par_iter().map(|f| op(*f)).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut out = Vec::with_capacity(fields.len());
        for field in fields {
            out.push(op(field)?);
        }
        Ok(out)
    }
}

pub(crate) fn validate_grid_compat<'a>(field: &Field<'a>, grid: &GridIndex) -> CoreResult<()> {
    if field.domain().grid().is_none() {
        return Err(CoreError::Unsupported {
            what: "field operators require grid-backed SpatialDomain",
        });
    }
    if field.len() != grid.n_bins() as usize {
        return Err(CoreError::LengthMismatch {
            what: "field/grid bin count",
            expected: field.len(),
            got: grid.n_bins() as usize,
        });
    }
    Ok(())
}

#[cfg(feature = "f64_fields")]
#[inline]
pub(crate) fn value_to_f64(v: FieldValue) -> f64 {
    v
}

#[cfg(not(feature = "f64_fields"))]
#[inline]
pub(crate) fn value_to_f64(v: FieldValue) -> f64 {
    v as f64
}

#[cfg(feature = "f64_fields")]
#[inline]
pub(crate) fn f64_to_value(v: f64) -> FieldValue {
    v
}

#[cfg(not(feature = "f64_fields"))]
#[inline]
pub(crate) fn f64_to_value(v: f64) -> FieldValue {
    v as f32
}

#[inline]
pub(crate) fn neighbor_value(
    field: &Field<'_>,
    grid: &GridIndex,
    gx: i32,
    gy: i32,
    include_masked: bool,
) -> Option<f64> {
    let bin = grid.bin_at_with_mask(gx, gy, include_masked)?;
    Some(value_to_f64(field.values()[bin as usize]))
}

#[inline]
pub(crate) fn neighbor_from_values(
    values: &[f64],
    grid: &GridIndex,
    gx: i32,
    gy: i32,
    include_masked: bool,
) -> Option<f64> {
    let bin = grid.bin_at_with_mask(gx, gy, include_masked)?;
    values.get(bin as usize).copied()
}

#[inline]
pub(crate) fn fallback_value(mode: EdgeMode, center: f64) -> f64 {
    match mode {
        EdgeMode::OneSided | EdgeMode::Neumann => center,
        EdgeMode::Dirichlet => 0.0,
    }
}

#[inline]
pub(crate) fn axis_gradient(
    center: f64,
    lo: Option<f64>,
    hi: Option<f64>,
    edge_mode: EdgeMode,
) -> f64 {
    match (lo, hi) {
        (Some(l), Some(r)) => 0.5 * (r - l),
        (Some(l), None) => match edge_mode {
            EdgeMode::OneSided => center - l,
            EdgeMode::Neumann => 0.5 * (center - l),
            EdgeMode::Dirichlet => -0.5 * l,
        },
        (None, Some(r)) => match edge_mode {
            EdgeMode::OneSided => r - center,
            EdgeMode::Neumann => 0.5 * (r - center),
            EdgeMode::Dirichlet => 0.5 * r,
        },
        (None, None) => 0.0,
    }
}

pub(crate) fn ensure_same_domain_len(
    a: &Field<'_>,
    b: &Field<'_>,
    what: &'static str,
) -> CoreResult<()> {
    if a.len() != b.len() {
        return Err(CoreError::LengthMismatch {
            what,
            expected: a.len(),
            got: b.len(),
        });
    }
    Ok(())
}

pub(crate) fn clone_field<'a>(field: &Field<'a>) -> CoreResult<Field<'a>> {
    let values: Vec<FieldValue> = field.values().to_vec();
    Field::new_unchecked(field.domain(), values)
}

pub(crate) fn resolve_threshold(
    field: &Field<'_>,
    threshold: DistanceThreshold,
    include_masked: bool,
) -> CoreResult<f32> {
    match threshold {
        DistanceThreshold::Absolute(v) => {
            if !v.is_finite() {
                return Err(CoreError::InvalidValue {
                    what: "threshold must be finite",
                });
            }
            Ok(v)
        }
        DistanceThreshold::Quantile(q) => {
            if !q.is_finite() || !(0.0..=1.0).contains(&q) {
                return Err(CoreError::InvalidValue {
                    what: "threshold quantile must be in [0,1]",
                });
            }
            let mut vals = Vec::<f32>::with_capacity(field.len());
            for i in 0..field.len() {
                if !include_masked && !field.domain().is_valid(i) {
                    continue;
                }
                vals.push(field.values()[i] as f32);
            }
            if vals.is_empty() {
                return Ok(0.0);
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            let idx = ((q as f64) * ((vals.len() - 1) as f64)).floor() as usize;
            Ok(vals[idx])
        }
    }
}

pub(crate) fn threshold_mask(field: &Field<'_>, threshold: f32, include_masked: bool) -> Vec<u8> {
    let mut out = vec![0_u8; field.len()];
    for (i, dst) in out.iter_mut().enumerate() {
        if !include_masked && !field.domain().is_valid(i) {
            *dst = 0;
        } else {
            *dst = u8::from((field.values()[i] as f32) >= threshold);
        }
    }
    out
}

pub(crate) fn boundary_from_mask(mask: &[u8], grid: &GridIndex, include_masked: bool) -> Vec<u8> {
    let mut out = vec![0_u8; mask.len()];

    for bin_id in 0..grid.n_bins() {
        let idx = bin_id as usize;
        if !include_masked && !grid.bin_is_valid(bin_id) {
            continue;
        }

        let val = mask[idx];
        let Ok((gx, gy)) = grid.grid_coord_of_bin(bin_id) else {
            continue;
        };
        let gx = gx as i32;
        let gy = gy as i32;

        let mut is_boundary = false;
        for (nx, ny) in [(gx - 1, gy), (gx + 1, gy), (gx, gy - 1), (gx, gy + 1)] {
            let Some(nb) = grid.bin_at_with_mask(nx, ny, include_masked) else {
                if val == 1 {
                    is_boundary = true;
                }
                continue;
            };
            if mask[nb as usize] != val {
                is_boundary = true;
                break;
            }
        }
        out[idx] = u8::from(is_boundary);
    }

    out
}
