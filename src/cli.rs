use std::path::PathBuf;

use clap::{Parser, ValueEnum};

#[derive(Debug, Parser)]
#[command(
    name = "kira-spatial",
    version,
    about = "Deterministic orchestrator: io -> field -> core -> 3d"
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) cmd: Command,
}

#[derive(Debug, clap::Subcommand)]
pub(crate) enum Command {
    /// Analyze a spatial dataset and export images or 3D artifacts.
    Run(RunArgs),
}

#[derive(Debug, Parser, serde::Serialize)]
pub(crate) struct RunArgs {
    /// Space Ranger output directory, matrix H5, feature_slice.h5, or .kira-spatial.bin.
    #[arg(long = "input", visible_alias = "h5")]
    #[serde(skip)]
    pub(crate) input: PathBuf,
    /// Requested Visium HD bin size in micrometers.
    #[arg(long)]
    pub(crate) bin_size_um: Option<u32>,
    /// Select the matrix when the input is a Space Ranger directory.
    #[arg(long, value_enum)]
    pub(crate) matrix: Option<MatrixSelection>,
    /// Comma-separated feature IDs or names. Use type:ID to disambiguate IDs.
    #[arg(long, required = true, value_delimiter = ',')]
    pub(crate) genes: Vec<String>,
    /// Output directory for all generated artifacts.
    #[arg(long)]
    #[serde(skip)]
    pub(crate) out_dir: PathBuf,
    /// Budget in MiB for staged input buffers and dense analysis fields.
    #[arg(long, default_value_t = 8192)]
    pub(crate) memory_budget_mb: usize,
    /// Derived scalar used for 3D projection.
    #[arg(long, value_enum, default_value = "grad-mag")]
    pub(crate) signal: SignalKind,
    /// Explicit pair for cross-gradient, selected from --genes, in the form A,B.
    #[arg(long)]
    pub(crate) cross_gradient_pair: Option<String>,
    /// Height interpretation mode before normalization.
    #[arg(long, value_enum, default_value = "abs")]
    pub(crate) height_mode: HeightModeArg,
    /// Normalization policy.
    #[arg(long, value_enum, default_value = "percentile")]
    pub(crate) normalization: NormalizationArg,
    /// Lower percentile for percentile normalization.
    #[arg(long, default_value_t = 5.0)]
    pub(crate) percentile_lo: f32,
    /// Upper percentile for percentile normalization.
    #[arg(long, default_value_t = 95.0)]
    pub(crate) percentile_hi: f32,
    /// Final z scale.
    #[arg(long, default_value_t = 20.0)]
    pub(crate) z_scale: f32,
    /// Final z offset.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) z_offset: f32,
    /// Contour levels computed on normalized field (pre-affine):
    /// "auto" (default) or comma-separated list like "0.2,0.4,0.6,0.8".
    #[arg(long, default_value = "auto")]
    pub(crate) contour_levels: String,
    /// Quantization grid for deterministic contour stitching.
    #[arg(long, default_value_t = 0.01)]
    pub(crate) quantize_grid: f32,
    /// Float decimals for text exports.
    #[arg(long, default_value_t = 6)]
    pub(crate) float_decimals: usize,
    /// Force scalar backend (disable SIMD path).
    #[arg(long)]
    pub(crate) scalar: bool,
    /// Disable contour extraction even if levels are provided.
    #[arg(long)]
    pub(crate) no_contours: bool,
    /// Write heavy surface.obj and surface.ply artifacts.
    #[arg(long, default_value_t = false)]
    pub(crate) write_obj_ply: bool,
    /// Extended output mode: in addition to per-gene images, write mesh/contour/json artifacts.
    #[arg(long, default_value_t = false)]
    pub(crate) extended: bool,
    /// Export numeric results and observation IDs in tab-separated tables.
    #[arg(long)]
    pub(crate) export_observations: bool,
    /// Laplacian visualization style for per-gene images.
    #[arg(long, value_enum, default_value = "diverging")]
    pub(crate) laplacian_viz: LaplacianVizMode,
    /// Optional Gaussian sigma for Laplacian image smoothing (LoG-like).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) laplacian_sigma: f32,
    /// Expression transform before spatial analysis. cpm-log1p requires total UMIs.
    #[arg(long, value_enum, default_value = "cpm-log1p")]
    pub(crate) normalize: NormalizeMode,
    /// Target sum for CPM-style library-size normalization (1e4 = CP10K, as in
    /// Seurat NormalizeData / scanpy default).
    #[arg(long, default_value_t = 10000.0)]
    pub(crate) target_sum: f32,
    /// Combine multiple genes by averaging their per-gene z-scores or by summing.
    #[arg(long, value_enum, default_value = "mean-zscore")]
    pub(crate) panel: PanelMode,
    /// Gaussian pre-smoothing sigma (in cells) applied before noise-sensitive
    /// second-order operators (laplacian, hessian, curvature, divergence) on
    /// sparse counts. 0 disables pre-smoothing.
    #[arg(long, default_value_t = 1.0)]
    pub(crate) pre_smooth_sigma: f32,
    /// Local sliding-window radius (in cells) for `fractal-dimension`. 0 selects
    /// the legacy single global value broadcast to every bin.
    #[arg(long, default_value_t = 8)]
    pub(crate) fractal_window: u32,
    /// Compute spatial-autocorrelation statistics on the normalized field and
    /// emit `spatial_stats.json` + local Moran/Getis-Ord z-score & hotspot
    /// images (with permutation p-values and BH-FDR).
    #[arg(long, default_value_t = false)]
    pub(crate) spatial_stats: bool,
    /// Permutations for Moran's I significance (pseudo p-value resolution).
    #[arg(long, default_value_t = 999)]
    pub(crate) stats_permutations: u32,
    /// Run both Moran permutation tests, only global or local tests, or observed statistics.
    #[arg(long, value_enum, default_value = "both")]
    pub(crate) stats_scope: StatsScope,
    /// Deterministic seed for permutation inference.
    #[arg(long, default_value_t = 0x5EED_1234_ABCD_0001)]
    pub(crate) stats_seed: u64,
    /// Detect spatial domains (Louvain community detection over a queen-adjacency
    /// graph weighted by signal similarity); emits `domains.json` + label image.
    #[arg(long, default_value_t = false)]
    pub(crate) domains: bool,
    /// Modularity resolution for spatial-domain detection (higher → more, smaller domains).
    #[arg(long, default_value_t = 1.0)]
    pub(crate) domain_resolution: f32,
    /// Spatial co-localization between two genes via bivariate Moran's R
    /// (permutation p-value + BH-FDR). Format: `GENE_A,GENE_B`. Both genes must
    /// appear in `--genes`. Emits `colocalize.json` + local association images.
    /// Uses `--stats-permutations`/`--stats-seed`.
    #[arg(long)]
    pub(crate) colocalize: Option<String>,
    /// Spatial topology. Automatic mode recognizes the staggered classic Visium array.
    #[arg(long, value_enum, default_value = "auto")]
    pub(crate) topology: TopologyArg,
    /// Minimum total UMI count per analysis bin, applied before panel fitting and spatial operators.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) min_counts: f32,
    /// Group N×N fine bins into one analysis bin. 1 disables aggregation.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) bin_aggregate: u32,
    /// Choose how expression is pooled when --bin-aggregate is greater than 1.
    #[arg(long, value_enum, default_value = "mean-normalized")]
    pub(crate) bin_aggregation: BinAggregation,
    /// Neighbourhood radius (in grid cells) for `--colocalize` bivariate Moran.
    /// 1 = immediate neighbours; larger integrates a wider Euclidean disk to
    /// capture compartment-scale co-localization (anti-MAUP).
    #[arg(long, default_value_t = 1)]
    pub(crate) neighbor_radius: u32,
}

impl RunArgs {
    pub(crate) fn cross_gradient_indices(
        &self,
    ) -> Result<Option<[usize; 2]>, crate::error::OrchestratorError> {
        use crate::error::OrchestratorError;
        if self.signal != SignalKind::CrossGradient {
            return if self.cross_gradient_pair.is_some() {
                Err(OrchestratorError::InvalidInput(
                    "--cross-gradient-pair requires --signal cross-gradient",
                ))
            } else {
                Ok(None)
            };
        }
        let names = if let Some(raw) = &self.cross_gradient_pair {
            raw.split_once(',')
                .map(|(first, second)| (first.trim(), second.trim()))
                .filter(|(first, second)| {
                    !first.is_empty() && !second.is_empty() && !second.contains(',')
                })
        } else if let [first, second] = self.genes.as_slice() {
            Some((first.as_str(), second.as_str()))
        } else {
            None
        };
        let Some((first, second)) = names else {
            return Err(OrchestratorError::InvalidInput(
                "cross-gradient requires exactly two genes or --cross-gradient-pair A,B",
            ));
        };
        if first == second {
            return Err(OrchestratorError::InvalidInput(
                "cross-gradient requires two distinct gene selectors",
            ));
        }
        let index = |name: &str| {
            self.genes
                .iter()
                .position(|gene| gene == name)
                .ok_or_else(|| {
                    OrchestratorError::InvalidInputOwned(format!(
                        "cross-gradient gene {name:?} must be in --genes"
                    ))
                })
        };
        Ok(Some([index(first)?, index(second)?]))
    }

    /// Parsed `--colocalize` gene pair, if provided and well-formed.
    pub(crate) fn colocalize_pair(&self) -> Option<(String, String)> {
        let raw = self.colocalize.as_ref()?;
        let parts: Vec<&str> = raw
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() == 2 {
            Some((parts[0].to_string(), parts[1].to_string()))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum MatrixSelection {
    Filtered,
    Raw,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum TopologyArg {
    Auto,
    Square,
    VisiumHex,
}

#[derive(Clone, Copy, Debug, ValueEnum, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum NormalizeMode {
    None,
    Log1p,
    CpmLog1p,
}

#[derive(Clone, Copy, Debug, ValueEnum, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum PanelMode {
    Sum,
    #[value(alias = "module-score")]
    MeanZscore,
}

#[derive(Clone, Copy, Debug, ValueEnum, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum BinAggregation {
    /// Average the normalized expression of valid fine bins.
    MeanNormalized,
    /// Sum raw UMI counts of valid fine bins, then normalize the larger bins.
    SumCounts,
}

#[derive(Clone, Copy, Debug, ValueEnum, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum StatsScope {
    Both,
    Global,
    Local,
    Observed,
}

impl StatsScope {
    pub(crate) fn global(self) -> bool {
        matches!(self, Self::Both | Self::Global)
    }

    pub(crate) fn local(self) -> bool {
        matches!(self, Self::Both | Self::Local)
    }
}

#[derive(Clone, Copy, Debug, ValueEnum, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum SignalKind {
    Raw,
    Gradient,
    GradMag,
    Laplacian,
    HessianRidge,
    HessianValley,
    StructureTensor,
    Divergence,
    Curl,
    DistanceTransform,
    Curvature,
    FractalDimension,
    Skeletonization,
    Diffusion,
    MultiscaleLog,
    CrossGradient,
    CrossGradientPanel,
}

#[derive(Clone, Copy, Debug, ValueEnum, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum LaplacianVizMode {
    Diverging,
    ZeroCrossings,
    Both,
}

#[derive(Clone, Copy, Debug, ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum HeightModeArg {
    Raw,
    Abs,
    Signed,
}

#[derive(Clone, Copy, Debug, ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum NormalizationArg {
    None,
    Minmax,
    Robustz,
    Percentile,
}
