//! Spatial-statistics and spatial-domain artifacts for the CLI pipeline.
//!
//! These run on the *normalized aggregate expression field* (not the operator
//! output), which is the scientifically meaningful target for spatial
//! autocorrelation (SVG-style) and domain detection.

use kira_spatial_core as kcore;
use serde::Serialize;

use crate::cli::{RunArgs, StatsScope};
use crate::error::OrchestratorError;
use crate::pipeline::grid::{AnalysisIndex, GridMapping, Lattice, hex_neighbors};

/// Global spatial-autocorrelation summary (serialized to `spatial_stats.json`).
#[derive(Debug, Serialize)]
pub(crate) struct SpatialStatsGlobal {
    pub global_moran_i: Option<f64>,
    pub global_moran_p_value: Option<f64>,
    pub global_moran_z_score: Option<f64>,
    pub global_geary_c: Option<f64>,
    pub n_valid: u32,
    pub weight_sum: f64,
    pub undefined_reason: Option<&'static str>,
    pub permutations: u32,
    pub inference_scope: StatsScope,
    pub seed: u64,
    pub neighbor_mode: &'static str,
    pub n_local_significant_q05: u32,
    pub n_local_moran_significant_q05: u32,
    pub n_local_getis_significant_q05: u32,
}

pub(crate) struct SpatialStatsArtifacts {
    pub global: SpatialStatsGlobal,
    pub nx: usize,
    pub ny: usize,
    pub local_moran: Option<LocalInferenceMaps>,
    pub getis_z: Vec<f32>,
    pub getis_q: Vec<f32>,
}

/// Spatial-domain (community) artifacts (serialized to `domains.json` + image).
#[derive(Debug, Serialize)]
pub(crate) struct DomainSummary {
    pub n_communities: u32,
    pub modularity: f64,
    pub passes: u32,
    pub resolution: f64,
    pub sizes: Vec<u32>,
}

pub(crate) struct DomainArtifacts {
    pub summary: DomainSummary,
    pub nx: usize,
    pub ny: usize,
    /// Dense per-cell labels shifted by +1 (0 = background / empty cell).
    pub labels_plus1: Vec<f32>,
}

/// Bivariate-Moran co-localization artifacts (serialized to `colocalize.json` + image).
#[derive(Debug, Serialize)]
pub(crate) struct ColocalizeSummary {
    pub gene_a: String,
    pub gene_b: String,
    pub global_bivariate_moran_r: Option<f64>,
    pub global_p_value: Option<f64>,
    pub global_z_score: Option<f64>,
    pub n_valid: u32,
    pub weight_sum: f64,
    pub undefined_reason: Option<&'static str>,
    pub permutations: u32,
    pub inference_scope: StatsScope,
    pub seed: u64,
    pub neighbor_mode: &'static str,
    pub neighbor_radius: u32,
    pub weight_transform: &'static str,
    pub global_null: &'static str,
    pub local_null: &'static str,
    pub local_adjustment: &'static str,
    pub n_local_significant_q05: u32,
    pub interpretation: String,
}

pub(crate) struct ColocalizeArtifacts {
    pub summary: ColocalizeSummary,
    pub nx: usize,
    pub ny: usize,
    pub local: Option<LocalInferenceMaps>,
}

pub(crate) struct LocalInferenceMaps {
    pub z: Vec<f32>,
    pub q: Vec<f32>,
}

#[cfg(kira_spatial_local_crates)]
impl From<StatsScope> for kcore::MoranPermutationScope {
    fn from(scope: StatsScope) -> Self {
        match scope {
            StatsScope::Both => Self::Both,
            StatsScope::Global => Self::Global,
            StatsScope::Local => Self::Local,
            StatsScope::Observed => Self::Observed,
        }
    }
}

pub(crate) type AnalysisArtifacts = (
    Option<SpatialStatsArtifacts>,
    Option<DomainArtifacts>,
    Option<ColocalizeArtifacts>,
);

/// Compute optional spatial-stats, spatial-domain, and co-localization artifacts
/// from the normalized fields, gated by CLI flags. `per_gene` holds the per-gene
/// normalized values aligned by gene name (used only for `--colocalize`).
pub(crate) fn build_extras(
    core_gene: &kcore::Field<'_>,
    analysis: Option<&AnalysisIndex>,
    grid: &GridMapping,
    args: &RunArgs,
    per_gene: &[(&str, &[f32])],
) -> Result<AnalysisArtifacts, OrchestratorError> {
    if !(args.spatial_stats || args.domains || args.colocalize.is_some()) {
        return Ok((None, None, None));
    }

    #[cfg(not(kira_spatial_local_crates))]
    if matches!(args.stats_scope, StatsScope::Global | StatsScope::Local)
        || (args.colocalize.is_some()
            && (args.stats_scope == StatsScope::Observed || args.stats_permutations == 0))
    {
        return Err(OrchestratorError::InvalidInput(
            "this Moran inference mode requires the current sibling crates; run via scripts/test_local_crates.py --run",
        ));
    }
    let index = &analysis
        .ok_or(OrchestratorError::InvalidInput(
            "spatial analyses require a grid index",
        ))?
        .grid;
    let stats = if args.spatial_stats {
        Some(compute_spatial_stats(core_gene, index, grid, args)?)
    } else {
        None
    };
    let domains = if args.domains {
        Some(compute_domains(core_gene, index, grid, args)?)
    } else {
        None
    };
    let coloc = if args.colocalize.is_some() {
        Some(compute_colocalize(
            core_gene.domain(),
            index,
            grid,
            args,
            per_gene,
        )?)
    } else {
        None
    };
    Ok((stats, domains, coloc))
}

fn statistics_config(
    lattice: Lattice,
    radius: u32,
) -> Result<kcore::SpatialStatsConfig, OrchestratorError> {
    let neighbor_mode = match lattice {
        Lattice::Square => kcore::NeighborMode::Rook,
        // The enum is part of core's serialized configuration contract.
        // Resolve the new variant without breaking builds against core 0.2.1.
        Lattice::VisiumHex => serde_json::from_value(serde_json::Value::String(
            "VisiumHex".to_owned(),
        ))
        .map_err(|_| {
            OrchestratorError::InvalidInput(
                "Visium hex statistics require a core build with VisiumHex support",
            )
        })?,
    };
    Ok(kcore::SpatialStatsConfig {
        neighbor_mode,
        neighbor_radius: radius,
        ..Default::default()
    })
}

fn hex_graph(index: &kcore::GridIndex) -> Result<kcore::CsrGraph, OrchestratorError> {
    let mut indptr = vec![0];
    let mut indices = Vec::new();
    for point in 0..index.n_bins() {
        let start = indices.len();
        if index.bin_is_valid(point) {
            indices.extend(
                hex_neighbors(index, point)?
                    .into_iter()
                    .filter_map(|(bin, _, _)| bin),
            );
            indices[start..].sort_unstable();
        }
        indptr.push(u32::try_from(indices.len()).map_err(|_| {
            OrchestratorError::InvalidInput("Visium hex graph exceeds 32-bit offsets")
        })?);
    }
    Ok(kcore::CsrGraph::with_structure(
        index.n_bins(),
        indptr,
        indices,
        false,
    )?)
}

fn compute_colocalize(
    core_domain: &kcore::SpatialDomain,
    index: &kcore::GridIndex,
    grid: &GridMapping,
    args: &RunArgs,
    per_gene: &[(&str, &[f32])],
) -> Result<ColocalizeArtifacts, OrchestratorError> {
    let (gene_a, gene_b) = args
        .colocalize_pair()
        .ok_or(OrchestratorError::InvalidInput(
            "--colocalize expects exactly two comma-separated gene names: GENE_A,GENE_B",
        ))?;
    let find = |name: &str| -> Result<&[f32], OrchestratorError> {
        per_gene
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| *v)
            .ok_or_else(|| {
                OrchestratorError::InvalidInputOwned(format!(
                    "--colocalize gene '{name}' must also be listed in --genes"
                ))
            })
    };
    let va = find(&gene_a)?;
    let vb = find(&gene_b)?;

    let fa = kcore::Field::new(core_domain, va.to_vec())?;
    let fb = kcore::Field::new(core_domain, vb.to_vec())?;
    let cfg = statistics_config(grid.lattice, args.neighbor_radius.max(1))?;
    let permutation_config = permutation_config(args);
    #[cfg(kira_spatial_local_crates)]
    let res = kcore::compute_bivariate_moran_inference_scoped(
        &fa,
        &fb,
        index,
        cfg,
        permutation_config,
        args.stats_scope.into(),
    )?;
    #[cfg(not(kira_spatial_local_crates))]
    let res = kcore::compute_bivariate_moran_inference(&fa, &fb, index, cfg, permutation_config)?;

    let local_q_sparse = res.local_q_value.values();
    let n_sig = local_q_sparse.iter().filter(|&&q| q < 0.05).count() as u32;
    let (weight_sum, undefined_reason) = if res.weight_sum > 0.0 {
        (res.weight_sum, None)
    } else {
        let weight = lattice_weight_sum(index, grid.lattice, cfg.neighbor_radius)?;
        let reason = if weight == 0.0 {
            "no_edges"
        } else if res.n_valid < 3 {
            "insufficient_observations"
        } else {
            "constant_field"
        };
        (weight, Some(reason))
    };
    let has_inference = permutation_config.permutations > 0 && undefined_reason.is_none();
    let has_global_inference = has_inference && args.stats_scope.global();
    let local = local_maps(
        grid,
        has_inference && args.stats_scope.local(),
        res.local_z_score.values(),
        local_q_sparse,
    )?;
    let interpretation =
        format!("Bivariate Moran compares {gene_a} at each bin with {gene_b} in neighboring bins.");

    Ok(ColocalizeArtifacts {
        summary: ColocalizeSummary {
            gene_a,
            gene_b,
            global_bivariate_moran_r: undefined_reason.is_none().then_some(res.global_r),
            global_p_value: has_global_inference.then_some(res.global_p_value),
            global_z_score: has_global_inference.then_some(res.global_z_score),
            n_valid: res.n_valid,
            weight_sum,
            undefined_reason,
            permutations: permutation_config.permutations,
            inference_scope: args.stats_scope,
            seed: args.stats_seed,
            neighbor_mode: match (grid.lattice, cfg.neighbor_radius) {
                (Lattice::VisiumHex, 1) => "visium_hex",
                (Lattice::VisiumHex, _) => "visium_hex_graph_radius",
                (Lattice::Square, 1) => "rook",
                (Lattice::Square, _) => "euclidean_disk",
            },
            neighbor_radius: cfg.neighbor_radius,
            weight_transform: "binary",
            global_null: "permute_y_across_valid_bins",
            local_null: "conditional_sample_y_excluding_center",
            local_adjustment: "benjamini_hochberg_over_tested_bins",
            n_local_significant_q05: n_sig,
            interpretation,
        },
        nx: grid.nx,
        ny: grid.ny,
        local,
    })
}

fn compute_spatial_stats(
    core_gene: &kcore::Field<'_>,
    index: &kcore::GridIndex,
    grid: &GridMapping,
    args: &RunArgs,
) -> Result<SpatialStatsArtifacts, OrchestratorError> {
    let cfg = statistics_config(grid.lattice, 1)?;
    let permutation_config = permutation_config(args);
    #[cfg(kira_spatial_local_crates)]
    let inf = kcore::compute_moran_inference_scoped(
        core_gene,
        index,
        cfg,
        permutation_config,
        args.stats_scope.into(),
    )?;
    #[cfg(not(kira_spatial_local_crates))]
    let inf = kcore::compute_moran_inference(core_gene, index, cfg, permutation_config)?;
    let getis = kcore::compute_getis_ord_gstar_local(core_gene, index, cfg)?;

    // Count locally significant bins (BH-q < 0.05) across both statistics.
    let moran_q = inf.local_q_value.values();
    let getis_q_sparse = getis.q_value.values();
    let mut n_sig = 0_u32;
    for (&mq, &gq) in moran_q.iter().zip(getis_q_sparse.iter()) {
        if mq < 0.05 || gq < 0.05 {
            n_sig += 1;
        }
    }

    let weight_sum = if inf.stats.weight_sum > 0.0 {
        inf.stats.weight_sum
    } else {
        lattice_weight_sum(index, grid.lattice, 1)?
    };
    let undefined_reason = if weight_sum == 0.0 {
        Some("no_edges")
    } else if inf.stats.variance * f64::from(inf.stats.n_valid) <= cfg.eps {
        Some("constant_field")
    } else {
        None
    };
    let has_inference =
        permutation_config.permutations > 0 && inf.stats.n_valid >= 3 && undefined_reason.is_none();
    let has_global_inference = has_inference && args.stats_scope.global();
    let local_moran = local_maps(
        grid,
        has_inference && args.stats_scope.local(),
        inf.local_z_score.values(),
        moran_q,
    )?;
    let global = SpatialStatsGlobal {
        global_moran_i: undefined_reason
            .is_none()
            .then_some(inf.stats.global_moran_i),
        global_moran_p_value: has_global_inference.then_some(inf.global_p_value),
        global_moran_z_score: has_global_inference.then_some(inf.global_z_score),
        global_geary_c: undefined_reason
            .is_none()
            .then_some(inf.stats.global_geary_c),
        n_valid: inf.stats.n_valid,
        weight_sum,
        undefined_reason,
        permutations: permutation_config.permutations,
        inference_scope: args.stats_scope,
        seed: args.stats_seed,
        neighbor_mode: if grid.lattice == Lattice::VisiumHex {
            "visium_hex"
        } else {
            "rook"
        },
        n_local_significant_q05: n_sig,
        n_local_moran_significant_q05: moran_q.iter().filter(|&&q| q < 0.05).count() as u32,
        n_local_getis_significant_q05: getis_q_sparse.iter().filter(|&&q| q < 0.05).count() as u32,
    };

    Ok(SpatialStatsArtifacts {
        global,
        nx: grid.nx,
        ny: grid.ny,
        local_moran,
        getis_z: grid.scatter_to_dense(getis.z_score.values())?,
        getis_q: grid.scatter_to_dense(getis_q_sparse)?,
    })
}

// Older core results omit adjacency weights when the estimate is undefined.
fn lattice_weight_sum(
    index: &kcore::GridIndex,
    lattice: Lattice,
    radius: u32,
) -> Result<f64, OrchestratorError> {
    let spec = index.spec();
    let reach_x = if lattice == Lattice::VisiumHex {
        radius.saturating_mul(2)
    } else {
        radius
    };
    let max_x = i64::from(spec.width.saturating_sub(1).min(reach_x));
    let max_y = i64::from(spec.height.saturating_sub(1).min(radius));
    let radius = i64::from(radius);
    let mut offsets = Vec::new();
    for dy in 0..=max_y {
        for dx in -max_x..=max_x {
            if dy == 0 && dx <= 0 {
                continue;
            }
            let inside = if lattice == Lattice::VisiumHex {
                let q2 = dx - dy;
                let q = q2 / 2;
                q2 % 2 == 0 && q.abs().max((q + dy).abs()) <= radius
            } else {
                let (x, y, r) = (i128::from(dx), i128::from(dy), i128::from(radius));
                x * x + y * y <= r * r
            };
            if inside {
                offsets.push((dx, dy));
            }
        }
    }
    let mut edges = 0_u64;
    for bin in 0..index.n_bins() {
        if !index.bin_is_valid(bin) {
            continue;
        }
        let (x, y) = index.grid_coord_of_bin(bin)?;
        for &(dx, dy) in &offsets {
            let gx = u32::try_from(i64::from(x) + dx);
            let gy = u32::try_from(i64::from(y) + dy);
            if let (Ok(gx), Ok(gy)) = (gx, gy)
                && index.bin_at(gx, gy).is_some()
            {
                edges += 1;
            }
        }
    }
    Ok(2.0 * edges as f64)
}

fn permutation_config(args: &RunArgs) -> kcore::MoranInferenceConfig {
    let permutations = if args.stats_scope == StatsScope::Observed {
        0
    } else {
        args.stats_permutations
    };
    kcore::MoranInferenceConfig {
        permutations,
        seed: args.stats_seed,
    }
}

fn local_maps(
    grid: &GridMapping,
    enabled: bool,
    z: &[f32],
    q: &[f32],
) -> Result<Option<LocalInferenceMaps>, OrchestratorError> {
    enabled
        .then(|| {
            Ok(LocalInferenceMaps {
                z: grid.scatter_to_dense(z)?,
                q: grid.scatter_to_dense(q)?,
            })
        })
        .transpose()
}

fn compute_domains(
    core_gene: &kcore::Field<'_>,
    index: &kcore::GridIndex,
    grid: &GridMapping,
    args: &RunArgs,
) -> Result<DomainArtifacts, OrchestratorError> {
    // Queen (8-neighbour) spatial adjacency, symmetric, tissue bins only.
    let graph = if grid.lattice == Lattice::VisiumHex {
        hex_graph(index)?
    } else {
        kcore::build_grid_adjacency(
            index,
            core_gene.domain(),
            kcore::GridAdjacency::Eight,
            false,
            true,
            None,
        )?
    };
    let values: Vec<f64> = core_gene.values().iter().map(|&v| v as f64).collect();
    let res = kcore::detect_domains(
        &graph,
        Some(&values),
        kcore::DomainConfig {
            resolution: args.domain_resolution as f64,
            ..kcore::DomainConfig::default()
        },
    )?;

    // Per-community sizes and a +1-shifted label field (0 = background).
    let mut sizes = vec![0_u32; res.n_communities as usize];
    let mut label_plus1_sparse = vec![0.0_f32; res.labels.len()];
    for (i, &lbl) in res.labels.iter().enumerate() {
        if lbl != kcore::BACKGROUND_LABEL {
            sizes[lbl as usize] += 1;
            label_plus1_sparse[i] = (lbl + 1) as f32;
        }
    }

    Ok(DomainArtifacts {
        summary: DomainSummary {
            n_communities: res.n_communities,
            modularity: res.modularity,
            passes: res.passes,
            resolution: args.domain_resolution as f64,
            sizes,
        },
        nx: grid.nx,
        ny: grid.ny,
        labels_plus1: grid.scatter_to_dense(&label_plus1_sparse)?,
    })
}
