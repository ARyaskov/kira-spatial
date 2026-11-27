use crate::field::Field;
use crate::field::FieldValue;
use crate::graph::{CsrGraph, VISIUM_HEX_OFFSETS};
use crate::index::GridIndex;
use crate::{CoreError, CoreResult};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum NeighborMode {
    Rook,
    Queen,
    /// Classic Visium array coordinates with alternating column parity.
    VisiumHex,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SpatialStatsConfig {
    pub neighbor_mode: NeighborMode,
    pub include_masked: bool,
    pub eps: f64,
    /// Neighbourhood radius in grid cells. `<=1` uses immediate `neighbor_mode`
    /// adjacency. Larger radii use a disk on square grids or a ball in graph
    /// steps for Visium's hexagonal lattice, widening the spatial kernel
    /// (anti-MAUP). Currently honoured by bivariate Moran (co-localization).
    pub neighbor_radius: u32,
}

impl Default for SpatialStatsConfig {
    fn default() -> Self {
        Self {
            neighbor_mode: NeighborMode::Rook,
            include_masked: false,
            eps: 1e-12,
            neighbor_radius: 1,
        }
    }
}

#[derive(Debug)]
pub struct SpatialStatsResult<'a> {
    pub global_moran_i: f64,
    pub global_geary_c: f64,
    pub local_moran_i: Field<'a>,
    pub local_geary_c: Field<'a>,
    pub mean: f64,
    pub variance: f64,
    pub n_valid: u32,
    pub weight_sum: f64,
}

impl<'a> Field<'a> {
    pub fn spatial_stats(
        &self,
        grid: &GridIndex,
        cfg: SpatialStatsConfig,
    ) -> CoreResult<SpatialStatsResult<'a>> {
        compute_spatial_stats(self, grid, cfg)
    }
}

pub fn compute_spatial_stats<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    cfg: SpatialStatsConfig,
) -> CoreResult<SpatialStatsResult<'a>> {
    validate_grid_compat(field, grid)?;

    let n = field.len();
    let mut values = vec![0.0_f64; n];
    let mut valid = vec![false; n];

    let mut count = 0_u32;
    let mut mean = 0.0_f64;

    for i in 0..n {
        if !cfg.include_masked && !field.domain().is_valid(i) {
            continue;
        }
        let x = field.values()[i] as f64;
        values[i] = x;
        valid[i] = true;
        count += 1;

        let delta = x - mean;
        mean += delta / count as f64;
    }

    if count == 0 {
        let zeros = vec![f64_to_value(0.0); n];
        return Ok(SpatialStatsResult {
            global_moran_i: 0.0,
            global_geary_c: 0.0,
            local_moran_i: Field::new(field.domain(), zeros.clone())?,
            local_geary_c: Field::new(field.domain(), zeros)?,
            mean: 0.0,
            variance: 0.0,
            n_valid: 0,
            weight_sum: 0.0,
        });
    }

    let mut z = vec![0.0_f64; n];
    let mut ss = 0.0_f64;
    for i in 0..n {
        if !valid[i] {
            continue;
        }
        let zi = values[i] - mean;
        z[i] = zi;
        ss += zi * zi;
    }

    if ss <= cfg.eps {
        let zeros = vec![f64_to_value(0.0); n];
        return Ok(SpatialStatsResult {
            global_moran_i: 0.0,
            global_geary_c: 0.0,
            local_moran_i: Field::new(field.domain(), zeros.clone())?,
            local_geary_c: Field::new(field.domain(), zeros)?,
            mean,
            variance: 0.0,
            n_valid: count,
            weight_sum: 0.0,
        });
    }

    let mut local_moran = vec![0.0_f64; n];
    let mut local_geary = vec![0.0_f64; n];

    let mut w_sum = 0.0_f64;
    let mut moran_num = 0.0_f64;
    let mut geary_num = 0.0_f64;

    let m2 = ss / count as f64;

    for bin_id in 0..grid.n_bins() {
        let i = bin_id as usize;
        if !valid[i] {
            continue;
        }

        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        let gx = gx as i32;
        let gy = gy as i32;

        let mut neigh_weight = 0.0_f64;
        let mut lag_z = 0.0_f64;
        let mut geary_acc = 0.0_f64;

        for (dx, dy) in neighbor_offsets(cfg.neighbor_mode) {
            let Some(n_bin) = grid.bin_at_with_mask(gx + dx, gy + dy, cfg.include_masked) else {
                continue;
            };
            let j = n_bin as usize;
            if !valid[j] {
                continue;
            }

            let wij = 1.0_f64;
            w_sum += wij;
            neigh_weight += wij;

            moran_num += wij * z[i] * z[j];
            lag_z += wij * z[j];

            let diff = values[i] - values[j];
            geary_num += wij * diff * diff;
            geary_acc += wij * diff * diff;
        }

        if neigh_weight > 0.0 {
            local_moran[i] = (z[i] / m2) * lag_z;
            local_geary[i] = geary_acc / (2.0 * m2);
        }
    }

    let global_moran_i = if w_sum <= cfg.eps {
        0.0
    } else {
        (count as f64 / w_sum) * (moran_num / ss)
    };

    let global_geary_c = if w_sum <= cfg.eps {
        0.0
    } else {
        ((count as f64 - 1.0) / (2.0 * w_sum)) * (geary_num / ss)
    };

    let local_moran_i: Vec<FieldValue> = local_moran.into_iter().map(f64_to_value).collect();
    let local_geary_c: Vec<FieldValue> = local_geary.into_iter().map(f64_to_value).collect();

    Ok(SpatialStatsResult {
        global_moran_i,
        global_geary_c,
        local_moran_i: Field::new(field.domain(), local_moran_i)?,
        local_geary_c: Field::new(field.domain(), local_geary_c)?,
        mean,
        variance: ss / count as f64,
        n_valid: count,
        weight_sum: w_sum,
    })
}

fn neighbor_offsets(mode: NeighborMode) -> &'static [(i32, i32)] {
    match mode {
        NeighborMode::Rook => &[(1, 0), (-1, 0), (0, 1), (0, -1)],
        NeighborMode::VisiumHex => &VISIUM_HEX_OFFSETS,
        NeighborMode::Queen => &[
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ],
    }
}

/// Neighbour offsets for a given radius. `radius <= 1` falls back to the
/// immediate `neighbor_mode` adjacency. Larger neighborhoods use Euclidean
/// distance on square lattices and graph distance on hexagonal lattices.
fn neighbor_offsets_radius(mode: NeighborMode, radius: u32, grid: &GridIndex) -> Vec<(i32, i32)> {
    if radius <= 1 {
        return neighbor_offsets(mode).to_vec();
    }
    let extent = grid.spec();
    let max_dx = if mode == NeighborMode::VisiumHex {
        radius.saturating_mul(2)
    } else {
        radius
    };
    let max_dx = extent
        .width
        .saturating_sub(1)
        .min(max_dx)
        .min(i32::MAX as u32) as i32;
    let max_dy = extent
        .height
        .saturating_sub(1)
        .min(radius)
        .min(i32::MAX as u32) as i32;
    let radius = u64::from(radius);
    let mut offsets = Vec::new();
    for dy in -max_dy..=max_dy {
        for dx in -max_dx..=max_dx {
            if (dx, dy) == (0, 0) {
                continue;
            }
            let inside = if mode == NeighborMode::VisiumHex {
                let q2 = i64::from(dx) - i64::from(dy);
                let q = q2 / 2;
                q2 % 2 == 0 && q.unsigned_abs().max((q + i64::from(dy)).unsigned_abs()) <= radius
            } else {
                let (x, y) = (u64::from(dx.unsigned_abs()), u64::from(dy.unsigned_abs()));
                x * x + y * y <= radius * radius
            };
            if inside {
                offsets.push((dx, dy));
            }
        }
    }
    offsets
}

fn validate_grid_compat(field: &Field<'_>, grid: &GridIndex) -> CoreResult<()> {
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

fn f64_to_value(v: f64) -> FieldValue {
    #[cfg(feature = "f64_fields")]
    {
        v
    }
    #[cfg(not(feature = "f64_fields"))]
    {
        v as f32
    }
}

pub fn compute_spatial_stats_csr<'a>(
    field: &Field<'a>,
    graph: &CsrGraph,
    eps: f64,
) -> CoreResult<SpatialStatsResult<'a>> {
    if field.len() != graph.n as usize {
        return Err(CoreError::LengthMismatch {
            what: "field/graph bin count",
            expected: field.len(),
            got: graph.n as usize,
        });
    }

    let n = field.len();
    let mut values = vec![0.0_f64; n];
    let mut valid = vec![false; n];

    let mut count = 0_u32;
    let mut mean = 0.0_f64;

    for i in 0..n {
        if !field.domain().is_valid(i) {
            continue;
        }
        let x = field.values()[i] as f64;
        values[i] = x;
        valid[i] = true;
        count += 1;

        let delta = x - mean;
        mean += delta / count as f64;
    }

    if count == 0 {
        let zeros = vec![f64_to_value(0.0); n];
        return Ok(SpatialStatsResult {
            global_moran_i: 0.0,
            global_geary_c: 0.0,
            local_moran_i: Field::new(field.domain(), zeros.clone())?,
            local_geary_c: Field::new(field.domain(), zeros)?,
            mean: 0.0,
            variance: 0.0,
            n_valid: 0,
            weight_sum: 0.0,
        });
    }

    let mut z = vec![0.0_f64; n];
    let mut ss = 0.0_f64;
    for i in 0..n {
        if !valid[i] {
            continue;
        }
        let zi = values[i] - mean;
        z[i] = zi;
        ss += zi * zi;
    }

    if ss <= eps {
        let zeros = vec![f64_to_value(0.0); n];
        return Ok(SpatialStatsResult {
            global_moran_i: 0.0,
            global_geary_c: 0.0,
            local_moran_i: Field::new(field.domain(), zeros.clone())?,
            local_geary_c: Field::new(field.domain(), zeros)?,
            mean,
            variance: 0.0,
            n_valid: count,
            weight_sum: 0.0,
        });
    }

    let mut local_moran = vec![0.0_f64; n];
    let mut local_geary = vec![0.0_f64; n];

    let mut w_sum = 0.0_f64;
    let mut moran_num = 0.0_f64;
    let mut geary_num = 0.0_f64;
    let m2 = ss / count as f64;

    for i in 0..graph.n {
        let idx = i as usize;
        if !valid[idx] {
            continue;
        }
        let (nbrs, weights_opt) = graph.neighbors_with_weights(i)?;
        let mut neigh_w = 0.0_f64;
        let mut lag_z = 0.0_f64;
        let mut geary_acc = 0.0_f64;

        for (k, &j) in nbrs.iter().enumerate() {
            if j == i {
                continue;
            }
            let jdx = j as usize;
            if !valid[jdx] {
                continue;
            }
            let wij = weights_opt.map_or(1.0, |w| w[k] as f64);
            w_sum += wij;
            neigh_w += wij;

            moran_num += wij * z[idx] * z[jdx];
            lag_z += wij * z[jdx];

            let diff = values[idx] - values[jdx];
            geary_num += wij * diff * diff;
            geary_acc += wij * diff * diff;
        }

        if neigh_w > 0.0 {
            local_moran[idx] = (z[idx] / m2) * lag_z;
            local_geary[idx] = geary_acc / (2.0 * m2);
        }
    }

    let global_moran_i = if w_sum <= eps {
        0.0
    } else {
        (count as f64 / w_sum) * (moran_num / ss)
    };
    let global_geary_c = if w_sum <= eps {
        0.0
    } else {
        ((count as f64 - 1.0) / (2.0 * w_sum)) * (geary_num / ss)
    };

    let local_moran_i: Vec<FieldValue> = local_moran.into_iter().map(f64_to_value).collect();
    let local_geary_c: Vec<FieldValue> = local_geary.into_iter().map(f64_to_value).collect();

    Ok(SpatialStatsResult {
        global_moran_i,
        global_geary_c,
        local_moran_i: Field::new(field.domain(), local_moran_i)?,
        local_geary_c: Field::new(field.domain(), local_geary_c)?,
        mean,
        variance: ss / count as f64,
        n_valid: count,
        weight_sum: w_sum,
    })
}

// ---------------------------------------------------------------------------
// Inference: permutation p-values for Moran's I, BH-FDR, and local Getis-Ord G*
// ---------------------------------------------------------------------------

/// Deterministic SplitMix64 PRNG. Used only for permutation inference; seeding
/// is derived from an explicit `seed` (and, for per-location work, the bin id)
/// so results are independent of thread scheduling and reproducible across runs.
#[derive(Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `[0, bound)` (`bound > 0`). Modulo bias is negligible
    /// for the small bounds used here and acceptable for permutation inference.
    #[inline]
    fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }
}

/// Standard normal survival function `P(Z > z)` via the Abramowitz–Stegun
/// 7.1.26 error-function approximation (|abs error| < 1.5e-7).
fn normal_sf(z: f64) -> f64 {
    0.5 * erfc(z / std::f64::consts::SQRT_2)
}

fn erfc(x: f64) -> f64 {
    // erfc(x) = 1 - erf(x); compute erf via A&S 7.1.26 with sign handling.
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-ax * ax).exp();
    1.0 - sign * y
}

/// Two-sided p-value from a z-score.
#[inline]
fn two_sided_p(z: f64) -> f64 {
    (2.0 * normal_sf(z.abs())).clamp(0.0, 1.0)
}

/// Benjamini–Hochberg FDR adjustment. Returns q-values aligned with `pvals`.
/// NaN/Inf inputs are treated as `1.0` (not significant) and preserved in place.
pub fn benjamini_hochberg(pvals: &[f64]) -> Vec<f64> {
    let m = pvals.len();
    let mut q = vec![1.0_f64; m];
    if m == 0 {
        return q;
    }
    // Rank by ascending p with deterministic index tie-break.
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        let pa = if pvals[a].is_finite() { pvals[a] } else { 1.0 };
        let pb = if pvals[b].is_finite() { pvals[b] } else { 1.0 };
        pa.total_cmp(&pb).then(a.cmp(&b))
    });
    let mf = m as f64;
    let mut running_min = 1.0_f64;
    for rank in (0..m).rev() {
        let idx = order[rank];
        let p = if pvals[idx].is_finite() {
            pvals[idx]
        } else {
            1.0
        };
        let adj = (p * mf / (rank as f64 + 1.0)).min(1.0);
        running_min = running_min.min(adj);
        q[idx] = running_min;
    }
    q
}

/// Configuration for permutation-based Moran's I inference.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct MoranInferenceConfig {
    /// Number of random permutations (e.g. 999). Pseudo p-values are computed as
    /// `(1 + #extreme) / (permutations + 1)`.
    pub permutations: u32,
    /// Base PRNG seed (determinism contract: same seed + input => same output).
    pub seed: u64,
}

impl Default for MoranInferenceConfig {
    fn default() -> Self {
        Self {
            permutations: 999,
            seed: 0x5EED_1234_ABCD_0001,
        }
    }
}

/// Selects which permutation tests to run. Observed statistics are always computed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MoranPermutationScope {
    Observed,
    Global,
    Local,
    #[default]
    Both,
}

impl MoranPermutationScope {
    fn global(self) -> bool {
        matches!(self, Self::Global | Self::Both)
    }

    fn local(self) -> bool {
        matches!(self, Self::Local | Self::Both)
    }
}

/// Result of permutation inference for global + local Moran's I.
#[derive(Debug)]
pub struct MoranInferenceResult<'a> {
    pub stats: SpatialStatsResult<'a>,
    /// Two-sided pseudo p-value for global Moran's I (conditional on the weights).
    pub global_p_value: f64,
    /// Standardized global Moran's I against the permutation null.
    pub global_z_score: f64,
    /// Per-bin two-sided pseudo p-value for local Moran's I (conditional perm).
    pub local_p_value: Field<'a>,
    /// Per-bin BH-FDR adjusted q-value over all valid locations with neighbors.
    pub local_q_value: Field<'a>,
    /// Per-bin standardized local Moran's I against its conditional null.
    pub local_z_score: Field<'a>,
}

/// Permutation inference for global and local Moran's I on a regular lattice.
///
/// - Global: full random permutation of the mean-centred values, recomputing the
///   numerator against the fixed adjacency (sum of squares is permutation-invariant).
/// - Local: conditional permutation (hold `z_i` fixed, sample `d_i` neighbours
///   without replacement from the remaining locations) per Anselin (1995) /
///   PySAL `esda`. p-values are then BH-FDR adjusted across locations.
pub fn compute_moran_inference<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    cfg: SpatialStatsConfig,
    inf: MoranInferenceConfig,
) -> CoreResult<MoranInferenceResult<'a>> {
    compute_moran_inference_scoped(field, grid, cfg, inf, MoranPermutationScope::Both)
}

/// Compute observed statistics and only the selected permutation tests.
/// Unavailable tests return p/q values of 1 and permutation z-scores of 0.
pub fn compute_moran_inference_scoped<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    cfg: SpatialStatsConfig,
    inf: MoranInferenceConfig,
    scope: MoranPermutationScope,
) -> CoreResult<MoranInferenceResult<'a>> {
    let stats = compute_spatial_stats(field, grid, cfg)?;
    let n = field.len();
    let permutations = inf.permutations as usize;
    if permutations == 0
        || scope == MoranPermutationScope::Observed
        || stats.n_valid < 3
        || stats.variance * f64::from(stats.n_valid) <= cfg.eps
        || stats.weight_sum <= cfg.eps
    {
        return Ok(MoranInferenceResult {
            stats,
            global_p_value: 1.0,
            global_z_score: 0.0,
            local_p_value: Field::new(field.domain(), vec![f64_to_value(1.0); n])?,
            local_q_value: Field::new(field.domain(), vec![f64_to_value(1.0); n])?,
            local_z_score: Field::new(field.domain(), vec![f64_to_value(0.0); n])?,
        });
    }

    let valid_bins: Vec<_> = (0..n)
        .filter(|&i| cfg.include_masked || field.domain().is_valid(i))
        .collect();
    let nv = valid_bins.len();
    let m2 = stats.variance;
    let mut z = vec![0.0_f64; n];
    let mut pos_of_bin = vec![u32::MAX; n];
    for (pos, &bin) in valid_bins.iter().enumerate() {
        z[bin] = field.values()[bin] as f64 - stats.mean;
        pos_of_bin[bin] = pos as u32;
    }
    let mut local_p = vec![1.0_f64; n];
    let mut local_z = vec![0.0_f64; n];
    let mut local_q = vec![1.0_f64; n];
    let pm = permutations as f64;

    // ---- Global permutation null --------------------------------------------
    let (global_p_value, global_z_score) = if scope.global() {
        // Observed numerator and directed adjacency over valid links.
        let mut obs_num = 0.0_f64;
        let mut edges: Vec<(u32, u32)> = Vec::new(); // positions into valid_bins
        for (p, &i) in valid_bins.iter().enumerate() {
            let (gx, gy) = grid.grid_coord_of_bin(i as u32)?;
            let (gx, gy) = (gx as i32, gy as i32);
            for (dx, dy) in neighbor_offsets(cfg.neighbor_mode) {
                let Some(nb) = grid.bin_at_with_mask(gx + dx, gy + dy, cfg.include_masked) else {
                    continue;
                };
                let j = nb as usize;
                if pos_of_bin[j] == u32::MAX {
                    continue;
                }
                obs_num += z[i] * z[j];
                edges.push((p as u32, pos_of_bin[j]));
            }
        }

        let mut shuffled: Vec<f64> = valid_bins.iter().map(|&b| z[b]).collect();
        let mut rng = SplitMix64::new(inf.seed);
        let obs_dev = obs_num; // numerator; sum-of-squares is permutation-invariant
        let mut perm_nums = Vec::<f64>::with_capacity(permutations);
        for _ in 0..permutations {
            // Fisher–Yates shuffle of the deviation multiset over valid locations.
            for k in (1..nv).rev() {
                let r = rng.below(k + 1);
                shuffled.swap(k, r);
            }
            let mut num = 0.0_f64;
            for &(a, b) in &edges {
                num += shuffled[a as usize] * shuffled[b as usize];
            }
            perm_nums.push(num);
        }
        let mean_num = perm_nums.iter().sum::<f64>() / pm;
        let var_num = (perm_nums
            .iter()
            .map(|v| (v - mean_num) * (v - mean_num))
            .sum::<f64>()
            / pm)
            .max(0.0);
        let sd_num = var_num.sqrt();
        let global_z_score = if sd_num > 0.0 {
            (obs_dev - mean_num) / sd_num
        } else {
            0.0
        };
        // Two-sided empirical pseudo p-value: fraction at least as extreme as
        // observed relative to the permutation mean, floored at 1/(B+1).
        let obs_abs = (obs_dev - mean_num).abs();
        let extreme = perm_nums
            .iter()
            .filter(|&&v| (v - mean_num).abs() >= obs_abs)
            .count() as f64;
        (((extreme + 1.0) / (pm + 1.0)).min(1.0), global_z_score)
    } else {
        (1.0, 0.0)
    };

    // ---- Local conditional permutation --------------------------------------
    // Per-location: observed I_i = (z_i/m2) * lag_i; null lag = sum of d_i
    // deviations sampled w/o replacement from the other nv-1 locations.
    if scope.local() {
        let mut idx_scratch: Vec<u32> = (0..nv as u32).collect();
        let mut tested_mask = vec![false; n];
        for &i in &valid_bins {
            let (gx, gy) = grid.grid_coord_of_bin(i as u32)?;
            let (gx, gy) = (gx as i32, gy as i32);
            let mut deg = 0_usize;
            let mut lag = 0.0_f64;
            for (dx, dy) in neighbor_offsets(cfg.neighbor_mode) {
                let Some(nb) = grid.bin_at_with_mask(gx + dx, gy + dy, cfg.include_masked) else {
                    continue;
                };
                let j = nb as usize;
                if pos_of_bin[j] == u32::MAX {
                    continue;
                }
                deg += 1;
                lag += z[j];
            }
            if deg == 0 {
                continue;
            }
            tested_mask[i] = true;
            let i_obs = (z[i] / m2) * lag;

            // Per-location deterministic RNG: independent of iteration/thread order.
            let mut lrng =
                SplitMix64::new(inf.seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let self_pos = pos_of_bin[i] as usize;
            let mut sum_i = 0.0_f64;
            let mut sum_i_sq = 0.0_f64;
            let mut ge_local = 0_u64;
            let mut le_local = 0_u64;
            for _ in 0..permutations {
                // Draw `deg` distinct positions (excluding self) via partial F–Y.
                let mut picked = 0_usize;
                let mut t = 0_usize;
                let mut lag_perm = 0.0_f64;
                while picked < deg && t < nv {
                    let r = t + lrng.below(nv - t);
                    idx_scratch.swap(t, r);
                    let cand = idx_scratch[t] as usize;
                    t += 1;
                    if cand == self_pos {
                        continue;
                    }
                    lag_perm += z[valid_bins[cand]];
                    picked += 1;
                }
                let i_perm = (z[i] / m2) * lag_perm;
                sum_i += i_perm;
                sum_i_sq += i_perm * i_perm;
                if i_perm >= i_obs {
                    ge_local += 1;
                }
                if i_perm <= i_obs {
                    le_local += 1;
                }
            }
            let mean_i = sum_i / pm;
            let var_i = (sum_i_sq / pm - mean_i * mean_i).max(0.0);
            let sd_i = var_i.sqrt();
            local_z[i] = if sd_i > 0.0 {
                (i_obs - mean_i) / sd_i
            } else {
                0.0
            };
            // Two-sided pseudo p: 2 * min(upper, lower) tail rank, floored at 1/(B+1).
            let upper = (ge_local as f64 + 1.0) / (pm + 1.0);
            let lower = (le_local as f64 + 1.0) / (pm + 1.0);
            local_p[i] = (2.0 * upper.min(lower)).min(1.0);
        }

        // BH-FDR over locations that actually had a test (deg>0).
        let tested: Vec<usize> = (0..n).filter(|&i| tested_mask[i]).collect();
        if !tested.is_empty() {
            let ps: Vec<f64> = tested.iter().map(|&i| local_p[i]).collect();
            let qs = benjamini_hochberg(&ps);
            for (k, &i) in tested.iter().enumerate() {
                local_q[i] = qs[k];
            }
        }
    }

    Ok(MoranInferenceResult {
        stats,
        global_p_value,
        global_z_score,
        local_p_value: Field::new(field.domain(), to_values(&local_p))?,
        local_q_value: Field::new(field.domain(), to_values(&local_q))?,
        local_z_score: Field::new(field.domain(), to_values(&local_z))?,
    })
}

#[inline]
fn to_values(v: &[f64]) -> Vec<FieldValue> {
    v.iter().copied().map(f64_to_value).collect()
}

/// Result of permutation inference for bivariate (cross-variable) Moran's I,
/// i.e. spatial co-localization between two fields `x` and `y`.
#[derive(Debug)]
pub struct BivariateMoranResult<'a> {
    /// Global weighted mean of cross-products of standardized values along the
    /// directed edges. Positive values indicate association of like deviations,
    /// negative values indicate association of opposite deviations.
    pub global_r: f64,
    /// Two-sided pseudo p-value for `global_r` against the permutation null
    /// (y-values randomly relabelled across locations, x and weights fixed).
    pub global_p_value: f64,
    /// Standardized `global_r` against the permutation null.
    pub global_z_score: f64,
    /// Per-bin local bivariate Moran statistic `sx_i * Σ_j w_ij sy_j`.
    pub local_r: Field<'a>,
    /// Per-bin two-sided pseudo p-value (conditional permutation of y neighbours).
    pub local_p_value: Field<'a>,
    /// Per-bin BH-FDR q-value over all valid locations with neighbours.
    pub local_q_value: Field<'a>,
    /// Per-bin standardized local statistic against its conditional null.
    pub local_z_score: Field<'a>,
    pub n_valid: u32,
    pub weight_sum: f64,
}

/// Bivariate (cross-variable) Moran's I / R — spatial co-localization between two
/// fields on the same lattice. Tests whether `x` at a location spatially co-varies
/// with `y` in its neighbourhood after standardizing each variable separately.
///
/// - Global: y-values are randomly relabelled across valid locations (x and the
///   adjacency fixed), recomputing `Σ_ij w_ij sx_i sy_j` — the GeoDa bivariate
///   permutation null.
/// - Local: conditional permutation (hold `sx_i` fixed, sample `d_i` neighbour
///   y-deviations without replacement from the other locations), then BH-FDR.
///
/// Identical inputs give the univariate observed statistic for the same
/// neighborhood and weights. The permutation null differs because only `y` is
/// relabelled in the bivariate test.
/// With zero permutations, the observed statistics are still computed. The
/// p/q values are 1 and the permutation z-scores are 0 when inference is off.
pub fn compute_bivariate_moran_inference<'a>(
    field_x: &Field<'a>,
    field_y: &Field<'a>,
    grid: &GridIndex,
    cfg: SpatialStatsConfig,
    inf: MoranInferenceConfig,
) -> CoreResult<BivariateMoranResult<'a>> {
    compute_bivariate_moran_inference_scoped(
        field_x,
        field_y,
        grid,
        cfg,
        inf,
        MoranPermutationScope::Both,
    )
}

/// Compute observed bivariate Moran and only the selected permutation tests.
pub fn compute_bivariate_moran_inference_scoped<'a>(
    field_x: &Field<'a>,
    field_y: &Field<'a>,
    grid: &GridIndex,
    cfg: SpatialStatsConfig,
    inf: MoranInferenceConfig,
    scope: MoranPermutationScope,
) -> CoreResult<BivariateMoranResult<'a>> {
    grid.validate_domain(field_x.domain())?;
    if !std::ptr::eq(field_x.domain(), field_y.domain()) {
        grid.validate_domain(field_y.domain())?;
    }
    let offsets = neighbor_offsets_radius(cfg.neighbor_mode, cfg.neighbor_radius, grid);
    bivariate_moran_with_neighbors(field_x, field_y, cfg, inf, scope, |i, row| {
        let (x, y) = grid.grid_coord_of_bin(i)?;
        for &(dx, dy) in &offsets {
            let Some((x, y)) = x.checked_add_signed(dx).zip(y.checked_add_signed(dy)) else {
                continue;
            };
            if let Some(neighbor) = grid.bin_at_with_mask(x as i32, y as i32, cfg.include_masked) {
                row.push((neighbor, 1.0));
            }
        }
        Ok(())
    })
}

/// Compute bivariate Moran on a weighted, potentially irregular spatial graph.
///
/// Vertex order must match both fields. Edges with zero weight, self edges and
/// edges incident to masked observations are excluded. Supplied weights are
/// retained without row standardization. The local null assigns distinct
/// values to the fixed neighbor weights, excluding the center.
pub fn compute_bivariate_moran_inference_csr<'a>(
    field_x: &Field<'a>,
    field_y: &Field<'a>,
    graph: &CsrGraph,
    eps: f64,
    inf: MoranInferenceConfig,
    scope: MoranPermutationScope,
) -> CoreResult<BivariateMoranResult<'a>> {
    if field_x.len() != graph.n as usize || field_y.len() != graph.n as usize {
        return Err(CoreError::InvalidValue {
            what: "field lengths must match the graph vertex count",
        });
    }
    let x = field_x.domain();
    let y = field_y.domain();
    if !std::ptr::eq(x, y) {
        for i in 0..x.len() {
            if x.coord_q(i)? != y.coord_q(i)? || x.is_valid(i) != y.is_valid(i) {
                return Err(CoreError::InvalidValue {
                    what: "bivariate fields must have matching coordinates and masks",
                });
            }
        }
    }
    graph.validate()?;
    if graph
        .weights
        .as_ref()
        .is_some_and(|weights| weights.iter().any(|&w| w < 0.0))
    {
        return Err(CoreError::InvalidValue {
            what: "Moran edge weights must be nonnegative",
        });
    }
    bivariate_moran_with_neighbors(
        field_x,
        field_y,
        SpatialStatsConfig {
            eps,
            ..SpatialStatsConfig::default()
        },
        inf,
        scope,
        |i, row| {
            let (neighbors, weights) = graph.neighbors_with_weights(i)?;
            row.extend(
                neighbors
                    .iter()
                    .enumerate()
                    .map(|(k, &j)| (j, weights.map_or(1.0, |weights| f64::from(weights[k])))),
            );
            Ok(())
        },
    )
}

fn bivariate_moran_with_neighbors<'a>(
    field_x: &Field<'a>,
    field_y: &Field<'a>,
    cfg: SpatialStatsConfig,
    inf: MoranInferenceConfig,
    scope: MoranPermutationScope,
    mut read_neighbors: impl FnMut(u32, &mut Vec<(u32, f64)>) -> CoreResult<()>,
) -> CoreResult<BivariateMoranResult<'a>> {
    let n = field_x.len();
    let domain = field_x.domain();

    // Validity mask + streaming means over valid bins (shared domain validity).
    let mut valid = vec![false; n];
    let mut count = 0_u32;
    let mut mean_x = 0.0_f64;
    let mut mean_y = 0.0_f64;
    for i in 0..n {
        if !cfg.include_masked && !domain.is_valid(i) {
            continue;
        }
        valid[i] = true;
        count += 1;
        let dx = field_x.values()[i] as f64 - mean_x;
        mean_x += dx / count as f64;
        let dy = field_y.values()[i] as f64 - mean_y;
        mean_y += dy / count as f64;
    }
    let mut sx = vec![0.0_f64; n];
    let mut sy = vec![0.0_f64; n];
    let mut ssx = 0.0_f64;
    let mut ssy = 0.0_f64;
    for i in 0..n {
        if valid[i] {
            sx[i] = field_x.values()[i] as f64 - mean_x;
            sy[i] = field_y.values()[i] as f64 - mean_y;
            ssx += sx[i] * sx[i];
            ssy += sy[i] * sy[i];
        }
    }

    let permutations = inf.permutations as usize;
    let run_global = permutations > 0 && scope.global();
    let run_local = permutations > 0 && scope.local();
    let mut local_r = vec![0.0_f64; n];
    let mut local_p = vec![1.0_f64; n];
    let mut local_z = vec![0.0_f64; n];
    let mut local_q = vec![1.0_f64; n];

    if count < 3 || ssx <= cfg.eps || ssy <= cfg.eps {
        return Ok(BivariateMoranResult {
            global_r: 0.0,
            global_p_value: 1.0,
            global_z_score: 0.0,
            local_r: Field::new(domain, to_values(&local_r))?,
            local_p_value: Field::new(domain, to_values(&local_p))?,
            local_q_value: Field::new(domain, to_values(&local_q))?,
            local_z_score: Field::new(domain, to_values(&local_z))?,
            n_valid: count,
            weight_sum: 0.0,
        });
    }

    // Standardize both variables to unit variance (population std over valid bins).
    let sdx = (ssx / count as f64).sqrt();
    let sdy = (ssy / count as f64).sqrt();
    for (x, y) in sx.iter_mut().zip(&mut sy) {
        *x /= sdx;
        *y /= sdy;
    }

    let valid_bins: Vec<usize> = (0..n).filter(|&i| valid[i]).collect();
    let nv = valid_bins.len();
    // Sum the fixed x contribution at each destination before shuffling y.
    // This makes each global permutation a dot product over valid bins.
    let mut weight_sum = 0.0_f64;
    let mut incoming_x = vec![0.0_f64; n];
    let pm = permutations as f64;

    // ---- Local conditional permutation: I_i = sx_i * Σ_j w_ij sy_j -------------
    let mut idx_scratch: Vec<u32> = if run_local {
        (0..(nv - 1) as u32).collect()
    } else {
        Vec::new()
    };
    let mut tested = Vec::new();
    let mut neighbors = Vec::new();
    let mut swaps = Vec::new();
    for (self_pos, &i) in valid_bins.iter().enumerate() {
        neighbors.clear();
        read_neighbors(i as u32, &mut neighbors)?;
        neighbors.retain(|&(j, w)| i != j as usize && valid[j as usize] && w > 0.0);
        if neighbors.is_empty() {
            continue;
        }
        let mut lag_y = 0.0_f64;
        for &(j, weight) in &neighbors {
            let j = j as usize;
            incoming_x[j] += weight * sx[i];
            weight_sum += weight;
            lag_y += weight * sy[j];
        }
        let i_obs = sx[i] * lag_y;
        local_r[i] = i_obs;
        if !run_local {
            continue;
        }
        tested.push(i);

        let mut lrng = SplitMix64::new(inf.seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut sum_i = 0.0_f64;
        let mut sum_i_sq = 0.0_f64;
        let mut ge_local = 0_u64;
        let mut le_local = 0_u64;
        swaps.resize(neighbors.len(), 0);
        for _ in 0..permutations {
            let mut lag_perm = 0.0_f64;
            // Partial Fisher–Yates on the compact population excluding the center.
            // Undo only the touched swaps to keep the draw independent of row order.
            for (t, &(_, weight)) in neighbors.iter().enumerate() {
                let r = t + lrng.below(nv - 1 - t);
                swaps[t] = r;
                idx_scratch.swap(t, r);
                let position = idx_scratch[t] as usize;
                let candidate = position + usize::from(position >= self_pos);
                lag_perm += weight * sy[valid_bins[candidate]];
            }
            for (t, &r) in swaps.iter().enumerate().rev() {
                idx_scratch.swap(t, r);
            }
            let i_perm = sx[i] * lag_perm;
            sum_i += i_perm;
            sum_i_sq += i_perm * i_perm;
            if i_perm >= i_obs {
                ge_local += 1;
            }
            if i_perm <= i_obs {
                le_local += 1;
            }
        }
        let mean_i = sum_i / pm;
        let var_i = (sum_i_sq / pm - mean_i * mean_i).max(0.0);
        let sd_i = var_i.sqrt();
        local_z[i] = if sd_i > 0.0 {
            (i_obs - mean_i) / sd_i
        } else {
            0.0
        };
        let upper = (ge_local as f64 + 1.0) / (pm + 1.0);
        let lower = (le_local as f64 + 1.0) / (pm + 1.0);
        local_p[i] = (2.0 * upper.min(lower)).min(1.0);
    }

    let s0 = weight_sum;
    let obs_num = valid_bins
        .iter()
        .map(|&i| incoming_x[i] * sy[i])
        .sum::<f64>();
    let global_r = if s0 > 0.0 { obs_num / s0 } else { 0.0 };

    // Global permutation null: relabel y across valid locations (x, weights fixed).
    let (global_p_value, global_z_score) = if !run_global || s0 == 0.0 {
        (1.0, 0.0)
    } else {
        let lag: Vec<f64> = valid_bins.iter().map(|&i| incoming_x[i]).collect();
        let mut sy_shuf: Vec<f64> = valid_bins.iter().map(|&b| sy[b]).collect();
        let mut rng = SplitMix64::new(inf.seed);
        let mut perm_nums = Vec::<f64>::with_capacity(permutations);
        for _ in 0..permutations {
            for k in (1..nv).rev() {
                let r = rng.below(k + 1);
                sy_shuf.swap(k, r);
            }
            perm_nums.push(lag.iter().zip(&sy_shuf).map(|(&x, &y)| x * y).sum());
        }
        let mean_num = perm_nums.iter().sum::<f64>() / pm;
        let var_num = (perm_nums
            .iter()
            .map(|v| (v - mean_num) * (v - mean_num))
            .sum::<f64>()
            / pm)
            .max(0.0);
        let sd_num = var_num.sqrt();
        let global_z_score = if sd_num > 0.0 {
            (obs_num - mean_num) / sd_num
        } else {
            0.0
        };
        let obs_abs = (obs_num - mean_num).abs();
        let extreme = perm_nums
            .iter()
            .filter(|&&v| (v - mean_num).abs() >= obs_abs)
            .count() as f64;
        (((extreme + 1.0) / (pm + 1.0)).min(1.0), global_z_score)
    };

    if !tested.is_empty() {
        let ps: Vec<f64> = tested.iter().map(|&i| local_p[i]).collect();
        let qs = benjamini_hochberg(&ps);
        for (k, &i) in tested.iter().enumerate() {
            local_q[i] = qs[k];
        }
    }

    Ok(BivariateMoranResult {
        global_r,
        global_p_value,
        global_z_score,
        local_r: Field::new(domain, to_values(&local_r))?,
        local_p_value: Field::new(domain, to_values(&local_p))?,
        local_q_value: Field::new(domain, to_values(&local_q))?,
        local_z_score: Field::new(domain, to_values(&local_z))?,
        n_valid: count,
        weight_sum: s0,
    })
}

/// Local Getis–Ord G*_i hotspot statistic with analytical z-scores.
///
/// G*_i includes the focal location itself in its neighbour set. The returned
/// `z_score` field is the standardized statistic (Ord & Getis 1995); positive =
/// hot spot (clustering of high values), negative = cold spot. `p_value` is the
/// two-sided normal-tail p, and `q_value` its BH-FDR adjustment.
#[derive(Debug)]
pub struct GetisOrdGStarResult<'a> {
    pub g_star: Field<'a>,
    pub z_score: Field<'a>,
    pub p_value: Field<'a>,
    pub q_value: Field<'a>,
}

pub fn compute_getis_ord_gstar_local<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    cfg: SpatialStatsConfig,
) -> CoreResult<GetisOrdGStarResult<'a>> {
    validate_grid_compat(field, grid)?;

    let n = field.len();
    let mut x = vec![0.0_f64; n];
    let mut valid = vec![false; n];
    let mut count = 0_u32;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for i in 0..n {
        if !cfg.include_masked && !field.domain().is_valid(i) {
            continue;
        }
        let v = field.values()[i] as f64;
        x[i] = v;
        valid[i] = true;
        count += 1;
        sum += v;
        sum_sq += v * v;
    }

    let mut g_star = vec![0.0_f64; n];
    let mut z_score = vec![0.0_f64; n];
    let mut p_value = vec![1.0_f64; n];
    let mut q_value = vec![1.0_f64; n];

    if count < 3 {
        return Ok(GetisOrdGStarResult {
            g_star: Field::new(field.domain(), to_values(&g_star))?,
            z_score: Field::new(field.domain(), to_values(&z_score))?,
            p_value: Field::new(field.domain(), to_values(&p_value))?,
            q_value: Field::new(field.domain(), to_values(&q_value))?,
        });
    }

    let nf = count as f64;
    let x_bar = sum / nf;
    let s = (sum_sq / nf - x_bar * x_bar).max(0.0).sqrt();

    for i in 0..n {
        if !valid[i] {
            continue;
        }
        let (gx, gy) = grid.grid_coord_of_bin(i as u32)?;
        let (gx, gy) = (gx as i32, gy as i32);

        // Self-inclusive neighbourhood (G*, not G).
        let mut w_i = 1.0_f64;
        let mut local_sum = x[i];
        for (dx, dy) in neighbor_offsets(cfg.neighbor_mode) {
            let Some(nb) = grid.bin_at_with_mask(gx + dx, gy + dy, cfg.include_masked) else {
                continue;
            };
            let j = nb as usize;
            if !valid[j] {
                continue;
            }
            w_i += 1.0;
            local_sum += x[j];
        }

        if sum.abs() > cfg.eps {
            g_star[i] = local_sum / sum;
        }

        // Standardized G*_i (binary weights, w_ij^2 = w_ij).
        let denom_inner = ((nf * w_i - w_i * w_i) / (nf - 1.0)).max(0.0);
        let denom = s * denom_inner.sqrt();
        if denom > cfg.eps {
            let z = (local_sum - x_bar * w_i) / denom;
            z_score[i] = z;
            p_value[i] = two_sided_p(z);
        }
    }

    // BH-FDR over valid locations.
    let tested: Vec<usize> = (0..n).filter(|&i| valid[i]).collect();
    let ps: Vec<f64> = tested.iter().map(|&i| p_value[i]).collect();
    let qs = benjamini_hochberg(&ps);
    for (k, &i) in tested.iter().enumerate() {
        q_value[i] = qs[k];
    }

    Ok(GetisOrdGStarResult {
        g_star: Field::new(field.domain(), to_values(&g_star))?,
        z_score: Field::new(field.domain(), to_values(&z_score))?,
        p_value: Field::new(field.domain(), to_values(&p_value))?,
        q_value: Field::new(field.domain(), to_values(&q_value))?,
    })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GetisOrdGResult {
    pub g: f64,
    pub weight_sum: f64,
    pub n_valid: u32,
}

pub fn compute_getis_ord_g<'a>(
    field: &Field<'a>,
    graph: &CsrGraph,
    eps: f64,
) -> CoreResult<GetisOrdGResult> {
    if field.len() != graph.n as usize {
        return Err(CoreError::LengthMismatch {
            what: "field/graph bin count",
            expected: field.len(),
            got: graph.n as usize,
        });
    }

    let n = field.len();
    let mut x = vec![0.0_f64; n];
    let mut valid = vec![false; n];
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut count = 0_u32;

    for i in 0..n {
        if !field.domain().is_valid(i) {
            continue;
        }
        let v = field.values()[i] as f64;
        x[i] = v;
        valid[i] = true;
        count += 1;
        sum += v;
        sum_sq += v * v;
    }

    let denom = sum * sum - sum_sq;
    if denom.abs() <= eps {
        return Ok(GetisOrdGResult {
            g: 0.0,
            weight_sum: 0.0,
            n_valid: count,
        });
    }

    let mut numer = 0.0_f64;
    let mut w_sum = 0.0_f64;

    for i in 0..graph.n {
        let idx = i as usize;
        if !valid[idx] {
            continue;
        }
        let (nbrs, weights_opt) = graph.neighbors_with_weights(i)?;
        for (k, &j) in nbrs.iter().enumerate() {
            if j == i {
                continue;
            }
            let jdx = j as usize;
            if !valid[jdx] {
                continue;
            }
            let wij = weights_opt.map_or(1.0, |w| w[k] as f64);
            w_sum += wij;
            numer += wij * x[idx] * x[jdx];
        }
    }

    Ok(GetisOrdGResult {
        g: numer / denom,
        weight_sum: w_sum,
        n_valid: count,
    })
}
