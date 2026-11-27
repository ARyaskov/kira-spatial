//! Community detection over a spatial graph — a scaffold for spatial-domain /
//! niche discovery.
//!
//! This implements a deterministic **single-level Louvain** (modularity
//! local-moving) on a weighted [`CsrGraph`]. It is intended as the first,
//! honest building block toward Leiden-style spatial-domain detection: Leiden
//! adds graph coarsening + a refinement phase on top of exactly this local
//! move, which can be layered on later. Edges may be weighted by feature
//! similarity (e.g. a Gaussian of the per-bin signal difference) so that
//! detected communities are spatially contiguous regions of similar expression.
//!
//! Determinism: nodes are visited in fixed index order, ties break toward the
//! current community then the lowest community id, and all accumulation is in
//! f64. No randomness is used (the `seed` is reserved for future refinement).

use crate::graph::CsrGraph;
use crate::{CoreError, CoreResult};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Label assigned to nodes with no incident edges (isolated / masked bins).
pub const BACKGROUND_LABEL: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DomainConfig {
    /// Modularity resolution γ. Higher → more, smaller communities.
    pub resolution: f64,
    /// Maximum local-moving passes over all nodes.
    pub max_passes: u32,
    /// Gaussian bandwidth (in signal units) for edge similarity weighting when
    /// node values are supplied. `0.0` ⇒ derive a robust bandwidth from the data
    /// (median absolute neighbour difference).
    pub similarity_sigma: f64,
    /// Reserved for future refinement randomness; unused (algorithm is
    /// deterministic).
    pub seed: u64,
}

impl Default for DomainConfig {
    fn default() -> Self {
        Self {
            resolution: 1.0,
            max_passes: 50,
            similarity_sigma: 0.0,
            seed: 0x5EED_D0A1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DomainResult {
    /// Per-node community label in `0..n_communities`, or [`BACKGROUND_LABEL`]
    /// for isolated nodes.
    pub labels: Vec<u32>,
    /// Number of non-background communities found.
    pub n_communities: u32,
    /// Final modularity Q of the partition.
    pub modularity: f64,
    /// Local-moving passes actually performed.
    pub passes: u32,
}

/// Detect communities (spatial domains) on `graph`.
///
/// If `node_values` is `Some`, edge weights are `exp(-Δ²/2σ²)` of the per-node
/// value difference (feature-similarity weighting); otherwise the graph's own
/// weights are used, or `1.0` for an unweighted graph.
pub fn detect_domains(
    graph: &CsrGraph,
    node_values: Option<&[f64]>,
    cfg: DomainConfig,
) -> CoreResult<DomainResult> {
    let n = graph.n as usize;
    if let Some(v) = node_values
        && v.len() != n
    {
        return Err(CoreError::LengthMismatch {
            what: "node_values/graph node count",
            expected: n,
            got: v.len(),
        });
    }
    if !cfg.resolution.is_finite() || cfg.resolution <= 0.0 {
        return Err(CoreError::InvalidValue {
            what: "resolution must be finite and > 0",
        });
    }

    // Effective edge weights aligned with graph.indices (self-loops -> 0).
    let eff_w = effective_weights(graph, node_values, cfg.similarity_sigma)?;

    // Weighted degree per node and total weight 2m.
    let mut k = vec![0.0_f64; n];
    for i in 0..n {
        let (start, end) = graph.row_range(i as u32)?;
        let mut acc = 0.0_f64;
        for e in start..end {
            if graph.indices[e] as usize != i {
                acc += eff_w[e];
            }
        }
        k[i] = acc;
    }
    let m2: f64 = k.iter().sum();

    let mut labels = vec![BACKGROUND_LABEL; n];
    if m2 <= 0.0 {
        return Ok(DomainResult {
            labels,
            n_communities: 0,
            modularity: 0.0,
            passes: 0,
        });
    }

    // community[i] = current community id (initialized to own index for active
    // nodes; isolated nodes never join and remain BACKGROUND).
    let mut comm = vec![usize::MAX; n];
    let mut sigma_tot = vec![0.0_f64; n];
    for i in 0..n {
        if k[i] > 0.0 {
            comm[i] = i;
            sigma_tot[i] = k[i];
        }
    }

    let gamma = cfg.resolution;
    let mut passes = 0_u32;
    let mut nbr_comm_w: BTreeMap<usize, f64> = BTreeMap::new();
    while passes < cfg.max_passes {
        passes += 1;
        let mut improved = false;
        for i in 0..n {
            if comm[i] == usize::MAX {
                continue; // isolated
            }
            let ci = comm[i];

            // Sum of effective weights from i into each neighbouring community.
            nbr_comm_w.clear();
            let (start, end) = graph.row_range(i as u32)?;
            for e in start..end {
                let j = graph.indices[e] as usize;
                if j == i || comm[j] == usize::MAX {
                    continue;
                }
                *nbr_comm_w.entry(comm[j]).or_insert(0.0) += eff_w[e];
            }

            // Tentatively remove i from its community.
            sigma_tot[ci] -= k[i];

            // Gain of placing i into community C (proportional, /m2 dropped):
            //   gain(C) = w_i_in(C) - γ · k_i · Σ_tot[C] / m2
            let w_in_ci = nbr_comm_w.get(&ci).copied().unwrap_or(0.0);
            let mut best_c = ci;
            let mut best_gain = w_in_ci - gamma * k[i] * sigma_tot[ci] / m2;
            for (&c, &w_in) in nbr_comm_w.iter() {
                if c == ci {
                    continue;
                }
                let gain = w_in - gamma * k[i] * sigma_tot[c] / m2;
                // Deterministic tie-break: strictly greater, else lower id.
                if gain > best_gain + 1e-12 || ((gain - best_gain).abs() <= 1e-12 && c < best_c) {
                    best_gain = gain;
                    best_c = c;
                }
            }

            sigma_tot[best_c] += k[i];
            if best_c != ci {
                comm[i] = best_c;
                improved = true;
            } else {
                comm[i] = ci;
            }
        }
        if !improved {
            break;
        }
    }

    // Removing an articulation vertex can disconnect its previous
    // community. Give each residual component a distinct output label.
    let next = label_connected_communities(graph, &comm, &mut labels)?;

    let modularity = modularity(graph, &eff_w, &labels, m2, gamma)?;

    Ok(DomainResult {
        labels,
        n_communities: next,
        modularity,
        passes,
    })
}

fn label_connected_communities(
    graph: &CsrGraph,
    communities: &[usize],
    labels: &mut [u32],
) -> CoreResult<u32> {
    let mut next = 0_u32;
    let mut stack = Vec::new();
    for (seed, &community) in communities.iter().enumerate() {
        if community == usize::MAX || labels[seed] != BACKGROUND_LABEL {
            continue;
        }
        labels[seed] = next;
        stack.push(seed as u32);
        while let Some(point) = stack.pop() {
            for &neighbor in graph.neighbors(point)? {
                let i = neighbor as usize;
                if communities[i] == community && labels[i] == BACKGROUND_LABEL {
                    labels[i] = next;
                    stack.push(neighbor);
                }
            }
        }
        next += 1;
    }
    Ok(next)
}

fn effective_weights(
    graph: &CsrGraph,
    node_values: Option<&[f64]>,
    similarity_sigma: f64,
) -> CoreResult<Vec<f64>> {
    let nnz = graph.indices.len();
    match node_values {
        Some(values) => {
            // Robust bandwidth: median absolute neighbour difference, if not set.
            let sigma = if similarity_sigma.is_finite() && similarity_sigma > 0.0 {
                similarity_sigma
            } else {
                let mut diffs = Vec::<f64>::with_capacity(nnz);
                for i in 0..graph.n {
                    let (start, end) = graph.row_range(i)?;
                    for e in start..end {
                        let j = graph.indices[e] as usize;
                        if j != i as usize {
                            diffs.push((values[i as usize] - values[j]).abs());
                        }
                    }
                }
                if diffs.is_empty() {
                    1.0
                } else {
                    diffs.sort_by(f64::total_cmp);
                    let med = diffs[diffs.len() / 2];
                    if med > 0.0 { med } else { 1.0 }
                }
            };
            let inv = 1.0 / (2.0 * sigma * sigma);
            let mut w = vec![0.0_f64; nnz];
            for i in 0..graph.n {
                let (start, end) = graph.row_range(i)?;
                for e in start..end {
                    let j = graph.indices[e] as usize;
                    if j == i as usize {
                        continue;
                    }
                    let d = values[i as usize] - values[j];
                    w[e] = (-d * d * inv).exp();
                }
            }
            Ok(w)
        }
        None => match &graph.weights {
            Some(gw) => Ok(gw.iter().map(|&x| x as f64).collect()),
            None => Ok(vec![1.0_f64; nnz]),
        },
    }
}

fn modularity(
    graph: &CsrGraph,
    eff_w: &[f64],
    labels: &[u32],
    m2: f64,
    gamma: f64,
) -> CoreResult<f64> {
    if m2 <= 0.0 {
        return Ok(0.0);
    }
    // Internal edge weight (ordered sum counts each undirected edge twice).
    let mut sum_in = 0.0_f64;
    let mut sigma_tot = BTreeMap::<u32, f64>::new();
    for i in 0..graph.n {
        let li = labels[i as usize];
        let (start, end) = graph.row_range(i)?;
        let mut ki = 0.0_f64;
        for e in start..end {
            let j = graph.indices[e] as usize;
            if j == i as usize {
                continue;
            }
            ki += eff_w[e];
            if li != BACKGROUND_LABEL && labels[j] == li {
                sum_in += eff_w[e];
            }
        }
        if li != BACKGROUND_LABEL {
            *sigma_tot.entry(li).or_insert(0.0) += ki;
        }
    }
    let mut q = sum_in / m2;
    for st in sigma_tot.into_values() {
        let frac = st / m2;
        q -= gamma * frac * frac;
    }
    Ok(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Build a symmetric CsrGraph from an undirected edge list.
    fn graph_from_edges(n: u32, edges: &[(u32, u32)]) -> CsrGraph {
        let mut buckets: Vec<Vec<u32>> = (0..n).map(|_| Vec::new()).collect();
        for &(a, b) in edges {
            buckets[a as usize].push(b);
            buckets[b as usize].push(a);
        }
        let mut indptr = vec![0u32];
        let mut indices = Vec::new();
        for b in buckets.iter_mut() {
            b.sort_unstable();
            b.dedup();
            indices.extend_from_slice(b);
            indptr.push(indices.len() as u32);
        }
        CsrGraph::with_structure(n, indptr, indices, false).unwrap()
    }

    #[test]
    fn two_cliques_split_into_two_communities() {
        // Two 3-cliques joined by a single bridge edge.
        let edges = [
            (0, 1),
            (0, 2),
            (1, 2), // clique A
            (3, 4),
            (3, 5),
            (4, 5), // clique B
            (2, 3), // bridge
        ];
        let g = graph_from_edges(6, &edges);
        let res = detect_domains(&g, None, DomainConfig::default()).unwrap();
        assert_eq!(res.n_communities, 2, "expected two domains");
        assert!(
            res.modularity > 0.3,
            "modularity should be high: {}",
            res.modularity
        );
        // Nodes 0,1,2 in one community; 3,4,5 in the other.
        assert_eq!(res.labels[0], res.labels[1]);
        assert_eq!(res.labels[1], res.labels[2]);
        assert_eq!(res.labels[3], res.labels[4]);
        assert_eq!(res.labels[4], res.labels[5]);
        assert_ne!(res.labels[0], res.labels[3]);
    }

    #[test]
    fn disconnected_members_of_a_community_receive_distinct_labels() {
        let graph = graph_from_edges(6, &[(0, 1), (1, 2), (2, 3), (3, 4)]);
        // Node 2 moved to another community and disconnected 0–1 from 3–4.
        let communities = [0, 0, 2, 0, 0, usize::MAX];
        let mut labels = [BACKGROUND_LABEL; 6];
        let count = label_connected_communities(&graph, &communities, &mut labels).unwrap();
        assert_eq!(count, 3);
        assert_eq!(labels, [0, 0, 1, 2, 2, BACKGROUND_LABEL]);
    }

    #[test]
    fn isolated_nodes_become_background() {
        // Node 2 has no edges.
        let g = graph_from_edges(3, &[(0, 1)]);
        let res = detect_domains(&g, None, DomainConfig::default()).unwrap();
        assert_eq!(res.labels[2], BACKGROUND_LABEL);
        assert_eq!(res.labels[0], res.labels[1]);
    }

    #[test]
    fn similarity_weighting_separates_value_groups() {
        // A 1-D chain 0-1-2-3-4-5 with a sharp value jump between 2 and 3.
        let g = graph_from_edges(6, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);
        let values = [0.0, 0.1, 0.2, 5.0, 5.1, 5.2];
        let res = detect_domains(&g, Some(&values), DomainConfig::default()).unwrap();
        // The low-value half and high-value half should land in different domains.
        assert_ne!(res.labels[0], res.labels[5]);
        assert_eq!(res.labels[0], res.labels[1]);
        assert_eq!(res.labels[4], res.labels[5]);
    }

    #[test]
    fn deterministic_repeat() {
        let g = graph_from_edges(6, &[(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)]);
        let a = detect_domains(&g, None, DomainConfig::default()).unwrap();
        let b = detect_domains(&g, None, DomainConfig::default()).unwrap();
        assert_eq!(a.labels, b.labels);
        assert_eq!(a.modularity, b.modularity);
    }
}
