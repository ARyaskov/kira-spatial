use crate::domain::SpatialDomain;
use crate::geometry::dist2_i32;
use crate::graph::csr::CsrGraph;
use crate::graph::weights::{WeightConfig, write_row_weights};
use crate::index::GridIndex;
use crate::{CoreError, CoreResult, Point2i};
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum GridAdjacency {
    Four,
    Eight,
    /// Classic Visium array coordinates with alternating column parity.
    VisiumHex,
}

/// Six adjacent spots in Space Ranger's staggered array row/column indices.
pub(crate) const VISIUM_HEX_OFFSETS: [(i32, i32); 6] =
    [(2, 0), (-2, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)];

pub fn build_grid_adjacency(
    grid: &GridIndex,
    domain: &SpatialDomain,
    adj: GridAdjacency,
    include_masked: bool,
    enforce_symmetry: bool,
    weights: Option<WeightConfig>,
) -> CoreResult<CsrGraph> {
    let n = checked_n(domain)?;
    let mut scratch = Vec::with_capacity(8);

    let graph = build_unweighted_csr(n, |bin_id, out| {
        collect_grid_adj_row(grid, domain, adj, bin_id, include_masked, &mut scratch, out)
    })?;

    // Grid adjacency is symmetric by construction.
    finalize_graph(graph, domain, enforce_symmetry, true, weights)
}

pub fn build_radius_graph_grid(
    grid: &GridIndex,
    domain: &SpatialDomain,
    r_cells: u32,
    include_center: bool,
    include_masked: bool,
    enforce_symmetry: bool,
    weights: Option<WeightConfig>,
    euclidean: bool,
) -> CoreResult<CsrGraph> {
    let n = checked_n(domain)?;
    let mut scratch = Vec::with_capacity(window_capacity(r_cells));

    let graph = build_unweighted_csr(n, |bin_id, out| {
        collect_radius_row(
            grid,
            domain,
            bin_id,
            r_cells,
            include_center,
            include_masked,
            euclidean,
            &mut scratch,
            out,
        )
    })?;

    finalize_graph(graph, domain, enforce_symmetry, true, weights)
}

pub fn build_knn_graph_grid(
    grid: &GridIndex,
    domain: &SpatialDomain,
    k: u32,
    search_r_cells: u32,
    include_masked: bool,
    enforce_symmetry: bool,
    weights: Option<WeightConfig>,
) -> CoreResult<CsrGraph> {
    let n = checked_n(domain)?;
    let _ = window_capacity(search_r_cells); // touch helper to keep it in scope
    let mut heap: BinaryHeap<(i64, u32)> = BinaryHeap::with_capacity(k as usize + 1);
    let mut chosen = Vec::with_capacity(k as usize);

    let graph = build_unweighted_csr(n, |bin_id, out| {
        collect_knn_row(
            grid,
            domain,
            bin_id,
            k,
            search_r_cells,
            include_masked,
            &mut heap,
            &mut chosen,
            out,
        )
    })?;

    // k-NN is asymmetric in general — symmetrization runs if requested.
    finalize_graph(graph, domain, enforce_symmetry, false, weights)
}

pub fn attach_weights(
    graph: &CsrGraph,
    domain: &SpatialDomain,
    cfg: WeightConfig,
) -> CoreResult<CsrGraph> {
    if graph.n as usize != domain.len() {
        return Err(CoreError::LengthMismatch {
            what: "graph/domain bin count",
            expected: domain.len(),
            got: graph.n as usize,
        });
    }

    let mut weights = vec![0.0_f32; graph.indices.len()];
    for i in 0..graph.n {
        let (start, end) = graph.row_range(i)?;
        write_row_weights(
            domain,
            i,
            &graph.indices[start..end],
            cfg,
            &mut weights[start..end],
        )?;
    }

    let weighted = CsrGraph {
        n: graph.n,
        indptr: graph.indptr.clone(),
        indices: graph.indices.clone(),
        weights: Some(weights),
        directed: graph.directed,
    };
    weighted.validate()?;
    Ok(weighted)
}

pub fn attach_weights_owned(
    mut graph: CsrGraph,
    domain: &SpatialDomain,
    cfg: WeightConfig,
) -> CoreResult<CsrGraph> {
    if graph.n as usize != domain.len() {
        return Err(CoreError::LengthMismatch {
            what: "graph/domain bin count",
            expected: domain.len(),
            got: graph.n as usize,
        });
    }

    let mut weights = vec![0.0_f32; graph.indices.len()];
    for i in 0..graph.n {
        let (start, end) = graph.row_range(i)?;
        write_row_weights(
            domain,
            i,
            &graph.indices[start..end],
            cfg,
            &mut weights[start..end],
        )?;
    }

    graph.weights = Some(weights);
    graph.validate()?;
    Ok(graph)
}

pub fn make_symmetric_union(graph: &CsrGraph) -> CoreResult<CsrGraph> {
    let n = graph.n as usize;
    let mut row_buckets: Vec<Vec<u32>> = (0..n).map(|_| Vec::new()).collect();

    for i in 0..graph.n {
        for &j in graph.neighbors(i)? {
            row_buckets[i as usize].push(j);
            if j != i {
                row_buckets[j as usize].push(i);
            }
        }
    }

    let mut degrees = vec![0_u32; n];
    for (i, bucket) in row_buckets.iter_mut().enumerate() {
        bucket.sort_unstable();
        bucket.dedup();
        degrees[i] = bucket.len() as u32;
    }

    let indptr = prefix_sum(&degrees)?;
    let mut indices = Vec::with_capacity(indptr[n] as usize);
    for bucket in row_buckets {
        indices.extend_from_slice(&bucket);
    }

    let symmetric = CsrGraph {
        n: graph.n,
        indptr,
        indices,
        weights: None,
        directed: false,
    };
    symmetric.validate()?;
    Ok(symmetric)
}

fn finalize_graph(
    graph: CsrGraph,
    domain: &SpatialDomain,
    enforce_symmetry: bool,
    known_symmetric: bool,
    weights: Option<WeightConfig>,
) -> CoreResult<CsrGraph> {
    let base = if enforce_symmetry && known_symmetric {
        CsrGraph {
            directed: false,
            ..graph
        }
    } else if enforce_symmetry {
        make_symmetric_union(&graph)?
    } else {
        graph
    };

    if let Some(cfg) = weights {
        attach_weights(&base, domain, cfg)
    } else {
        Ok(base)
    }
}

fn build_unweighted_csr<F>(n: u32, mut collect_row: F) -> CoreResult<CsrGraph>
where
    F: FnMut(u32, &mut Vec<u32>) -> CoreResult<()>,
{
    let mut row = Vec::<u32>::new();
    let mut indices = Vec::<u32>::new();
    let mut indptr = Vec::<u32>::with_capacity(n as usize + 1);
    indptr.push(0);

    let mut acc: u64 = 0;
    for i in 0..n {
        collect_row(i, &mut row)?;
        acc += row.len() as u64;
        if acc > u32::MAX as u64 {
            return Err(CoreError::InvalidValue {
                what: "csr edge count exceeds u32::MAX",
            });
        }
        indices.extend_from_slice(&row);
        indptr.push(acc as u32);
    }

    let graph = CsrGraph {
        n,
        indptr,
        indices,
        weights: None,
        directed: true,
    };
    graph.validate()?;
    Ok(graph)
}

fn prefix_sum(degrees: &[u32]) -> CoreResult<Vec<u32>> {
    let total: u64 = degrees.iter().map(|&d| d as u64).sum();
    if total > u32::MAX as u64 {
        return Err(CoreError::InvalidValue {
            what: "csr edge count exceeds u32::MAX",
        });
    }

    let mut indptr = Vec::with_capacity(degrees.len() + 1);
    indptr.push(0_u32);
    let mut acc: u32 = 0;
    for &d in degrees {
        acc += d;
        indptr.push(acc);
    }
    Ok(indptr)
}

fn collect_grid_adj_row(
    grid: &GridIndex,
    domain: &SpatialDomain,
    adj: GridAdjacency,
    bin_id: u32,
    include_masked: bool,
    scratch: &mut Vec<u32>,
    out: &mut Vec<u32>,
) -> CoreResult<()> {
    scratch.clear();

    if !include_masked && !domain.is_valid(bin_id as usize) {
        out.clear();
        return Ok(());
    }

    let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
    let gx = gx as i32;
    let gy = gy as i32;

    const OFFSETS_4: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
    const OFFSETS_8: [(i32, i32); 8] = [
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
    ];

    let offsets: &[(i32, i32)] = match adj {
        GridAdjacency::Four => &OFFSETS_4,
        GridAdjacency::Eight => &OFFSETS_8,
        GridAdjacency::VisiumHex => &VISIUM_HEX_OFFSETS,
    };

    for (dx, dy) in offsets {
        if let Some(nbr) = grid.bin_at_with_mask(gx + dx, gy + dy, include_masked) {
            scratch.push(nbr);
        }
    }

    scratch.sort_unstable();
    scratch.dedup();
    out.clear();
    out.extend_from_slice(scratch);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_radius_row(
    grid: &GridIndex,
    domain: &SpatialDomain,
    bin_id: u32,
    r_cells: u32,
    include_center: bool,
    include_masked: bool,
    euclidean: bool,
    scratch: &mut Vec<u32>,
    out: &mut Vec<u32>,
) -> CoreResult<()> {
    scratch.clear();

    if !include_masked && !domain.is_valid(bin_id as usize) {
        out.clear();
        return Ok(());
    }

    let (cgx, cgy) = grid.grid_coord_of_bin(bin_id)?;
    let cgx = cgx as i32;
    let cgy = cgy as i32;
    let r2 = i64::from(r_cells) * i64::from(r_cells);

    for cand in grid.iter_radius(bin_id, r_cells, true) {
        if !include_center && cand == bin_id {
            continue;
        }
        if !include_masked && !domain.is_valid(cand as usize) {
            continue;
        }

        if euclidean {
            let (ngx, ngy) = grid.grid_coord_of_bin(cand)?;
            let dx = ngx as i32 - cgx;
            let dy = ngy as i32 - cgy;
            let d2 = i64::from(dx) * i64::from(dx) + i64::from(dy) * i64::from(dy);
            if d2 > r2 {
                continue;
            }
        }
        scratch.push(cand);
    }

    scratch.sort_unstable();
    scratch.dedup();
    out.clear();
    out.extend_from_slice(scratch);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_knn_row(
    grid: &GridIndex,
    domain: &SpatialDomain,
    bin_id: u32,
    k: u32,
    search_r_cells: u32,
    include_masked: bool,
    heap: &mut BinaryHeap<(i64, u32)>,
    chosen: &mut Vec<u32>,
    out: &mut Vec<u32>,
) -> CoreResult<()> {
    heap.clear();
    chosen.clear();

    if k == 0 {
        out.clear();
        return Ok(());
    }

    if !include_masked && !domain.is_valid(bin_id as usize) {
        out.clear();
        return Ok(());
    }

    let (cx, cy) = domain.coord_q(bin_id as usize)?;
    let center = Point2i { x: cx, y: cy };
    let k_usize = k as usize;

    // Max-heap of size ≤ k: O(M log k) vs. O(M log M) for a full sort.
    for cand in grid.iter_radius(bin_id, search_r_cells, true) {
        if cand == bin_id {
            continue;
        }
        if !include_masked && !domain.is_valid(cand as usize) {
            continue;
        }

        let (nx, ny) = domain.coord_q(cand as usize)?;
        let nbr = Point2i { x: nx, y: ny };
        let d2 = dist2_i32(center, nbr);
        let key = (d2, cand);

        if heap.len() < k_usize {
            heap.push(key);
        } else if let Some(&top) = heap.peek()
            && key < top
        {
            heap.pop();
            heap.push(key);
        }
    }

    for &(_, bin) in heap.iter() {
        chosen.push(bin);
    }
    chosen.sort_unstable();
    chosen.dedup();
    out.clear();
    out.extend_from_slice(chosen);
    Ok(())
}

fn window_capacity(r_cells: u32) -> usize {
    let side = r_cells as usize * 2 + 1;
    side.saturating_mul(side)
}

fn checked_n(domain: &SpatialDomain) -> CoreResult<u32> {
    if domain.len() > u32::MAX as usize {
        return Err(CoreError::InvalidValue {
            what: "domain length exceeds u32::MAX",
        });
    }
    Ok(domain.len() as u32)
}
