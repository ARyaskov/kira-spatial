use crate::field::Field;
use crate::field::ops::{
    SkeletonAlgorithm, SkeletonConfig, SkeletonEdge, SkeletonGraph, SkeletonNode, SkeletonResult,
    f64_to_value, resolve_threshold, threshold_mask, validate_grid_compat,
};
use crate::{CoreResult, GridIndex};
use std::collections::BTreeSet;

pub(crate) fn compute_skeletonization<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    cfg: SkeletonConfig,
) -> CoreResult<SkeletonResult<'a>> {
    validate_grid_compat(field, grid)?;

    let threshold = resolve_threshold(field, cfg.threshold, cfg.include_masked)?;
    let mut skeleton = threshold_mask(field, threshold, cfg.include_masked);

    match cfg.algorithm {
        SkeletonAlgorithm::ZhangSuen => zhang_suen_thin(&mut skeleton, grid)?,
        SkeletonAlgorithm::GuoHall => guo_hall_thin(&mut skeleton, grid)?,
    }

    let mut image = vec![f64_to_value(0.0); field.len()];
    let mut skeleton_count = 0_u64;
    let mut valid_count = 0_u64;

    for i in 0..field.len() {
        if field.domain().is_valid(i) {
            valid_count += 1;
        }
        if !cfg.include_masked && !field.domain().is_valid(i) {
            continue;
        }
        image[i] = f64_to_value(skeleton[i] as f64);
        if skeleton[i] == 1 {
            skeleton_count += 1;
        }
    }

    let graph = skeleton_to_graph(
        &skeleton,
        grid,
        cfg.include_masked,
        valid_count,
        skeleton_count,
    )?;

    Ok(SkeletonResult {
        image: Field::new(field.domain(), image)?,
        graph,
    })
}

fn zhang_suen_thin(skeleton: &mut [u8], grid: &GridIndex) -> CoreResult<()> {
    use bitvec::prelude::*;

    let n_bins = grid.n_bins() as usize;
    let mut candidates: Vec<u32> = (0..grid.n_bins())
        .filter(|&bin| skeleton[bin as usize] == 1)
        .collect();
    let mut next_dirty: BitVec<u64, Lsb0> = BitVec::repeat(false, n_bins);
    let mut to_remove = Vec::<usize>::new();

    loop {
        let mut iter_changed = false;
        next_dirty.fill(false);

        for phase in 0..2_u8 {
            to_remove.clear();
            mark_zhang_suen(skeleton, grid, phase, &candidates, &mut to_remove)?;
            if to_remove.is_empty() {
                continue;
            }
            iter_changed = true;
            for &idx in &to_remove {
                skeleton[idx] = 0;
                mark_neighbours_dirty(grid, idx, &mut next_dirty)?;
            }
        }

        if !iter_changed {
            break;
        }

        candidates.clear();
        for (i, bit) in next_dirty.iter().enumerate() {
            if *bit && skeleton[i] == 1 {
                candidates.push(i as u32);
            }
        }
        if candidates.is_empty() {
            break;
        }
    }

    Ok(())
}

fn mark_zhang_suen(
    skeleton: &[u8],
    grid: &GridIndex,
    phase: u8,
    candidates: &[u32],
    to_remove: &mut Vec<usize>,
) -> CoreResult<()> {
    for &bin_id in candidates {
        let idx = bin_id as usize;
        if skeleton[idx] == 0 {
            continue;
        }

        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        let gx = gx as i32;
        let gy = gy as i32;

        let n = neighbor_bits(skeleton, grid, gx, gy);
        let b = n.iter().map(|&v| u32::from(v)).sum::<u32>();
        if !(2..=6).contains(&b) {
            continue;
        }
        if transitions(&n) != 1 {
            continue;
        }

        let p2 = n[0];
        let p4 = n[2];
        let p6 = n[4];
        let p8 = n[6];

        let remove = if phase == 0 {
            (p2 * p4 * p6 == 0) && (p4 * p6 * p8 == 0)
        } else {
            (p2 * p4 * p8 == 0) && (p2 * p6 * p8 == 0)
        };

        if remove {
            to_remove.push(idx);
        }
    }
    Ok(())
}

fn mark_neighbours_dirty(
    grid: &GridIndex,
    idx: usize,
    dirty: &mut bitvec::vec::BitVec<u64, bitvec::order::Lsb0>,
) -> CoreResult<()> {
    let bin = idx as u32;
    let (gx, gy) = grid.grid_coord_of_bin(bin)?;
    let gx = gx as i32;
    let gy = gy as i32;
    for (dx, dy) in [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ] {
        if let Some(nb) = grid.bin_at_with_mask(gx + dx, gy + dy, true) {
            dirty.set(nb as usize, true);
        }
    }
    Ok(())
}

fn neighbor_bits(skeleton: &[u8], grid: &GridIndex, gx: i32, gy: i32) -> [u8; 8] {
    let coords = [
        (gx, gy - 1),
        (gx + 1, gy - 1),
        (gx + 1, gy),
        (gx + 1, gy + 1),
        (gx, gy + 1),
        (gx - 1, gy + 1),
        (gx - 1, gy),
        (gx - 1, gy - 1),
    ];

    let mut out = [0_u8; 8];
    for (i, (x, y)) in coords.iter().enumerate() {
        out[i] = grid
            .bin_at_with_mask(*x, *y, true)
            .and_then(|bin| skeleton.get(bin as usize).copied())
            .unwrap_or(0);
    }
    out
}

fn transitions(neigh: &[u8; 8]) -> u32 {
    let mut t = 0_u32;
    for i in 0..8 {
        if neigh[i] == 0 && neigh[(i + 1) % 8] == 1 {
            t += 1;
        }
    }
    t
}

// Guo–Hall thinning (Guo & Hall 1989).
fn guo_hall_thin(skeleton: &mut [u8], grid: &GridIndex) -> CoreResult<()> {
    use bitvec::prelude::*;

    let n_bins = grid.n_bins() as usize;
    let mut candidates: Vec<u32> = (0..grid.n_bins())
        .filter(|&bin| skeleton[bin as usize] == 1)
        .collect();
    let mut next_dirty: BitVec<u64, Lsb0> = BitVec::repeat(false, n_bins);
    let mut to_remove = Vec::<usize>::new();

    loop {
        let mut iter_changed = false;
        next_dirty.fill(false);

        for phase in 0..2_u8 {
            to_remove.clear();
            mark_guo_hall(skeleton, grid, phase, &candidates, &mut to_remove)?;
            if to_remove.is_empty() {
                continue;
            }
            iter_changed = true;
            for &idx in &to_remove {
                skeleton[idx] = 0;
                mark_neighbours_dirty(grid, idx, &mut next_dirty)?;
            }
        }

        if !iter_changed {
            break;
        }

        candidates.clear();
        for (i, bit) in next_dirty.iter().enumerate() {
            if *bit && skeleton[i] == 1 {
                candidates.push(i as u32);
            }
        }
        if candidates.is_empty() {
            break;
        }
    }
    Ok(())
}

fn mark_guo_hall(
    skeleton: &[u8],
    grid: &GridIndex,
    phase: u8,
    candidates: &[u32],
    to_remove: &mut Vec<usize>,
) -> CoreResult<()> {
    for &bin_id in candidates {
        let idx = bin_id as usize;
        if skeleton[idx] == 0 {
            continue;
        }

        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        let gx = gx as i32;
        let gy = gy as i32;
        // n[0]=N, n[1]=NE, ..., n[7]=NW.
        let n = neighbor_bits(skeleton, grid, gx, gy);

        // Yokoi 8-connectivity number C(p).
        let c = (1 - n[0] as i32) * (n[1] as i32 | n[2] as i32)
            + (1 - n[2] as i32) * (n[3] as i32 | n[4] as i32)
            + (1 - n[4] as i32) * (n[5] as i32 | n[6] as i32)
            + (1 - n[6] as i32) * (n[7] as i32 | n[0] as i32);
        if c != 1 {
            continue;
        }

        let n1 = ((n[7] | n[0]) + (n[1] | n[2]) + (n[3] | n[4]) + (n[5] | n[6])) as u32;
        let n2 = ((n[0] | n[1]) + (n[2] | n[3]) + (n[4] | n[5]) + (n[6] | n[7])) as u32;
        let nmin = n1.min(n2);
        if !(2..=3).contains(&nmin) {
            continue;
        }

        let m = if phase == 0 {
            ((n[4] | n[5] | (1 - n[7])) & n[6]) as u32
        } else {
            ((n[0] | n[1] | (1 - n[3])) & n[2]) as u32
        };
        if m != 0 {
            continue;
        }

        to_remove.push(idx);
    }
    Ok(())
}

fn skeleton_to_graph(
    skeleton: &[u8],
    grid: &GridIndex,
    include_masked: bool,
    valid_count: u64,
    skeleton_count: u64,
) -> CoreResult<SkeletonGraph> {
    let n = skeleton.len();
    let mut degree = vec![0_u8; n];

    for bin_id in 0..grid.n_bins() {
        let idx = bin_id as usize;
        if skeleton[idx] == 0 {
            continue;
        }
        if !include_masked && !grid.bin_is_valid(bin_id) {
            continue;
        }

        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        let gx = gx as i32;
        let gy = gy as i32;

        let mut d = 0_u8;
        for (nx, ny) in [(gx - 1, gy), (gx + 1, gy), (gx, gy - 1), (gx, gy + 1)] {
            if let Some(nb) = grid.bin_at_with_mask(nx, ny, include_masked)
                && skeleton[nb as usize] == 1
            {
                d += 1;
            }
        }
        degree[idx] = d;
    }

    let mut nodes = Vec::<SkeletonNode>::new();
    let mut node_idx_by_bin = vec![u32::MAX; n];
    for bin_id in 0..grid.n_bins() {
        let idx = bin_id as usize;
        if skeleton[idx] == 1 && degree[idx] != 2 {
            node_idx_by_bin[idx] = nodes.len() as u32;
            nodes.push(SkeletonNode {
                bin_id,
                degree: degree[idx],
            });
        }
    }

    if nodes.is_empty()
        && let Some(first_bin) = (0..grid.n_bins()).find(|&bin| skeleton[bin as usize] == 1)
    {
        node_idx_by_bin[first_bin as usize] = 0;
        nodes.push(SkeletonNode {
            bin_id: first_bin,
            degree: degree[first_bin as usize],
        });
    }

    let mut visited_links = BTreeSet::<(u32, u32)>::new();
    let mut edges = Vec::<SkeletonEdge>::new();
    let step = grid.spec().step as f64;

    for node in &nodes {
        let start = node.bin_id;
        let (sx, sy) = grid.grid_coord_of_bin(start)?;
        let sx = sx as i32;
        let sy = sy as i32;

        for (nx, ny) in [(sx - 1, sy), (sx + 1, sy), (sx, sy - 1), (sx, sy + 1)] {
            let Some(mut curr) = grid.bin_at_with_mask(nx, ny, include_masked) else {
                continue;
            };
            if skeleton[curr as usize] == 0 {
                continue;
            }

            let mut prev = start;
            let mut path_len = step;
            let key = ord_pair(prev, curr);
            if visited_links.contains(&key) {
                continue;
            }
            visited_links.insert(key);

            loop {
                let cidx = curr as usize;
                if node_idx_by_bin[cidx] != u32::MAX {
                    edges.push(SkeletonEdge {
                        from: start,
                        to: curr,
                        length: path_len,
                    });
                    break;
                }

                let (cx, cy) = grid.grid_coord_of_bin(curr)?;
                let cx = cx as i32;
                let cy = cy as i32;

                let mut next = u32::MAX;
                for (tx, ty) in [(cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)] {
                    if let Some(nb) = grid.bin_at_with_mask(tx, ty, include_masked)
                        && nb != prev
                        && skeleton[nb as usize] == 1
                    {
                        next = nb;
                        break;
                    }
                }

                if next == u32::MAX {
                    edges.push(SkeletonEdge {
                        from: start,
                        to: curr,
                        length: path_len,
                    });
                    break;
                }

                let key2 = ord_pair(curr, next);
                if visited_links.contains(&key2) {
                    break;
                }
                visited_links.insert(key2);

                prev = curr;
                curr = next;
                path_len += step;
            }
        }
    }

    edges.sort_by(|a, b| {
        a.from
            .cmp(&b.from)
            .then_with(|| a.to.cmp(&b.to))
            .then_with(|| a.length.total_cmp(&b.length))
    });

    let mut total_branch_length = 0.0_f64;
    for e in &edges {
        total_branch_length += e.length;
    }

    Ok(SkeletonGraph {
        branch_count: edges.len() as u32,
        total_branch_length,
        network_density: if valid_count == 0 {
            0.0
        } else {
            skeleton_count as f64 / valid_count as f64
        },
        nodes,
        edges,
    })
}

fn ord_pair(a: u32, b: u32) -> (u32, u32) {
    if a <= b { (a, b) } else { (b, a) }
}
