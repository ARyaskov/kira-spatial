//! Marker-controlled watershed segmentation (Meyer).

use crate::field::Field;
use crate::field::ops::validate_grid_compat;
use crate::{CoreError, CoreResult, GridIndex};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub const WATERSHED: u32 = 0;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct WatershedConfig {
    pub connectivity_8: bool,
    pub include_masked: bool,
}

impl Default for WatershedConfig {
    fn default() -> Self {
        Self {
            connectivity_8: true,
            include_masked: false,
        }
    }
}

impl WatershedConfig {
    pub fn with_connectivity_8(mut self, c: bool) -> Self {
        self.connectivity_8 = c;
        self
    }
    pub fn with_include_masked(mut self, im: bool) -> Self {
        self.include_masked = im;
        self
    }
}

#[derive(Debug)]
pub struct WatershedResult {
    pub labels: Vec<u32>,
    pub basin_count: u32,
}

pub fn compute_watershed(
    field: &Field<'_>,
    grid: &GridIndex,
    markers: &[u32],
    cfg: WatershedConfig,
) -> CoreResult<WatershedResult> {
    validate_grid_compat(field, grid)?;
    if markers.len() != field.len() {
        return Err(CoreError::LengthMismatch {
            what: "watershed.markers",
            expected: field.len(),
            got: markers.len(),
        });
    }

    let n = field.len();
    let mut labels = markers.to_vec();
    let mut max_label = 0_u32;
    for &m in markers {
        if m > max_label {
            max_label = m;
        }
    }

    // Min-heap via Reverse; tie-break on bin id for determinism.
    let mut heap: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::new();

    let offsets_4: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
    let offsets_8: [(i32, i32); 8] = [
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
    ];
    let offsets: &[(i32, i32)] = if cfg.connectivity_8 {
        &offsets_8
    } else {
        &offsets_4
    };

    let mut enqueued = vec![false; n];
    for bin_id in 0..grid.n_bins() {
        let idx = bin_id as usize;
        if labels[idx] == 0 {
            continue;
        }
        if !cfg.include_masked && !field.domain().is_valid(idx) {
            continue;
        }
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        let gx = gx as i32;
        let gy = gy as i32;
        for (dx, dy) in offsets {
            if let Some(nbr) = grid.bin_at_with_mask(gx + dx, gy + dy, cfg.include_masked) {
                let nidx = nbr as usize;
                if labels[nidx] == 0 && !enqueued[nidx] {
                    let key = sortable_bits(field.values()[nidx] as f32);
                    heap.push(Reverse((key, nbr)));
                    enqueued[nidx] = true;
                }
            }
        }
    }

    while let Some(Reverse((_, bin_id))) = heap.pop() {
        let idx = bin_id as usize;
        if labels[idx] != 0 {
            continue;
        }
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        let gx = gx as i32;
        let gy = gy as i32;

        let mut chosen: u32 = 0;
        let mut conflict = false;
        for (dx, dy) in offsets {
            if let Some(nbr) = grid.bin_at_with_mask(gx + dx, gy + dy, cfg.include_masked) {
                let nl = labels[nbr as usize];
                if nl == 0 {
                    continue;
                }
                if chosen == 0 {
                    chosen = nl;
                } else if chosen != nl {
                    conflict = true;
                    break;
                }
            }
        }
        labels[idx] = if conflict { WATERSHED } else { chosen };

        for (dx, dy) in offsets {
            if let Some(nbr) = grid.bin_at_with_mask(gx + dx, gy + dy, cfg.include_masked) {
                let nidx = nbr as usize;
                if labels[nidx] == 0 && !enqueued[nidx] {
                    let key = sortable_bits(field.values()[nidx] as f32);
                    heap.push(Reverse((key, nbr)));
                    enqueued[nidx] = true;
                }
            }
        }
    }

    Ok(WatershedResult {
        labels,
        basin_count: max_label,
    })
}

// Re-bias f32 so bitwise compare agrees with float order (finite inputs only).
#[inline]
fn sortable_bits(v: f32) -> u64 {
    let bits = v.to_bits() as u64;
    if v.is_sign_negative() {
        !bits & 0xFFFF_FFFF
    } else {
        bits | 0x8000_0000
    }
}
