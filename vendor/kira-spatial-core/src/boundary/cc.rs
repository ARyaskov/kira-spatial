use crate::{CoreError, CoreResult, GridIndex};

pub fn label_components(
    grid: &GridIndex,
    boundary_mask: &[u8],
    connectivity_8: bool,
) -> CoreResult<(Vec<u32>, u32)> {
    let n = grid.n_bins() as usize;
    if boundary_mask.len() != n {
        return Err(CoreError::LengthMismatch {
            what: "boundary_mask/grid.n_bins",
            expected: n,
            got: boundary_mask.len(),
        });
    }

    let mut labels = vec![0_u32; n];
    let mut next_label = 1_u32;
    let mut queue = Vec::<u32>::new();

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
    let offsets = if connectivity_8 {
        &OFFSETS_8[..]
    } else {
        &OFFSETS_4[..]
    };

    for i in 0..n {
        if boundary_mask[i] == 0 || labels[i] != 0 {
            continue;
        }

        labels[i] = next_label;
        queue.clear();
        queue.push(i as u32);
        let mut q_head = 0_usize;

        while q_head < queue.len() {
            let cur = queue[q_head];
            q_head += 1;
            let (gx, gy) = grid.grid_coord_of_bin(cur)?;
            let gx = gx as i32;
            let gy = gy as i32;

            for (dx, dy) in offsets {
                if let Some(nbr) = grid.bin_at_with_mask(gx + dx, gy + dy, true) {
                    let ni = nbr as usize;
                    if boundary_mask[ni] == 1 && labels[ni] == 0 {
                        labels[ni] = next_label;
                        queue.push(nbr);
                    }
                }
            }
        }

        next_label = next_label.saturating_add(1);
    }

    Ok((labels, next_label.saturating_sub(1)))
}
