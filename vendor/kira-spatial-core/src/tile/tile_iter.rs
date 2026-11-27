use crate::index::GridIndex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tile {
    pub gx0: u32,
    pub gy0: u32,
    pub gx1: u32,
    pub gy1: u32,
}

#[derive(Debug, Clone)]
pub struct TileIter<'a> {
    inner: TileIterInner<'a>,
}

#[derive(Debug, Clone)]
enum TileIterInner<'a> {
    RowMajor {
        grid: &'a GridIndex,
        tile_w: u32,
        tile_h: u32,
        cur_gx0: u32,
        cur_gy0: u32,
    },
    Hilbert(std::vec::IntoIter<Tile>),
}

impl<'a> TileIter<'a> {
    pub(crate) fn row_major(grid: &'a GridIndex, tile_w: u32, tile_h: u32) -> Self {
        Self {
            inner: TileIterInner::RowMajor {
                grid,
                tile_w,
                tile_h,
                cur_gx0: 0,
                cur_gy0: 0,
            },
        }
    }

    pub(crate) fn hilbert(grid: &GridIndex, tile_w: u32, tile_h: u32) -> Self {
        let tiles = build_hilbert_tiles(grid, tile_w, tile_h);
        Self {
            inner: TileIterInner::Hilbert(tiles.into_iter()),
        }
    }
}

impl<'a> Iterator for TileIter<'a> {
    type Item = Tile;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            TileIterInner::RowMajor {
                grid,
                tile_w,
                tile_h,
                cur_gx0,
                cur_gy0,
            } => {
                let spec = grid.spec();
                if *cur_gy0 >= spec.height {
                    return None;
                }

                let gx0 = *cur_gx0;
                let gy0 = *cur_gy0;
                let gx1 = gx0.saturating_add(*tile_w).min(spec.width);
                let gy1 = gy0.saturating_add(*tile_h).min(spec.height);

                *cur_gx0 = cur_gx0.saturating_add(*tile_w);
                if *cur_gx0 >= spec.width {
                    *cur_gx0 = 0;
                    *cur_gy0 = cur_gy0.saturating_add(*tile_h);
                }

                Some(Tile { gx0, gy0, gx1, gy1 })
            }
            TileIterInner::Hilbert(inner) => inner.next(),
        }
    }
}

fn build_hilbert_tiles(grid: &GridIndex, tile_w: u32, tile_h: u32) -> Vec<Tile> {
    let spec = grid.spec();
    if spec.width == 0 || spec.height == 0 {
        return Vec::new();
    }
    let n_tiles_x = ceil_div_u32(spec.width, tile_w);
    let n_tiles_y = ceil_div_u32(spec.height, tile_h);
    let max_side = n_tiles_x.max(n_tiles_y).max(1);
    let n = next_power_of_two_u32(max_side);

    let mut tiles: Vec<(u64, Tile)> =
        Vec::with_capacity((n_tiles_x as usize) * (n_tiles_y as usize));
    for tile_y in 0..n_tiles_y {
        for tile_x in 0..n_tiles_x {
            let d = xy_to_hilbert_d(n, tile_x, tile_y);
            let gx0 = tile_x.saturating_mul(tile_w);
            let gy0 = tile_y.saturating_mul(tile_h);
            let gx1 = gx0.saturating_add(tile_w).min(spec.width);
            let gy1 = gy0.saturating_add(tile_h).min(spec.height);
            tiles.push((d, Tile { gx0, gy0, gx1, gy1 }));
        }
    }
    // Tie-break on coords for determinism.
    tiles.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.gy0.cmp(&b.1.gy0))
            .then_with(|| a.1.gx0.cmp(&b.1.gx0))
    });

    tiles.into_iter().map(|(_, t)| t).collect()
}

fn ceil_div_u32(a: u32, b: u32) -> u32 {
    if b == 0 {
        return 0;
    }
    a.saturating_add(b - 1) / b
}

fn next_power_of_two_u32(v: u32) -> u32 {
    if v <= 1 {
        return 1;
    }
    1u32 << (32 - (v - 1).leading_zeros())
}

fn xy_to_hilbert_d(n: u32, mut x: u32, mut y: u32) -> u64 {
    let mut d: u64 = 0;
    let mut s = n / 2;
    while s > 0 {
        let rx = ((x & s) > 0) as u32;
        let ry = ((y & s) > 0) as u32;
        d += (s as u64) * (s as u64) * ((3 * rx) ^ ry) as u64;
        if ry == 0 {
            if rx == 1 {
                x = s.wrapping_sub(1).wrapping_sub(x);
                y = s.wrapping_sub(1).wrapping_sub(y);
            }
            std::mem::swap(&mut x, &mut y);
        }
        s /= 2;
    }
    d
}
