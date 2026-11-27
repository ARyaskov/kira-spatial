use crate::domain::{GridSpec, SpatialDomain};
use crate::index::WindowIter;
use crate::tile::Tile;
use crate::{CoreError, CoreResult};
use bitvec::prelude::*;

const EMPTY_BIN: u32 = u32::MAX;
const EMPTY_CELL: u32 = u32::MAX;

#[derive(Debug, Clone)]
pub struct GridIndex {
    spec: GridSpec,
    cell_to_bin: Vec<u32>,
    bin_to_cell: Vec<u32>,
    bin_valid: BitVec<u64, Lsb0>,
}

impl GridIndex {
    pub fn build(domain: &SpatialDomain) -> CoreResult<Self> {
        let spec = domain.grid().ok_or(CoreError::Unsupported {
            what: "GridIndex requires SpatialDomain::grid",
        })?;

        let domain_len = domain.len();
        if domain_len > u32::MAX as usize {
            return Err(CoreError::InvalidValue {
                what: "domain length exceeds u32::MAX",
            });
        }

        let grid_cells = (spec.width as usize)
            .checked_mul(spec.height as usize)
            .ok_or(CoreError::InvalidValue {
                what: "grid cell count overflow",
            })?;
        if grid_cells > u32::MAX as usize {
            return Err(CoreError::InvalidValue {
                what: "grid cell count exceeds u32::MAX",
            });
        }

        let mut cell_to_bin = vec![EMPTY_BIN; grid_cells];
        let mut bin_to_cell = vec![EMPTY_CELL; domain_len];
        let mut bin_valid: BitVec<u64, Lsb0> = BitVec::repeat(true, domain_len);

        let width_i32 = spec.width as i32;
        let height_i32 = spec.height as i32;

        for i in 0..domain_len {
            let (x_q, y_q) = domain.coord_q(i)?;
            let dx = x_q - spec.origin_x;
            let dy = y_q - spec.origin_y;

            if dx % spec.step != 0 || dy % spec.step != 0 {
                return Err(CoreError::InvalidValue {
                    what: "domain coordinate is not divisible by grid step",
                });
            }

            let gx = dx / spec.step;
            let gy = dy / spec.step;
            if gx < 0 || gy < 0 || gx >= width_i32 || gy >= height_i32 {
                return Err(CoreError::InvalidValue {
                    what: "domain coordinate maps outside grid bounds",
                });
            }

            let gx_u = gx as u32;
            let gy_u = gy as u32;
            let cell_u32 = gy_u
                .checked_mul(spec.width)
                .and_then(|v| v.checked_add(gx_u))
                .ok_or(CoreError::InvalidValue {
                    what: "cell linearization overflow",
                })?;
            let cell = cell_u32 as usize;

            if cell_to_bin[cell] != EMPTY_BIN {
                return Err(CoreError::InvalidValue {
                    what: "multiple bins map to the same grid cell",
                });
            }

            let bin_id = i as u32;
            cell_to_bin[cell] = bin_id;
            bin_to_cell[i] = cell_u32;
            bin_valid.set(i, domain.is_valid(i));
        }

        Ok(Self {
            spec,
            cell_to_bin,
            bin_to_cell,
            bin_valid,
        })
    }

    pub(crate) fn validate_domain(&self, domain: &SpatialDomain) -> CoreResult<()> {
        if domain.grid() != Some(self.spec) || self.bin_to_cell.len() != domain.len() {
            return Err(CoreError::InvalidValue {
                what: "field geometry does not match the grid index",
            });
        }
        let (ox, oy, step) = (
            i64::from(self.spec.origin_x),
            i64::from(self.spec.origin_y),
            i64::from(self.spec.step),
        );
        for i in 0..domain.len() {
            let (gx, gy) = self.grid_coord_of_bin(i as u32)?;
            let (x, y) = domain.coord_q(i)?;
            if i64::from(x) != ox + i64::from(gx) * step
                || i64::from(y) != oy + i64::from(gy) * step
                || domain.is_valid(i) != self.bin_is_valid(i as u32)
            {
                return Err(CoreError::InvalidValue {
                    what: "field coordinates or validity mask do not match the grid index",
                });
            }
        }
        Ok(())
    }

    pub fn spec(&self) -> GridSpec {
        self.spec
    }

    pub fn n_bins(&self) -> u32 {
        self.bin_to_cell.len() as u32
    }

    #[inline]
    pub fn cell_index(&self, gx: u32, gy: u32) -> Option<u32> {
        if gx >= self.spec.width || gy >= self.spec.height {
            return None;
        }
        gy.checked_mul(self.spec.width)?.checked_add(gx)
    }

    #[inline]
    pub fn bin_at(&self, gx: u32, gy: u32) -> Option<u32> {
        self.bin_at_with_mask(gx as i32, gy as i32, false)
    }

    pub fn grid_coord_of_bin(&self, bin_id: u32) -> CoreResult<(u32, u32)> {
        let cell = *self
            .bin_to_cell
            .get(bin_id as usize)
            .ok_or(CoreError::OutOfBounds {
                what: "grid_coord_of_bin",
                idx: bin_id as usize,
                len: self.bin_to_cell.len(),
            })?;

        if cell == EMPTY_CELL {
            return Err(CoreError::InvalidValue {
                what: "bin has no mapped grid cell",
            });
        }

        let gx = cell % self.spec.width;
        let gy = cell / self.spec.width;
        Ok((gx, gy))
    }

    pub fn iter_tile_bins<'a>(&'a self, tile: Tile, include_masked: bool) -> WindowIter<'a> {
        self.iter_rect_gxgy(
            tile.gx0 as i32,
            tile.gy0 as i32,
            tile.gx1 as i32,
            tile.gy1 as i32,
            include_masked,
        )
    }

    #[inline]
    pub fn bin_is_valid(&self, bin_id: u32) -> bool {
        self.bin_valid.get(bin_id as usize).is_some_and(|b| *b)
    }

    #[inline]
    pub(crate) fn bin_at_with_mask(&self, gx: i32, gy: i32, include_masked: bool) -> Option<u32> {
        if gx < 0 || gy < 0 || gx >= self.spec.width as i32 || gy >= self.spec.height as i32 {
            return None;
        }

        let cell = self.cell_index(gx as u32, gy as u32)? as usize;
        let bin_id = self.cell_to_bin[cell];
        if bin_id == EMPTY_BIN {
            return None;
        }
        if !include_masked && !self.bin_is_valid(bin_id) {
            return None;
        }
        Some(bin_id)
    }
}
