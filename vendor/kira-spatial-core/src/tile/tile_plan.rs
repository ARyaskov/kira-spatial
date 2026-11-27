use crate::index::GridIndex;
use crate::tile::TileIter;
use crate::{CoreError, CoreResult};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum TileOrder {
    #[default]
    RowMajor,
    Hilbert,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TilePlan {
    pub tile_w: u32,
    pub tile_h: u32,
    pub order: TileOrder,
}

impl TilePlan {
    pub fn new(tile_w: u32, tile_h: u32, order: TileOrder) -> CoreResult<Self> {
        if tile_w == 0 || tile_h == 0 {
            return Err(CoreError::InvalidValue {
                what: "tile dimensions must be > 0",
            });
        }
        Ok(Self {
            tile_w,
            tile_h,
            order,
        })
    }

    pub fn iter_tiles<'a>(&self, grid: &'a GridIndex) -> CoreResult<TileIter<'a>> {
        match self.order {
            TileOrder::RowMajor => Ok(TileIter::row_major(grid, self.tile_w, self.tile_h)),
            TileOrder::Hilbert => Ok(TileIter::hilbert(grid, self.tile_w, self.tile_h)),
        }
    }
}
