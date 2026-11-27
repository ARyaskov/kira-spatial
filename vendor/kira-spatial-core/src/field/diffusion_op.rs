use crate::CoreResult;
use crate::diffusion::{DiffusionConfig, diffuse_grid};
use crate::field::Field;
use crate::index::GridIndex;
use crate::tile::TilePlan;

pub(crate) fn compute_diffusion<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    cfg: DiffusionConfig,
) -> CoreResult<Field<'a>> {
    diffuse_grid(field, grid, tile_plan, cfg)
}
