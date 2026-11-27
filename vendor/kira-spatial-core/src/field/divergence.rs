use crate::CoreResult;
use crate::field::Field;
use crate::field::ops::{
    EdgeMode, LaplacianConfig, LaplacianStencil, OpsConfig, ensure_same_domain_len, f64_to_value,
    fallback_value, neighbor_from_values, validate_grid_compat, value_to_f64,
};
use crate::index::GridIndex;
use crate::tile::TilePlan;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// `div(∇f) ≡ ∇²f` — this is the Laplacian by definition and delegates to it.
/// See [`crate::Field::divergence_of_gradient`] for the caveat: it is identical
/// to `laplacian` and is not a distinct analysis. A non-degenerate divergence
/// requires an independent vector field ([`compute_divergence_from_vector`]).
pub(crate) fn compute_divergence_of_gradient<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    edge_mode: EdgeMode,
    ops_cfg: OpsConfig,
) -> CoreResult<Field<'a>> {
    crate::field::laplacian::compute_laplacian(
        field,
        grid,
        tile_plan,
        LaplacianConfig {
            stencil: LaplacianStencil::Stencil5,
            edge_mode,
        },
        ops_cfg,
    )
}

pub(crate) fn compute_divergence_from_vector<'a>(
    x_comp: &Field<'a>,
    y_comp: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    edge_mode: EdgeMode,
    ops_cfg: OpsConfig,
) -> CoreResult<Field<'a>> {
    let mut ws = crate::Workspace::new();
    compute_divergence_from_vector_with_workspace(
        x_comp, y_comp, grid, tile_plan, edge_mode, ops_cfg, &mut ws,
    )
}

pub(crate) fn compute_divergence_from_vector_with_workspace<'a>(
    x_comp: &Field<'a>,
    y_comp: &Field<'a>,
    grid: &GridIndex,
    tile_plan: &TilePlan,
    edge_mode: EdgeMode,
    ops_cfg: OpsConfig,
    ws: &mut crate::Workspace,
) -> CoreResult<Field<'a>> {
    ensure_same_domain_len(x_comp, y_comp, "vector field component length")?;
    validate_grid_compat(x_comp, grid)?;
    validate_grid_compat(y_comp, grid)?;
    let _ = tile_plan.iter_tiles(grid)?;

    let n = x_comp.len();
    let mut vx = ws.rent_f64(n);
    let mut vy = ws.rent_f64(n);
    for i in 0..n {
        vx[i] = value_to_f64(x_comp.values()[i]);
        vy[i] = value_to_f64(y_comp.values()[i]);
    }

    let mut out = vec![f64_to_value(0.0); n];
    let include_masked = ops_cfg.include_masked;

    #[cfg(feature = "parallel")]
    {
        out.par_iter_mut()
            .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
            .enumerate()
            .try_for_each(|(idx, slot)| -> CoreResult<()> {
                *slot = divergence_at(x_comp, grid, idx, &vx, &vy, edge_mode, include_masked)?;
                Ok(())
            })?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (idx, slot) in out.iter_mut().enumerate() {
            *slot = divergence_at(x_comp, grid, idx, &vx, &vy, edge_mode, include_masked)?;
        }
    }

    ws.return_f64(vx);
    ws.return_f64(vy);
    Field::new_unchecked(x_comp.domain(), out)
}

#[inline]
fn divergence_at(
    domain_field: &Field<'_>,
    grid: &GridIndex,
    idx: usize,
    vx: &[f64],
    vy: &[f64],
    edge_mode: EdgeMode,
    include_masked: bool,
) -> CoreResult<crate::field::FieldValue> {
    if !include_masked && !domain_field.domain().is_valid(idx) {
        return Ok(f64_to_value(0.0));
    }
    let bin_id = idx as u32;
    let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
    let gx = gx as i32;
    let gy = gy as i32;
    let cx = vx[idx];
    let cy = vy[idx];

    let vx_l = neighbor_from_values(vx, grid, gx - 1, gy, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cx));
    let vx_r = neighbor_from_values(vx, grid, gx + 1, gy, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cx));
    let vy_u = neighbor_from_values(vy, grid, gx, gy - 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cy));
    let vy_d = neighbor_from_values(vy, grid, gx, gy + 1, include_masked)
        .unwrap_or_else(|| fallback_value(edge_mode, cy));

    let dvx_dx = 0.5 * (vx_r - vx_l);
    let dvy_dy = 0.5 * (vy_d - vy_u);
    Ok(f64_to_value(dvx_dx + dvy_dy))
}
