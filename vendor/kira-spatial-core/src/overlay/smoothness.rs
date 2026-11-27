use crate::field::{Field, LaplacianConfig, LaplacianStencil, OpsConfig};
use crate::{CoreResult, GridIndex, TilePlan};

pub fn spatial_smoothness_index(
    field: &Field,
    grid: &GridIndex,
    tile_plan: &TilePlan,
) -> CoreResult<f64> {
    let lap = field.laplacian(
        grid,
        tile_plan,
        LaplacianConfig {
            stencil: LaplacianStencil::Stencil5,
            edge_mode: crate::EdgeMode::OneSided,
        },
        OpsConfig {
            include_masked: false,
        },
    )?;

    let var_f = variance(field);
    if var_f <= crate::numeric::DIV_EPSILON_F64 {
        return Ok(0.0);
    }
    let var_lap = variance(&lap);

    Ok(1.0 - (var_lap / var_f))
}

fn variance(field: &Field) -> f64 {
    let mut n = 0_u64;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;

    for i in 0..field.len() {
        if !field.domain().is_valid(i) {
            continue;
        }
        let x = field.values()[i] as f64;
        n += 1;
        let delta = x - mean;
        mean += delta / n as f64;
        let delta2 = x - mean;
        m2 += delta * delta2;
    }

    if n == 0 { 0.0 } else { m2 / n as f64 }
}
