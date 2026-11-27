use crate::boundary::BoundaryResult;
use crate::field::Field;
use crate::{CoreError, CoreResult, GridIndex};

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct BoundaryMetrics {
    pub boundary_density: f64,
    pub component_count: u32,
    pub fragmentation_index: f64,
    pub boundary_sharpness: f64,
}

pub fn compute_boundary_metrics(
    boundary: &BoundaryResult,
    mag: &[f32],
) -> CoreResult<BoundaryMetrics> {
    if mag.len() != boundary.mask.len() {
        return Err(CoreError::LengthMismatch {
            what: "boundary.mag length",
            expected: boundary.mask.len(),
            got: mag.len(),
        });
    }

    let mut valid_bins = 0_u64;
    let mut boundary_count = 0_u64;
    let mut sharp_sum = 0.0_f64;

    for i in 0..boundary.mask.len() {
        if boundary.domain.is_valid(i) {
            valid_bins += 1;
        }
        if boundary.mask[i] == 1 {
            boundary_count += 1;
            sharp_sum += mag[i] as f64;
        }
    }

    let density = if valid_bins == 0 {
        0.0
    } else {
        boundary_count as f64 / valid_bins as f64
    };

    let fragmentation = boundary.n_components as f64 / (boundary_count.max(1) as f64);
    let sharpness = if boundary_count == 0 {
        0.0
    } else {
        sharp_sum / boundary_count as f64
    };

    Ok(BoundaryMetrics {
        boundary_density: density,
        component_count: boundary.n_components,
        fragmentation_index: fragmentation,
        boundary_sharpness: sharpness,
    })
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct ComponentStats {
    pub label: u32,
    pub area: u64,
    pub bbox_gx0: u32,
    pub bbox_gy0: u32,
    pub bbox_gx1: u32,
    pub bbox_gy1: u32,
    pub centroid_gx: f64,
    pub centroid_gy: f64,
    pub mean_field_value: f64,
}

pub fn compute_component_stats(
    boundary: &BoundaryResult,
    grid: &GridIndex,
    field: Option<&Field<'_>>,
) -> CoreResult<Vec<ComponentStats>> {
    if boundary.labels.len() != grid.n_bins() as usize {
        return Err(CoreError::LengthMismatch {
            what: "boundary.labels/grid.n_bins",
            expected: grid.n_bins() as usize,
            got: boundary.labels.len(),
        });
    }
    if let Some(f) = field
        && f.len() != boundary.labels.len()
    {
        return Err(CoreError::LengthMismatch {
            what: "boundary.labels/field.len",
            expected: boundary.labels.len(),
            got: f.len(),
        });
    }

    let n = boundary.n_components as usize;
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut area = vec![0_u64; n];
    let mut sum_gx = vec![0_u64; n];
    let mut sum_gy = vec![0_u64; n];
    let mut sum_field = vec![0.0_f64; n];
    let mut bbox = vec![[u32::MAX, u32::MAX, 0_u32, 0_u32]; n];

    for bin_id in 0..grid.n_bins() {
        let idx = bin_id as usize;
        let label = boundary.labels[idx];
        if label == 0 {
            continue;
        }
        let li = (label - 1) as usize;
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        area[li] += 1;
        sum_gx[li] += gx as u64;
        sum_gy[li] += gy as u64;
        if let Some(f) = field {
            sum_field[li] += f.values()[idx] as f64;
        }
        let bb = &mut bbox[li];
        if gx < bb[0] {
            bb[0] = gx;
        }
        if gy < bb[1] {
            bb[1] = gy;
        }
        if gx + 1 > bb[2] {
            bb[2] = gx + 1;
        }
        if gy + 1 > bb[3] {
            bb[3] = gy + 1;
        }
    }

    let mut out = Vec::with_capacity(n);
    for li in 0..n {
        if area[li] == 0 {
            continue;
        }
        let a = area[li] as f64;
        out.push(ComponentStats {
            label: (li + 1) as u32,
            area: area[li],
            bbox_gx0: bbox[li][0],
            bbox_gy0: bbox[li][1],
            bbox_gx1: bbox[li][2],
            bbox_gy1: bbox[li][3],
            centroid_gx: sum_gx[li] as f64 / a,
            centroid_gy: sum_gy[li] as f64 / a,
            mean_field_value: if field.is_some() {
                sum_field[li] / a
            } else {
                0.0
            },
        });
    }

    Ok(out)
}
