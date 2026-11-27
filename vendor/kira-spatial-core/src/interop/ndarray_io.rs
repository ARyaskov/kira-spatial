//! ndarray interop. Convert between `Field<'a>` and 2-D `Array2<f32>` over a grid domain.

use crate::field::{Field, FieldValue};
use crate::index::GridIndex;
use crate::{CoreError, CoreResult, SpatialDomain};
use ndarray::{Array2, ArrayView2};

pub fn field_to_array2(field: &Field<'_>, grid: &GridIndex) -> CoreResult<Array2<f32>> {
    if field.len() != grid.n_bins() as usize {
        return Err(CoreError::LengthMismatch {
            what: "field/grid bin count",
            expected: field.len(),
            got: grid.n_bins() as usize,
        });
    }
    let spec = grid.spec();
    let width = spec.width as usize;
    let height = spec.height as usize;

    let mut out = Array2::<f32>::zeros((height, width));
    for bin_id in 0..grid.n_bins() {
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        out[(gy as usize, gx as usize)] = field.values()[bin_id as usize] as f32;
    }
    Ok(out)
}

pub fn field_from_array2<'a>(
    domain: &'a SpatialDomain,
    grid: &GridIndex,
    view: ArrayView2<'_, f32>,
) -> CoreResult<Field<'a>> {
    let spec = grid.spec();
    let width = spec.width as usize;
    let height = spec.height as usize;

    if view.shape() != [height, width] {
        return Err(CoreError::LengthMismatch {
            what: "ndarray view shape vs grid dimensions",
            expected: width * height,
            got: view.len(),
        });
    }

    let mut values: Vec<FieldValue> = vec![Default::default(); grid.n_bins() as usize];
    for bin_id in 0..grid.n_bins() {
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        values[bin_id as usize] = view[(gy as usize, gx as usize)] as FieldValue;
    }
    Field::new(domain, values)
}
