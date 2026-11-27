use crate::field::Field;
use crate::field::ops::{
    DistanceThreshold, f64_to_value, resolve_threshold, threshold_mask, validate_grid_compat,
};
use crate::{CoreResult, GridIndex, SpatialDomain};

pub(crate) fn compute_distance_transform<'a>(
    field: &Field<'a>,
    grid: &GridIndex,
    threshold: DistanceThreshold,
    include_masked: bool,
) -> CoreResult<Field<'a>> {
    validate_grid_compat(field, grid)?;

    let thr = resolve_threshold(field, threshold, include_masked)?;
    let region = threshold_mask(field, thr, include_masked);
    let boundary = crate::field::ops::boundary_from_mask(&region, grid, include_masked);

    let dist = euclidean_distance_to_feature(&boundary, grid, include_masked, field.domain())?;
    let mut out = vec![f64_to_value(0.0); field.len()];
    for i in 0..field.len() {
        if !include_masked && !field.domain().is_valid(i) {
            out[i] = f64_to_value(0.0);
        } else {
            out[i] = f64_to_value(dist[i]);
        }
    }

    Field::new(field.domain(), out)
}

fn euclidean_distance_to_feature(
    feature_mask: &[u8],
    grid: &GridIndex,
    include_masked: bool,
    domain: &SpatialDomain,
) -> CoreResult<Vec<f64>> {
    let spec = grid.spec();
    let width = spec.width as usize;
    let height = spec.height as usize;

    let inf = 1.0e20_f64;
    let mut seed = vec![inf; width * height];

    for bin_id in 0..grid.n_bins() {
        let idx = bin_id as usize;
        if !include_masked && !domain.is_valid(idx) {
            continue;
        }
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        let cell = (gy as usize) * width + (gx as usize);
        seed[cell] = if feature_mask[idx] == 1 { 0.0 } else { inf };
    }

    let mut tmp = vec![inf; width * height];
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        // Transpose so each rayon task gets a contiguous column slice.
        let mut col_major_in = vec![inf; width * height];
        let mut col_major_out = vec![inf; width * height];
        for y in 0..height {
            for x in 0..width {
                col_major_in[x * height + y] = seed[y * width + x];
            }
        }
        col_major_in
            .par_chunks_exact(height)
            .zip(col_major_out.par_chunks_exact_mut(height))
            .for_each(|(input, output)| {
                edt_1d(input, output);
            });
        for y in 0..height {
            for x in 0..width {
                tmp[y * width + x] = col_major_out[x * height + y];
            }
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut col_in = vec![0.0_f64; height];
        let mut col_out = vec![0.0_f64; height];
        for x in 0..width {
            for y in 0..height {
                col_in[y] = seed[y * width + x];
            }
            edt_1d(&col_in, &mut col_out);
            for y in 0..height {
                tmp[y * width + x] = col_out[y];
            }
        }
    }

    let mut dist2 = vec![inf; width * height];
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        tmp.par_chunks_exact(width)
            .zip(dist2.par_chunks_exact_mut(width))
            .for_each(|(input, output)| {
                edt_1d(input, output);
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut row_out = vec![0.0_f64; width];
        for y in 0..height {
            let row = y * width;
            edt_1d(&tmp[row..row + width], &mut row_out);
            dist2[row..row + width].copy_from_slice(&row_out);
        }
    }

    let step = spec.step as f64;
    let mut out = vec![0.0_f64; domain.len()];
    for bin_id in 0..grid.n_bins() {
        let idx = bin_id as usize;
        let (gx, gy) = grid.grid_coord_of_bin(bin_id)?;
        let cell = (gy as usize) * width + (gx as usize);
        let d2 = dist2[cell];
        out[idx] = if d2 >= inf / 2.0 {
            0.0
        } else {
            d2.sqrt() * step
        };
    }

    Ok(out)
}

fn edt_1d(input: &[f64], output: &mut [f64]) {
    let n = input.len();
    if n == 0 {
        return;
    }

    let inf = 1.0e20_f64;
    let mut v = vec![0_usize; n];
    let mut z = vec![0.0_f64; n + 1];

    let mut k = 0_usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let mut s = intersection(input, v[k], q, inf);
        while s <= z[k] {
            if k == 0 {
                break;
            }
            k -= 1;
            s = intersection(input, v[k], q, inf);
        }

        if s <= z[k] {
            v[0] = q;
            z[0] = f64::NEG_INFINITY;
            z[1] = f64::INFINITY;
            k = 0;
        } else {
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f64::INFINITY;
        }
    }

    let mut kk = 0_usize;
    for (q, out) in output.iter_mut().enumerate() {
        while z[kk + 1] < q as f64 {
            kk += 1;
        }
        let i = v[kk] as f64;
        *out = (q as f64 - i).powi(2) + input[v[kk]];
    }
}

fn intersection(input: &[f64], p: usize, q: usize, inf: f64) -> f64 {
    let fp = input[p];
    let fq = input[q];
    if fp >= inf / 2.0 && fq >= inf / 2.0 {
        0.0
    } else {
        ((fq + (q * q) as f64) - (fp + (p * p) as f64)) / (2.0 * (q as f64 - p as f64))
    }
}
