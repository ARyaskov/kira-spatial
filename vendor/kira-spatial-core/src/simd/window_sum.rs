//! Sum / sum-of-squares over `&[f32]` → `f64`. SIMD under `simd-reduce`.

#[cfg(not(feature = "simd-reduce"))]
#[allow(dead_code)]
pub fn sum(values: &[f32]) -> f64 {
    values.iter().fold(0.0_f64, |acc, &v| acc + v as f64)
}

#[cfg(not(feature = "simd-reduce"))]
#[allow(dead_code)]
pub fn sum_sq(values: &[f32]) -> f64 {
    values.iter().fold(0.0_f64, |acc, &v| {
        let x = v as f64;
        acc + x * x
    })
}

#[cfg(feature = "simd-reduce")]
#[allow(dead_code)]
pub fn sum(values: &[f32]) -> f64 {
    use wide::f32x8;
    let lanes = 8;
    let chunks = values.chunks_exact(lanes);
    let tail = chunks.remainder();
    let mut acc = 0.0_f64;
    for c in chunks {
        let v = f32x8::new([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        acc += v.reduce_add() as f64;
    }
    for &v in tail {
        acc += v as f64;
    }
    acc
}

#[cfg(feature = "simd-reduce")]
#[allow(dead_code)]
pub fn sum_sq(values: &[f32]) -> f64 {
    use wide::f32x8;
    let lanes = 8;
    let chunks = values.chunks_exact(lanes);
    let tail = chunks.remainder();
    let mut acc = 0.0_f64;
    for c in chunks {
        let v = f32x8::new([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let sq = v * v;
        acc += sq.reduce_add() as f64;
    }
    for &v in tail {
        let x = v as f64;
        acc += x * x;
    }
    acc
}
