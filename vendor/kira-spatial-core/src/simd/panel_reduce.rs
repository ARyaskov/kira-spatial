//! Sum reduction over `&[f32]` → `f64`. Scalar by default; SIMD under `simd-reduce`.

#[cfg(not(feature = "simd-reduce"))]
#[allow(dead_code)]
pub fn sum(values: &[f32]) -> f64 {
    values.iter().fold(0.0_f64, |acc, &v| acc + v as f64)
}

#[cfg(feature = "simd-reduce")]
#[allow(dead_code)]
pub fn sum(values: &[f32]) -> f64 {
    use wide::f32x8;
    // Accumulate into f64 outside the SIMD loop — f32 sum drifts at Visium-HD scale.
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
