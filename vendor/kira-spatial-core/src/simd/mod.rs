//! Runtime SIMD capability detection for stencil/window kernels.

pub mod panel_reduce;
pub mod window_sum;

#[cfg(feature = "force_scalar")]
pub fn use_simd() -> bool {
    false
}

#[cfg(all(not(feature = "force_scalar"), target_arch = "x86_64"))]
pub fn use_simd() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(all(not(feature = "force_scalar"), target_arch = "aarch64"))]
pub fn use_simd() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

#[cfg(all(
    not(feature = "force_scalar"),
    not(target_arch = "x86_64"),
    not(target_arch = "aarch64"),
))]
pub fn use_simd() -> bool {
    false
}

pub fn simd_available() -> bool {
    use_simd()
}
