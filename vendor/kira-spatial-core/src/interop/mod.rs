//! Optional interop adapters, each behind its own Cargo feature.

#[cfg(feature = "mmap")]
pub mod mmap_io;

#[cfg(feature = "ndarray")]
pub mod ndarray_io;
