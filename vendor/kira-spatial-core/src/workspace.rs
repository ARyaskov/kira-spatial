//! Reusable scratch-buffer pool for operators with per-call auxiliaries.

use std::mem;

#[derive(Debug, Default)]
pub struct Workspace {
    pool_f64: Vec<Vec<f64>>,
    pool_f32: Vec<Vec<f32>>,
    pool_u8: Vec<Vec<u8>>,
    cap_per_type: usize,
}

impl Clone for Workspace {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl Workspace {
    pub fn new() -> Self {
        Self {
            pool_f64: Vec::new(),
            pool_f32: Vec::new(),
            pool_u8: Vec::new(),
            cap_per_type: 16,
        }
    }

    pub fn with_cap(cap_per_type: usize) -> Self {
        Self {
            pool_f64: Vec::new(),
            pool_f32: Vec::new(),
            pool_u8: Vec::new(),
            cap_per_type,
        }
    }

    pub fn rent_f64(&mut self, size: usize) -> Vec<f64> {
        rent::<f64>(&mut self.pool_f64, size, 0.0)
    }

    pub fn return_f64(&mut self, buf: Vec<f64>) {
        return_to(&mut self.pool_f64, buf, self.cap_per_type);
    }

    pub fn rent_f32(&mut self, size: usize) -> Vec<f32> {
        rent::<f32>(&mut self.pool_f32, size, 0.0)
    }
    pub fn return_f32(&mut self, buf: Vec<f32>) {
        return_to(&mut self.pool_f32, buf, self.cap_per_type);
    }

    pub fn rent_u8(&mut self, size: usize) -> Vec<u8> {
        rent::<u8>(&mut self.pool_u8, size, 0)
    }
    pub fn return_u8(&mut self, buf: Vec<u8>) {
        return_to(&mut self.pool_u8, buf, self.cap_per_type);
    }

    pub fn clear(&mut self) {
        self.pool_f64.clear();
        self.pool_f32.clear();
        self.pool_u8.clear();
    }

    pub fn pool_sizes(&self) -> (usize, usize, usize) {
        (self.pool_f64.len(), self.pool_f32.len(), self.pool_u8.len())
    }
}

#[inline]
fn rent<T: Clone>(pool: &mut Vec<Vec<T>>, size: usize, fill: T) -> Vec<T> {
    if let Some(mut buf) = pool.pop() {
        buf.clear();
        buf.resize(size, fill);
        buf
    } else {
        vec![fill; size]
    }
}

#[inline]
fn return_to<T>(pool: &mut Vec<Vec<T>>, buf: Vec<T>, cap: usize) {
    if pool.len() < cap {
        pool.push(buf);
    } else {
        mem::drop(buf);
    }
}
