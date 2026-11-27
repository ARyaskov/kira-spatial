use crate::CoreResult;
use crate::numeric::ensure_finite_f32;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point2f {
    pub x: f32,
    pub y: f32,
}

impl Point2f {
    pub fn new(x: f32, y: f32) -> CoreResult<Self> {
        Ok(Self {
            x: ensure_finite_f32(x, "Point2f.x")?,
            y: ensure_finite_f32(y, "Point2f.y")?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Point2i {
    pub x: i32,
    pub y: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RectI {
    pub min_x: i32,
    pub min_y: i32,
    pub max_x: i32,
    pub max_y: i32,
}

impl RectI {
    pub fn contains(&self, p: Point2i) -> bool {
        p.x >= self.min_x && p.x < self.max_x && p.y >= self.min_y && p.y < self.max_y
    }

    pub fn width(&self) -> i32 {
        self.max_x - self.min_x
    }

    pub fn height(&self) -> i32 {
        self.max_y - self.min_y
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DistanceMetric {
    Euclidean,
    Manhattan,
}

pub fn dist2_i32(a: Point2i, b: Point2i) -> i64 {
    let dx = i64::from(a.x) - i64::from(b.x);
    let dy = i64::from(a.y) - i64::from(b.y);
    dx * dx + dy * dy
}

pub fn dist_f64(metric: DistanceMetric, a: Point2i, b: Point2i) -> f64 {
    match metric {
        DistanceMetric::Euclidean => (dist2_i32(a, b) as f64).sqrt(),
        DistanceMetric::Manhattan => {
            let dx = (i64::from(a.x) - i64::from(b.x)).abs();
            let dy = (i64::from(a.y) - i64::from(b.y)).abs();
            (dx + dy) as f64
        }
    }
}
