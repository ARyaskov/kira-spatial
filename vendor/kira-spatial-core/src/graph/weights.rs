use crate::domain::SpatialDomain;
use crate::geometry::{DistanceMetric, Point2i, dist_f64};
use crate::{CoreError, CoreResult};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum WeightModel {
    Binary,
    IdwRowStochastic { d0: f64 },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct WeightConfig {
    pub model: WeightModel,
    pub metric: DistanceMetric,
}

impl Default for WeightConfig {
    fn default() -> Self {
        Self {
            model: WeightModel::IdwRowStochastic { d0: 1.0 },
            metric: DistanceMetric::Euclidean,
        }
    }
}

pub fn normalize_row_stochastic(weights_row: &mut [f32]) {
    let sum = weights_row.iter().fold(0.0_f64, |acc, &w| acc + w as f64);
    if sum <= 0.0 {
        return;
    }
    for w in weights_row {
        *w = (*w as f64 / sum) as f32;
    }
}

pub(crate) fn write_row_weights(
    domain: &SpatialDomain,
    center_bin: u32,
    neighbors: &[u32],
    cfg: WeightConfig,
    out: &mut [f32],
) -> CoreResult<()> {
    if neighbors.len() != out.len() {
        return Err(CoreError::LengthMismatch {
            what: "write_row_weights out slice",
            expected: neighbors.len(),
            got: out.len(),
        });
    }

    match cfg.model {
        WeightModel::Binary => {
            for w in out.iter_mut() {
                *w = 1.0;
            }
            Ok(())
        }
        WeightModel::IdwRowStochastic { d0 } => {
            if !d0.is_finite() || d0 <= 0.0 {
                return Err(CoreError::InvalidValue {
                    what: "WeightModel::IdwRowStochastic requires finite d0 > 0",
                });
            }

            let center = domain.coord_q(center_bin as usize)?;
            for (k, &nbr) in neighbors.iter().enumerate() {
                let p = domain.coord_q(nbr as usize)?;
                let d = dist_f64(
                    cfg.metric,
                    Point2i {
                        x: center.0,
                        y: center.1,
                    },
                    Point2i { x: p.0, y: p.1 },
                );
                let denom = d.max(d0);
                let raw = 1.0 / denom;
                if !raw.is_finite() {
                    return Err(CoreError::InvalidValue {
                        what: "non-finite IDW weight",
                    });
                }
                out[k] = raw as f32;
            }
            normalize_row_stochastic(out);
            Ok(())
        }
    }
}
