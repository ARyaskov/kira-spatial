//! Batched panel projection: build N panel fields in a single CSR sweep.

use crate::cache::FieldCache;
use crate::expr::{BinMajorCsr, validate_bin_major_csr};
use crate::field::Field;
use crate::field::builders::{PanelFieldConfig, PanelReduce};
use crate::field::reducer::trimmed_mean_f64;
use crate::{CoreError, CoreResult, SpatialDomain};
use std::sync::Arc;

pub fn build_panel_fields_batch<'a, E>(
    domain: &'a SpatialDomain,
    expr: &E,
    panels: &[PanelFieldConfig],
    mut cache: Option<&mut FieldCache>,
) -> CoreResult<Vec<Field<'a>>>
where
    E: BinMajorCsr,
{
    if panels.is_empty() {
        return Ok(Vec::new());
    }
    if expr.n_bins() as usize != domain.len() {
        return Err(CoreError::LengthMismatch {
            what: "expr.n_bins/domain.len",
            expected: domain.len(),
            got: expr.n_bins() as usize,
        });
    }
    validate_bin_major_csr(expr)?;

    let n_bins = domain.len();
    let n_panels = panels.len();

    let mut output_slots: Vec<Option<Field<'a>>> = (0..n_panels).map(|_| None).collect();
    let mut miss_indices: Vec<usize> = Vec::with_capacity(n_panels);
    let mut miss_panels: Vec<PreparedPanel> = Vec::with_capacity(n_panels);
    let mut miss_keys: Vec<u64> = Vec::with_capacity(n_panels);

    for (i, cfg) in panels.iter().enumerate() {
        let key = crate::cache::hash_panel_key(cfg);
        if let Some(c) = cache.as_mut()
            && let Some(hit) = c.get_panel(key)
        {
            output_slots[i] = Some(Field::from_arc_f32(domain, hit)?);
            continue;
        }
        let prepared = PreparedPanel::new(cfg, expr.n_genes())?;
        miss_indices.push(i);
        miss_panels.push(prepared);
        miss_keys.push(key);
    }

    if miss_panels.is_empty() {
        return Ok(output_slots.into_iter().map(|s| s.unwrap()).collect());
    }

    let indptr = expr.indptr();
    let indices = expr.indices();
    let data = expr.data();

    let mut sums: Vec<Vec<f64>> = miss_panels.iter().map(|_| vec![0.0_f64; n_bins]).collect();
    let mut trimmed_outputs: Vec<Vec<f32>> = miss_panels
        .iter()
        .map(|p| {
            if matches!(p.reduce, PanelReduce::TrimmedMean { .. }) {
                vec![0.0_f32; n_bins]
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut scratch: Vec<f32> = Vec::new();

    for bin in 0..n_bins {
        let s = indptr[bin] as usize;
        let e = indptr[bin + 1] as usize;
        let row_indices = &indices[s..e];
        let row_data = &data[s..e];

        for (pi, panel) in miss_panels.iter().enumerate() {
            match panel.reduce {
                PanelReduce::TrimmedMean { trim_frac } => {
                    scratch.clear();
                    scratch.resize(panel.genes.len(), 0.0);
                    for p in 0..row_indices.len() {
                        if let Ok(pos) = panel.genes.binary_search(&row_indices[p]) {
                            scratch[pos] += row_data[p];
                        }
                    }
                    trimmed_outputs[pi][bin] = trimmed_mean_f64(&mut scratch, trim_frac)? as f32;
                }
                PanelReduce::WeightedMean => {
                    for p in 0..row_indices.len() {
                        if let Ok(pos) = panel.genes.binary_search(&row_indices[p]) {
                            sums[pi][bin] += (row_data[p] as f64) * panel.weights[pos];
                        }
                    }
                }
                PanelReduce::Sum | PanelReduce::Mean => {
                    for p in 0..row_indices.len() {
                        if panel.genes.binary_search(&row_indices[p]).is_ok() {
                            sums[pi][bin] += row_data[p] as f64;
                        }
                    }
                }
            }
        }
    }

    for (slot_idx, (panel, key)) in miss_panels.iter().zip(miss_keys.iter()).enumerate() {
        let out_pos = miss_indices[slot_idx];
        let data_vec: Vec<f32> = match panel.reduce {
            PanelReduce::Sum => sums[slot_idx].iter().map(|&v| v as f32).collect(),
            PanelReduce::Mean => {
                let denom = panel.genes.len() as f64;
                sums[slot_idx].iter().map(|&v| (v / denom) as f32).collect()
            }
            PanelReduce::WeightedMean => {
                if panel.weight_sum.abs() <= crate::numeric::DIV_EPSILON_F64 {
                    vec![0.0_f32; n_bins]
                } else {
                    sums[slot_idx]
                        .iter()
                        .map(|&v| (v / panel.weight_sum) as f32)
                        .collect()
                }
            }
            PanelReduce::TrimmedMean { .. } => trimmed_outputs[slot_idx].clone(),
        };
        let arc = Arc::new(data_vec);
        if let Some(c) = cache.as_mut() {
            c.put_panel(*key, Arc::clone(&arc));
        }
        output_slots[out_pos] = Some(Field::from_arc_f32(domain, arc)?);
    }

    Ok(output_slots.into_iter().map(|s| s.unwrap()).collect())
}

struct PreparedPanel {
    reduce: PanelReduce,
    genes: Vec<u32>,
    weights: Vec<f64>,
    weight_sum: f64,
}

impl PreparedPanel {
    fn new(cfg: &PanelFieldConfig, n_genes: u32) -> CoreResult<Self> {
        if cfg.genes.is_empty() {
            return Err(CoreError::InvalidValue {
                what: "panel genes cannot be empty",
            });
        }
        for &g in &cfg.genes {
            if g >= n_genes {
                return Err(CoreError::OutOfBounds {
                    what: "panel gene id",
                    idx: g as usize,
                    len: n_genes as usize,
                });
            }
        }
        let mut pairs: Vec<(u32, f64)> = match cfg.reduce {
            PanelReduce::WeightedMean => {
                let ws = cfg.gene_weights.as_ref().ok_or(CoreError::InvalidValue {
                    what: "WeightedMean requires gene_weights",
                })?;
                if ws.len() != cfg.genes.len() {
                    return Err(CoreError::LengthMismatch {
                        what: "panel gene_weights",
                        expected: cfg.genes.len(),
                        got: ws.len(),
                    });
                }
                cfg.genes
                    .iter()
                    .copied()
                    .zip(ws.iter().map(|&w| w as f64))
                    .collect()
            }
            _ => cfg.genes.iter().copied().map(|g| (g, 1.0_f64)).collect(),
        };
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        for w in pairs.windows(2) {
            if w[0].0 == w[1].0 {
                return Err(CoreError::InvalidValue {
                    what: "panel genes must be unique",
                });
            }
        }
        let genes: Vec<u32> = pairs.iter().map(|(g, _)| *g).collect();
        let weights: Vec<f64> = pairs.iter().map(|(_, w)| *w).collect();
        let weight_sum = weights.iter().sum::<f64>();
        Ok(Self {
            reduce: cfg.reduce,
            genes,
            weights,
            weight_sum,
        })
    }
}
