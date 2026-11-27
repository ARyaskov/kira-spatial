use crate::cache::{FieldCache, hash_panel_key};
use crate::expr::{
    BinMajorCsr, GeneIndex, GeneIndexView, validate_bin_major_csr, validate_gene_index,
};
use crate::field::Field;
use crate::field::reducer::{trimmed_mean_f64, weighted_mean_f64};
use crate::{CoreError, CoreResult};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum FillMode {
    DenseZeroFill,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GeneFieldConfig {
    pub fill: FillMode,
}

impl Default for GeneFieldConfig {
    fn default() -> Self {
        Self {
            fill: FillMode::DenseZeroFill,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PanelReduce {
    Sum,
    Mean,
    TrimmedMean { trim_frac: f32 },
    WeightedMean,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PanelFieldConfig {
    pub reduce: PanelReduce,
    pub genes: Vec<u32>,
    pub gene_weights: Option<Vec<f32>>,
}

pub fn build_gene_field<'a, E>(
    domain: &'a crate::SpatialDomain,
    expr: &E,
    gene_id: u32,
    cfg: GeneFieldConfig,
) -> CoreResult<Field<'a>>
where
    E: BinMajorCsr,
{
    build_gene_field_cached(domain, expr, gene_id, cfg, None)
}

pub fn build_gene_field_cached<'a, E>(
    domain: &'a crate::SpatialDomain,
    expr: &E,
    gene_id: u32,
    cfg: GeneFieldConfig,
    mut cache: Option<&mut FieldCache>,
) -> CoreResult<Field<'a>>
where
    E: BinMajorCsr,
{
    validate_expr_domain_compat(domain, expr)?;
    validate_bin_major_csr(expr)?;

    if gene_id >= expr.n_genes() {
        return Err(CoreError::OutOfBounds {
            what: "gene_id",
            idx: gene_id as usize,
            len: expr.n_genes() as usize,
        });
    }

    if let Some(c) = cache.as_mut()
        && let Some(hit) = c.get_gene(gene_id)
    {
        return Field::from_arc_f32(domain, hit);
    }

    let data = match cfg.fill {
        FillMode::DenseZeroFill => project_gene_dense(domain.len(), expr, None, gene_id)?,
    };

    let data_arc = Arc::new(data);
    if let Some(c) = cache.as_mut() {
        c.put_gene(gene_id, Arc::clone(&data_arc));
    }

    Field::from_arc_f32(domain, data_arc)
}

pub fn build_gene_field_with_gene_index<'a, E>(
    domain: &'a crate::SpatialDomain,
    expr: &E,
    gene_id: u32,
    cfg: GeneFieldConfig,
) -> CoreResult<Field<'a>>
where
    E: BinMajorCsr + GeneIndex,
{
    build_gene_field_cached_with_gene_index(domain, expr, gene_id, cfg, None)
}

pub fn build_gene_field_cached_with_gene_index<'a, E>(
    domain: &'a crate::SpatialDomain,
    expr: &E,
    gene_id: u32,
    cfg: GeneFieldConfig,
    cache: Option<&mut FieldCache>,
) -> CoreResult<Field<'a>>
where
    E: BinMajorCsr + GeneIndex,
{
    validate_gene_index(expr)?;
    build_gene_field_cached_internal(domain, expr, expr.gene_index(), gene_id, cfg, cache)
}

pub fn build_panel_field<'a, E>(
    domain: &'a crate::SpatialDomain,
    expr: &E,
    panel_cfg: &PanelFieldConfig,
) -> CoreResult<Field<'a>>
where
    E: BinMajorCsr,
{
    build_panel_field_cached(domain, expr, panel_cfg, None)
}

pub fn build_panel_field_cached<'a, E>(
    domain: &'a crate::SpatialDomain,
    expr: &E,
    panel_cfg: &PanelFieldConfig,
    cache: Option<&mut FieldCache>,
) -> CoreResult<Field<'a>>
where
    E: BinMajorCsr,
{
    build_panel_field_cached_internal(domain, expr, None, panel_cfg, cache)
}

pub fn build_panel_field_with_gene_index<'a, E>(
    domain: &'a crate::SpatialDomain,
    expr: &E,
    panel_cfg: &PanelFieldConfig,
) -> CoreResult<Field<'a>>
where
    E: BinMajorCsr + GeneIndex,
{
    build_panel_field_cached_with_gene_index(domain, expr, panel_cfg, None)
}

pub fn build_panel_field_cached_with_gene_index<'a, E>(
    domain: &'a crate::SpatialDomain,
    expr: &E,
    panel_cfg: &PanelFieldConfig,
    cache: Option<&mut FieldCache>,
) -> CoreResult<Field<'a>>
where
    E: BinMajorCsr + GeneIndex,
{
    validate_gene_index(expr)?;
    build_panel_field_cached_internal(domain, expr, expr.gene_index(), panel_cfg, cache)
}

fn build_gene_field_cached_internal<'a, E>(
    domain: &'a crate::SpatialDomain,
    expr: &E,
    gene_index: Option<GeneIndexView<'_>>,
    gene_id: u32,
    cfg: GeneFieldConfig,
    mut cache: Option<&mut FieldCache>,
) -> CoreResult<Field<'a>>
where
    E: BinMajorCsr,
{
    validate_expr_domain_compat(domain, expr)?;
    validate_bin_major_csr(expr)?;

    if gene_id >= expr.n_genes() {
        return Err(CoreError::OutOfBounds {
            what: "gene_id",
            idx: gene_id as usize,
            len: expr.n_genes() as usize,
        });
    }

    if let Some(c) = cache.as_mut()
        && let Some(hit) = c.get_gene(gene_id)
    {
        return Field::from_arc_f32(domain, hit);
    }

    let data = match cfg.fill {
        FillMode::DenseZeroFill => project_gene_dense(domain.len(), expr, gene_index, gene_id)?,
    };

    let data_arc = Arc::new(data);
    if let Some(c) = cache.as_mut() {
        c.put_gene(gene_id, Arc::clone(&data_arc));
    }

    Field::from_arc_f32(domain, data_arc)
}

fn build_panel_field_cached_internal<'a, E>(
    domain: &'a crate::SpatialDomain,
    expr: &E,
    gene_index: Option<GeneIndexView<'_>>,
    panel_cfg: &PanelFieldConfig,
    mut cache: Option<&mut FieldCache>,
) -> CoreResult<Field<'a>>
where
    E: BinMajorCsr,
{
    validate_expr_domain_compat(domain, expr)?;
    validate_bin_major_csr(expr)?;

    let panel = PreparedPanel::new(panel_cfg, expr.n_genes())?;
    let panel_key = hash_panel_key(panel_cfg);

    if let Some(c) = cache.as_mut()
        && let Some(hit) = c.get_panel(panel_key)
    {
        return Field::from_arc_f32(domain, hit);
    }

    let use_gene_index_path = !matches!(panel.reduce, PanelReduce::TrimmedMean { .. });
    let data = match (use_gene_index_path, gene_index) {
        (true, Some(view)) => project_panel_gene_index(domain.len(), view, &panel)?,
        _ => project_panel_bin_major(domain.len(), expr, &panel)?,
    };

    let data_arc = Arc::new(data);
    if let Some(c) = cache.as_mut() {
        c.put_panel(panel_key, Arc::clone(&data_arc));
    }

    Field::from_arc_f32(domain, data_arc)
}

fn validate_expr_domain_compat(
    domain: &crate::SpatialDomain,
    expr: &impl BinMajorCsr,
) -> CoreResult<()> {
    if expr.n_bins() as usize != domain.len() {
        return Err(CoreError::LengthMismatch {
            what: "expr.n_bins/domain.len",
            expected: domain.len(),
            got: expr.n_bins() as usize,
        });
    }
    Ok(())
}

fn project_gene_dense(
    n_bins: usize,
    expr: &impl BinMajorCsr,
    gene_index: Option<GeneIndexView<'_>>,
    gene_id: u32,
) -> CoreResult<Vec<f32>> {
    let mut out = vec![0.0_f32; n_bins];

    if let Some(view) = gene_index {
        let start = view.indptr[gene_id as usize] as usize;
        let end = view.indptr[gene_id as usize + 1] as usize;
        for p in start..end {
            let bin = view.bins[p] as usize;
            out[bin] += view.data[p];
        }
        return Ok(out);
    }

    let indptr = expr.indptr();
    let indices = expr.indices();
    let data = expr.data();

    for bin in 0..n_bins {
        let s = indptr[bin] as usize;
        let e = indptr[bin + 1] as usize;
        let mut acc = 0.0_f64;
        for p in s..e {
            if indices[p] == gene_id {
                acc += data[p] as f64;
            }
        }
        out[bin] = acc as f32;
    }

    Ok(out)
}

fn project_panel_gene_index(
    n_bins: usize,
    view: GeneIndexView<'_>,
    panel: &PreparedPanel,
) -> CoreResult<Vec<f32>> {
    let mut sums = vec![0.0_f64; n_bins];

    for (k, &gene) in panel.genes.iter().enumerate() {
        let start = view.indptr[gene as usize] as usize;
        let end = view.indptr[gene as usize + 1] as usize;
        for p in start..end {
            let bin = view.bins[p] as usize;
            match panel.reduce {
                PanelReduce::WeightedMean => sums[bin] += (view.data[p] as f64) * panel.weights[k],
                _ => sums[bin] += view.data[p] as f64,
            }
        }
    }

    Ok(finalize_panel_dense(sums, panel))
}

fn project_panel_bin_major(
    n_bins: usize,
    expr: &impl BinMajorCsr,
    panel: &PreparedPanel,
) -> CoreResult<Vec<f32>> {
    let mut out = vec![0.0_f32; n_bins];
    let indptr = expr.indptr();
    let indices = expr.indices();
    let data = expr.data();

    let mut scratch = vec![0.0_f32; panel.genes.len()];

    for bin in 0..n_bins {
        let s = indptr[bin] as usize;
        let e = indptr[bin + 1] as usize;

        match panel.reduce {
            PanelReduce::TrimmedMean { trim_frac } => {
                scratch.fill(0.0);
                for p in s..e {
                    if let Ok(pos) = panel.genes.binary_search(&indices[p]) {
                        scratch[pos] += data[p];
                    }
                }
                out[bin] = trimmed_mean_f64(&mut scratch, trim_frac)? as f32;
            }
            PanelReduce::WeightedMean => {
                scratch.fill(0.0);
                for p in s..e {
                    if let Ok(pos) = panel.genes.binary_search(&indices[p]) {
                        scratch[pos] += data[p];
                    }
                }
                out[bin] = weighted_mean_f64(&scratch, &panel.weights)? as f32;
            }
            PanelReduce::Sum => {
                let mut acc = 0.0_f64;
                for p in s..e {
                    if panel.genes.binary_search(&indices[p]).is_ok() {
                        acc += data[p] as f64;
                    }
                }
                out[bin] = acc as f32;
            }
            PanelReduce::Mean => {
                let mut acc = 0.0_f64;
                for p in s..e {
                    if panel.genes.binary_search(&indices[p]).is_ok() {
                        acc += data[p] as f64;
                    }
                }
                out[bin] = (acc / panel.genes.len() as f64) as f32;
            }
        }
    }

    Ok(out)
}

fn finalize_panel_dense(sums: Vec<f64>, panel: &PreparedPanel) -> Vec<f32> {
    let mut out = vec![0.0_f32; sums.len()];
    for (i, &s) in sums.iter().enumerate() {
        out[i] = match panel.reduce {
            PanelReduce::Sum => s as f32,
            PanelReduce::Mean => (s / panel.genes.len() as f64) as f32,
            PanelReduce::WeightedMean => {
                if panel.weight_sum.abs() <= crate::numeric::DIV_EPSILON_F64 {
                    0.0
                } else {
                    (s / panel.weight_sum) as f32
                }
            }
            PanelReduce::TrimmedMean { .. } => 0.0,
        };
    }
    out
}

#[derive(Debug)]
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
