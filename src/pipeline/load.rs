use std::time::Instant;

use kira_spatial_core as kcore;
use kira_spatial_io::{BinsCsr, Dataset};

use crate::cli::{BinAggregation, NormalizeMode, RunArgs, SignalKind};
use crate::error::OrchestratorError;
use crate::pipeline::grid::{AnalysisIndex, GridMapping, Lattice};
use crate::pipeline::log_timing;
use crate::pipeline::signal::{compute_signal, find_gene_id, scale_spatial_signal};

use crate::pipeline::stats::{
    ColocalizeArtifacts, DomainArtifacts, SpatialStatsArtifacts, build_extras,
};

/// Result of the load+signal stage, including optional spatial-stats / domain /
/// co-localization artifacts computed on the normalized fields.
pub(crate) struct LoadedSignal {
    pub(crate) grid: GridMapping,
    pub(crate) signal_dense: Vec<f32>,
    pub(crate) per_gene_signal_dense: Vec<(String, Vec<f32>)>,
    pub(crate) stats: Option<SpatialStatsArtifacts>,
    pub(crate) domains: Option<DomainArtifacts>,
    pub(crate) coloc: Option<ColocalizeArtifacts>,
}

type CoarsenedFields = (GridMapping, Vec<bool>, Option<Vec<f32>>, Vec<Vec<f32>>);

/// Coarsen during analysis using measured tissue bins only.
fn apply_bin_aggregate(
    grid: &GridMapping,
    valid: &[bool],
    libsize: Option<&[f32]>,
    per_gene: &[Vec<f32>],
    factor: u32,
    mode: BinAggregation,
) -> Result<CoarsenedFields, OrchestratorError> {
    let (coarse_grid, assign, n_coarse) = grid.coarsen_plan(factor)?;
    let mut counts = vec![0_u32; n_coarse];
    let mut coarse_valid = vec![false; n_coarse];
    for (i, &c) in assign.iter().enumerate() {
        if valid[i] {
            counts[c as usize] += 1;
            coarse_valid[c as usize] = true;
        }
    }
    let coarse_libsize = libsize.map(|ls| {
        let mut out = vec![0.0_f32; n_coarse];
        for (i, &c) in assign.iter().enumerate() {
            if valid[i] {
                out[c as usize] += ls[i];
            }
        }
        out
    });
    let mut coarse_per_gene = Vec::with_capacity(per_gene.len());
    for g in per_gene {
        let mut acc = vec![0.0_f32; n_coarse];
        for (i, &c) in assign.iter().enumerate() {
            if valid[i] {
                acc[c as usize] += g[i];
            }
        }
        for (c, a) in acc.iter_mut().enumerate() {
            if mode == BinAggregation::MeanNormalized && counts[c] > 0 {
                *a /= counts[c] as f32;
            }
        }
        coarse_per_gene.push(acc);
    }
    eprintln!(
        "[bin-aggregate] factor {} -> {} coarse bins (from {} fine)",
        factor,
        n_coarse,
        assign.len()
    );
    Ok((coarse_grid, coarse_valid, coarse_libsize, coarse_per_gene))
}

pub(crate) fn compute_signal_dense_from_dataset(
    args: &RunArgs,
    dataset: &Dataset,
) -> Result<LoadedSignal, OrchestratorError> {
    let t_total = Instant::now();
    let io_domain = dataset.spatial_domain();
    let io_expr = dataset.expression_csr();
    let features = &dataset.features().rows;

    let gene_ids = args
        .genes
        .iter()
        .map(|gene| find_gene_id(features, gene))
        .collect::<Result<Vec<_>, _>>()?;
    let (per_gene, libsize) = load_matrix_fields(io_expr, &gene_ids, io_domain.len())?;

    let result = analyze(args, io_domain, per_gene, Some(libsize));
    log_timing("dataset_path_total", t_total);
    result
}

type MatrixFields = (Vec<Vec<f32>>, Vec<f32>);

fn load_matrix_fields(
    expr: &BinsCsr,
    gene_ids: &[u32],
    n_bins: usize,
) -> Result<MatrixFields, OrchestratorError> {
    if n_bins != expr.n_bins as usize || expr.indptr.len() != n_bins + 1 {
        return Err(OrchestratorError::InvalidInput(
            "CSR bin count does not match the spatial domain",
        ));
    }
    let mut per_gene = vec![vec![0.0; n_bins]; gene_ids.len()];
    let mut libsize = Vec::with_capacity(n_bins);
    for bin in 0..n_bins {
        let range = usize::try_from(expr.indptr.get(bin))
            .ok()
            .zip(usize::try_from(expr.indptr.get(bin + 1)).ok())
            .map(|(start, end)| start..end)
            .ok_or(OrchestratorError::InvalidInput(
                "CSR offset exceeds this platform's address space",
            ))?;
        let (Some(indices), Some(values)) = (expr.indices.get(range.clone()), expr.data.get(range))
        else {
            return Err(OrchestratorError::InvalidInput("invalid CSR row bounds"));
        };
        for (&gene_id, field) in gene_ids.iter().zip(&mut per_gene) {
            if let Ok(position) = indices.binary_search(&gene_id) {
                field[bin] = values[position];
            }
        }
        let sum: f64 = values
            .iter()
            .copied()
            .filter(|&value| value > 0.0 && value.is_finite())
            .map(f64::from)
            .sum();
        libsize.push(sum as f32);
    }
    Ok((per_gene, libsize))
}

pub(crate) fn compute_signal_dense_from_feature_slice(
    args: &RunArgs,
    input: &crate::feature_slice::FeatureSliceInput,
) -> Result<LoadedSignal, OrchestratorError> {
    let require_library_sizes = args.normalize == NormalizeMode::CpmLog1p || args.min_counts > 0.0;
    let loaded = crate::feature_slice::load_slices(input, &args.genes, require_library_sizes)?;
    analyze(args, &loaded.domain, loaded.values, loaded.library_sizes)
}

fn analyze(
    args: &RunArgs,
    io_domain: &kira_spatial_io::SpatialDomain,
    mut per_gene: Vec<Vec<f32>>,
    libsize: Option<Vec<f32>>,
) -> Result<LoadedSignal, OrchestratorError> {
    let mut grid = GridMapping::from_io_domain(io_domain)?;
    grid.select_lattice(io_domain, args.topology)?;
    if grid.lattice == Lattice::VisiumHex && args.extended {
        return Err(OrchestratorError::InvalidInput(
            "extended heightmaps require a square lattice; Visium hex supports 2D output",
        ));
    }
    if grid.lattice == Lattice::VisiumHex && args.bin_aggregate > 1 {
        return Err(OrchestratorError::InvalidInput(
            "square bin aggregation requires square coordinates",
        ));
    }
    let valid: Vec<bool> = io_domain.tissue_mask.iter().map(|b| *b).collect();
    let normalize =
        |fields: &mut [Vec<f32>], libsize: Option<&[f32]>| -> Result<(), OrchestratorError> {
            for values in fields {
                crate::pipeline::normalize::normalize_gene(
                    values,
                    libsize,
                    args.normalize,
                    args.target_sum,
                )?;
            }
            Ok(())
        };
    let pool_counts = args.bin_aggregate > 1 && args.bin_aggregation == BinAggregation::SumCounts;
    if !pool_counts {
        normalize(&mut per_gene, libsize.as_deref())?;
    }
    let (grid, mut valid, libsize, mut per_gene) = if args.bin_aggregate > 1 {
        apply_bin_aggregate(
            &grid,
            &valid,
            libsize.as_deref(),
            &per_gene,
            args.bin_aggregate,
            args.bin_aggregation,
        )?
    } else {
        (grid, valid, libsize, per_gene)
    };
    if pool_counts {
        normalize(&mut per_gene, libsize.as_deref())?;
    }
    if args.min_counts > 0.0 {
        let libsize = libsize
            .as_deref()
            .filter(|counts| counts.len() == valid.len())
            .ok_or(OrchestratorError::InvalidInput(
                "--min-counts requires total UMI counts aligned with the analysis bins",
            ))?;
        for (valid, &count) in valid.iter_mut().zip(libsize) {
            *valid &= count >= args.min_counts;
        }
    }
    let core_domain = grid.to_core_domain_with_mask(&valid)?;

    let needs_index = args.signal != SignalKind::Raw
        || args.spatial_stats
        || args.domains
        || args.colocalize.is_some();
    let analysis = needs_index
        .then(|| AnalysisIndex::new(&core_domain))
        .transpose()?;
    let panel = crate::pipeline::normalize::aggregate_panel(&per_gene, &valid, args.panel)?;
    let panel = kcore::Field::new(&core_domain, panel)?;
    let per_gene_fields = per_gene
        .iter()
        .map(|values| kcore::Field::new(&core_domain, values.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let cross_gradient = args.signal == SignalKind::CrossGradient;
    let transform = |field, reference| -> Result<Vec<f32>, OrchestratorError> {
        let mut values = compute_signal(
            args.signal,
            analysis.as_ref(),
            grid.lattice,
            field,
            reference,
            args.pre_smooth_sigma,
            args.fractal_window,
        )?;
        scale_spatial_signal(args.signal, grid.cell_step, &mut values);
        Ok(values)
    };
    let signal = if cross_gradient {
        let [first, second, ..] = per_gene_fields.as_slice() else {
            return Err(OrchestratorError::InvalidInput(
                "cross-gradient requires at least two values in --genes",
            ));
        };
        transform(first, Some(second))?
    } else {
        transform(&panel, None)?
    };
    let signal_dense = grid.scatter_observed(&signal, &valid)?;

    let mut per_gene_signal_dense = Vec::with_capacity(per_gene.len());
    for (name, field) in args.genes.iter().zip(&per_gene_fields) {
        let signal = transform(field, cross_gradient.then_some(&panel))?;
        per_gene_signal_dense.push((name.clone(), grid.scatter_observed(&signal, &valid)?));
    }
    let per_gene_ref: Vec<_> = args
        .genes
        .iter()
        .map(String::as_str)
        .zip(per_gene.iter().map(Vec::as_slice))
        .collect();
    let (stats, domains, coloc) =
        build_extras(&panel, analysis.as_ref(), &grid, args, &per_gene_ref)?;
    Ok(LoadedSignal {
        grid,
        signal_dense,
        per_gene_signal_dense,
        stats,
        domains,
        coloc,
    })
}

#[cfg(test)]
mod tests {
    use super::{apply_bin_aggregate, load_matrix_fields};
    use crate::{cli::BinAggregation, pipeline::grid::GridMapping};
    use kira_spatial_io::{BinsCsr, CoordSystem, Indptr, SpatialDomain};

    #[test]
    fn reads_compact_and_wide_csr_without_changing_fields() {
        for offsets in [Indptr::U32(vec![0, 2, 2, 3]), Indptr::U64(vec![0, 2, 2, 3])] {
            let csr = BinsCsr::new(offsets, vec![0, 2, 1], vec![2.0, 5.0, 9.0], 3, 3, 3, false);
            let (fields, totals) = load_matrix_fields(&csr, &[2, 1], 3).unwrap();
            assert_eq!(fields, [vec![5.0, 0.0, 0.0], vec![0.0, 0.0, 9.0]]);
            assert_eq!(totals, [7.0, 0.0, 9.0]);
        }
    }

    #[test]
    fn bin_aggregation_excludes_background_and_distinguishes_sums_from_means() {
        let domain = SpatialDomain::new(
            vec![0.0, 1.0, 0.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            Some(vec![0, 0, 1, 1]),
            Some(vec![0, 1, 0, 1]),
            vec![0, 1, 2, 3],
            [true, false, true, true].into_iter().collect(),
            CoordSystem::Pixel,
            1,
        )
        .unwrap();
        let grid = GridMapping::from_io_domain(&domain).unwrap();
        for (mode, expected) in [
            (BinAggregation::MeanNormalized, 3.0),
            (BinAggregation::SumCounts, 9.0),
        ] {
            let (_, valid, totals, values) = apply_bin_aggregate(
                &grid,
                &[true, false, true, true],
                Some(&[10.0, 1000.0, 50.0, 5.0]),
                &[vec![1.0, 100.0, 5.0, 3.0]],
                2,
                mode,
            )
            .unwrap();
            assert_eq!(valid, [true]);
            assert_eq!(totals.unwrap(), [65.0]);
            assert_eq!(values, [vec![expected]]);
        }
    }
}
