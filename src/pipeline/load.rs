use std::time::Instant;

use kira_spatial_core as kcore;
use kira_spatial_io::{BinsCsr, Dataset, FeatureRow, Indptr};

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
    pub(crate) analysis_input_digest: String,
    pub(crate) source_xy_units: &'static str,
    pub(crate) grid: GridMapping,
    pub(crate) signal_dense: Vec<f32>,
    pub(crate) per_gene_signal_dense: Vec<(String, Vec<f32>)>,
    pub(crate) stats: Option<SpatialStatsArtifacts>,
    pub(crate) domains: Option<DomainArtifacts>,
    pub(crate) coloc: Option<ColocalizeArtifacts>,
}

type CoarsenedFields = (
    GridMapping,
    Vec<bool>,
    Option<Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<u32>,
);

/// Coarsen during analysis using measured tissue bins only.
fn apply_bin_aggregate(
    grid: &GridMapping,
    valid: &[bool],
    libsize: Option<&[f32]>,
    per_gene: &[Vec<f32>],
    args: &RunArgs,
    resident_csr: usize,
) -> Result<CoarsenedFields, OrchestratorError> {
    let factor = args.bin_aggregate;
    let mode = args.bin_aggregation;
    let grid_cell_bytes = 2 * size_of::<u32>() + size_of::<usize>();
    let fine_bytes = resident_csr
        .saturating_add(field_bytes(valid.len(), per_gene.len(), libsize.is_some()))
        .saturating_add(
            valid
                .len()
                .saturating_mul(grid_cell_bytes + size_of::<bool>()),
        );
    let assignment_bytes = valid.len().saturating_mul(size_of::<u32>());
    // Allow for hash buckets, control bytes and overlap while the table grows.
    let plan_bytes_per_bin =
        grid_cell_bytes + size_of::<usize>() + 4 * (size_of::<(u32, u32, u32)>() + 1);
    enforce_budget(
        args,
        "bin aggregation plan and retained fine fields",
        fine_bytes.saturating_add(assignment_bytes).saturating_add(
            grid.coarse_bin_bound(factor)
                .saturating_mul(plan_bytes_per_bin),
        ),
    )?;
    let (coarse_grid, assign, n_coarse) = grid.coarsen_plan(factor)?;
    let coarse_bytes = field_bytes(n_coarse, per_gene.len(), libsize.is_some()).saturating_add(
        n_coarse.saturating_mul(grid_cell_bytes + size_of::<u32>() + size_of::<bool>()),
    );
    enforce_budget(
        args,
        "bin aggregation fields and retained fine fields",
        fine_bytes
            .saturating_add(assignment_bytes)
            .saturating_add(coarse_bytes),
    )?;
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
    Ok((
        coarse_grid,
        coarse_valid,
        coarse_libsize,
        coarse_per_gene,
        assign,
    ))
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
    let library_features = if requires_raw_totals(args) {
        if io_expr.normalized {
            return Err(OrchestratorError::InvalidInput(
                "count QC and library-size normalization require an unnormalized matrix",
            ));
        }
        Some(library_features(features, &gene_ids)?)
    } else {
        None
    };
    let csr_bytes = resident_csr_bytes(io_expr);
    let projection_bytes = field_bytes(io_domain.len(), gene_ids.len(), library_features.is_some());
    enforce_budget(
        args,
        "matrix projection and resident CSR",
        csr_bytes.saturating_add(projection_bytes),
    )?;
    let (per_gene, libsize) = load_matrix_fields(
        io_expr,
        &gene_ids,
        io_domain.len(),
        library_features.as_deref(),
    )?;

    let result = analyze(
        args,
        io_domain,
        per_gene,
        libsize,
        csr_bytes,
        Some(dataset.metadata_json()),
        dataset.observation_barcodes(),
    );
    log_timing("dataset_path_total", t_total);
    result
}

fn requires_raw_totals(args: &RunArgs) -> bool {
    args.normalize == NormalizeMode::CpmLog1p || args.min_counts > 0.0
}

fn library_features(
    features: &[FeatureRow],
    selected: &[u32],
) -> Result<Vec<bool>, OrchestratorError> {
    let Some(first) = selected.first() else {
        return Err(OrchestratorError::InvalidInput(
            "select at least one feature",
        ));
    };
    let assay = &features[*first as usize].feature_type;
    if selected
        .iter()
        .any(|&id| features[id as usize].feature_type != *assay)
    {
        return Err(OrchestratorError::InvalidInput(
            "library-size normalization and count QC require a single feature type; analyze feature types separately",
        ));
    }
    if assay.is_empty()
        && features
            .iter()
            .any(|feature| !feature.feature_type.is_empty())
    {
        return Err(OrchestratorError::InvalidInput(
            "selected features have unknown types in a mixed-feature matrix",
        ));
    }
    Ok(features
        .iter()
        .map(|feature| feature.feature_type == *assay)
        .collect())
}

type MatrixFields = (Vec<Vec<f32>>, Option<Vec<f32>>);

fn load_matrix_fields(
    expr: &BinsCsr,
    gene_ids: &[u32],
    n_bins: usize,
    library_features: Option<&[bool]>,
) -> Result<MatrixFields, OrchestratorError> {
    if n_bins != expr.n_bins as usize || expr.indptr.len() != n_bins + 1 {
        return Err(OrchestratorError::InvalidInput(
            "CSR bin count does not match the spatial domain",
        ));
    }
    let mut per_gene = vec![vec![0.0; n_bins]; gene_ids.len()];
    let mut libsize = library_features.map(|mask| (mask, Vec::with_capacity(n_bins)));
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
        if let Some((features, totals)) = &mut libsize {
            let mut total = 0.0_f64;
            for (&id, &value) in indices.iter().zip(values) {
                let keep = features
                    .get(id as usize)
                    .ok_or(OrchestratorError::InvalidInput(
                        "CSR feature index is outside the feature table",
                    ))?;
                if *keep {
                    total += f64::from(value);
                }
            }
            totals.push(total as f32);
        }
    }
    Ok((per_gene, libsize.map(|(_, totals)| totals)))
}

pub(crate) fn compute_signal_dense_from_feature_slice(
    args: &RunArgs,
    input: &crate::feature_slice::FeatureSliceInput,
) -> Result<LoadedSignal, OrchestratorError> {
    let require_library_sizes = requires_raw_totals(args);
    let loaded = crate::feature_slice::load_slices(
        input,
        &args.genes,
        require_library_sizes,
        args.memory_budget_mb,
    )?;
    analyze(
        args,
        &loaded.domain,
        loaded.values,
        loaded.library_sizes,
        0,
        None,
        None,
    )
}

fn analyze(
    args: &RunArgs,
    io_domain: &kira_spatial_io::SpatialDomain,
    mut per_gene: Vec<Vec<f32>>,
    libsize: Option<Vec<f32>>,
    resident_csr: usize,
    metadata: Option<&serde_json::Value>,
    barcodes: Option<&[String]>,
) -> Result<LoadedSignal, OrchestratorError> {
    let analysis_input_digest =
        super::manifest::analysis_input_digest(io_domain, &per_gene, libsize.as_deref());
    let mut grid = GridMapping::from_io_domain(io_domain)?;
    let topology = match metadata.and_then(|meta| meta["tenx"]["spatial_topology"].as_str()) {
        Some("visium_hex") => Some(Lattice::VisiumHex),
        Some("square") => Some(Lattice::Square),
        _ => None,
    };
    grid.select_lattice(io_domain, args.topology, topology)?;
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
        let (coarse, mask, totals, fields, assignment) = apply_bin_aggregate(
            &grid,
            &valid,
            libsize.as_deref(),
            &per_gene,
            args,
            resident_csr,
        )?;
        if args.export_observations {
            super::observations::write_sources(
                &args.out_dir,
                io_domain,
                barcodes,
                &coarse,
                &assignment,
            )?;
        }
        (coarse, mask, totals, fields)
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
    check_analysis_budget(args, &grid, valid.len(), per_gene.len(), resident_csr)?;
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
    let pair = args.cross_gradient_indices()?;
    let against_panel = args.signal == SignalKind::CrossGradientPanel;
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
    let mut signal = match pair {
        Some([first, second]) => {
            transform(&per_gene_fields[first], Some(&per_gene_fields[second]))?
        }
        None if against_panel => vec![0.0; valid.len()],
        None => transform(&panel, None)?,
    };
    let mut per_gene_signal_dense = Vec::new();
    if pair.is_none() {
        per_gene_signal_dense.reserve(per_gene.len());
        for (name, field) in args.genes.iter().zip(&per_gene_fields) {
            let values = transform(field, against_panel.then_some(&panel))?;
            if against_panel {
                for (mean, &value) in signal.iter_mut().zip(&values) {
                    *mean += value / per_gene_fields.len() as f32;
                }
            }
            per_gene_signal_dense.push((name.clone(), grid.scatter_observed(&values, &valid)?));
        }
    }
    let signal_dense = grid.scatter_observed(&signal, &valid)?;
    let per_gene_ref: Vec<_> = args
        .genes
        .iter()
        .map(String::as_str)
        .zip(per_gene.iter().map(Vec::as_slice))
        .collect();
    let (stats, domains, coloc) =
        build_extras(&panel, analysis.as_ref(), &grid, args, &per_gene_ref)?;
    let loaded = LoadedSignal {
        analysis_input_digest,
        source_xy_units: super::observations::coordinate_units(io_domain),
        grid,
        signal_dense,
        per_gene_signal_dense,
        stats,
        domains,
        coloc,
    };
    if args.export_observations {
        super::observations::write_observations(
            args,
            &loaded,
            io_domain,
            barcodes,
            &valid,
            analysis.as_ref(),
            panel.values(),
        )?;
    }
    Ok(loaded)
}

fn check_analysis_budget(
    args: &RunArgs,
    grid: &GridMapping,
    observations: usize,
    fields: usize,
    resident_csr: usize,
) -> Result<(), OrchestratorError> {
    // Count retained fields, their core copies and a one-field rendering buffer.
    let sparse_bytes =
        observations.saturating_mul(32_usize.saturating_add(fields.saturating_mul(8)));
    let cells = grid.nx.saturating_mul(grid.ny);
    let maps = 3
        + usize::from(args.spatial_stats) * 5
        + usize::from(args.domains)
        + usize::from(args.colocalize.is_some()) * 2;
    let dense_bytes = cells.saturating_mul(4_usize.saturating_mul(fields.saturating_add(maps)));
    enforce_budget(
        args,
        "dense analysis buffers and resident CSR",
        resident_csr
            .saturating_add(sparse_bytes)
            .saturating_add(dense_bytes),
    )
}

fn field_bytes(bins: usize, fields: usize, totals: bool) -> usize {
    bins.saturating_mul(fields.saturating_add(usize::from(totals)))
        .saturating_mul(size_of::<f32>())
        .saturating_add(fields.saturating_mul(size_of::<Vec<f32>>()))
}

fn resident_csr_bytes(matrix: &BinsCsr) -> usize {
    let offsets = match &matrix.indptr {
        Indptr::U32(values) => values.capacity().saturating_mul(size_of::<u32>()),
        Indptr::U64(values) => values.capacity().saturating_mul(size_of::<u64>()),
    };
    offsets
        .saturating_add(matrix.indices.capacity().saturating_mul(size_of::<u32>()))
        .saturating_add(matrix.data.capacity().saturating_mul(size_of::<f32>()))
}

fn enforce_budget(args: &RunArgs, stage: &str, estimated: usize) -> Result<(), OrchestratorError> {
    let budget = args.memory_budget_mb.saturating_mul(1024 * 1024);
    if estimated > budget {
        return Err(OrchestratorError::InvalidInputOwned(format!(
            "{stage} require an estimated {estimated} bytes; configured memory budget is {budget} bytes"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{apply_bin_aggregate, library_features, load_matrix_fields};
    use crate::{cli::BinAggregation, pipeline::grid::GridMapping};
    use kira_spatial_io::{BinsCsr, CoordSystem, FeatureRow, Indptr, SpatialDomain};

    #[test]
    fn reads_compact_and_wide_csr_without_changing_fields() {
        for offsets in [Indptr::U32(vec![0, 2, 2, 3]), Indptr::U64(vec![0, 2, 2, 3])] {
            let csr = BinsCsr::new(offsets, vec![0, 2, 1], vec![2.0, 5.0, 9.0], 3, 3, 3, false);
            let (fields, totals) = load_matrix_fields(&csr, &[2, 1], 3, Some(&[true; 3])).unwrap();
            assert_eq!(fields, [vec![5.0, 0.0, 0.0], vec![0.0, 0.0, 9.0]]);
            assert_eq!(totals.unwrap(), [7.0, 0.0, 9.0]);
        }
    }

    #[test]
    fn library_size_stays_within_the_selected_assay() {
        let features = ["Gene Expression", "Antibody Capture", "Gene Expression"]
            .into_iter()
            .enumerate()
            .map(|(id, kind)| {
                FeatureRow::new(id as u32, id.to_string(), id.to_string(), kind.to_owned())
            })
            .collect::<Vec<_>>();
        let csr = BinsCsr::new(
            Indptr::U32(vec![0, 3]),
            vec![0, 1, 2],
            vec![2.0, 100.0, 3.0],
            1,
            3,
            3,
            false,
        );
        let mask = library_features(&features, &[0]).unwrap();
        let (fields, totals) = load_matrix_fields(&csr, &[0], 1, Some(&mask)).unwrap();
        assert_eq!(fields, [vec![2.0]]);
        assert_eq!(totals, Some(vec![5.0]));
        assert!(library_features(&features, &[0, 1]).is_err());
        assert_eq!(load_matrix_fields(&csr, &[0, 1], 1, None).unwrap().1, None);
    }

    #[test]
    fn bin_aggregation_excludes_background_and_distinguishes_sums_from_means() {
        use crate::cli::{Cli, Command};
        use clap::Parser;

        let Cli {
            cmd: Command::Run(mut args),
        } = Cli::parse_from([
            "kira-spatial",
            "run",
            "--input",
            "fixture",
            "--out-dir",
            "out",
            "--genes",
            "A",
            "--bin-aggregate",
            "2",
        ]);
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
            args.bin_aggregation = mode;
            let (_, valid, totals, values, _) = apply_bin_aggregate(
                &grid,
                &[true, false, true, true],
                Some(&[10.0, 1000.0, 50.0, 5.0]),
                &[vec![1.0, 100.0, 5.0, 3.0]],
                &args,
                0,
            )
            .unwrap();
            assert_eq!(valid, [true]);
            assert_eq!(totals.unwrap(), [65.0]);
            assert_eq!(values, [vec![expected]]);
        }
    }
}
