use std::time::Instant;

use kira_spatial_core as kcore;
use kira_spatial_io::{Dataset, LoadConfig};

use crate::cli::{RunArgs, SignalKind};
use crate::error::OrchestratorError;
use crate::feature_slice::{
    FeatureSliceCache, detect_feature_slice_paths, feature_slice_cache_path,
    load_feature_slice_cache, load_feature_slice_values_from_h5, load_or_build_feature_index,
    open_h5, write_feature_slice_cache,
};
use crate::pipeline::grid::GridMapping;
use crate::pipeline::log_timing;
use crate::pipeline::signal::{compute_signal, find_gene_id};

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

pub(crate) fn is_feature_slice_matrix_missing(err: &kira_spatial_io::SpatialIoError) -> bool {
    err.to_string().contains("missing /matrix/barcodes dataset")
}

/// Coarsen the grid by `factor` (N×N fine cells → one super-bin): per-gene
/// values are pooled by mean, the library size by sum, and a coarse bin is valid
/// if any of its fine bins was. Returns the coarse grid, core domain, validity
/// mask, (optional) library size, and pooled per-gene fields. This densifies
/// sparse HD bins and lifts the whole analysis to a compartment scale.
#[allow(clippy::type_complexity)]
fn apply_bin_aggregate(
    grid: &GridMapping,
    valid: &[bool],
    libsize: Option<&[f32]>,
    per_gene: &[Vec<f32>],
    factor: u32,
) -> Result<
    (
        GridMapping,
        kcore::SpatialDomain,
        Vec<bool>,
        Option<Vec<f32>>,
        Vec<Vec<f32>>,
    ),
    OrchestratorError,
> {
    let (coarse_grid, assign, n_coarse) = grid.coarsen_plan(factor)?;
    let mut counts = vec![0_u32; n_coarse];
    let mut coarse_valid = vec![false; n_coarse];
    for (i, &c) in assign.iter().enumerate() {
        counts[c as usize] += 1;
        if valid[i] {
            coarse_valid[c as usize] = true;
        }
    }
    let coarse_libsize = libsize.map(|ls| {
        let mut out = vec![0.0_f32; n_coarse];
        for (i, &c) in assign.iter().enumerate() {
            out[c as usize] += ls[i];
        }
        out
    });
    let mut coarse_per_gene = Vec::with_capacity(per_gene.len());
    for g in per_gene {
        let mut acc = vec![0.0_f32; n_coarse];
        for (i, &c) in assign.iter().enumerate() {
            acc[c as usize] += g[i];
        }
        for (c, a) in acc.iter_mut().enumerate() {
            if counts[c] > 0 {
                *a /= counts[c] as f32;
            }
        }
        coarse_per_gene.push(acc);
    }
    let coarse_domain = coarse_grid.to_core_domain_with_mask(&coarse_valid)?;
    eprintln!(
        "[bin-aggregate] factor {} -> {} coarse bins (from {} fine)",
        factor,
        n_coarse,
        assign.len()
    );
    Ok((
        coarse_grid,
        coarse_domain,
        coarse_valid,
        coarse_libsize,
        coarse_per_gene,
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

    let grid = GridMapping::from_io_domain(io_domain)?;
    let core_domain = grid.to_core_domain(io_domain)?;

    let mut core_indptr = Vec::with_capacity(io_expr.indptr.len());
    for i in 0..io_expr.indptr.len() {
        let p = io_expr.indptr.get(i);
        core_indptr.push(
            u32::try_from(p)
                .map_err(|_| OrchestratorError::InvalidInput("csr indptr does not fit u32"))?,
        );
    }
    let core_expr_view = kcore::BinMajorCsrView::new(
        io_expr.n_bins,
        io_expr.n_genes,
        &core_indptr,
        &io_expr.indices,
        &io_expr.data,
    );

    // Per-bin library sizes (total counts over ALL genes) for CPM normalization.
    let indptr_u64 = io_expr.indptr.to_u64_vec();
    let libsize = crate::pipeline::normalize::bin_library_sizes(&indptr_u64, &io_expr.data);

    // Build each requested gene's field in canonical bin order.
    let mut per_gene = Vec::<Vec<f32>>::with_capacity(args.genes.len());
    for gene in &args.genes {
        let gene_id = find_gene_id(features, gene)?;
        let gene_field = kcore::build_gene_field(
            &core_domain,
            &core_expr_view,
            gene_id,
            kcore::GeneFieldConfig::default(),
        )?;
        per_gene.push(gene_field.values().to_vec());
    }

    let result = analyze(args, io_domain, per_gene, Some(libsize));
    log_timing("dataset_path_total", t_total);
    result
}

pub(crate) fn compute_signal_dense_from_feature_slice(
    args: &RunArgs,
) -> Result<LoadedSignal, OrchestratorError> {
    let t_total = Instant::now();
    let Some(paths) = detect_feature_slice_paths(&args.h5) else {
        return Err(OrchestratorError::InvalidInputOwned(format!(
            "feature_slice.h5 layout not detected at {}",
            args.h5.display()
        )));
    };

    let mut genes = args.genes.iter();
    let first_gene = genes.next().ok_or(OrchestratorError::InvalidInput(
        "at least one gene is required in --genes",
    ))?;

    let cache_path = feature_slice_cache_path(&paths.parquet_path);
    eprintln!(
        "[timing] feature_slice_cache path={} exists={}",
        cache_path.display(),
        cache_path.is_file()
    );
    let cache = load_feature_slice_cache(&cache_path).ok();
    eprintln!("[timing] feature_slice_cache loaded={}", cache.is_some());

    let fallback_io_path = || compute_signal_dense_from_feature_slice_via_io(args);

    let (domain, summed, cache_for_rest, h5_and_index) = if let Some(cache) = cache {
        let t_fast = Instant::now();
        let h5 = open_h5(&paths.h5_path)?;
        let feature_index = match load_or_build_feature_index(&paths.h5_path, &h5) {
            Ok(v) => v,
            Err(_) => return fallback_io_path(),
        };
        let first_idx = *feature_index.get(first_gene).ok_or_else(|| {
            OrchestratorError::InvalidInputOwned(format!(
                "gene not found in /features/name: {first_gene}"
            ))
        })?;
        let domain = cache.domain.clone();
        let first_vals =
            load_feature_slice_values_from_h5(&h5, first_idx, domain.len(), &cache.coord_to_bin)?;
        log_timing("feature_slice_fast_first_gene", t_fast);
        (domain, first_vals, Some(cache), Some((h5, feature_index)))
    } else {
        let t_slow = Instant::now();
        let first =
            kira_spatial_io::load_feature_slice_gene(&args.h5, first_gene, LoadConfig::default())?;
        let built_cache = FeatureSliceCache::from_domain(&first.spatial_domain)?;
        if let Err(err) = write_feature_slice_cache(&cache_path, &built_cache) {
            eprintln!(
                "warning: failed writing feature-slice mmap cache {}: {}",
                cache_path.display(),
                err
            );
        }
        log_timing("feature_slice_io_first_gene", t_slow);
        let h5_and_index = match open_h5(&paths.h5_path)
            .and_then(|h5| load_or_build_feature_index(&paths.h5_path, &h5).map(|idx| (h5, idx)))
        {
            Ok(v) => Some(v),
            Err(err) => {
                eprintln!(
                    "warning: failed switching to fast path after cache build; staying io-only: {}",
                    err
                );
                None
            }
        };
        (
            first.spatial_domain,
            first.values,
            Some(built_cache),
            h5_and_index,
        )
    };
    let expected_len = summed.len();
    let mut per_gene_sparse = Vec::<Vec<f32>>::with_capacity(args.genes.len());
    per_gene_sparse.push(summed);

    // Per-bin library size (sum over all features) for CPM on the feature-slice
    // path; only the fast (H5 + coord-cache) branch can compute it.
    let mut libsize_opt: Option<Vec<f32>> = None;

    if let (Some(cache), Some((h5, feature_index))) = (cache_for_rest, h5_and_index) {
        for gene in genes {
            let t_gene = Instant::now();
            let idx = *feature_index.get(gene).ok_or_else(|| {
                OrchestratorError::InvalidInputOwned(format!(
                    "gene not found in /features/name: {gene}"
                ))
            })?;
            let values =
                load_feature_slice_values_from_h5(&h5, idx, domain.len(), &cache.coord_to_bin)?;
            per_gene_sparse.push(values);
            eprintln!(
                "[timing] feature_slice_fast_gene {} {:?}",
                gene,
                t_gene.elapsed()
            );
        }
        // Library size is needed for CPM normalization and/or the --min-counts QC mask.
        if args.normalize == crate::cli::NormalizeMode::CpmLog1p || args.min_counts > 0.0 {
            match crate::feature_slice::compute_feature_slice_library_sizes(
                &h5,
                feature_index.len(),
                domain.len(),
                &cache.coord_to_bin,
                &cache_path,
            ) {
                Ok(ls) => libsize_opt = Some(ls),
                Err(e) => eprintln!(
                    "warning: feature-slice library-size computation failed (CPM falls back to \
                     log1p; QC mask skipped): {e}"
                ),
            }
        }
    } else {
        for gene in genes {
            let t_gene = Instant::now();
            let loaded =
                kira_spatial_io::load_feature_slice_gene(&args.h5, gene, LoadConfig::default())?;
            if loaded.spatial_domain.len() != domain.len() || loaded.values.len() != expected_len {
                return Err(OrchestratorError::InvalidInput(
                    "feature-slice domains mismatch across requested genes",
                ));
            }
            per_gene_sparse.push(loaded.values);
            eprintln!(
                "[timing] feature_slice_io_gene {} {:?}",
                gene,
                t_gene.elapsed()
            );
        }
    }

    let result = analyze(args, &domain, per_gene_sparse, libsize_opt);
    log_timing("feature_slice_total", t_total);
    result
}

pub(crate) fn compute_signal_dense_from_feature_slice_via_io(
    args: &RunArgs,
) -> Result<LoadedSignal, OrchestratorError> {
    let t_total = Instant::now();
    eprintln!("[timing] fallback=io_only");
    let mut genes = args.genes.iter();
    let first_gene = genes.next().ok_or(OrchestratorError::InvalidInput(
        "at least one gene is required in --genes",
    ))?;
    let first =
        kira_spatial_io::load_feature_slice_gene(&args.h5, first_gene, LoadConfig::default())?;

    let summed = first.values;
    let domain = first.spatial_domain;
    let expected_len = summed.len();
    let mut per_gene_sparse = Vec::<Vec<f32>>::with_capacity(args.genes.len());
    per_gene_sparse.push(summed);

    for gene in genes {
        let loaded =
            kira_spatial_io::load_feature_slice_gene(&args.h5, gene, LoadConfig::default())?;
        if loaded.spatial_domain.len() != domain.len() || loaded.values.len() != expected_len {
            return Err(OrchestratorError::InvalidInput(
                "feature-slice domains mismatch across requested genes",
            ));
        }
        per_gene_sparse.push(loaded.values);
    }

    let result = analyze(args, &domain, per_gene_sparse, None);
    log_timing("feature_slice_io_total", t_total);
    result
}

fn analyze(
    args: &RunArgs,
    io_domain: &kira_spatial_io::SpatialDomain,
    mut per_gene: Vec<Vec<f32>>,
    libsize: Option<Vec<f32>>,
) -> Result<LoadedSignal, OrchestratorError> {
    let grid = GridMapping::from_io_domain(io_domain)?;
    let valid: Vec<bool> = io_domain.tissue_mask.iter().map(|b| *b).collect();
    for values in &mut per_gene {
        crate::pipeline::normalize::normalize_gene(
            values,
            libsize.as_deref(),
            args.normalize,
            args.target_sum,
        );
    }

    let (grid, core_domain, valid, libsize, per_gene) = if args.bin_aggregate > 1 {
        apply_bin_aggregate(
            &grid,
            &valid,
            libsize.as_deref(),
            &per_gene,
            args.bin_aggregate,
        )?
    } else {
        let core_domain = grid.to_core_domain(io_domain)?;
        (grid, core_domain, valid, libsize, per_gene)
    };

    let panel = crate::pipeline::normalize::aggregate_panel(&per_gene, &valid, args.panel)?;
    let panel = kcore::Field::new(&core_domain, panel)?;
    let per_gene_fields = per_gene
        .iter()
        .map(|values| kcore::Field::new(&core_domain, values.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let cross_gradient = args.signal == SignalKind::CrossGradient;
    let transform = |field, reference| {
        compute_signal(
            args.signal,
            &core_domain,
            field,
            reference,
            args.pre_smooth_sigma,
            args.fractal_window,
        )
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
    let signal_dense = grid.scatter_to_dense(&signal)?;

    let mut per_gene_signal_dense = Vec::with_capacity(per_gene.len());
    for (name, field) in args.genes.iter().zip(&per_gene_fields) {
        let signal = transform(field, cross_gradient.then_some(&panel))?;
        per_gene_signal_dense.push((name.clone(), grid.scatter_to_dense(&signal)?));
    }
    let per_gene_ref: Vec<_> = args
        .genes
        .iter()
        .map(String::as_str)
        .zip(per_gene.iter().map(Vec::as_slice))
        .collect();
    let (stats, domains, coloc) = build_extras(
        &panel,
        &core_domain,
        &grid,
        args,
        &per_gene_ref,
        libsize.as_deref(),
    )?;
    Ok(LoadedSignal {
        grid,
        signal_dense,
        per_gene_signal_dense,
        stats,
        domains,
        coloc,
    })
}
