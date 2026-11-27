use std::collections::HashSet;
use std::io::BufRead;
use std::path::Path;

use crate::error::{IoPathExt, SpatialIoError};
use crate::input::util::open_text_maybe_gz;
use crate::model::features::{FeatureRow, FeatureTable};

/// Raw feature row parsed from `features.tsv`.
#[derive(Debug, Clone)]
pub(crate) struct FeatureRowRaw {
    /// Stable upstream feature identifier (column 0; typically Ensembl gene id).
    pub feature_id: String,
    /// Raw gene name (column 1).
    pub gene_name: String,
    /// Raw feature type string (column 2; defaults to "Gene Expression" if absent).
    pub feature_type: String,
}

/// Canonicalized feature-table build result.
#[derive(Debug, Clone)]
pub(crate) struct FeatureBuildResult {
    /// Canonical feature table.
    pub table: FeatureTable,
    /// Mapping from file-order feature index to canonical `gene_id`.
    pub old_to_new: Vec<u32>,
}

/// Loads raw feature rows from `features.tsv(.gz)`.
pub(crate) fn load_feature_rows(path: &Path) -> Result<Vec<FeatureRowRaw>, SpatialIoError> {
    let reader = open_text_maybe_gz(path)?;
    let mut out = Vec::new();

    for (lineno, line) in reader.lines().enumerate() {
        let line = line.io_path(path)?;
        let mut cols = line.split('\t');
        let feature_id = cols.next().unwrap_or_default().to_string();
        let gene_name = cols.next().unwrap_or_default().to_string();
        let feature_type = cols.next().unwrap_or_default().to_string();

        if gene_name.is_empty() {
            return Err(SpatialIoError::UnsupportedFormat(format!(
                "features.tsv row {} missing gene_name",
                lineno + 1
            )));
        }

        let feature_type = if feature_type.is_empty() {
            "Gene Expression".to_string()
        } else {
            feature_type
        };

        out.push(FeatureRowRaw {
            feature_id,
            gene_name,
            feature_type,
        });
    }

    Ok(out)
}

/// Sort by symbol, type and upstream feature ID.
pub(crate) fn build_feature_table(
    rows: Vec<FeatureRowRaw>,
) -> Result<FeatureBuildResult, SpatialIoError> {
    let mut indexed: Vec<(usize, FeatureRowRaw)> = rows.into_iter().enumerate().collect();
    indexed.sort_by(|(_, a), (_, b)| {
        (&a.gene_name, &a.feature_type, &a.feature_id).cmp(&(
            &b.gene_name,
            &b.feature_type,
            &b.feature_id,
        ))
    });
    {
        let mut seen = HashSet::with_capacity(indexed.len());
        for (_, raw) in &indexed {
            let has_id = !raw.feature_id.is_empty();
            let identity = if has_id {
                &raw.feature_id
            } else {
                &raw.gene_name
            };
            if !seen.insert((&raw.feature_type, has_id, identity)) {
                return Err(SpatialIoError::DuplicateGene(format!(
                    "{}:{identity}",
                    raw.feature_type,
                )));
            }
        }
    }

    let mut out = Vec::with_capacity(indexed.len());
    let mut old_to_new = vec![0_u32; indexed.len()];

    for (new_id, (old_idx, raw)) in indexed.into_iter().enumerate() {
        old_to_new[old_idx] = new_id as u32;
        out.push(FeatureRow {
            gene_id: new_id as u32,
            feature_id: raw.feature_id,
            gene_name: raw.gene_name,
            feature_type: raw.feature_type,
        });
    }

    Ok(FeatureBuildResult {
        table: FeatureTable::new(out),
        old_to_new,
    })
}
