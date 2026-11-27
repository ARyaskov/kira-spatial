use crate::error::OrchestratorError;

#[derive(Clone, Copy)]
pub(crate) struct FeatureKey<'a> {
    pub(crate) id: &'a str,
    pub(crate) name: &'a str,
    pub(crate) feature_type: &'a str,
}

pub(crate) fn resolve_feature<'a>(
    query: &str,
    features: impl Iterator<Item = FeatureKey<'a>> + Clone,
) -> Result<usize, OrchestratorError> {
    let by_id = matching_feature(query, features.clone(), |feature| feature.id == query)?;
    if let Some(index) = by_id {
        return Ok(index);
    }
    if let Some((feature_type, id)) = query.split_once(':')
        && let Some(index) = matching_feature(query, features.clone(), |feature| {
            feature.feature_type == feature_type && feature.id == id
        })?
    {
        return Ok(index);
    }
    matching_feature(query, features, |feature| feature.name == query)?
        .ok_or_else(|| OrchestratorError::InvalidInputOwned(format!("feature not found: {query}")))
}

fn matching_feature<'a>(
    query: &str,
    features: impl Iterator<Item = FeatureKey<'a>>,
    matches: impl Fn(FeatureKey<'a>) -> bool,
) -> Result<Option<usize>, OrchestratorError> {
    let mut found = features
        .enumerate()
        .filter(|&(_, feature)| matches(feature));
    let Some((index, first)) = found.next() else {
        return Ok(None);
    };
    let Some((_, second)) = found.next() else {
        return Ok(Some(index));
    };
    let candidates = [first, second]
        .into_iter()
        .chain(found.map(|(_, feature)| feature))
        .map(|key| format!("{}:{}", key.feature_type, key.id))
        .collect::<Vec<_>>()
        .join(", ");
    Err(OrchestratorError::InvalidInputOwned(format!(
        "ambiguous feature {query:?}; select a unique feature ID or type:ID ({candidates})"
    )))
}

#[cfg(test)]
mod tests {
    use super::{FeatureKey, resolve_feature};

    #[test]
    fn stable_identifiers_disambiguate_shared_symbols() {
        let features = [
            FeatureKey {
                id: "id1",
                name: "SHARED",
                feature_type: "Gene Expression",
            },
            FeatureKey {
                id: "id2",
                name: "SHARED",
                feature_type: "Gene Expression",
            },
            FeatureKey {
                id: "id2",
                name: "Protein",
                feature_type: "Antibody Capture",
            },
        ];
        assert_eq!(resolve_feature("id1", features.into_iter()).unwrap(), 0);
        assert_eq!(
            resolve_feature("Antibody Capture:id2", features.into_iter()).unwrap(),
            2
        );
        assert!(
            resolve_feature("SHARED", features.into_iter())
                .unwrap_err()
                .to_string()
                .contains("id1")
        );
        assert!(resolve_feature("id2", features.into_iter()).is_err());
    }
}
