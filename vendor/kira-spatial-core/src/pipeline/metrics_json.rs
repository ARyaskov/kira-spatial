use crate::{CoreError, CoreResult};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

pub fn write_metrics_json(path: &Path, metrics: &BTreeMap<String, Value>) -> CoreResult<()> {
    for v in metrics.values() {
        validate_json_finite(v)?;
    }

    let mut map = Map::new();
    for (k, v) in metrics {
        map.insert(k.clone(), v.clone());
    }
    let value = Value::Object(map);

    let body = serde_json::to_string_pretty(&value).map_err(|_| CoreError::InvalidValue {
        what: "failed to serialize metrics json",
    })?;

    std::fs::write(path, body).map_err(|_| CoreError::Unsupported {
        what: "failed to write metrics json",
    })
}

fn validate_json_finite(value: &Value) -> CoreResult<()> {
    match value {
        Value::Null | Value::Bool(_) | Value::String(_) => Ok(()),
        Value::Number(n) => {
            if let Some(f) = n.as_f64()
                && !f.is_finite()
            {
                return Err(CoreError::InvalidValue {
                    what: "metrics json contains non-finite number",
                });
            }
            Ok(())
        }
        Value::Array(xs) => {
            for x in xs {
                validate_json_finite(x)?;
            }
            Ok(())
        }
        Value::Object(m) => {
            for x in m.values() {
                validate_json_finite(x)?;
            }
            Ok(())
        }
    }
}
