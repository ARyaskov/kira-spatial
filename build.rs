use std::{env, fs, path::PathBuf};

use serde::Deserialize;
use serde_json::{Value, json};

const LIBRARIES: [&str; 4] = [
    "kira-spatial-io",
    "kira-spatial-core",
    "kira-spatial-field",
    "kira-spatial-3d",
];

#[derive(Deserialize)]
struct Lockfile {
    package: Vec<Package>,
}

#[derive(Deserialize)]
struct Package {
    name: String,
    version: String,
    source: Option<String>,
    checksum: Option<String>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=Cargo.lock");
    println!("cargo::rerun-if-env-changed=KIRA_SPATIAL_LOCAL_CRATES");
    println!("cargo::rerun-if-env-changed=KIRA_SPATIAL_LIBRARY_REVISIONS");
    println!("cargo::rustc-check-cfg=cfg(kira_spatial_local_crates)");
    let local = env::var_os("KIRA_SPATIAL_LOCAL_CRATES").is_some_and(|value| value == "1");
    if local {
        println!("cargo::rustc-cfg=kira_spatial_local_crates");
    }
    let locked: Lockfile = toml::from_str(&fs::read_to_string("Cargo.lock")?)?;
    let revisions = env::var("KIRA_SPATIAL_LIBRARY_REVISIONS")
        .ok()
        .map(|raw| serde_json::from_str::<Value>(&raw))
        .transpose()?
        .unwrap_or(Value::Null);
    let libraries: Vec<_> = locked
        .package
        .into_iter()
        .filter(|package| LIBRARIES.contains(&package.name.as_str()))
        .map(|package| {
            let revision = package
                .source
                .is_none()
                .then(|| revisions.get(&package.name))
                .flatten();
            json!({
                "name": package.name,
                "version": package.version,
                "source": package.source,
                "checksum": package.checksum,
                "revision": revision,
            })
        })
        .collect();
    let build = json!({
        "mode": if local { "adjacent-checkouts" } else { "cargo" },
        "target": env::var("TARGET")?,
        "profile": env::var("PROFILE")?,
        "libraries": libraries,
    });
    let output = PathBuf::from(env::var_os("OUT_DIR").ok_or("missing OUT_DIR")?);
    fs::write(
        output.join("build-provenance.json"),
        serde_json::to_vec(&build)?,
    )?;
    Ok(())
}
