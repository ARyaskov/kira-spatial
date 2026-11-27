use std::{env, fs, path::PathBuf};

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;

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

fn hash_tree(hash: &mut Sha256, root: &Path, path: &Path) -> std::io::Result<()> {
    if path.is_dir() {
        let mut entries = fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
        entries.sort_unstable_by_key(|entry| entry.file_name());
        for entry in entries {
            hash_tree(hash, root, &entry.path())?;
        }
    } else {
        let relative = path.strip_prefix(root).expect("path is in crate");
        let name = relative.to_string_lossy().replace('\\', "/");
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update(Sha256::digest(fs::read(path)?));
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=Cargo.lock");
    println!("cargo::rerun-if-changed=vendor");
    println!("cargo::rerun-if-env-changed=KIRA_SPATIAL_LIBRARY_REVISIONS");
    let locked: Lockfile = toml::from_str(&fs::read_to_string("Cargo.lock")?)?;
    let revisions = env::var("KIRA_SPATIAL_LIBRARY_REVISIONS")
        .ok()
        .map(|raw| serde_json::from_str::<Value>(&raw))
        .transpose()?
        .unwrap_or(Value::Null);
    let adjacent = !revisions.is_null();
    let bases: Value = serde_json::from_str(&fs::read_to_string("vendor/revisions.json")?)?;
    let libraries = locked
        .package
        .into_iter()
        .filter(|package| LIBRARIES.contains(&package.name.as_str()))
        .map(|package| {
            let revision = if package.source.is_some() {
                Value::Null
            } else if adjacent {
                revisions[&package.name].clone()
            } else {
                let root = Path::new("vendor").join(&package.name);
                let mut hash = Sha256::new();
                hash_tree(&mut hash, &root, &root.join("Cargo.toml"))?;
                hash_tree(&mut hash, &root, &root.join("src"))?;
                json!({
                    "git_revision": bases[&package.name],
                    "source_sha256": format!("{:x}", hash.finalize()),
                })
            };
            Ok::<_, std::io::Error>(json!({
                "name": package.name,
                "version": package.version,
                "source": package.source,
                "checksum": package.checksum,
                "revision": revision,
            }))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let build = json!({
        "mode": if adjacent { "adjacent-checkouts" } else { "bundled-sources" },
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
