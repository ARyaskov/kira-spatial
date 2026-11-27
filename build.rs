fn main() {
    println!("cargo::rerun-if-env-changed=KIRA_SPATIAL_LOCAL_CRATES");
    println!("cargo::rustc-check-cfg=cfg(kira_spatial_local_crates)");
    if std::env::var_os("KIRA_SPATIAL_LOCAL_CRATES").is_some_and(|value| value == "1") {
        println!("cargo::rustc-cfg=kira_spatial_local_crates");
    }
}
