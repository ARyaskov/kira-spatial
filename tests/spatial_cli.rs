use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use hdf5::types::VarLenUnicode;
use serde_json::Value;

// Avoid spawning a CLI process while another test holds an HDF5 fixture open.
static HDF5_FIXTURE: Mutex<()> = Mutex::new(());

struct FixtureDir(PathBuf);

impl FixtureDir {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("kira-spatial-cli-{}-{stamp}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for FixtureDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_checkerboard_matrix(root: &Path) {
    let strings = |values: &[&str]| {
        values
            .iter()
            .map(|value| value.parse::<VarLenUnicode>().unwrap())
            .collect::<Vec<_>>()
    };
    let h5 = hdf5::File::create(root.join("matrix.h5")).unwrap();
    let matrix = h5.create_group("matrix").unwrap();
    let features = matrix.create_group("features").unwrap();
    matrix
        .new_dataset_builder()
        .with_data(&strings(&["b4", "b1", "b3", "b2"]))
        .create("barcodes")
        .unwrap();
    features
        .new_dataset_builder()
        .with_data(&strings(&["B", "A"]))
        .create("name")
        .unwrap();
    features
        .new_dataset_builder()
        .with_data(&strings(&["Gene Expression"; 2]))
        .create("feature_type")
        .unwrap();
    matrix
        .new_dataset_builder()
        .with_data(&[2_u32, 4])
        .create("shape")
        .unwrap();
    matrix
        .new_dataset_builder()
        .with_data(&[0_u32, 2, 4, 4, 4])
        .create("indptr")
        .unwrap();
    matrix
        .new_dataset_builder()
        .with_data(&[0_u32, 1, 0, 1])
        .create("indices")
        .unwrap();
    matrix
        .new_dataset_builder()
        .with_data(&[1_u32; 4])
        .create("data")
        .unwrap();

    fs::create_dir(root.join("spatial")).unwrap();
    fs::write(
        root.join("spatial/tissue_positions.csv"),
        "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n\
         b2,1,0,1,10,20\nb3,1,1,0,20,10\nb1,1,0,0,10,10\nb4,1,1,1,20,20\n",
    )
    .unwrap();
}

fn artifact(out: &Path, name: &str) -> PathBuf {
    let index: Value = serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
    out.join(index["artifact_dir"].as_str().unwrap()).join(name)
}

#[test]
fn matrix_run_writes_gene_maps_and_panel_statistics() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    write_checkerboard_matrix(&fixture.0);
    let out_dir = fixture.0.join("out");
    let output = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
        .arg("run")
        .arg("--h5")
        .arg(fixture.0.join("matrix.h5"))
        .arg("--out-dir")
        .arg(&out_dir)
        .args([
            "--genes",
            "A,B",
            "--signal",
            "raw",
            "--normalize",
            "none",
            "--panel",
            "module-score",
            "--spatial-stats",
            "--colocalize",
            "A,B",
            "--neighbor-radius",
            "2",
            "--stats-permutations",
            "19",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stats: Value =
        serde_json::from_slice(&fs::read(artifact(&out_dir, "spatial_stats.json")).unwrap())
            .unwrap();
    assert_eq!(stats["n_valid"], 4);
    assert_eq!(stats["weight_sum"], 8.0);
    assert!((stats["global_moran_i"].as_f64().unwrap() + 1.0).abs() < 1e-8);
    let coloc: Value =
        serde_json::from_slice(&fs::read(artifact(&out_dir, "colocalize.json")).unwrap()).unwrap();
    assert_eq!(coloc["neighbor_mode"], "euclidean_disk");
    assert_eq!(coloc["weight_sum"], 12.0);
    assert_eq!(coloc["weight_transform"], "binary");
    assert!((coloc["global_bivariate_moran_r"].as_f64().unwrap() + 1.0 / 3.0).abs() < 1e-8);
    for name in ["gene.A.webp", "gene.B.webp"] {
        let map = image::open(artifact(&out_dir, name)).unwrap();
        assert_eq!((map.width(), map.height()), (2, 2));
    }
}

#[test]
fn cached_binary_preserves_analysis_output() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    write_checkerboard_matrix(&fixture.0);
    let matrix = fixture.0.join("matrix.h5");
    let binary = fixture.0.join("matrix.kira-spatial.bin");
    let dataset =
        kira_spatial_io::Dataset::open_h5(&matrix, kira_spatial_io::LoadConfig::default()).unwrap();
    dataset.export_kira_bin(&binary).unwrap();

    let run = |input: &Path, output: &str| {
        let out = fixture.0.join(output);
        let result = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
            .args(["run", "--input"])
            .arg(input)
            .arg("--out-dir")
            .arg(&out)
            .args([
                "--genes",
                "A",
                "--normalize",
                "none",
                "--signal",
                "raw",
                "--export-observations",
            ])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let image = fs::read(artifact(&out, "gene.A.webp")).unwrap();
        let manifest: Value =
            serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
        let libraries = manifest["build"]["libraries"].as_array().unwrap();
        assert_eq!(libraries.len(), 4);
        for lib in libraries {
            if lib["source"].is_null() {
                assert_eq!(lib["revision"]["git_revision"].as_str().unwrap().len(), 40);
                assert_eq!(lib["revision"]["source_sha256"].as_str().unwrap().len(), 64);
            } else {
                assert_eq!(lib["checksum"].as_str().unwrap().len(), 64);
            }
        }
        let digest = manifest["input"]["analysis_input_digest"].as_str().unwrap();
        assert!(digest.starts_with("blake3:"));
        assert_eq!(digest.len(), 71);
        (
            image,
            digest.to_owned(),
            fs::read(artifact(&out, "observations.tsv")).unwrap(),
        )
    };
    let direct = run(&matrix, "direct");
    assert_eq!(direct, run(&binary, "cached"));
    let original_size = fs::metadata(&matrix).unwrap().len();
    {
        let file = hdf5::File::open_rw(&matrix).unwrap();
        file.dataset("matrix/data")
            .unwrap()
            .write(&[1_u32, 2, 1, 1])
            .unwrap();
    }
    assert_eq!(fs::metadata(&matrix).unwrap().len(), original_size);
    assert_ne!(direct.1, run(&matrix, "modified").1);
}

fn write_slice_group(group: &hdf5::Group, rows: &[u32], cols: &[u32], counts: &[u32]) {
    for (name, data) in [("row", rows), ("col", cols), ("data", counts)] {
        group
            .new_dataset_builder()
            .with_data(data)
            .create(name)
            .unwrap();
    }
}

#[test]
fn feature_slice_reuses_total_umis_and_preserves_known_zero_features() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    let path = fixture.0.join("sample_feature_slice.h5");
    {
        let file = hdf5::File::create(&path).unwrap();
        let features = file.create_group("features").unwrap();
        for (name, strings) in [
            ("name", ["Zero", "Expressed"]),
            ("id", ["id_zero", "id_expr"]),
        ] {
            let values = strings.map(|value| value.parse::<VarLenUnicode>().unwrap());
            features
                .new_dataset_builder()
                .with_data(&values)
                .create(name)
                .unwrap();
        }
        let slices = file.create_group("feature_slices").unwrap();
        write_slice_group(
            &slices.create_group("1").unwrap(),
            &[0, 1],
            &[0, 1],
            &[1, 1],
        );
        let mask = file
            .create_group("masks")
            .unwrap()
            .create_group("filtered")
            .unwrap();
        write_slice_group(&mask, &[1, 0, 0, 1], &[1, 0, 1, 0], &[1; 4]);
        let total = file
            .create_group("umis")
            .unwrap()
            .create_group("total")
            .unwrap();
        write_slice_group(&total, &[0, 0, 1, 1], &[0, 1, 0, 1], &[4; 4]);
    }

    {
        let file = hdf5::File::open(&path).unwrap();
        assert!(
            file.link_exists("feature_slices"),
            "{:?}",
            file.member_names()
        );
        assert!(file.group("masks").unwrap().link_exists("filtered"));
    }
    let run = |name: &str| {
        let out_dir = fixture.0.join(name);
        let output = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
            .args(["run", "--h5"])
            .arg(&path)
            .arg("--out-dir")
            .arg(&out_dir)
            .args([
                "--genes",
                "id_zero,Expressed",
                "--signal",
                "raw",
                "--min-counts",
                "3",
                "--spatial-stats",
                "--stats-permutations",
                "19",
                "--export-observations",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(artifact(&out_dir, "gene.id_zero.webp").is_file());
        let observations = fs::read_to_string(artifact(&out_dir, "observations.tsv")).unwrap();
        assert!(
            observations
                .lines()
                .skip(1)
                .any(|row| row.starts_with("bin:0:0\t\t0\t0\t"))
        );
        fs::read(artifact(&out_dir, "spatial_stats.json")).unwrap()
    };
    let fresh = run("fresh");
    fs::write(
        fixture.0.join("barcode_mappings.kira_spatial.libsize"),
        b"stale",
    )
    .unwrap();
    fs::write(path.with_extension("features.index.cache.json"), b"stale").unwrap();
    assert_eq!(run("with_old_sidecars"), fresh);
    let stats: Value = serde_json::from_slice(&fresh).unwrap();
    assert_eq!(stats["n_valid"], 4);
    assert!((stats["global_moran_i"].as_f64().unwrap() + 1.0).abs() < 1e-8);
    {
        let h5 = hdf5::File::open_rw(&path).unwrap();
        h5.dataset("masks/filtered/col")
            .unwrap()
            .write(&[1_u32, 0, 90_000, 0])
            .unwrap();
    }
    let limited_out = fixture.0.join("limited");
    let limited = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
        .args(["run", "--input"])
        .arg(&path)
        .arg("--out-dir")
        .arg(&limited_out)
        .args([
            "--genes",
            "Expressed",
            "--signal",
            "raw",
            "--normalize",
            "none",
            "--memory-budget-mb",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!limited.status.success());
    assert!(String::from_utf8_lossy(&limited.stderr).contains("dense analysis buffers"));
    assert!(!limited_out.join("run.json").exists());
}

#[test]
fn mesh_and_contours_share_observation_mask_and_height_mapping() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    write_checkerboard_matrix(&fixture.0);

    for (label, qc, expected_indices) in [("all", "0", 6), ("qc", "1", 0)] {
        let out = fixture.0.join(label);
        let command = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
            .args(["run", "--h5"])
            .arg(fixture.0.join("matrix.h5"))
            .arg("--out-dir")
            .arg(&out)
            .args([
                "--genes",
                "A",
                "--signal",
                "raw",
                "--normalize",
                "none",
                "--normalization",
                "minmax",
                "--extended",
                "--contour-levels",
                "0.5",
                "--z-scale",
                "20",
                "--min-counts",
                qc,
            ])
            .output()
            .unwrap();
        assert!(
            command.status.success(),
            "{}",
            String::from_utf8_lossy(&command.stderr)
        );
        let mesh: Value =
            serde_json::from_slice(&fs::read(artifact(&out, "mesh.k3d.json")).unwrap()).unwrap();
        assert_eq!(mesh["index_count"], expected_indices);
        let contour = fs::read_dir(artifact(&out, ""))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("polylines.level_")
                    && path.extension().is_some_and(|ext| ext == "json")
            })
            .unwrap();
        let contour: Value = serde_json::from_slice(&fs::read(contour).unwrap()).unwrap();
        assert_eq!(contour["level"], 0.5);
        let lines = contour["polylines"].as_array().unwrap();
        if expected_indices == 0 {
            assert!(lines.is_empty());
        } else {
            assert!(!lines.is_empty());
            for line in lines {
                for point in line["points"].as_array().unwrap() {
                    assert_eq!(point[2], 10.0);
                }
            }
        }
    }
}

#[test]
fn input_directory_selects_requested_hd_resolution_and_matrix() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    let hd_root = fixture.0.join("binned_outputs");
    let square = hd_root.join("square_016um");
    fs::create_dir_all(&square).unwrap();
    write_checkerboard_matrix(&square);
    fs::rename(
        square.join("matrix.h5"),
        square.join("raw_feature_bc_matrix.h5"),
    )
    .unwrap();
    let preferred = hd_root.join("square_008um");
    fs::create_dir(&preferred).unwrap();
    write_checkerboard_matrix(&preferred);
    fs::rename(
        preferred.join("matrix.h5"),
        preferred.join("filtered_feature_bc_matrix.h5"),
    )
    .unwrap();
    let out = fixture.0.join("raw_output");
    let invoke = |matrix: &str, size: Option<&str>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_kira-spatial"));
        command
            .args(["run", "--input"])
            .arg(&fixture.0)
            .arg("--out-dir")
            .arg(&out)
            .args([
                "--matrix",
                matrix,
                "--genes",
                "A",
                "--signal",
                "raw",
                "--normalize",
                "none",
            ]);
        if let Some(size) = size {
            command.args(["--bin-size-um", size]);
        }
        command.output().unwrap()
    };
    for size in [Some("16"), None] {
        let raw = invoke("raw", size);
        assert!(
            raw.status.success(),
            "{}",
            String::from_utf8_lossy(&raw.stderr)
        );
        assert!(artifact(&out, "gene.A.webp").exists());
        let run: Value = serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
        assert_eq!(run["input"]["bin_size_um"], 16);
    }
    assert!(!invoke("filtered", Some("16")).status.success());
    assert!(!invoke("raw", Some("8")).status.success());
    assert!(invoke("filtered", None).status.success());
    let run: Value = serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
    assert_eq!(run["input"]["bin_size_um"], 8);
}

#[test]
fn run_manifest_keeps_distinct_rounded_levels_and_excludes_stale_outputs() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    write_checkerboard_matrix(&fixture.0);
    let out = fixture.0.join("manifest");
    fs::create_dir(&out).unwrap();
    fs::write(out.join("polylines.level_old.json"), "{}").unwrap();

    let command = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
        .args(["run", "--input"])
        .arg(fixture.0.join("matrix.h5"))
        .arg("--out-dir")
        .arg(&out)
        .args([
            "--genes",
            "A",
            "--signal",
            "raw",
            "--normalize",
            "none",
            "--normalization",
            "minmax",
            "--extended",
            "--float-decimals",
            "3",
            "--contour-levels",
            "0.50001,0.50002",
        ])
        .output()
        .unwrap();
    assert!(
        command.status.success(),
        "{}",
        String::from_utf8_lossy(&command.stderr)
    );
    let index: Value = serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
    assert_eq!(index["version"], "kira-spatial/run/v2");
    assert_eq!(index["parameters"]["normalize"], "none");
    let files: Vec<_> = index["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_str().unwrap())
        .collect();
    assert!(files.iter().all(|file| artifact(&out, file).is_file()));
    assert!(!files.contains(&"polylines.level_old.json"));
    let contour_files: Vec<_> = files
        .iter()
        .filter(|file| file.starts_with("polylines.level_") && file.ends_with(".json"))
        .collect();
    assert_eq!(contour_files.len(), 2);
    assert_ne!(contour_files[0], contour_files[1]);
    let previous = fs::read(out.join("run.json")).unwrap();
    let original_artifact = artifact(&out, "gene.A.webp");
    let original_bytes = fs::read(&original_artifact).unwrap();
    let failed = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
        .args(["run", "--input"])
        .arg(fixture.0.join("matrix.h5"))
        .arg("--out-dir")
        .arg(&out)
        .args([
            "--genes",
            "A",
            "--signal",
            "raw",
            "--extended",
            "--contour-levels",
            "invalid",
        ])
        .output()
        .unwrap();
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("invalid contour level"));
    assert_eq!(fs::read(out.join("run.json")).unwrap(), previous);
    assert_eq!(fs::read(original_artifact).unwrap(), original_bytes);
    assert_eq!(fs::read_dir(out.join("runs")).unwrap().count(), 1);
}

#[test]
fn classic_visium_statistics_use_the_hexagonal_graph_without_inference() {
    let _fixture_lock = HDF5_FIXTURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = FixtureDir::new();
    write_checkerboard_matrix(&fixture.0);
    fs::write(
        fixture.0.join("spatial/tissue_positions.csv"),
        "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n\
         b1,1,0,0,10,10\nb2,1,0,2,10,20\nb3,1,1,1,19,15\nb4,1,1,3,19,25\n\
         background,0,2,0,28,10\n",
    )
    .unwrap();
    let run = |scope: &str, permutations: &str| {
        let out = fixture.0.join(scope);
        let output = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
            .args(["run", "--input"])
            .arg(fixture.0.join("matrix.h5"))
            .arg("--out-dir")
            .arg(&out)
            .args([
                "--genes",
                "A,B",
                "--signal",
                "raw",
                "--normalize",
                "none",
                "--spatial-stats",
                "--colocalize",
                "A,B",
                "--stats-permutations",
                permutations,
                "--extended",
                "--height-mode",
                "signed",
                "--normalization",
                "minmax",
                "--contour-levels",
                "0.5",
                "--stats-scope",
                scope,
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        out
    };
    let out = run("observed", "0");
    let stats: Value =
        serde_json::from_slice(&fs::read(artifact(&out, "spatial_stats.json")).unwrap()).unwrap();
    let coloc: Value =
        serde_json::from_slice(&fs::read(artifact(&out, "colocalize.json")).unwrap()).unwrap();
    assert_eq!(stats["neighbor_mode"], "visium_hex");
    assert_eq!(stats["weight_sum"], 10.0);
    assert!((stats["global_moran_i"].as_f64().unwrap() + 0.6).abs() < 1e-8);
    assert!((coloc["global_bivariate_moran_r"].as_f64().unwrap() + 0.6).abs() < 1e-8);
    assert!(stats["global_moran_p_value"].is_null());
    assert!(stats["global_moran_z_score"].is_null());
    assert!(coloc["global_p_value"].is_null());
    assert!(!artifact(&out, "colocalize.local_z.webp").exists());
    assert!(!artifact(&out, "spatial.local_moran_clusters.webp").exists());
    assert!(artifact(&out, "spatial.getis_hotspots.webp").exists());

    let metadata: Value =
        serde_json::from_slice(&fs::read(artifact(&out, "metadata.json")).unwrap()).unwrap();
    assert_eq!(metadata["vertex_count"], 4);
    assert_eq!(metadata["triangle_count"], 2);
    assert_eq!(metadata["xy_units"], "full-resolution-pixel");
    let run_manifest: Value =
        serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
    let geometry = &run_manifest["geometry"];
    assert_eq!(geometry["raster"]["coordinates"], "zero-based-row-column");
    assert_eq!(
        geometry["raster"]["coordinate_table"],
        "spatial_coordinates.tsv"
    );
    assert_eq!(
        geometry["surface_and_contours"]["xy_units"],
        "full-resolution-pixel"
    );
    assert_eq!(geometry["spatial_signal"]["distance_units"], "spot-spacing");
    let coordinates = fs::read_to_string(artifact(&out, "spatial_coordinates.tsv")).unwrap();
    let mut spots: Vec<_> = coordinates.lines().skip(1).collect();
    spots.sort_unstable();
    assert_eq!(
        spots,
        [
            "0\t0\t0\t0\t10\t10",
            "0\t2\t0\t2\t20\t10",
            "1\t1\t1\t1\t15\t19",
            "1\t3\t1\t3\t25\t19"
        ]
    );
    let polylines: Value = serde_json::from_slice(
        &fs::read(artifact(&out, "polylines.level_0000-0.500000.json")).unwrap(),
    )
    .unwrap();
    let points: Vec<_> = polylines["polylines"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|line| line["points"].as_array().unwrap())
        .collect();
    assert!(!points.is_empty());
    assert!(points.iter().all(|point| point[2] == 10.0));
    assert!(
        points
            .iter()
            .all(|point| point[0].as_f64().unwrap() >= 10.0)
    );

    for (scope, has_global) in [("global", true), ("local", false)] {
        let out = run(scope, "19");
        let coloc: Value =
            serde_json::from_slice(&fs::read(artifact(&out, "colocalize.json")).unwrap()).unwrap();
        assert_eq!(coloc["global_p_value"].is_number(), has_global);
        assert_eq!(coloc["global_bivariate_moran_r"], -0.6);
        let manifest: Value =
            serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
        let files = manifest["files"].as_array().unwrap();
        assert_eq!(
            files.contains(&"colocalize.local_z.webp".into()),
            !has_global
        );
    }
}

#[test]
fn automatic_contours_follow_signed_panel_surface() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    write_checkerboard_matrix(&fixture.0);
    let out = fixture.0.join("auto");
    let output = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
        .args(["run", "--input"])
        .arg(fixture.0.join("matrix.h5"))
        .arg("--out-dir")
        .arg(&out)
        .args([
            "--genes",
            "A,B",
            "--signal",
            "raw",
            "--normalize",
            "none",
            "--height-mode",
            "signed",
            "--normalization",
            "none",
            "--extended",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let index: Value = serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
    let levels = index["contour_levels"].as_array().unwrap();
    assert!(!levels.is_empty());
    assert!(
        levels
            .iter()
            .all(|level| level.as_f64().is_some_and(|v| v > -1.0 && v < 1.0))
    );
    let file = index["files"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .find(|name| name.starts_with("polylines.") && name.ends_with(".json"))
        .unwrap();
    let lines: Value = serde_json::from_slice(&fs::read(artifact(&out, file)).unwrap()).unwrap();
    assert!(!lines["polylines"].as_array().unwrap().is_empty());
}

#[test]
fn constant_fields_keep_graph_weights_and_report_undefined_estimates() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    write_checkerboard_matrix(&fixture.0);
    let matrix = fixture.0.join("matrix.h5");
    {
        let h5 = hdf5::File::open_rw(&matrix).unwrap();
        h5.dataset("matrix/indices")
            .unwrap()
            .write(&[1_u32; 4])
            .unwrap();
    }
    for (label, min_counts, reason, weights) in [
        ("constant", "0", "constant_field", [8, 12]),
        ("isolated", "1", "no_edges", [0, 0]),
    ] {
        let out = fixture.0.join(label);
        let radius = if label == "constant" { "2" } else { "1" };
        let output = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
            .args(["run", "--input"])
            .arg(&matrix)
            .arg("--out-dir")
            .arg(&out)
            .args([
                "--genes",
                "B",
                "--signal",
                "raw",
                "--normalize",
                "none",
                "--spatial-stats",
                "--colocalize",
                "B,B",
                "--min-counts",
                min_counts,
                "--neighbor-radius",
                radius,
                "--stats-permutations",
                "3",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stats: Value =
            serde_json::from_slice(&fs::read(artifact(&out, "spatial_stats.json")).unwrap())
                .unwrap();
        let coloc: Value =
            serde_json::from_slice(&fs::read(artifact(&out, "colocalize.json")).unwrap()).unwrap();
        assert!(String::from_utf8_lossy(&output.stderr).contains("Moran\u{27}s I = undefined"));
        assert!(stats["global_moran_i"].is_null());
        assert!(stats["global_geary_c"].is_null());
        assert!(coloc["global_bivariate_moran_r"].is_null());
        assert_eq!(stats["undefined_reason"], reason);
        assert_eq!(coloc["undefined_reason"], reason);
        assert_eq!(stats["weight_sum"], f64::from(weights[0]));
        assert_eq!(coloc["weight_sum"], f64::from(weights[1]));
    }
}

#[test]
fn matrix_projection_is_rejected_before_allocating_an_oversized_panel() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    let root = &fixture.0;
    fs::create_dir(root.join("spatial")).unwrap();
    fs::write(root.join("features.tsv"), "id_a\tA\tGene Expression\n").unwrap();
    let count = 512;
    let mut barcodes = String::new();
    let mut positions = String::from(
        "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n",
    );
    for bin in 0..count {
        use std::fmt::Write;
        writeln!(barcodes, "bin{bin}").unwrap();
        writeln!(
            positions,
            "bin{bin},1,{},{},{},{}",
            bin / 32,
            bin % 32,
            bin / 32,
            bin % 32
        )
        .unwrap();
    }
    fs::write(root.join("barcodes.tsv"), barcodes).unwrap();
    fs::write(root.join("spatial/tissue_positions.csv"), positions).unwrap();
    fs::write(
        root.join("matrix.mtx"),
        format!("%%MatrixMarket matrix coordinate integer general\n1 {count} 1\n1 1 1\n"),
    )
    .unwrap();
    let out = root.join("limited");
    let repeated = vec!["A"; 600].join(",");
    let result = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
        .args(["run", "--input"])
        .arg(root)
        .arg("--out-dir")
        .arg(&out)
        .args([
            "--genes",
            &repeated,
            "--normalize",
            "none",
            "--signal",
            "raw",
            "--memory-budget-mb",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("matrix projection and resident CSR"),
        "{stderr}"
    );
    assert!(!out.join("run.json").exists());
    let out = root.join("limited-aggregation");
    let repeated = vec!["A"; 450].join(",");
    let result = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
        .args(["run", "--input"])
        .arg(root)
        .arg("--out-dir")
        .arg(&out)
        .args([
            "--genes",
            &repeated,
            "--normalize",
            "none",
            "--signal",
            "raw",
            "--bin-aggregate",
            "2",
            "--memory-budget-mb",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("bin aggregation fields and retained fine fields"),
        "{stderr}"
    );
    assert!(!out.join("run.json").exists());
}

#[test]
fn cropped_visium_uses_slide_topology_after_binary_roundtrip() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    let root = &fixture.0;
    fs::create_dir(root.join("spatial")).unwrap();
    fs::write(root.join("features.tsv"), "id_a\tA\tGene Expression\n").unwrap();
    fs::write(root.join("barcodes.tsv"), "b1\nb2\n").unwrap();
    fs::write(
        root.join("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n1 2 1\n1 2 3\n",
    )
    .unwrap();
    fs::write(root.join("spatial/tissue_positions.csv"), "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\nb1,1,0,0,10,10\nb2,1,0,2,10,20\nunused,0,1,1,19,15\n").unwrap();
    let binary = root.join("crop.kira-spatial.bin");
    let dataset =
        kira_spatial_io::Dataset::open_10x(root, kira_spatial_io::LoadConfig::default()).unwrap();
    assert_eq!(
        dataset.metadata_json()["tenx"]["spatial_topology"],
        "visium_hex"
    );
    dataset.export_kira_bin(&binary).unwrap();
    for (name, input, topology, expected) in [
        ("direct", root.as_path(), "auto", 2.0),
        ("cache", binary.as_path(), "auto", 2.0),
        ("explicit", binary.as_path(), "square", 0.0),
    ] {
        let out = root.join(name);
        let result = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
            .args(["run", "--input"])
            .arg(input)
            .arg("--out-dir")
            .arg(&out)
            .args([
                "--genes",
                "A",
                "--signal",
                "raw",
                "--normalize",
                "none",
                "--spatial-stats",
                "--stats-scope",
                "observed",
                "--topology",
                topology,
            ])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let stats: Value =
            serde_json::from_slice(&fs::read(artifact(&out, "spatial_stats.json")).unwrap())
                .unwrap();
        assert_eq!(stats["weight_sum"], expected);
        if expected > 0.0 {
            assert_eq!(stats["global_moran_i"], -1.0);
        }
    }
}

#[test]
fn cross_gradient_uses_the_same_explicit_pair_for_image_and_mesh() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    let root = &fixture.0;
    fs::create_dir(root.join("spatial")).unwrap();
    fs::write(
        root.join("features.tsv"),
        "a\tA\tGene Expression\nb\tB\tGene Expression\nc\tC\tGene Expression\n",
    )
    .unwrap();
    fs::write(root.join("barcodes.tsv"), "b1\nb2\nb3\nb4\n").unwrap();
    fs::write(root.join("spatial/tissue_positions.csv"), "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\nb1,1,0,0,0,0\nb2,1,0,1,0,1\nb3,1,1,0,1,0\nb4,1,1,1,1,1\n").unwrap();
    fs::write(root.join("matrix.mtx"), "%%MatrixMarket matrix coordinate integer general\n3 4 12\n1 1 1\n2 1 1\n3 1 1\n1 2 2\n2 2 1\n3 2 10\n1 3 1\n2 3 2\n3 3 1\n1 4 2\n2 4 2\n3 4 10\n").unwrap();
    let run = |name: &str, genes: &str, signal: &str, pair: Option<&str>| {
        let out = root.join(name);
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_kira-spatial"));
        cmd.args(["run", "--input"])
            .arg(root)
            .arg("--out-dir")
            .arg(&out)
            .args([
                "--genes",
                genes,
                "--signal",
                signal,
                "--normalize",
                "none",
                "--normalization",
                "none",
                "--height-mode",
                "raw",
                "--z-scale",
                "1",
                "--extended",
                "--no-contours",
            ]);
        if let Some(pair) = pair {
            cmd.args(["--cross-gradient-pair", pair]);
        }
        let result = cmd.output().unwrap();
        (out, result)
    };
    let (ambiguous, result) = run("ambiguous", "A,B,C", "cross-gradient", None);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("exactly two genes"));
    assert!(!ambiguous.join("run.json").exists());
    let check = |name: &str, genes: &str, pair: Option<&str>, expected: f32| {
        let (out, result) = run(name, genes, "cross-gradient", pair);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let mesh = fs::read(artifact(&out, "mesh.k3d.bin")).unwrap();
        for point in mesh[..48].as_chunks::<12>().0 {
            let z = f32::from_le_bytes(point[8..12].try_into().unwrap());
            assert_eq!(z, expected);
        }
        assert!(!artifact(&out, "gene.A.webp").exists());
        (fs::read(artifact(&out, "pair.webp")).unwrap(), mesh)
    };
    assert_eq!(
        check("ab", "A,B", None, 1.0),
        check("abc", "C,A,B", Some("A,B"), 1.0)
    );
    check("ac", "A,B,C", Some("A,C"), 0.0);
    let (out, result) = run("panel", "A,B,C", "cross-gradient-panel", None);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(artifact(&out, "gene.C.webp").is_file());
    assert!(!artifact(&out, "pair.webp").exists());
}

#[test]
fn custom_hd_bin_size_drives_grid_and_survives_binary_roundtrip() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    let root = &fixture.0;
    let square = root.join("binned_outputs/square_010um");
    fs::create_dir_all(&square).unwrap();
    write_checkerboard_matrix(&square);
    let h5 = square.join("filtered_feature_bc_matrix.h5");
    fs::rename(square.join("matrix.h5"), &h5).unwrap();
    let dataset =
        kira_spatial_io::Dataset::open_h5(&h5, kira_spatial_io::LoadConfig::default()).unwrap();
    assert_eq!(dataset.metadata_json()["tenx"]["bin_size_um"], 10);
    let cache = root.join("custom.kira-spatial.bin");
    dataset.export_kira_bin(&cache).unwrap();
    for (name, input, explicit) in [
        ("explicit", root.as_path(), true),
        ("auto", root.as_path(), false),
        ("cached", cache.as_path(), false),
    ] {
        let output = fixture.0.join(name);
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_kira-spatial"));
        cmd.args(["run", "--input"])
            .arg(input)
            .arg("--out-dir")
            .arg(&output)
            .args([
                "--genes",
                "A",
                "--signal",
                "raw",
                "--normalize",
                "none",
                "--extended",
                "--no-contours",
            ]);
        if explicit {
            cmd.args(["--bin-size-um", "10"]);
        }
        let result = cmd.output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let manifest: Value =
            serde_json::from_slice(&fs::read(output.join("run.json")).unwrap()).unwrap();
        assert_eq!(manifest["input"]["bin_size_um"], 10);
        assert_eq!(manifest["grid"]["cell_step"], 10.0);
        assert_eq!(manifest["grid"]["units"], "micrometer");
        assert_eq!(manifest["grid"]["lattice"], "square");
        let mesh = fs::read(artifact(&output, "mesh.k3d.bin")).unwrap();
        let x0 = f32::from_le_bytes(mesh[..4].try_into().unwrap());
        let x1 = f32::from_le_bytes(mesh[12..16].try_into().unwrap());
        assert_eq!(x1 - x0, 10.0);
    }
}

#[test]
fn moran_cluster_image_distinguishes_all_four_quadrants() {
    use std::fmt::Write;

    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    let root = &fixture.0;
    let side = 20;
    let patches = [
        (3_i32, 3_i32, 20, 20, [230, 41, 31]),
        (3, 15, 0, 0, [31, 107, 237]),
        (15, 3, 0, 20, [247, 157, 43]),
        (15, 15, 20, 0, [125, 73, 181]),
    ];
    fs::create_dir(root.join("spatial")).unwrap();
    fs::write(root.join("features.tsv"), "id_a\tA\tGene Expression\n").unwrap();
    let mut barcodes = String::new();
    let mut positions = String::from(
        "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n",
    );
    let mut entries = Vec::new();
    for y in 0..side {
        for x in 0..side {
            let barcode = 1 + y * side + x;
            writeln!(barcodes, "b{barcode}").unwrap();
            writeln!(positions, "b{barcode},1,{y},{x},{y},{x}").unwrap();
            let count = patches
                .iter()
                .find(|&&(cx, cy, _, _, _)| (x - cx).abs() <= 1 && (y - cy).abs() <= 1)
                .map_or(
                    10,
                    |&(cx, cy, ring, center, _)| {
                        if (x, y) == (cx, cy) { center } else { ring }
                    },
                );
            if count > 0 {
                entries.push(format!("1 {barcode} {count}\n"));
            }
        }
    }
    fs::write(root.join("barcodes.tsv"), barcodes).unwrap();
    fs::write(root.join("spatial/tissue_positions.csv"), positions).unwrap();
    fs::write(
        root.join("matrix.mtx"),
        format!(
            "%%MatrixMarket matrix coordinate integer general\n1 {} {}\n{}",
            side * side,
            entries.len(),
            entries.concat(),
        ),
    )
    .unwrap();

    let out = root.join("out");
    let result = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
        .args(["run", "--input"])
        .arg(root)
        .arg("--out-dir")
        .arg(&out)
        .args([
            "--genes",
            "A",
            "--normalize",
            "none",
            "--signal",
            "raw",
            "--spatial-stats",
            "--stats-scope",
            "local",
            "--stats-permutations",
            "9999",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let map = image::open(artifact(&out, "spatial.local_moran_clusters.webp"))
        .unwrap()
        .to_rgb8();
    for (cx, cy, _, _, rgb) in patches {
        assert_eq!(map.get_pixel(cx as u32, cy as u32).0, rgb);
    }
    assert_eq!(map.get_pixel(10, 10).0, [41, 41, 46]);
    assert!(artifact(&out, "spatial.local_moran_z.webp").is_file());
}

#[test]
fn observation_export_keeps_barcodes_missing_values_and_aggregation_membership() {
    let _fixture_lock = HDF5_FIXTURE.lock().unwrap();
    let fixture = FixtureDir::new();
    let root = &fixture.0;
    write_checkerboard_matrix(root);
    fs::write(
        root.join("spatial/tissue_positions.csv"),
        "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n\
         b1,1,0,0,10,10\nb2,1,0,1,10,20\nb3,1,1,0,20,10\nb4,0,1,1,20,20\n",
    )
    .unwrap();
    let run = |name: &str, factor: &str| {
        let out = root.join(name);
        let output = Command::new(env!("CARGO_BIN_EXE_kira-spatial"))
            .args(["run", "--input"])
            .arg(root.join("matrix.h5"))
            .arg("--out-dir")
            .arg(&out)
            .args([
                "--genes",
                "A",
                "--signal",
                "raw",
                "--normalize",
                "none",
                "--spatial-stats",
                "--stats-scope",
                "local",
                "--stats-permutations",
                "19",
                "--domains",
                "--bin-aggregate",
                factor,
                "--bin-aggregation",
                "sum-counts",
                "--export-observations",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        out
    };
    let read_table = |out: &Path, name: &str| {
        let text = fs::read_to_string(artifact(out, name)).unwrap();
        let mut lines = text.lines();
        let header: Vec<_> = lines.next().unwrap().split('\t').collect();
        lines
            .map(|line| {
                let values: Vec<_> = line.split('\t').collect();
                assert_eq!(header.len(), values.len(), "row width for {line}");
                header
                    .iter()
                    .zip(values)
                    .map(|(&key, value)| (key.to_owned(), value.to_owned()))
                    .collect::<std::collections::BTreeMap<_, _>>()
            })
            .collect::<Vec<_>>()
    };
    let native = run("native_table", "1");
    let rows = read_table(&native, "observations.tsv");
    assert_eq!(rows.len(), 4);
    let b1 = rows.iter().find(|row| row["analysis_id"] == "b1").unwrap();
    assert_eq!(b1["barcode"], "b1");
    assert_eq!(b1["source_x"], "10");
    assert_eq!(b1["surface_signal"], "1");
    assert_eq!(b1["signal:A"], "1");
    assert!(b1["local_moran_q"].parse::<f32>().is_ok());
    assert!(b1["domain"].parse::<u32>().is_ok());
    let b2 = rows.iter().find(|row| row["analysis_id"] == "b2").unwrap();
    assert_eq!(b2["signal:A"], "0");
    let b4 = rows.iter().find(|row| row["analysis_id"] == "b4").unwrap();
    assert_eq!(b4["valid"], "false");
    for field in [
        "surface_signal",
        "local_moran_z",
        "local_moran_q",
        "getis_gstar_q",
        "domain",
        "signal:A",
    ] {
        assert_eq!(b4[field], "");
    }

    let coarse = run("coarse_table", "2");
    let rows = read_table(&coarse, "observations.tsv");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["analysis_id"], "bin:0:0");
    assert_eq!(rows[0]["analysis_x"], "0.5");
    assert_eq!(rows[0]["source_x"], "");
    assert_eq!(rows[0]["signal:A"], "1");
    assert_eq!(rows[0]["local_moran_q"], "");
    assert_eq!(rows[0]["getis_gstar_q"], "");

    let sources = read_table(&coarse, "observation_sources.tsv");
    assert_eq!(sources.len(), 4);
    assert!(sources.iter().all(|row| row["analysis_id"] == "bin:0:0"));
    let b4 = sources.iter().find(|row| row["source_id"] == "b4").unwrap();
    assert_eq!(b4["in_tissue"], "false");
    let run: Value = serde_json::from_slice(&fs::read(coarse.join("run.json")).unwrap()).unwrap();
    assert_eq!(run["input"]["source_xy_units"], "full-resolution-pixel");
    assert_eq!(
        run["geometry"]["observations"]["analysis_xy_units"],
        "grid-index"
    );
    assert_eq!(
        run["geometry"]["observations"]["source_mapping"],
        "observation_sources.tsv"
    );
}
