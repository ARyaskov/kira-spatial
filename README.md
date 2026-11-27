# kira-spatial

Deterministic orchestrator crate for sequential pipeline:

1. `kira-spatial-io` (read H5)
2. `kira-spatial-field` (dense gene field)
3. `kira-spatial-core` (derived scalar: raw / `|grad|` / laplacian)
4. `kira-spatial-3d` (mesh, contours, stitching, metrics, exports)

## Run

```bash
cargo run --release -- run \
  --h5 ../Visium_HD_FF_Human_Breast_Cancer_feature_slice.h5 \
  --genes EPCAM \
  --signal grad-mag \
  --out-dir ./out \
  --contour-levels 0.2,0.4,0.6,0.8
```

Outputs are deterministic for identical inputs and options.

By default the command generates per-gene images and a run manifest.
The manifest points to an immutable generation under runs/ through
artifact_dir. Resolve each entry of files relative to that directory.
A successful run replaces run.json atomically. Previous generations
remain available for readers that already opened their manifest. The
`--input` option also accepts Space Ranger output directories and v2
`.kira-spatial.bin` files produced by `kira-spatial-io`.

Visium HD feature slices use the tissue mask in `/masks/filtered` and total
UMIs in `/umis/total`. For files without total UMIs, choose `--normalize log1p`
or `--normalize none` and omit count QC. For feature-barcode matrices, count
QC and library-size normalization use all features of the selected type
(for example, all Gene Expression features for an RNA panel). Analyze
assays separately when using library-size normalization or count QC.

Use --memory-budget-mb to limit staged input allocations and reject
oversized dense analysis fields before raster allocation. Native feature
slices read triplets in chunks sized to the remaining input budget.
This budget covers the input builders and estimated analysis buffers.

Use `--genes` with a comma-separated list to aggregate multiple genes, for example `--genes EPCAM,KRT19,MSLN`.

Add `--extended` to generate K3D mesh and contour exports. Add
`--write-obj-ply` for OBJ and PLY. Classic Visium uses triangles between
neighboring spots at their original pixel coordinates, and the same
triangles determine the contours.

```bash
cargo run --release -- run \
  --h5 ../Visium_HD_FF_Human_Breast_Cancer_feature_slice.h5 \
  --genes EPCAM \
  --signal grad-mag \
  --out-dir ./out \
  --extended
```

## Testing against sibling repositories

`cargo test --locked` uses the published crates in `Cargo.lock`. With
`kira-spatial-io`, `kira-spatial-core`, `kira-spatial-field` and
`kira-spatial-3d` checked out next to this repository, run
`python3 scripts/test_local_crates.py` to exercise their current sources
without changing the published dependency lockfile. Run the CLI from those
same sources with `python3 scripts/test_local_crates.py --run run --help`.
Use this build for classic Visium hex statistics until the sibling crate
revisions are available through the registry lockfile.
Use `--stats-scope global` for global permutation tests only, `local` for
local tests only, or `observed` to skip permutations. The separate scopes
and observed bivariate Moran use the sibling build. Available inference
images are listed in `run.json`. Getis–Ord uses its analytical test.

The run manifest records analysis_input_digest, a BLAKE3 digest of the
coordinates, observation mask, selected values and any library totals
before normalization and coarsening. It also records the locked library
versions and registry checksums. The adjacent-checkout launcher records
the Git revision and a SHA-256 digest of each library's source files.

## Initial Tumor Hypothesis Screening

For an initial hypothesis about tumor biology, start with the following aggregate gene set:

```text
EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1
```

The commands below run the same gene set through the currently available signal operators and write each output into a separate directory.

### Raw

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal raw --out-dir .\out\raw
```

### Gradient

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal gradient --out-dir .\out\gradient
```

### GradMag

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal grad-mag --out-dir .\out\gradmag
```

### Laplacian

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal laplacian --out-dir .\out\laplacian
```

### HessianRidge

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal hessian-ridge --out-dir .\out\hessian_ridge
```

### HessianValley

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal hessian-valley --out-dir .\out\hessian_valley
```

### StructureTensor

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal structure-tensor --out-dir .\out\structure_tensor
```

### Divergence

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal divergence --out-dir .\out\divergence
```

### Curl

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal curl --out-dir .\out\curl
```

### DistanceTransform

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal distance-transform --out-dir .\out\distance_transform
```

### Curvature

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal curvature --out-dir .\out\curvature
```

### FractalDimension

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal fractal-dimension --out-dir .\out\fractal_dimension
```

### Skeletonization

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal skeletonization --out-dir .\out\skeletonization
```

### Diffusion

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal diffusion --out-dir .\out\diffusion
```

### MultiscaleLoG

```powershell
kira-spatial.exe run --h5 .\feature_slice.h5 --genes EPCAM,KRT8,KRT19,CDH1,ESR1,PGR,GATA3,ERBB2,KRT5,KRT14,TP63,EGFR,VIM,FN1,COL1A1,ACTA2,PECAM1,CD3D,LYZ,SPP1 --signal multiscale-log --out-dir .\out\multiscale_log
```

### CrossGradient

`cross-gradient` is a pairwise operator. In the current CLI implementation it uses the first two genes from `--genes`, so run it as a focused comparison between two specific markers rather than the full aggregate panel.
