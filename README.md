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

Visium HD inputs support native 2 and 8 µm bins and even bin sizes from
10 to 100 µm. Choose a resolution with --bin-size-um. The manifest records
the source bin size and the physical step of the analysis grid.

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
The `geometry` section of `run.json` records the raster convention, surface
and contour XY units, and the distance units of the spatial signal. For
classic Visium, `spatial_coordinates.tsv` maps zero-based raster cells to
array indices and source XY coordinates. Gradient and cross-gradient values
on the Visium hex lattice use spot-spacing units for their spatial dimensions.

```bash
cargo run --release -- run \
  --h5 ../Visium_HD_FF_Human_Breast_Cancer_feature_slice.h5 \
  --genes EPCAM \
  --signal grad-mag \
  --out-dir ./out \
  --extended
```

## Building and testing

The regular Cargo build uses the pinned first-party library sources under
vendor/. It includes classic Visium statistics and all Moran inference modes.
The optional adjacent-checkout runner can test newer library worktrees and
records their Git revisions in the same run manifest.

Refresh the runtime snapshots from sibling Git repositories and verify the
exact pinned sources with:

```bash
python3 scripts/vendor_snapshots.py refresh
python3 scripts/vendor_snapshots.py check-upstream
```

To advance a library, add `--pin kira-spatial-io=<commit-or-ref>` to
`refresh`, then update `Cargo.lock` if the dependency graph changed.
The regular CI checks snapshot hashes against `vendor/snapshots.json`.
After the pinned commits are published, the manual CI option
`verify_published_revisions` compares the snapshots directly against Git.
Use `cargo fmt` for CLI code so formatting keeps the vendored sources intact.

Use `--stats-scope global` for global permutation tests only, `local` for
local tests only, or `observed` to skip permutations. Available inference images are listed in `run.json`. Getis–Ord uses its analytical test.
The local Moran cluster map shows significant bins (BH q < 0.05) as
high–high (red), low–low (blue), high–low (orange), or low–high (purple).
The first term refers to the centered value at the bin and the second to
its centered spatial lag. The permutation z-score has a separate image.

Use `--export-observations` to save `observations.tsv` alongside the images.
It contains each analysis bin's coordinates, QC validity, signals, local
z-scores and q-values, significant Moran quadrant, and domain label when
available. Empty fields represent missing values, and numeric zero is
written as `0`. Domain labels are zero-based. With native bins,
`analysis_id` is the original barcode when available, otherwise
`bin:<array_row>:<array_col>`. Join on the barcode for native matrix runs.
When bins are aggregated, `observation_sources.tsv` lists all original
observations and the corresponding coarse `analysis_id`. Its `in_tissue`
column records which original observations contributed to pooling, before
coarse-bin QC. Both tables use tab separators with double-quoted text when
needed. The manifest records analysis and source XY units.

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

For cross-gradient, pass exactly two genes in --genes or select a pair with
`--cross-gradient-pair A,B` when the panel contains additional genes. The
same pair determines pair.webp, the heightmap and contours. Use the separate
cross-gradient-panel signal to compare each gene with the aggregate panel.
Its surface shows the mean of the per-gene cross-gradient magnitudes.
