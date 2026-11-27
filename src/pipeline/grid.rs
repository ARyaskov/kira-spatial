use std::collections::HashMap;

use kira_spatial_core as kcore;

use crate::cli::TopologyArg;
use crate::error::OrchestratorError;

fn sanitize(v: f32) -> f32 {
    if v.is_finite() {
        if v == 0.0 { 0.0 } else { v }
    } else {
        0.0
    }
}

pub(crate) struct AnalysisIndex {
    pub(crate) grid: kcore::GridIndex,
    pub(crate) tiles: kcore::TilePlan,
}

impl AnalysisIndex {
    pub(crate) fn new(domain: &kcore::SpatialDomain) -> Result<Self, OrchestratorError> {
        let grid = kcore::GridIndex::build(domain)?;
        let spec = grid.spec();
        let tiles = kcore::TilePlan::new(spec.width, spec.height, kcore::TileOrder::RowMajor)?;
        Ok(Self { grid, tiles })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lattice {
    Square,
    VisiumHex,
}

impl Lattice {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Square => "square",
            Self::VisiumHex => "visium_hex",
        }
    }
}

const HEX_OFFSETS: [(i32, i32); 6] = [(2, 0), (-2, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)];

pub(crate) fn hex_neighbors(
    grid: &kcore::GridIndex,
    point: u32,
) -> Result<[(Option<u32>, i32, i32); 6], OrchestratorError> {
    let (x, y) = grid.grid_coord_of_bin(point)?;
    Ok(HEX_OFFSETS.map(|(dx, dy)| {
        let neighbor = x
            .checked_add_signed(dx)
            .zip(y.checked_add_signed(dy))
            .and_then(|(x, y)| grid.bin_at(x, y))
            .filter(|&bin| grid.bin_is_valid(bin));
        (neighbor, dx, dy)
    }))
}

pub(crate) struct GridMapping {
    rows: Vec<u32>,
    cols: Vec<u32>,
    min_row: u32,
    min_col: u32,
    dense_indices: Vec<usize>,
    pub(crate) nx: usize,
    pub(crate) ny: usize,
    pub(crate) origin_x: f32,
    pub(crate) origin_y: f32,
    pub(crate) cell_step: f32,
    pub(crate) physical_scale: bool,
    pub(crate) lattice: Lattice,
    pub(crate) hex_locations: Option<HexLocations>,
}

pub(crate) struct HexLocations {
    pub(crate) coordinates: Vec<(usize, [f32; 2])>,
    pub(crate) units: &'static str,
}

impl GridMapping {
    pub(crate) fn array_origin(&self) -> (u32, u32) {
        (self.min_row, self.min_col)
    }

    pub(crate) fn cell_at_observation(&self, bin: usize) -> (u32, u32, usize) {
        (self.rows[bin], self.cols[bin], self.dense_indices[bin])
    }

    pub(crate) fn from_io_domain(
        domain: &kira_spatial_io::SpatialDomain,
    ) -> Result<Self, OrchestratorError> {
        let rows = domain
            .grid_row
            .as_ref()
            .ok_or(OrchestratorError::InvalidInput(
                "grid_row is required for regular-grid projection",
            ))?;
        let cols = domain
            .grid_col
            .as_ref()
            .ok_or(OrchestratorError::InvalidInput(
                "grid_col is required for regular-grid projection",
            ))?;
        if rows.len() != cols.len() || rows.len() != domain.len() {
            return Err(OrchestratorError::InvalidInput(
                "grid_row/grid_col lengths are inconsistent",
            ));
        }

        let mut min_row = u32::MAX;
        let mut max_row = 0_u32;
        let mut min_col = u32::MAX;
        let mut max_col = 0_u32;
        for i in 0..rows.len() {
            min_row = min_row.min(rows[i]);
            max_row = max_row.max(rows[i]);
            min_col = min_col.min(cols[i]);
            max_col = max_col.max(cols[i]);
        }

        let nx_u32 = max_col
            .checked_sub(min_col)
            .and_then(|d| d.checked_add(1))
            .ok_or(OrchestratorError::InvalidInput("invalid grid_col range"))?;
        let ny_u32 = max_row
            .checked_sub(min_row)
            .and_then(|d| d.checked_add(1))
            .ok_or(OrchestratorError::InvalidInput("invalid grid_row range"))?;

        let pitch = kira_spatial_io::hd_bin_size_um(domain.bin_level).map(|size| size as f32);
        let cell_step = pitch.unwrap_or(1.0);
        let dense_indices = dense_indices(rows, cols, min_row, min_col, nx_u32 as usize)?;
        Ok(Self {
            rows: rows.clone(),
            cols: cols.clone(),
            min_row,
            min_col,
            dense_indices,
            nx: nx_u32 as usize,
            ny: ny_u32 as usize,
            origin_x: min_col as f32 * cell_step,
            origin_y: min_row as f32 * cell_step,
            cell_step,
            physical_scale: pitch.is_some(),
            lattice: Lattice::Square,
            hex_locations: None,
        })
    }
    pub(crate) fn select_lattice(
        &mut self,
        domain: &kira_spatial_io::SpatialDomain,
        requested: TopologyArg,
        source_topology: Option<Lattice>,
    ) -> Result<(), OrchestratorError> {
        let staggered = self
            .rows
            .iter()
            .zip(&self.cols)
            .all(|(&row, &col)| (row ^ col) & 1 == 0);
        let selected = match requested {
            TopologyArg::Square => Lattice::Square,
            TopologyArg::VisiumHex => Lattice::VisiumHex,
            TopologyArg::Auto => source_topology.unwrap_or_else(|| {
                if domain.bin_level == 0
                    && domain.coord_system == kira_spatial_io::CoordSystem::Pixel
                    && staggered
                    && self.rows.iter().any(|row| (row ^ self.min_row) & 1 == 1)
                {
                    Lattice::VisiumHex
                } else {
                    Lattice::Square
                }
            }),
        };
        if selected == Lattice::VisiumHex && !staggered {
            return Err(OrchestratorError::InvalidInput(
                "Visium hex coordinates must have matching row and column parity",
            ));
        }
        self.lattice = selected;
        self.hex_locations = (self.lattice == Lattice::VisiumHex).then(|| {
            let (units, actual) = match domain.coord_system {
                kira_spatial_io::CoordSystem::Pixel => ("full-resolution-pixel", true),
                kira_spatial_io::CoordSystem::Micron => ("micrometer", true),
                _ => ("spot-spacing", false),
            };
            let coordinates = self
                .dense_indices
                .iter()
                .copied()
                .enumerate()
                .map(|(i, index)| {
                    let xy = if actual {
                        [domain.x[i], domain.y[i]]
                    } else {
                        [
                            self.cols[i] as f32 * 0.5,
                            self.rows[i] as f32 * 3.0_f32.sqrt() * 0.5,
                        ]
                    };
                    (index, xy)
                })
                .collect();
            HexLocations { coordinates, units }
        });
        Ok(())
    }

    /// Builds a core domain over the same geometry but with an explicit validity
    /// mask (`valid[i] == true` keeps bin `i`). Used to apply a per-bin QC mask
    /// (e.g. minimum library size) so spatial statistics ignore background bins.
    pub(crate) fn to_core_domain_with_mask(
        &self,
        valid: &[bool],
    ) -> Result<kcore::SpatialDomain, OrchestratorError> {
        if valid.len() != self.rows.len() {
            return Err(OrchestratorError::InvalidInput(
                "QC mask length mismatches spatial domain",
            ));
        }
        let width = u32::try_from(self.nx)
            .map_err(|_| OrchestratorError::InvalidInput("nx does not fit u32"))?;
        let height = u32::try_from(self.ny)
            .map_err(|_| OrchestratorError::InvalidInput("ny does not fit u32"))?;

        let mut x_q = Vec::with_capacity(self.cols.len());
        let mut y_q = Vec::with_capacity(self.rows.len());
        let mut mask = Vec::with_capacity(self.rows.len());
        for i in 0..self.rows.len() {
            x_q.push(
                i32::try_from(self.cols[i])
                    .map_err(|_| OrchestratorError::InvalidInput("grid_col does not fit i32"))?,
            );
            y_q.push(
                i32::try_from(self.rows[i])
                    .map_err(|_| OrchestratorError::InvalidInput("grid_row does not fit i32"))?,
            );
            mask.push(u8::from(valid[i]));
        }

        let grid = kcore::GridSpec::new(
            i32::try_from(self.min_col)
                .map_err(|_| OrchestratorError::InvalidInput("min_col does not fit i32"))?,
            i32::try_from(self.min_row)
                .map_err(|_| OrchestratorError::InvalidInput("min_row does not fit i32"))?,
            1,
            width,
            height,
        )?;

        Ok(kcore::SpatialDomain::new_quantized(
            x_q,
            y_q,
            Some(mask),
            Some(grid),
        )?)
    }

    fn coarse_bounds(&self, factor: u32) -> (u32, u32, usize, usize) {
        let min_col = self.min_col / factor;
        let min_row = self.min_row / factor;
        let max_col = (self.min_col + (self.nx - 1) as u32) / factor;
        let max_row = (self.min_row + (self.ny - 1) as u32) / factor;
        (
            min_col,
            min_row,
            (max_col - min_col + 1) as usize,
            (max_row - min_row + 1) as usize,
        )
    }

    pub(crate) fn coarse_bin_bound(&self, factor: u32) -> usize {
        let (_, _, width, height) = self.coarse_bounds(factor);
        self.rows.len().min(width.saturating_mul(height))
    }

    /// Plans a coarsening of the grid by `factor` (NxN fine cells → one
    /// super-bin). Returns the coarse `GridMapping` (one entry per occupied
    /// coarse cell, in first-appearance order), an `assign` map from each fine
    /// bin to its coarse-bin index, and the coarse bin count. Deterministic.
    pub(crate) fn coarsen_plan(
        &self,
        factor: u32,
    ) -> Result<(GridMapping, Vec<u32>, usize), OrchestratorError> {
        if factor <= 1 {
            return Err(OrchestratorError::InvalidInput(
                "bin-aggregate factor must be >= 2",
            ));
        }
        let (min_col, min_row, cnx, cny) = self.coarse_bounds(factor);

        let mut cell_index: HashMap<(u32, u32), u32> = HashMap::new();
        let mut crows = Vec::new();
        let mut ccols = Vec::new();
        let mut assign = vec![0_u32; self.rows.len()];
        for i in 0..self.rows.len() {
            let ccol = self.cols[i] / factor;
            let crow = self.rows[i] / factor;
            let idx = *cell_index.entry((crow, ccol)).or_insert_with(|| {
                let id = crows.len() as u32;
                crows.push(crow);
                ccols.push(ccol);
                id
            });
            assign[i] = idx;
        }
        let n_coarse = crows.len();
        let dense_indices = dense_indices(&crows, &ccols, min_row, min_col, cnx)?;
        let cell_step = self.cell_step * factor as f32;
        let center_offset = (factor - 1) as f32 * self.cell_step / 2.0;
        let coarse = GridMapping {
            rows: crows,
            cols: ccols,
            min_row,
            min_col,
            dense_indices,
            nx: cnx,
            ny: cny,
            origin_x: min_col as f32 * cell_step + center_offset,
            origin_y: min_row as f32 * cell_step + center_offset,
            cell_step,
            physical_scale: self.physical_scale,
            lattice: self.lattice,
            hex_locations: None,
        };
        Ok((coarse, assign, n_coarse))
    }

    pub(crate) fn scatter_to_dense(&self, sparse: &[f32]) -> Result<Vec<f32>, OrchestratorError> {
        self.scatter(sparse, None, 0.0)
    }

    pub(crate) fn scatter_observed(
        &self,
        sparse: &[f32],
        valid: &[bool],
    ) -> Result<Vec<f32>, OrchestratorError> {
        if valid.len() != sparse.len() {
            return Err(OrchestratorError::InvalidInput(
                "signal and validity mask lengths differ",
            ));
        }
        self.scatter(sparse, Some(valid), f32::NAN)
    }

    fn scatter(
        &self,
        sparse: &[f32],
        valid: Option<&[bool]>,
        missing: f32,
    ) -> Result<Vec<f32>, OrchestratorError> {
        if sparse.len() != self.rows.len() {
            return Err(OrchestratorError::InvalidInput(
                "sparse field length mismatches spatial domain",
            ));
        }
        let n_cells = self
            .nx
            .checked_mul(self.ny)
            .ok_or(OrchestratorError::InvalidInput("grid dimensions overflow"))?;
        let mut dense = vec![missing; n_cells];
        for (bin, (&index, &value)) in self.dense_indices.iter().zip(sparse).enumerate() {
            if valid.is_none_or(|mask| mask[bin]) {
                dense[index] = sanitize(value);
            }
        }

        Ok(dense)
    }
}

fn dense_indices(
    rows: &[u32],
    cols: &[u32],
    min_row: u32,
    min_col: u32,
    width: usize,
) -> Result<Vec<usize>, OrchestratorError> {
    let indices = rows
        .iter()
        .zip(cols)
        .map(|(&row, &col)| {
            ((row - min_row) as usize)
                .checked_mul(width)
                .and_then(|offset| offset.checked_add((col - min_col) as usize))
                .ok_or(OrchestratorError::InvalidInput("grid dimensions overflow"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut sorted = indices.clone();
    sorted.sort_unstable();
    if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(OrchestratorError::InvalidInput(
            "multiple bins map to the same grid cell",
        ));
    }
    Ok(indices)
}

#[cfg(test)]
mod tests {
    use super::GridMapping;
    use kira_spatial_io::{CoordSystem, SpatialDomain};

    #[test]
    fn hd_coarse_bins_keep_absolute_lattice_alignment() {
        let domain = SpatialDomain::new(
            vec![100.0, 101.0],
            vec![100.0, 100.0],
            Some(vec![5, 5]),
            Some(vec![7, 8]),
            vec![0, 1],
            [true, true].into_iter().collect(),
            CoordSystem::Pixel,
            2,
        )
        .unwrap();
        let grid = GridMapping::from_io_domain(&domain).unwrap();
        let (coarse, assign, count) = grid.coarsen_plan(2).unwrap();
        assert_eq!(assign, [0, 1]);
        assert_eq!(count, 2);
        assert_eq!(coarse.nx, 2);
        assert_eq!((coarse.origin_x, coarse.origin_y), (52.0, 36.0));
        assert_eq!(coarse.cell_step, 16.0);
        assert!(coarse.physical_scale);
    }
}
