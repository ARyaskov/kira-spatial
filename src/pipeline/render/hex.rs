use std::collections::HashSet;

use kira_spatial_3d::{ContourSegment, ContourSet, HeightMapSpec, Mesh};
use serde_json::json;

use crate::cli::RunArgs;
use crate::error::OrchestratorError;
use crate::pipeline::grid::HexLocations;
use crate::pipeline::signal::normalize_for_contours;

use super::{export_contours, export_mesh, mesh_files};

pub(super) fn render(
    args: &RunArgs,
    width: usize,
    locations: &HexLocations,
    signal: &[f32],
    levels: &[f32],
    spec: HeightMapSpec,
) -> Result<Vec<String>, OrchestratorError> {
    let normalized = normalize_for_contours(signal, spec);
    let mut positions = Vec::new();
    let mut values = Vec::new();
    let mut point_at = vec![None; signal.len()];
    for &(cell, [x, y]) in &locations.coordinates {
        let value = normalized[cell];
        if !value.is_finite() {
            continue;
        }
        let z = spec.z_offset + spec.z_scale * value;
        if !z.is_finite() {
            return Err(OrchestratorError::InvalidInput(
                "height transform overflowed",
            ));
        }
        point_at[cell] = Some(u32::try_from(positions.len()).map_err(|_| {
            OrchestratorError::InvalidInput("too many Visium spots for mesh indices")
        })?);
        positions.push([x, y, z]);
        values.push(value);
    }
    let mesh = triangulate(width, &point_at, positions)?;
    export_mesh(args, &mesh)?;
    let mut files = mesh_files(args);
    let levels = if args.no_contours { &[] } else { levels };
    files.extend(export_contours(
        args,
        levels.iter().map(|&level| contour(&mesh, &values, level)),
        spec,
    )?);

    let metadata = json!({
        "version": "kira-spatial/triangular-heightmap/v1",
        "lattice": "visium_hex",
        "xy_units": locations.units,
        "height": { "scale": spec.z_scale, "offset": spec.z_offset },
        "contour_levels": levels,
        "vertex_count": mesh.vertex_count(),
        "triangle_count": mesh.face_count(),
    });
    std::fs::write(
        args.out_dir.join("metadata.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    files.push("metadata.json".to_owned());
    Ok(files)
}

fn triangulate(
    width: usize,
    points: &[Option<u32>],
    vertices: Vec<[f32; 3]>,
) -> Result<Mesh, OrchestratorError> {
    let mut indices = Vec::new();
    let mut normals = vec![[0.0_f64; 3]; vertices.len()];
    for (row, cells) in points.chunks_exact(width).enumerate() {
        for (&left, col) in cells.iter().zip(0..width.saturating_sub(2)) {
            let (Some(left), Some(right)) = (left, cells[col + 2]) else {
                continue;
            };
            for adjacent in [row.checked_sub(1), row.checked_add(1)]
                .into_iter()
                .flatten()
            {
                let Some(Some(mid)) = points.get(adjacent * width + col + 1).copied() else {
                    continue;
                };
                let mut triangle = [left, right, mid];
                let mut normal = face_normal(triangle.map(|i| vertices[i as usize]));
                if normal[2] == 0.0 {
                    continue;
                }
                if normal[2] < 0.0 {
                    triangle.swap(1, 2);
                    normal = normal.map(|value| -value);
                }
                for point in triangle {
                    for (component, increment) in normals[point as usize].iter_mut().zip(normal) {
                        *component += increment;
                    }
                }
                indices.extend(triangle);
            }
        }
    }
    let normals = normals
        .into_iter()
        .map(|normal| {
            let [x, y, z] = normal;
            let length = x.hypot(y).hypot(z);
            if length == 0.0 {
                [0.0, 0.0, 1.0]
            } else {
                normal.map(|component| (component / length) as f32)
            }
        })
        .collect();
    Ok(Mesh::new(vertices, normals, indices)?)
}

fn face_normal([a, b, c]: [[f32; 3]; 3]) -> [f64; 3] {
    let a = a.map(f64::from);
    let b = b.map(f64::from);
    let c = c.map(f64::from);
    let u: [f64; 3] = std::array::from_fn(|i| b[i] - a[i]);
    let v: [f64; 3] = std::array::from_fn(|i| c[i] - a[i]);
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

fn contour(mesh: &Mesh, values: &[f32], level: f32) -> ContourSet {
    let mut segments = Vec::new();
    let mut coincident_edges = HashSet::new();
    for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
        let mut crossing = [[0.0; 3]; 2];
        let mut exact_vertices = [None; 2];
        let mut count = 0;
        for (first, second) in [(a, b), (b, c), (c, a)] {
            // Canonical interpolation direction gives the same shared edge point.
            let (i, j) = (first.min(second) as usize, first.max(second) as usize);
            let (lo, hi) = (values[i], values[j]);
            if (lo >= level) == (hi >= level) {
                continue;
            }
            exact_vertices[count] = if lo == level {
                Some(i)
            } else {
                (hi == level).then_some(j)
            };
            let t = (f64::from(level) - f64::from(lo)) / (f64::from(hi) - f64::from(lo));
            let a = mesh.vertices[i].map(f64::from);
            let b = mesh.vertices[j].map(f64::from);
            crossing[count] = [
                (a[0] + (b[0] - a[0]) * t) as f32,
                (a[1] + (b[1] - a[1]) * t) as f32,
                level,
            ];
            count += 1;
        }
        let [p0, p1] = crossing;
        if let [Some(a), Some(b)] = exact_vertices
            && !coincident_edges.insert((a.min(b), a.max(b)))
        {
            continue;
        }
        if count == 2 && p0 != p1 {
            segments.push(ContourSegment { p0, p1 });
        }
    }
    ContourSet { level, segments }
}
