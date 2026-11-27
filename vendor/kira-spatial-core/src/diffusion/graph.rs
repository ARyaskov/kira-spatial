use crate::diffusion::DiffusionConfig;
use crate::field::Field;
use crate::{CoreError, CoreResult, CsrGraph};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub fn diffuse_graph<'a>(
    field: &Field<'a>,
    graph: &CsrGraph,
    cfg: DiffusionConfig,
) -> CoreResult<Field<'a>> {
    cfg.validate()?;

    if graph.n as usize != field.len() {
        return Err(CoreError::LengthMismatch {
            what: "graph.n/field.len",
            expected: field.len(),
            got: graph.n as usize,
        });
    }

    let n = field.len();
    let mut current = vec![0.0_f64; n];
    let mut next = vec![0.0_f64; n];

    for i in 0..n {
        current[i] = field.values()[i] as f64;
        if !cfg.include_masked && !field.domain().is_valid(i) {
            current[i] = 0.0;
        }
    }

    let alpha = cfg.alpha as f64;
    for _ in 0..cfg.steps {
        #[cfg(feature = "parallel")]
        {
            next.par_iter_mut()
                .with_min_len(crate::field::ops::PAR_MIN_CHUNK)
                .enumerate()
                .try_for_each(|(idx, out)| -> CoreResult<()> {
                    if !cfg.include_masked && !field.domain().is_valid(idx) {
                        *out = 0.0;
                        return Ok(());
                    }
                    let i = idx as u32;
                    let (nbrs, w_opt) = graph.neighbors_with_weights(i)?;
                    if nbrs.is_empty() {
                        *out = current[idx];
                        return Ok(());
                    }
                    let fi = current[idx];
                    let mut delta = 0.0_f64;
                    match w_opt {
                        Some(ws) => {
                            for (&j, &w) in nbrs.iter().zip(ws.iter()) {
                                let fj = current[j as usize];
                                delta += (w as f64) * (fj - fi);
                            }
                        }
                        None => {
                            let norm = 1.0 / nbrs.len() as f64;
                            for &j in nbrs {
                                let fj = current[j as usize];
                                delta += norm * (fj - fi);
                            }
                        }
                    }
                    *out = fi + alpha * delta;
                    Ok(())
                })?;
            std::mem::swap(&mut current, &mut next);
        }

        #[cfg(not(feature = "parallel"))]
        {
            for i in 0..graph.n {
                let idx = i as usize;
                if !cfg.include_masked && !field.domain().is_valid(idx) {
                    next[idx] = 0.0;
                    continue;
                }

                let (nbrs, w_opt) = graph.neighbors_with_weights(i)?;
                if nbrs.is_empty() {
                    next[idx] = current[idx];
                    continue;
                }

                let fi = current[idx];
                let mut delta = 0.0_f64;

                match w_opt {
                    Some(ws) => {
                        for (&j, &w) in nbrs.iter().zip(ws.iter()) {
                            let fj = current[j as usize];
                            delta += (w as f64) * (fj - fi);
                        }
                    }
                    None => {
                        let norm = 1.0 / nbrs.len() as f64;
                        for &j in nbrs {
                            let fj = current[j as usize];
                            delta += norm * (fj - fi);
                        }
                    }
                }

                next[idx] = fi + alpha * delta;
            }
            std::mem::swap(&mut current, &mut next);
        }
    }

    let out: Vec<crate::field::FieldValue> = current
        .into_iter()
        .map(|v| v as crate::field::FieldValue)
        .collect();
    Field::new_unchecked(field.domain(), out)
}
