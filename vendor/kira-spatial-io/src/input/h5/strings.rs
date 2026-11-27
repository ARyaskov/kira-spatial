//! HDF5 string-dataset readers covering variable-length and fixed-width layouts.

use crate::error::SpatialIoError;

/// Decodes an HDF5 string dataset of unknown storage flavour into owned `String`s.
pub fn read_string_dataset_any(
    ds: &hdf5::Dataset,
    path: &str,
) -> Result<Vec<String>, SpatialIoError> {
    decode_strings(ds).map_err(|error| {
        SpatialIoError::UnsupportedFormat(format!("cannot decode strings at {path}: {error}"))
    })
}

fn decode_strings(ds: &hdf5::Dataset) -> hdf5::Result<Vec<String>> {
    use hdf5::types::{
        FixedAscii, FixedUnicode, IntSize, TypeDescriptor, VarLenAscii, VarLenUnicode,
    };
    let descriptor = ds.dtype()?.to_descriptor()?;
    match descriptor {
        TypeDescriptor::VarLenAscii => {
            return Ok(ds
                .read_raw::<VarLenAscii>()?
                .into_iter()
                .map(|v| v.to_string())
                .collect());
        }
        TypeDescriptor::VarLenUnicode => {
            return Ok(ds
                .read_raw::<VarLenUnicode>()?
                .into_iter()
                .map(|v| v.to_string())
                .collect());
        }
        _ => (),
    }
    macro_rules! read_width {
        ($capacity:expr) => {
            match &descriptor {
                TypeDescriptor::FixedAscii(width) if *width <= $capacity => {
                    return Ok(ds
                        .read_raw::<FixedAscii<$capacity>>()?
                        .into_iter()
                        .map(|value| value.to_string())
                        .collect());
                }
                TypeDescriptor::FixedUnicode(width) if *width <= $capacity => {
                    return Ok(ds
                        .read_raw::<FixedUnicode<$capacity>>()?
                        .into_iter()
                        .map(|value| value.to_string())
                        .collect());
                }
                TypeDescriptor::FixedArray(inner, width)
                    if *width == $capacity && **inner == TypeDescriptor::Unsigned(IntSize::U1) =>
                {
                    return Ok(ds
                        .read_raw::<[u8; $capacity]>()?
                        .iter()
                        .map(|bytes| {
                            let end = bytes
                                .iter()
                                .position(|&byte| byte == 0)
                                .unwrap_or(bytes.len());
                            String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
                        })
                        .collect());
                }
                _ => (),
            }
        };
    }
    read_width!(16);
    read_width!(24);
    read_width!(32);
    read_width!(48);
    read_width!(64);
    read_width!(96);
    read_width!(128);
    read_width!(192);
    read_width!(256);
    read_width!(384);
    read_width!(512);
    read_width!(768);
    read_width!(1024);
    read_width!(1536);
    read_width!(2048);
    Err(hdf5::Error::Internal(format!(
        "unsupported string type {descriptor}"
    )))
}

/// Tries to read an optional string dataset; returns `Ok(None)` when the path is missing.
pub fn read_optional_string_dataset(
    file: &hdf5::File,
    path: &str,
) -> Result<Option<Vec<String>>, SpatialIoError> {
    match file.dataset(path) {
        Ok(ds) => Ok(Some(read_string_dataset_any(&ds, path)?)),
        Err(_) => Ok(None),
    }
}
