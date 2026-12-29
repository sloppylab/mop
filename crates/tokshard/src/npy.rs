//! Minimal .npy v1.0 writer/parser for 1-D little-endian unsigned arrays.
use crate::Dtype;
use anyhow::{bail, Result};

/// Fixed header size (multiple of 64 as numpy recommends); lets us rewrite the shape in place.
pub const HEADER_LEN: usize = 128;

pub fn header(dtype: Dtype, n: u64) -> Vec<u8> {
    let dict = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': ({},), }}",
        dtype.npy_descr(),
        n
    );
    let mut h = Vec::with_capacity(HEADER_LEN);
    h.extend_from_slice(b"\x93NUMPY\x01\x00");
    let body_len = (HEADER_LEN - 10) as u16;
    h.extend_from_slice(&body_len.to_le_bytes());
    h.extend_from_slice(dict.as_bytes());
    while h.len() < HEADER_LEN - 1 {
        h.push(b' ');
    }
    h.push(b'\n');
    assert_eq!(h.len(), HEADER_LEN);
    h
}

/// Parse a header: returns (dtype, n_elements, data_offset).
pub fn parse_header(buf: &[u8]) -> Result<(Dtype, u64, usize)> {
    if buf.len() < 10 || &buf[..6] != b"\x93NUMPY" || buf[6] != 1 {
        bail!("not an npy v1.x file");
    }
    let hl = u16::from_le_bytes([buf[8], buf[9]]) as usize;
    if buf.len() < 10 + hl {
        bail!("short npy header");
    }
    let s = std::str::from_utf8(&buf[10..10 + hl])?;
    let dtype = if s.contains("'<u2'") {
        Dtype::U16
    } else if s.contains("'<u4'") {
        Dtype::U32
    } else {
        bail!("unsupported npy dtype in header: {s}")
    };
    let i = s
        .find("'shape': (")
        .ok_or_else(|| anyhow::anyhow!("no shape"))?
        + "'shape': (".len();
    let j = s[i..]
        .find(',')
        .ok_or_else(|| anyhow::anyhow!("bad shape"))?
        + i;
    let n: u64 = s[i..j].trim().parse()?;
    Ok((dtype, n, 10 + hl))
}
