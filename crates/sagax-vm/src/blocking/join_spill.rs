//! Partitioned disk-spill helper for Grace-hash [`super::join::HashJoinTable`].

use crate::handle::Shared;

use sagax_core::{Result, SagaxError, ScalarValue, SpillHandle, SpillStore};

use super::{read_scalar, read_u32, write_scalar};

pub(super) const JOIN_NUM_PARTS: usize = 16;
const SPILL_READ_CHUNK: usize = 256 * 1024;

pub(super) struct HashJoinSpiller<'l> {
    spill: Shared<'l, dyn SpillStore>,
    spill_bytes: u64,
    build_parts: Vec<Option<SpillHandle>>,
    probe_parts: Vec<Option<SpillHandle>>,
    null_right: Option<SpillHandle>,
    null_probe: Option<SpillHandle>,
}

impl<'l> HashJoinSpiller<'l> {
    pub(super) fn new(spill: Shared<'l, dyn SpillStore>) -> Self {
        Self {
            spill,
            spill_bytes: 0,
            build_parts: vec![None; JOIN_NUM_PARTS],
            probe_parts: vec![None; JOIN_NUM_PARTS],
            null_right: None,
            null_probe: None,
        }
    }

    pub(super) fn spill_bytes(&self) -> u64 {
        self.spill_bytes
    }

    pub(super) fn spill_build_row(
        &mut self,
        hash: u64,
        key: &[ScalarValue],
        row: &[ScalarValue],
    ) -> Result<()> {
        if key.iter().any(ScalarValue::is_null) {
            let h = match self.null_right {
                Some(h) => h,
                None => {
                    let h = self.spill.create_spill()?;
                    self.null_right = Some(h);
                    h
                }
            };
            let mut buf = Vec::new();
            encode_row_only(row, &mut buf);
            self.spill.write_spill(h, &buf)?;
            self.spill_bytes = self.spill_bytes.saturating_add(buf.len() as u64);
            return Ok(());
        }
        let part = ((hash >> 4) as usize) & (JOIN_NUM_PARTS - 1);
        let h = match self.build_parts[part] {
            Some(h) => h,
            None => {
                let h = self.spill.create_spill()?;
                self.build_parts[part] = Some(h);
                h
            }
        };
        let mut buf = Vec::new();
        encode_keyed_join_row(hash, key, row, &mut buf);
        self.spill.write_spill(h, &buf)?;
        self.spill_bytes = self.spill_bytes.saturating_add(buf.len() as u64);
        Ok(())
    }

    pub(super) fn spill_probe_row(
        &mut self,
        hash: u64,
        key: &[ScalarValue],
        lrow: &[ScalarValue],
    ) -> Result<()> {
        if key.iter().any(ScalarValue::is_null) {
            let h = match self.null_probe {
                Some(h) => h,
                None => {
                    let h = self.spill.create_spill()?;
                    self.null_probe = Some(h);
                    h
                }
            };
            let mut buf = Vec::new();
            encode_row_only(lrow, &mut buf);
            self.spill.write_spill(h, &buf)?;
            self.spill_bytes = self.spill_bytes.saturating_add(buf.len() as u64);
            return Ok(());
        }
        let part = ((hash >> 4) as usize) & (JOIN_NUM_PARTS - 1);
        let h = match self.probe_parts[part] {
            Some(h) => h,
            None => {
                let h = self.spill.create_spill()?;
                self.probe_parts[part] = Some(h);
                h
            }
        };
        let mut buf = Vec::new();
        encode_keyed_join_row(hash, key, lrow, &mut buf);
        self.spill.write_spill(h, &buf)?;
        self.spill_bytes = self.spill_bytes.saturating_add(buf.len() as u64);
        Ok(())
    }

    pub(super) fn take_null_right(&mut self) -> Result<Vec<Vec<ScalarValue>>> {
        take_plain_rows(&*self.spill, self.null_right.take())
    }

    pub(super) fn take_null_probe(&mut self) -> Result<Vec<Vec<ScalarValue>>> {
        take_plain_rows(&*self.spill, self.null_probe.take())
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn take_partition(
        &mut self,
        part: usize,
    ) -> Result<
        Option<(
            Vec<(Vec<ScalarValue>, u64, Vec<ScalarValue>)>,
            Vec<(Vec<ScalarValue>, Vec<ScalarValue>)>,
        )>,
    > {
        let bh = self.build_parts.get_mut(part).and_then(Option::take);
        let ph = self.probe_parts.get_mut(part).and_then(Option::take);
        if bh.is_none() && ph.is_none() {
            return Ok(None);
        }
        let build_rows = if let Some(h) = bh {
            read_all_keyed(&*self.spill, h)?
        } else {
            Vec::new()
        };
        let probe_rows = if let Some(h) = ph {
            read_all_keyed(&*self.spill, h)?
                .into_iter()
                .map(|(k, _, r)| (k, r))
                .collect()
        } else {
            Vec::new()
        };
        Ok(Some((build_rows, probe_rows)))
    }
}

impl Drop for HashJoinSpiller<'_> {
    fn drop(&mut self) {
        if let Some(h) = self.null_right.take() {
            self.spill.drop_spill(h);
        }
        if let Some(h) = self.null_probe.take() {
            self.spill.drop_spill(h);
        }
        for h in self.build_parts.iter_mut().filter_map(Option::take) {
            self.spill.drop_spill(h);
        }
        for h in self.probe_parts.iter_mut().filter_map(Option::take) {
            self.spill.drop_spill(h);
        }
    }
}

fn encode_row_only(row: &[ScalarValue], out: &mut Vec<u8>) {
    out.extend_from_slice(&(row.len() as u32).to_le_bytes());
    for v in row {
        write_scalar(out, v);
    }
}

fn encode_keyed_join_row(hash: u64, key: &[ScalarValue], row: &[ScalarValue], out: &mut Vec<u8>) {
    out.extend_from_slice(&hash.to_le_bytes());
    out.extend_from_slice(&(key.len() as u32).to_le_bytes());
    for v in key {
        write_scalar(out, v);
    }
    encode_row_only(row, out);
}

fn read_all_bytes(spill: &dyn SpillStore, handle: SpillHandle) -> Result<Vec<u8>> {
    let mut all = Vec::new();
    let mut off = 0u64;
    loop {
        let chunk = spill.read_spill(handle, off, SPILL_READ_CHUNK)?;
        if chunk.is_empty() {
            break;
        }
        off += chunk.len() as u64;
        all.extend_from_slice(&chunk);
    }
    spill.drop_spill(handle);
    Ok(all)
}

fn take_plain_rows(
    spill: &dyn SpillStore,
    handle: Option<SpillHandle>,
) -> Result<Vec<Vec<ScalarValue>>> {
    let Some(h) = handle else {
        return Ok(Vec::new());
    };
    let all = read_all_bytes(spill, h)?;
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < all.len() {
        let rlen = read_u32(&all, &mut pos)? as usize;
        let mut row = Vec::with_capacity(rlen);
        for _ in 0..rlen {
            row.push(read_scalar(&all, &mut pos)?);
        }
        out.push(row);
    }
    Ok(out)
}

pub(super) type KeyedJoinRow = (Vec<ScalarValue>, u64, Vec<ScalarValue>);

fn read_all_keyed(spill: &dyn SpillStore, handle: SpillHandle) -> Result<Vec<KeyedJoinRow>> {
    let all = read_all_bytes(spill, handle)?;
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < all.len() {
        let hbytes = all
            .get(pos..)
            .and_then(<[u8]>::first_chunk::<8>)
            .ok_or_else(|| SagaxError::Spill("EOF join hash".to_owned()))?;
        pos += 8;
        let hash = u64::from_le_bytes(*hbytes);
        let klen = read_u32(&all, &mut pos)? as usize;
        let mut key = Vec::with_capacity(klen);
        for _ in 0..klen {
            key.push(read_scalar(&all, &mut pos)?);
        }
        let rlen = read_u32(&all, &mut pos)? as usize;
        let mut row = Vec::with_capacity(rlen);
        for _ in 0..rlen {
            row.push(read_scalar(&all, &mut pos)?);
        }
        out.push((key, hash, row));
    }
    Ok(out)
}
