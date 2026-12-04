//! `KeptStore::gather`: rebuild a [`DataChunk`] from row addresses.
//!
//! Fixed values are copied; a string longer than 12 bytes becomes a [`StringView`] over the page
//! heap or the large value, so no value byte is copied. The views are valid while the page and
//! large value stay in memory: a released page stays until the store's fence, but a page that is
//! spilled frees its memory at once, so the caller must not hold a chunk gathered from a page
//! when it spills that page. The column type is matched once per column.

use sagax_core::{Result, SagaxError, ScalarValue};

use super::codec::{read_json_value, read_value};
use super::layout::Kind;
use super::layout::RowAddr;
use super::store::{KeptStore, Page, damaged};
use crate::DEFAULT_CHUNK_CAP;
use crate::string_view::StringView;
use crate::vector::{ColumnData, ColumnVector, DataChunk};

impl KeptStore {
    /// Gather the rows at `addrs` (at most [`DEFAULT_CHUNK_CAP`]) into `out`, in that order,
    /// taking the kept columns `cols` as the chunk's columns. `out` is reset, keeping its
    /// buffers when its schema already matches. Every page must be in memory and every large
    /// value read back; a released or spilled page is an error.
    pub fn gather(&self, addrs: &[RowAddr], cols: &[usize], out: &mut DataChunk) -> Result<()> {
        if addrs.len() > DEFAULT_CHUNK_CAP {
            return Err(SagaxError::Execution(
                "a chunk holds at most 1,024 rows".to_owned(),
            ));
        }
        let mut same = out.columns.len() == cols.len();
        for (c, &k) in out.columns.iter().zip(cols) {
            same = same && self.col_type(k).is_some_and(|t| *t == c.data_type);
        }
        if same {
            out.reset();
        } else {
            out.columns.clear();
            for &k in cols {
                let ty = self.col_type(k).ok_or_else(|| {
                    SagaxError::Execution("a kept column does not exist".to_owned())
                })?;
                out.columns
                    .push(ColumnVector::with_capacity(ty.clone(), DEFAULT_CHUNK_CAP));
            }
            out.selection.reset_flat(0);
            out.row_count = 0;
            out.arena.reset();
        }
        let DataChunk { columns, arena, .. } = out;
        for (col, &k) in columns.iter_mut().zip(cols) {
            self.gather_col(k, addrs, col, arena)?;
        }
        out.row_count = addrs.len();
        out.selection.reset_flat(addrs.len());
        Ok(())
    }

    fn gather_col(
        &self,
        k: usize,
        addrs: &[RowAddr],
        col: &mut ColumnVector,
        arena: &mut crate::string_view::ChunkArena,
    ) -> Result<()> {
        let kc = self.col(k)?;
        let n = addrs.len();
        match kc.kind {
            Kind::Null
            | Kind::Bool
            | Kind::Int64
            | Kind::Float64
            | Kind::Timestamp
            | Kind::Str
            | Kind::Bytes => {
                col.reset_all_null(n);
            }
            _ => col.clear(),
        }
        let ColumnVector { data, validity, .. } = col;
        let at = kc.data_off as usize;
        // Each address resolved to its page and validity once; the type is matched once, then one
        // loop per kind.
        let rows = addrs.iter().enumerate().map(|(i, a)| {
            let (p, slot) = self.locate(*a)?;
            let valid = kc.kind != Kind::Null && self.is_valid(p, kc, slot)?;
            Ok::<_, SagaxError>((i, p, slot, valid))
        });
        let word = |p: &Page, at: usize| -> Result<[u8; 8]> {
            p.buf.region(at, 8)?.try_into().map_err(|_| damaged())
        };
        match data {
            ColumnData::Null => {}
            ColumnData::Bool(v) => {
                for r in rows {
                    let (i, p, slot, valid) = r?;
                    if valid {
                        *v.get_mut(i).ok_or_else(damaged)? = p.buf.region(at + slot, 1)?[0];
                        validity.set(i, true);
                    }
                }
            }
            ColumnData::Int64(v) | ColumnData::Timestamp(v) => {
                for r in rows {
                    let (i, p, slot, valid) = r?;
                    if valid {
                        *v.get_mut(i).ok_or_else(damaged)? =
                            i64::from_le_bytes(word(p, at + slot * 8)?);
                        validity.set(i, true);
                    }
                }
            }
            ColumnData::Float64(v) => {
                for r in rows {
                    let (i, p, slot, valid) = r?;
                    if valid {
                        *v.get_mut(i).ok_or_else(damaged)? =
                            f64::from_le_bytes(word(p, at + slot * 8)?);
                        validity.set(i, true);
                    }
                }
            }
            ColumnData::String(v) | ColumnData::Bytes(v) => {
                for r in rows {
                    let (i, p, slot, valid) = r?;
                    if valid {
                        let b = self.slot_bytes(p, kc, slot)?;
                        // SAFETY: `b` lies in a page or large value that stays in memory while
                        // the chunk is held (the fence), and the page never moves.
                        *v.get_mut(i).ok_or_else(damaged)? =
                            unsafe { StringView::from_borrowed(b) };
                        validity.set(i, true);
                    }
                }
            }
            ColumnData::FixedVector { dim, data } => {
                let d = *dim as usize;
                for r in rows {
                    let (_, p, slot, valid) = r?;
                    validity.push(valid);
                    if valid {
                        let raw = p.buf.region(at + slot * d * 4, d * 4)?;
                        data.extend(
                            raw.as_chunks::<4>()
                                .0
                                .iter()
                                .map(|b| f32::from_le_bytes(*b)),
                        );
                    } else {
                        data.resize(data.len() + d, 0.0);
                    }
                }
            }
            ColumnData::Json(v) => {
                for r in rows {
                    let (_, p, slot, valid) = r?;
                    validity.push(valid);
                    v.push(if valid {
                        read_json_value(self.slot_bytes(p, kc, slot)?)?
                    } else {
                        sagax_core::JsonValue::Null
                    });
                }
            }
            ColumnData::List { offsets, child, .. } => {
                for r in rows {
                    let (_, p, slot, valid) = r?;
                    validity.push(valid);
                    if valid {
                        let ScalarValue::List(items) = read_value(self.slot_bytes(p, kc, slot)?)?
                        else {
                            return Err(damaged());
                        };
                        for item in &items {
                            child.push_scalar(item, arena)?;
                        }
                    }
                    offsets.push(child.len() as u32);
                }
            }
            ColumnData::Tuple { rows: out, .. } => {
                for r in rows {
                    let (_, p, slot, valid) = r?;
                    validity.push(valid);
                    out.push(if valid {
                        let ScalarValue::List(items) = read_value(self.slot_bytes(p, kc, slot)?)?
                        else {
                            return Err(damaged());
                        };
                        items
                    } else {
                        Vec::new()
                    });
                }
            }
        }
        Ok(())
    }
}
