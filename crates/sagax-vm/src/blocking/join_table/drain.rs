//! Drain of a Right or Full join: after the probe input ends, the build rows no pair passed come out
//! in build order, in chunks of at most `out_cap` rows, with an all-null left side. Build rows with a NULL
//! key are in the store and never marked, so they come out here too.

use sagax_core::{DataType, Result, SagaxError};
use sagax_data::{DEFAULT_CHUNK_CAP, DataChunk};

use super::probe::Probed;
use super::seal::RowCursor;
use super::{JoinTable, Phase, corrupt};

/// Where a drain stands in the build rows.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DrainCursor {
    rows: RowCursor,
}

impl JoinTable {
    /// Emit the next unmatched build rows into `out` (reset first): `left_types` null columns,
    /// then the build columns, for at most `out_cap` rows. One work unit is charged per build row
    /// examined; the call stops when the budget is spent or the chunk is full and returns
    /// [`Probed::More`], and the caller calls again with the same cursor once it has taken `out`.
    /// Call it only after every probe chunk has been joined. A table whose kind keeps no
    /// unmatched build rows (anything but Right and Full) drains nothing.
    pub(crate) fn drain(
        &mut self,
        left_types: &[DataType],
        out: &mut DataChunk,
        cursor: &mut DrainCursor,
        budget_left: &mut usize,
    ) -> Result<Probed> {
        if self.phase != Phase::Sealed {
            return Err(SagaxError::Execution(
                "a join table is drained only after it is sealed".to_owned(),
            ));
        }
        if self.sp.is_some() {
            return Err(SagaxError::Execution(
                "a join table that spilled is drained with drain_spilled".to_owned(),
            ));
        }
        self.ensure_schema(left_types.len(), |i| left_types.get(i).ok_or_else(corrupt))?;
        self.pair_addr.clear();
        let mut done = !self.marks_matched();
        while !done && self.pair_addr.len() < self.out_cap && *budget_left > 0 {
            let Some((addr, _)) = cursor.rows.next(&self.store, usize::MAX)? else {
                done = true;
                break;
            };
            *budget_left -= 1;
            if !self.is_matched(addr)? {
                self.pair_addr.push(addr).map_err(|_| corrupt())?;
            }
        }
        let cnt = self.pair_addr.len();
        out.reset_for_schema(&self.out_schema, DEFAULT_CHUNK_CAP);
        for col in out.columns.iter_mut().take(left_types.len()) {
            col.pad_nulls_to(cnt);
        }
        if cnt > 0 {
            // SAFETY: the table is sealed and in memory (checked above), so its store neither
            // spills nor appends while `out` is read; the caller runs `out` through the stages
            // after the join before it calls the table again, and the table is released only
            // when the end of the pipeline has finished with every output chunk.
            unsafe {
                self.store.gather(
                    self.pair_addr.as_slice(),
                    &self.right_cols,
                    &mut self.gather,
                )?;
            }
            for (dst, src) in out
                .columns
                .iter_mut()
                .skip(left_types.len())
                .zip(self.gather.columns.iter_mut())
            {
                std::mem::swap(dst, src);
            }
            // Nested values gathered into the arena travel with their columns.
            std::mem::swap(&mut out.arena, &mut self.gather.arena);
        }
        out.row_count = cnt;
        out.selection.reset_flat(cnt);
        if done {
            *cursor = DrainCursor::default();
            Ok(Probed::Done)
        } else {
            Ok(Probed::More)
        }
    }
}
