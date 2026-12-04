// Expected behaviour: master plan 2.4, 2.14 & 6.1 (a kept plan run over host-provided
// rows equals the same filter/project plan run over a scan of those rows).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    BinaryOp, CappedLedger, CollectionId, DataType, ExecutionKnobs, Expr, FieldId, MemoryRowSink,
    MemorySpillStore, NativeHooks, ParamValue, PipelineDriver, PlanLowerer, PlanNode, PlanSpec,
    ReferenceEvaluator, ResumeInput, SimdTable, StandardDialect, Step,
};
use sagax_pbt::{SampleHost, check_source, drive_row_pages, gen_rows, sample_catalog};

#[test]
fn prop_kept_plan_equals_scan() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check_source(&Config::default().tests(80), |g: &mut Source| {
        let rows = gen_rows(g, 20);
        let host = SampleHost::new(rows.clone());
        let thresh = g.int(-100i64..=100);

        let scan_plan = PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        };
        let kept_plan = PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::KeptInput {
                    schema: vec![
                        DataType::String,
                        DataType::Int64,
                        DataType::Float64,
                        DataType::Bool,
                    ],
                }),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        };

        let expected = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&scan_plan, &[ParamValue::Int64(thresh)], None)
            .map_err(|e| e.to_string())?;

        let params = [ParamValue::Int64(thresh)];
        let scan_prog =
            Arc::new(PlanLowerer::lower(&scan_plan, &cat, &*dialect).map_err(|e| e.to_string())?);
        let mut scan_drv = PipelineDriver::new(
            scan_prog,
            &params,
            Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
            host.registry(),
            None,
            Arc::new(CappedLedger::new(1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        let mut scan_sink = MemoryRowSink::new();
        drive_row_pages(&mut scan_drv, &host, 6, 100, &mut scan_sink).map_err(|e| e.to_string())?;

        let kept_prog =
            Arc::new(PlanLowerer::lower(&kept_plan, &cat, &*dialect).map_err(|e| e.to_string())?);
        let mut kept_drv = PipelineDriver::new(
            kept_prog,
            &params,
            dialect.clone(),
            host.registry(),
            None,
            Arc::new(CappedLedger::new(1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        let mut kept_sink = MemoryRowSink::new();
        assert!(matches!(
            kept_drv
                .resume(None, 100, &mut kept_sink)
                .map_err(|e| e.to_string())?,
            Step::NeedPage(_)
        ));
        let step = kept_drv
            .resume(
                Some(ResumeInput::DecodedRows { rows, eof: true }),
                100,
                &mut kept_sink,
            )
            .map_err(|e| e.to_string())?;
        if !matches!(step, Step::Done) {
            return Err("expected Step::Done for kept plan".to_owned());
        }

        if scan_sink.rows != expected || kept_sink.rows != expected {
            return Err("kept plan differed from scan".to_owned());
        }
        Ok(())
    })
    .assert_passed();
}

// Expected behaviour: design 2-kept-rows-and-output section A (append_selected then gather of any
// row order gives the source rows; a spilled page reads back to the same rows; damage is an error).
mod store {
    use std::sync::Arc;

    use ephyra::{Config, Source};
    use sagax::{CappedLedger, DataType, Ledger, MemorySpillStore, ScalarValue, SpillStore};
    use sagax_data::DataChunk;
    use sagax_data::kept::{AppendSrc, KeptConfig, KeptStore, RowAddr, RunMemory};
    use sagax_pbt::check_source;

    /// A spill store that flips one byte of every read.
    struct Flip(MemorySpillStore, usize);

    impl SpillStore for Flip {
        fn create_spill(&self) -> sagax::Result<sagax::SpillHandle> {
            self.0.create_spill()
        }
        fn write_spill(&self, h: sagax::SpillHandle, b: &[u8]) -> sagax::Result<()> {
            self.0.write_spill(h, b)
        }
        fn read_spill(
            &self,
            h: sagax::SpillHandle,
            off: u64,
            max: usize,
        ) -> sagax::Result<Vec<u8>> {
            let mut v = self.0.read_spill(h, off, max)?;
            if let Some(b) = v.get_mut(self.1) {
                *b ^= 0xff;
            }
            Ok(v)
        }
        fn drop_spill(&self, h: sagax::SpillHandle) {
            self.0.drop_spill(h);
        }
    }

    fn schema() -> Vec<DataType> {
        vec![
            DataType::Int64,
            DataType::Bool,
            DataType::String,
            DataType::Bytes,
            DataType::List(Box::new(DataType::Int64)),
            DataType::Float64,
            DataType::Timestamp,
        ]
    }

    /// A value size drawn from empty, inline, heap and (rarely) out-of-line classes.
    fn size(g: &mut Source) -> usize {
        match g.int(0u8..=19) {
            0..=4 => g.int(0usize..=12),
            5..=17 => g.int(13usize..=3000),
            18 => g.int(3000usize..=70_000),
            _ => g.int(262_145usize..=300_000),
        }
    }

    fn gen_row(g: &mut Source) -> Vec<ScalarValue> {
        let null = |g: &mut Source| g.bool_with(0.15);
        let n = size(g);
        let seed = g.int(0u8..=25);
        let text: String = (0..n)
            .map(|i| char::from(b'a' + (i as u8).wrapping_add(seed) % 26))
            .collect();
        let list_len = g.int(0usize..=4);
        vec![
            if null(g) {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(g.int(-1000i64..=1000))
            },
            if null(g) {
                ScalarValue::Null
            } else {
                ScalarValue::Bool(g.bool())
            },
            if null(g) {
                ScalarValue::Null
            } else {
                ScalarValue::String(text.clone())
            },
            if null(g) {
                ScalarValue::Null
            } else {
                ScalarValue::Bytes(text.into_bytes())
            },
            if null(g) {
                ScalarValue::Null
            } else {
                ScalarValue::List(
                    (0..list_len)
                        .map(|i| ScalarValue::Int64(i as i64))
                        .collect(),
                )
            },
            if null(g) {
                ScalarValue::Null
            } else {
                ScalarValue::Float64(f64::from(g.int(-1000i32..=1000)) / 8.0)
            },
            if null(g) {
                ScalarValue::Null
            } else {
                ScalarValue::Timestamp(g.int(-1_000_000i64..=1_000_000))
            },
        ]
    }

    fn rows_of(c: &DataChunk) -> Vec<Vec<ScalarValue>> {
        (0..c.selection.len())
            .map(|i| {
                c.columns
                    .iter()
                    // SAFETY: the chunk and its arena are alive for the whole test.
                    .map(|col| unsafe { col.get_scalar(c.selection.get(i) as usize) })
                    .collect()
            })
            .collect()
    }

    fn build(rows: &[Vec<ScalarValue>]) -> DataChunk {
        let mut c = DataChunk::with_schema(&schema(), rows.len().max(1));
        let DataChunk { columns, arena, .. } = &mut c;
        for r in rows {
            for (col, v) in columns.iter_mut().zip(r) {
                col.push_scalar(v, arena).expect("push");
            }
        }
        c.row_count = rows.len();
        c.selection.reset_flat(rows.len());
        c
    }

    /// Append every row, spilling the oldest resident page whenever the store stalls.
    fn append_all(
        s: &mut KeptStore,
        c: &DataChunk,
        mem: &mut RunMemory,
        sp: &dyn SpillStore,
    ) -> Vec<RowAddr> {
        let n = c.selection.len();
        let cols: Vec<usize> = (0..s.width()).collect();
        let mut out = Vec::with_capacity(n);
        let mut buf = vec![RowAddr::new(0, 0); n];
        while out.len() < n {
            let src = AppendSrc {
                chunk: c,
                from: out.len(),
                cols: &cols,
                keys: None,
            };
            // SAFETY: the chunk is alive and unchanged.
            let k = unsafe { s.append_selected(&src, mem, sp, &mut buf[..n - out.len()]) }
                .expect("append");
            out.extend_from_slice(&buf[..k]);
            if out.len() < n {
                let page = (0..s.page_count())
                    .find(|p| s.is_resident(*p))
                    .expect("resident");
                s.spill_page(page, mem, sp).expect("spill");
            }
        }
        out
    }

    fn reload(s: &mut KeptStore, addrs: &[RowAddr], mem: &mut RunMemory, sp: &dyn SpillStore) {
        for p in 0..s.page_count() {
            if s.is_spilled(p) {
                s.read_page(p, mem, sp).expect("read page");
            }
        }
        for a in addrs {
            for col in [2, 3] {
                s.load_large(*a, col, mem, sp).expect("load large");
            }
        }
    }

    #[test]
    fn prop_append_gather_equals_source_rows() {
        check_source(&Config::default().tests(40), |g: &mut Source| {
            let n = g.int(1usize..=40);
            let rows: Vec<_> = (0..n).map(|_| gen_row(g)).collect();
            let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(256 * 1024 * 1024));
            let mut mem = RunMemory::default();
            mem.bind(&ledger).expect("bind");
            let sp = MemorySpillStore::default();
            let rpp = g.int(1u16..=8);
            let budget = *g.pick(&[1usize << 20, 4 << 20, 32 << 20]);
            let mut s = KeptStore::new(
                &schema(),
                KeptConfig {
                    rows_per_page: rpp,
                    budget,
                    key_bound: 0,
                },
            )
            .expect("store");
            let mut chunk = build(&rows);
            // A random selection of the rows, in ascending order, so the store sees positions
            // that are not 0..n.
            let kept: Vec<usize> = (0..n).filter(|_| g.bool_with(0.7)).collect();
            if kept.len() < n {
                let idx: Vec<u16> = kept.iter().map(|i| *i as u16).collect();
                chunk.selection.set_indices(&idx);
            }
            let addrs = append_all(&mut s, &chunk, &mut mem, &sp);
            reload(&mut s, &addrs, &mut mem, &sp);
            let m = kept.len();
            // Any order: a random permutation prefix of the selected rows (no repeats).
            let mut order: Vec<usize> = (0..m).collect();
            for i in (1..m).rev() {
                order.swap(i, g.int(0..=i));
            }
            order.truncate(if m == 0 { 0 } else { g.int(1usize..=m) });
            let picked: Vec<RowAddr> = order.iter().map(|i| addrs[*i]).collect();
            let cols: Vec<usize> = (0..schema().len()).collect();
            let mut out = DataChunk::empty();
            s.gather(&picked, &cols, &mut out).expect("gather");
            let want: Vec<_> = order.iter().map(|i| rows[kept[*i]].clone()).collect();
            assert_eq!(rows_of(&out), want);
            s.release(&mut mem, &sp).expect("release");
            assert_eq!(mem.held(), 0, "release returns every charged byte");
            mem.end_run(0);
            assert_eq!(ledger.used_bytes(), 0, "release returns every charged byte");
            Ok(())
        })
        .assert_passed();
    }

    #[test]
    fn prop_spilled_page_bytes_survive_and_damage_is_an_error() {
        check_source(&Config::default().tests(40), |g: &mut Source| {
            let n = g.int(1usize..=12);
            let rows: Vec<_> = (0..n)
                .map(|_| {
                    let mut r = gen_row(g);
                    // Keep the page small: this property is about page bytes, not large values.
                    for v in &mut r {
                        if let ScalarValue::String(s) = v {
                            s.truncate(500)
                        }
                        if let ScalarValue::Bytes(b) = v {
                            b.truncate(500)
                        }
                    }
                    r
                })
                .collect();
            let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(64 * 1024 * 1024));
            let mut mem = RunMemory::default();
            mem.bind(&ledger).expect("bind");
            let sp = MemorySpillStore::default();
            let mut s = KeptStore::new(
                &schema(),
                KeptConfig {
                    rows_per_page: 64,
                    budget: 8 << 20,
                    key_bound: 0,
                },
            )
            .expect("store");
            let chunk = build(&rows);
            let addrs = append_all(&mut s, &chunk, &mut mem, &sp);
            let before = s.page_bytes(0).expect("bytes").to_vec();
            s.spill_page(0, &mut mem, &sp).expect("spill");
            s.read_page(0, &mut mem, &sp).expect("read");
            assert_eq!(s.page_bytes(0).expect("bytes"), &before[..]);
            let cols: Vec<usize> = (0..schema().len()).collect();
            let mut out = DataChunk::empty();
            s.gather(&addrs, &cols, &mut out).expect("gather");
            assert_eq!(rows_of(&out), rows);
            // Damage one byte of a spilled copy's header: the read is an error, never a wrong row.
            let bad = Flip(MemorySpillStore::default(), g.int(0usize..=27));
            let mut t = KeptStore::new(
                &schema(),
                KeptConfig {
                    rows_per_page: 64,
                    budget: 8 << 20,
                    key_bound: 0,
                },
            )
            .expect("store");
            append_all(&mut t, &chunk, &mut mem, &bad);
            t.spill_page(0, &mut mem, &bad).expect("spill");
            assert!(t.read_page(0, &mut mem, &bad).is_err());
            Ok(())
        })
        .assert_passed();
    }
}
