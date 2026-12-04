//! A lent column batch is read in place: fixed-width values and validity are the host's own
//! bytes, strings are views into the host's data, and the batch is checked once.

use sagax_core::{DataType, FieldId, ScalarValue};
use sagax_data::vector::ColumnData;
use sagax_data::{ColumnBatch, ColumnBufferRef, DataChunk, ValidityBitmap};

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Validity bytes of `n` rows, row `i` valid unless `i % 3 == 1`, exactly `ceil(n / 8)` bytes.
fn validity(n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n.div_ceil(8)];
    for i in (0..n).filter(|i| i % 3 != 1) {
        v[i / 8] |= 1 << (i % 8);
    }
    v
}

fn data_ptr(col: &sagax_data::ColumnVector) -> usize {
    match &col.data {
        ColumnData::Int64(b) | ColumnData::Timestamp(b) => b.as_ptr() as usize,
        ColumnData::Float64(b) => b.as_ptr() as usize,
        _ => panic!("not a fixed-width column"),
    }
}

#[test]
fn fixed_width_columns_and_validity_are_the_hosts_bytes_at_every_start() {
    let n = 41;
    let ints: Vec<i64> = (0..n as i64).collect();
    let floats: Vec<f64> = (0..n).map(|i| i as f64 * 0.5).collect();
    let valid = validity(n);
    let cols = [
        (
            FieldId(0),
            ColumnBufferRef::Int64 {
                values: &ints,
                validity: &valid,
            },
        ),
        (
            FieldId(1),
            ColumnBufferRef::Float64 {
                values: &floats,
                validity: &valid,
            },
        ),
        (
            FieldId(2),
            ColumnBufferRef::Timestamp {
                values: &ints,
                validity: &[],
            },
        ),
    ];
    let batch = ColumnBatch {
        columns: &cols,
        len: n,
    };
    let fids = [FieldId(0), FieldId(1), FieldId(2)];
    batch.check_columns(&fids).unwrap();
    let schema = [DataType::Int64, DataType::Float64, DataType::Timestamp];
    let mut chunk = DataChunk::with_schema(&schema, 64);
    // Start rows 0..=9 cover every bit offset 0 to 7, with an end that leaves a partial tail.
    for start in 0..=9 {
        for end in [start, start + 1, start + 9, n] {
            chunk.reset();
            unsafe { batch.bind_range(&fids, start, end, &mut chunk) }.unwrap();
            let len = end - start;
            assert_eq!(chunk.row_count, len);
            assert_eq!(data_ptr(&chunk.columns[0]), ints[start..].as_ptr() as usize);
            assert_eq!(
                data_ptr(&chunk.columns[1]),
                floats[start..].as_ptr() as usize
            );
            assert_eq!(data_ptr(&chunk.columns[2]), ints[start..].as_ptr() as usize);
            let copied: Vec<u8> = {
                let mut bytes = vec![0u8; len.div_ceil(8)];
                for i in (0..len).filter(|i| (start + i) % 3 != 1) {
                    bytes[i / 8] |= 1 << (i % 8);
                }
                bytes
            };
            let want = ValidityBitmap::from_lsb_bytes(&copied, len);
            for col in &chunk.columns[..2] {
                assert_eq!(col.validity.len(), len);
                for i in 0..len {
                    assert_eq!(col.validity.is_valid(i), want.is_valid(i), "{start} {i}");
                }
                for w in 0..len.div_ceil(64) {
                    let mask = if len - 64 * w >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << (len - 64 * w)) - 1
                    };
                    assert_eq!(col.validity.word(w) & mask, want.word(w) & mask);
                }
            }
            assert!(chunk.columns[2].validity.is_all_valid());
        }
    }
}

#[test]
fn a_validity_tail_the_host_did_not_pad_reads_null_not_garbage() {
    // 10 rows need 2 validity bytes; the host gave 1, so rows 8 and 9 read null.
    let ints = [1i64; 10];
    let valid = [0xFFu8];
    let cols = [(
        FieldId(0),
        ColumnBufferRef::Int64 {
            values: &ints,
            validity: &valid,
        },
    )];
    let batch = ColumnBatch {
        columns: &cols,
        len: 10,
    };
    let mut chunk = DataChunk::with_schema(&[DataType::Int64], 16);
    batch.check_columns(&[FieldId(0)]).unwrap();
    unsafe { batch.bind_range(&[FieldId(0)], 3, 10, &mut chunk) }.unwrap();
    let v = &chunk.columns[0].validity;
    assert_eq!(
        (0..7).map(|i| v.is_valid(i)).collect::<Vec<_>>(),
        [true, true, true, true, true, false, false]
    );
}

fn utf8_batch<'a>(offsets: &'a [i32], data: &'a [u8]) -> [(FieldId, ColumnBufferRef<'a>); 1] {
    [(
        FieldId(0),
        ColumnBufferRef::Utf8 {
            offsets,
            data,
            validity: &[],
        },
    )]
}

#[test]
fn string_views_for_unselected_rows_are_empty() {
    let data = b"alpha_long_string_value_1beta_long_string_value_02gamma";
    let offsets = [0, 25, 50, 55];
    let cols = utf8_batch(&offsets, data);
    let batch = ColumnBatch {
        columns: &cols,
        len: 3,
    };
    batch.check_columns(&[FieldId(0)]).unwrap();
    let mut chunk = DataChunk::with_schema(&[DataType::String], 4);
    chunk.row_count = 3;
    chunk.selection.set_indices(&[0, 2]);
    unsafe { batch.bind_range(&[FieldId(0)], 0, 3, &mut chunk) }.unwrap();
    let get = |i| unsafe { chunk.columns[0].get_scalar(i) };
    assert_eq!(
        get(0),
        ScalarValue::String("alpha_long_string_value_1".into())
    );
    assert_eq!(get(1), ScalarValue::String(String::new()));
    assert_eq!(get(2), ScalarValue::String("gamma".into()));
    match &chunk.columns[0].data {
        ColumnData::String(views) => {
            assert_eq!(views[1].len(), 0);
            // A long value is a pointer into the host's data, not a copy.
            let p = unsafe { views[0].as_bytes() }.as_ptr() as usize;
            assert_eq!(p, data.as_ptr() as usize);
        }
        _ => panic!("string column"),
    }
}

#[test]
fn invalid_utf8_or_a_split_character_fails_the_whole_batch() {
    let euro = "\u{20AC}".as_bytes(); // 3 bytes
    let mut data = Vec::new();
    data.extend_from_slice(b"ab");
    data.extend_from_slice(euro);
    let split = [0, 3, 5]; // boundary inside the euro sign
    let cols = utf8_batch(&split, &data);
    let batch = ColumnBatch {
        columns: &cols,
        len: 2,
    };
    assert!(batch.check_columns(&[FieldId(0)]).is_err());
    let bad = [b'a', 0xFF, b'b'];
    let off = [0, 1, 3];
    let cols = utf8_batch(&off, &bad);
    let batch = ColumnBatch {
        columns: &cols,
        len: 2,
    };
    let err = batch.check_columns(&[FieldId(0)]).unwrap_err();
    assert!(err.to_string().contains("UTF-8"), "{err}");
    // Bytes are not text: the same bytes pass as Binary.
    let bin = [(
        FieldId(0),
        ColumnBufferRef::Binary {
            offsets: &off,
            data: &bad,
            validity: &[],
        },
    )];
    ColumnBatch {
        columns: &bin,
        len: 2,
    }
    .check_columns(&[FieldId(0)])
    .unwrap();
    // Offsets that go backwards or leave the data are refused for both kinds.
    for offs in [[0, 2, 1], [0, 1, 9], [-1, 1, 2]] {
        let cols = utf8_batch(&offs, &bad);
        let batch = ColumnBatch {
            columns: &cols,
            len: 2,
        };
        assert!(batch.check_columns(&[FieldId(0)]).is_err(), "{offs:?}");
    }
}

#[test]
fn the_batch_check_equals_per_value_validation() {
    let alphabet: [&[u8]; 12] = [
        b"a",
        b"Z",
        b" ",
        "\u{e9}".as_bytes(),
        "\u{20AC}".as_bytes(),
        "\u{1F600}".as_bytes(),
        &[0x80],
        &[0xBF],
        &[0xC3],
        &[0xE2, 0x82],
        &[0xFF],
        &[0xF0, 0x9F],
    ];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let (mut valid, mut invalid) = (0, 0);
    for _ in 0..40_000 {
        let mut data = Vec::new();
        for _ in 0..(xorshift(&mut s) % 14) {
            data.extend_from_slice(alphabet[(xorshift(&mut s) % 12) as usize]);
        }
        // Random non-decreasing offsets over the bytes, with repeats (empty values).
        let rows = (xorshift(&mut s) % 6) as usize;
        let mut offsets = vec![0i32];
        let mut at = (xorshift(&mut s) % (data.len() as u64 + 1)) as usize;
        offsets[0] = at as i32;
        for _ in 0..rows {
            let room = data.len() - at;
            at += (xorshift(&mut s) % (room as u64 + 1)) as usize;
            offsets.push(at as i32);
        }
        let want = offsets
            .windows(2)
            .all(|w| core::str::from_utf8(&data[w[0] as usize..w[1] as usize]).is_ok());
        let cols = utf8_batch(&offsets, &data);
        let batch = ColumnBatch {
            columns: &cols,
            len: rows,
        };
        assert_eq!(
            batch.check_columns(&[FieldId(0)]).is_ok(),
            want,
            "{data:?} {offsets:?}"
        );
        if want {
            valid += 1;
        } else {
            invalid += 1;
        }
    }
    assert!(valid > 2_000 && invalid > 2_000, "{valid} {invalid}");
}

/// `checked` covers every column of the batch, also one no query projects.
#[test]
fn checked_fails_on_a_bad_column_nobody_projects_and_passes_a_valid_or_empty_batch() {
    let ints: Vec<i64> = (0..4).collect();
    let euro = "\u{20AC}".as_bytes();
    let good_data = b"abcdefgh";
    let good_offsets = [0, 2, 4, 6, 8];
    let mut euro_data = b"ab".to_vec();
    euro_data.extend_from_slice(euro);
    euro_data.extend_from_slice(b"xxxxx");
    let invalid = [b'a', 0xFF, b'b', b'c', b'd', b'e', b'f', b'g'];
    let cases: [(&str, &[i32], &[u8], usize); 5] = [
        ("invalid UTF-8", &good_offsets, &invalid, 4),
        ("split character", &[0, 3, 4, 6, 10], &euro_data, 4),
        ("decreasing offsets", &[0, 4, 2, 6, 8], good_data, 4),
        ("offset past the data", &[0, 2, 4, 6, 100], good_data, 4),
        ("short values buffer", &good_offsets, good_data, 9),
    ];
    for (name, offsets, data, len) in cases {
        let cols = [
            (
                FieldId(0),
                ColumnBufferRef::Int64 {
                    values: if name == "short values buffer" {
                        &ints[..2]
                    } else {
                        &ints
                    },
                    validity: &[],
                },
            ),
            (
                FieldId(1),
                ColumnBufferRef::Utf8 {
                    offsets,
                    data,
                    validity: &[],
                },
            ),
        ];
        let batch = ColumnBatch {
            columns: &cols,
            len: if name == "short values buffer" {
                4
            } else {
                len
            },
        };
        assert!(
            matches!(batch.checked(), Err(sagax_core::SagaxError::ColumnBatch(_))),
            "{name}"
        );
    }
    let cols = [
        (
            FieldId(0),
            ColumnBufferRef::Int64 {
                values: &ints,
                validity: &[],
            },
        ),
        (
            FieldId(1),
            ColumnBufferRef::Utf8 {
                offsets: &good_offsets,
                data: good_data,
                validity: &[],
            },
        ),
    ];
    let ok = ColumnBatch {
        columns: &cols,
        len: 4,
    }
    .checked()
    .unwrap();
    assert_eq!(ok.batch().len, 4);
    let empty = [(
        FieldId(0),
        ColumnBufferRef::Utf8 {
            offsets: &[],
            data: &[],
            validity: &[],
        },
    )];
    assert!(
        ColumnBatch {
            columns: &empty,
            len: 0
        }
        .checked()
        .is_ok()
    );
}

type Corrupt = fn(&mut Vec<i32>);

fn view_bytes(v: sagax_core::vector::StringView) -> [u8; 16] {
    // SAFETY: a view is 16 plain bytes; the padding of an inline view is zero.
    unsafe { core::mem::transmute::<sagax_core::vector::StringView, [u8; 16]>(v) }
}

/// Binds rows `start..start + count` of `offsets` as a Utf8 column, selecting `selected` rows
/// (all rows when `None`), and returns the 16 bytes of every view.
fn bound_views(
    offsets: &[i32],
    data: &[u8],
    start: usize,
    count: usize,
    selected: Option<&[u16]>,
) -> Vec<[u8; 16]> {
    let cols = utf8_batch(offsets, data);
    let batch = ColumnBatch {
        columns: &cols,
        len: offsets.len() - 1,
    };
    let mut chunk = DataChunk::with_schema(&[DataType::String], count);
    if let Some(sel) = selected {
        chunk.row_count = count;
        chunk.selection.set_indices(sel);
    }
    // SAFETY: the buffers outlive the chunk; the data is ASCII.
    unsafe { batch.bind_range(&[FieldId(0)], start, start + count, &mut chunk) }.unwrap();
    match &chunk.columns[0].data {
        ColumnData::String(views) => views.iter().map(|v| view_bytes(*v)).collect(),
        _ => panic!("string column"),
    }
}

/// The views the clamping constructor gives for the same window.
fn clamped_views(
    offsets: &[i32],
    data: &[u8],
    start: usize,
    count: usize,
    selected: Option<&[u16]>,
) -> Vec<[u8; 16]> {
    (0..count)
        .map(|i| {
            if selected.is_some_and(|s| !s.contains(&(i as u16))) {
                return view_bytes(sagax_core::vector::StringView::EMPTY);
            }
            let (s, e) = (offsets[start + i], offsets[start + i + 1]);
            // SAFETY: `data` outlives the view.
            view_bytes(unsafe {
                sagax_core::vector::StringView::from_span(data, s as usize, e as usize)
            })
        })
        .collect()
}

#[test]
fn a_bound_utf8_window_equals_the_clamped_views_clean_or_not() {
    let mut rng = 0x1234_5678_9abc_def1u64;
    let data: Vec<u8> = (0..300)
        .map(|_| b'a' + (xorshift(&mut rng) % 26) as u8)
        .collect();
    let count = 64usize;
    let mut clean = vec![0i32];
    for _ in 0..count + 5 {
        let step = (xorshift(&mut rng) % 21) as i32;
        let next = (*clean.last().unwrap() + step).min(data.len() as i32);
        clean.push(next);
    }
    let corrupt: [(&str, Corrupt); 4] = [
        ("clean", |_| {}),
        ("negative", |o| o[9] = -4),
        ("decreasing", |o| o.swap(20, 21)),
        ("past the data", |o| o[40] = 5_000),
    ];
    let dense: Vec<u16> = (0..count as u16).step_by(2).collect();
    let sparse = [3u16];
    for (name, corrupt) in &corrupt {
        let mut offsets = clean.clone();
        corrupt(&mut offsets);
        for start in [0, 2] {
            for sel in [None, Some(&dense[..]), Some(&sparse[..])] {
                assert_eq!(
                    bound_views(&offsets, &data, start, count, sel),
                    clamped_views(&offsets, &data, start, count, sel),
                    "{name} start {start} sel {:?}",
                    sel.map(<[u16]>::len)
                );
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Form {
    Flat,
    Sorted,
    Unsorted,
    Bits,
}

/// Binds `count` rows under a selection of the given form over `rows` (which may hold rows at
/// and past `count`) and returns the 16 bytes of every view.
fn bound_with_form(
    offsets: &[i32],
    data: &[u8],
    count: usize,
    form: Form,
    rows: &[u16],
) -> Vec<[u8; 16]> {
    let cols = utf8_batch(offsets, data);
    let batch = ColumnBatch {
        columns: &cols,
        len: offsets.len() - 1,
    };
    let mut chunk = DataChunk::with_schema(&[DataType::String], count);
    chunk.row_count = count;
    match form {
        Form::Flat => chunk.selection.reset_flat(rows.len()),
        Form::Sorted | Form::Unsorted => chunk.selection.set_indices(rows),
        Form::Bits => {
            let domain = rows.iter().map(|&r| r as usize + 1).max().unwrap_or(0);
            let mut words = vec![0u64; domain.div_ceil(64)];
            rows.iter()
                .for_each(|&r| words[r as usize / 64] |= 1 << (r % 64));
            chunk.selection.set_from_bitmap(&words, domain);
        }
    }
    // SAFETY: the buffers outlive the chunk; the data is ASCII.
    unsafe { batch.bind_range(&[FieldId(0)], 0, count, &mut chunk) }.unwrap();
    match &chunk.columns[0].data {
        ColumnData::String(views) => views.iter().map(|v| view_bytes(*v)).collect(),
        _ => panic!("string column"),
    }
}

#[test]
fn every_selection_form_binds_the_selected_rows_and_leaves_the_rest_empty() {
    let mut rng = 0x0dd_ba11_cafe_f00du64;
    let data: Vec<u8> = (0..400)
        .map(|_| b'a' + (xorshift(&mut rng) % 26) as u8)
        .collect();
    for round in 0..300 {
        let count = 1 + (xorshift(&mut rng) % 150) as usize;
        let mut offsets = vec![0i32];
        for _ in 0..count {
            let step = (xorshift(&mut rng) % 30) as i32;
            offsets.push((offsets[offsets.len() - 1] + step).min(data.len() as i32));
        }
        match round % 4 {
            1 => offsets[(xorshift(&mut rng) as usize) % (count + 1)] = -3,
            2 => {
                let k = (xorshift(&mut rng) as usize) % count;
                offsets.swap(k, k + 1);
            }
            3 => offsets[(xorshift(&mut rng) as usize) % (count + 1)] = 9_999,
            _ => {}
        }
        // Ascending distinct rows, some at and past `count`.
        let mut sorted: Vec<u16> = (0..count as u16 + 5)
            .filter(|_| xorshift(&mut rng).is_multiple_of(3))
            .collect();
        sorted.push(count as u16 + 2);
        sorted.dedup();
        let mut unsorted = sorted.clone();
        unsorted.reverse();
        for (form, rows) in [
            (Form::Flat, (0..count as u16 + 3).collect::<Vec<_>>()),
            (Form::Sorted, sorted.clone()),
            (Form::Unsorted, unsorted),
            (Form::Bits, sorted),
        ] {
            let got = bound_with_form(&offsets, &data, count, form, &rows);
            let want: Vec<[u8; 16]> = (0..count)
                .map(|i| {
                    if rows.contains(&(i as u16)) {
                        // SAFETY: `data` outlives the view.
                        view_bytes(unsafe {
                            sagax_core::vector::StringView::from_span(
                                &data,
                                offsets[i] as usize,
                                offsets[i + 1] as usize,
                            )
                        })
                    } else {
                        view_bytes(sagax_core::vector::StringView::EMPTY)
                    }
                })
                .collect();
            assert_eq!(got, want, "round {round} count {count} form {form:?}");
        }
    }
}
