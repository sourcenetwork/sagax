//! Deterministic dataset generated once as Arrow arrays and read by both engines.
//!
//! Rows are generated in segments of [`SEGMENT_PAGES`] pages, each segment seeded from its own
//! index, so the dataset is identical for any generator thread count. Every page owns compact
//! buffers sized to the page, so Arrow's per-batch memory statistics are the page's real size.

use std::ops::Range;
use std::sync::Arc;
use std::thread;

use datafusion::arrow::array::{
    ArrayRef, AsArray, Float64Array, Int64Array, RecordBatch, StringArray,
};
use datafusion::arrow::buffer::{Buffer, OffsetBuffer};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};

/// Pages per generated segment.
pub const SEGMENT_PAGES: usize = 128;

/// Width in bytes of every `orders.id`.
pub const ID_BYTES: usize = 12;

/// Country codes; `country = 'DE'` selects one in sixteen rows.
pub const COUNTRIES: [&[u8; 2]; 16] = [
    b"US", b"DE", b"JP", b"GB", b"CA", b"FR", b"BR", b"SG", b"AU", b"IN", b"CN", b"ES", b"IT",
    b"NL", b"SE", b"MX",
];

const SEED: u64 = 0x5A6A_2026_1203;

/// SplitMix64, seeded per segment.
struct Rng(u64);

impl Rng {
    #[inline]
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Schema of `orders`.
pub fn orders_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("cust_id", DataType::Int64, false),
        Field::new("dept", DataType::Int64, false),
        Field::new("amount", DataType::Float64, false),
        Field::new("sort_key", DataType::Float64, false),
        Field::new("country", DataType::Utf8, false),
    ]))
}

/// Schema of `customers`.
pub fn customers_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("cust_id", DataType::Int64, false),
        Field::new("tier", DataType::Int64, false),
    ]))
}

/// The generated tables, already cut into pages.
pub struct Dataset {
    /// `orders` pages in row order.
    pub orders: Vec<RecordBatch>,
    /// `customers` pages in row order.
    pub customers: Vec<RecordBatch>,
    /// Rows in `orders`.
    pub rows: usize,
    /// Rows in `customers`.
    pub n_customers: usize,
    /// Rows per page.
    pub page_rows: usize,
}

impl Dataset {
    /// Generate `rows` orders and `max(rows / 100, 1)` customers using `threads` generators.
    pub fn generate(rows: usize, page_rows: usize, threads: usize) -> Self {
        let n_customers = (rows / 100).max(1);
        let seg_rows = SEGMENT_PAGES * page_rows;
        let segments = rows.div_ceil(seg_rows);
        let workers = threads.clamp(1, segments);

        let mut made: Vec<(usize, Vec<RecordBatch>)> = thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|w| {
                    s.spawn(move || {
                        (w..segments)
                            .step_by(workers)
                            .map(|seg| {
                                let start = seg * seg_rows;
                                let len = seg_rows.min(rows - start);
                                let pages = orders_segment(seg, start, len, n_customers, page_rows);
                                (seg, pages)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("generator thread panicked"))
                .collect()
        });
        made.sort_by_key(|(seg, _)| *seg);

        Self {
            orders: made.into_iter().flat_map(|(_, pages)| pages).collect(),
            customers: customers_pages(n_customers, page_rows),
            rows,
            n_customers,
            page_rows,
        }
    }
}

impl Dataset {
    /// The first `rows` rows of `orders` (all of them when the table is smaller) as a dataset
    /// of its own: whole pages are shared, the page the cut falls in is a zero-copy slice from
    /// its start, `customers` is shared. Nothing is copied.
    pub fn head(&self, rows: usize) -> Self {
        let rows = rows.min(self.rows);
        let mut left = rows;
        let orders = self
            .orders
            .iter()
            .map_while(|p| {
                let n = p.num_rows().min(left);
                left -= n;
                (n > 0).then(|| {
                    if n == p.num_rows() {
                        p.clone()
                    } else {
                        p.slice(0, n)
                    }
                })
            })
            .collect();
        Self {
            orders,
            customers: self.customers.clone(),
            rows,
            n_customers: self.n_customers,
            page_rows: self.page_rows,
        }
    }

    /// The `orders.id` of row `row`, or `None` past the end.
    pub fn id(&self, mut row: usize) -> Option<String> {
        self.orders.iter().find_map(|p| {
            if row >= p.num_rows() {
                row -= p.num_rows();
                return None;
            }
            Some(p.column(0).as_string::<i32>().value(row).to_owned())
        })
    }
}

/// The pages of one segment; the generator state runs on across them in row order.
fn orders_segment(
    seg: usize,
    start: usize,
    len: usize,
    n_customers: usize,
    page_rows: usize,
) -> Vec<RecordBatch> {
    let mut rng = Rng(SEED ^ (seg as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    (0..len)
        .step_by(page_rows)
        .map(|off| {
            let n = page_rows.min(len - off);
            orders_page(&mut rng, start + off, n, n_customers)
        })
        .collect()
}

fn orders_page(rng: &mut Rng, start: usize, len: usize, n_customers: usize) -> RecordBatch {
    let mut ids = Vec::with_capacity(len * ID_BYTES);
    let mut cust = Vec::with_capacity(len);
    let mut dept = Vec::with_capacity(len);
    let mut amount = Vec::with_capacity(len);
    let mut key = Vec::with_capacity(len);
    let mut country = Vec::with_capacity(len * 2);
    for i in 0..len {
        let row = (start + i) as u64;
        ids.extend_from_slice(b"ord-");
        ids.extend(
            (0..8)
                .rev()
                .map(|d| b"0123456789abcdef"[(row >> (4 * d)) as usize & 15]),
        );
        cust.push(rng.below(n_customers as u64) as i64);
        dept.push(rng.below(1000) as i64);
        amount.push(rng.below(50_000) as f64);
        key.push((((rng.next() & 0xF_FFFF) << 27) | row) as f64);
        country.extend_from_slice(COUNTRIES[rng.below(16) as usize]);
    }
    let strings = |data: Vec<u8>, width: i32| -> ArrayRef {
        let offsets = OffsetBuffer::from_lengths(std::iter::repeat_n(width as usize, len));
        Arc::new(StringArray::new(offsets, Buffer::from_vec(data), None))
    };
    RecordBatch::try_new(
        orders_schema(),
        vec![
            strings(ids, ID_BYTES as i32),
            Arc::new(Int64Array::from(cust)),
            Arc::new(Int64Array::from(dept)),
            Arc::new(Float64Array::from(amount)),
            Arc::new(Float64Array::from(key)),
            strings(country, 2),
        ],
    )
    .expect("orders page matches its schema")
}

fn customers_pages(n: usize, page_rows: usize) -> Vec<RecordBatch> {
    (0..n)
        .step_by(page_rows)
        .map(|off| {
            let ids = off as i64..(off + page_rows).min(n) as i64;
            RecordBatch::try_new(
                customers_schema(),
                vec![
                    Arc::new(Int64Array::from_iter_values(ids.clone())),
                    Arc::new(Int64Array::from_iter_values(ids.map(|i| i % 5))),
                ],
            )
            .expect("customers page matches its schema")
        })
        .collect()
}

/// Contiguous page range of partition `t` out of `n`: `[t*P/N, (t+1)*P/N)`.
pub fn page_range(pages: usize, t: usize, n: usize) -> Range<usize> {
    t * pages / n..(t + 1) * pages / n
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{Array, AsArray};
    use datafusion::arrow::datatypes::{Float64Type, Int64Type};

    #[test]
    fn identical_for_any_generator_thread_count() {
        // Three segments at page_rows = 8 (1024 rows each) plus a short tail.
        let rows = 3 * SEGMENT_PAGES * 8 + 100;
        let a = Dataset::generate(rows, 8, 1);
        let b = Dataset::generate(rows, 8, 3);
        let c = Dataset::generate(rows, 8, 7);
        assert_eq!(a.orders, b.orders);
        assert_eq!(a.orders, c.orders);
        assert_eq!(a.customers, b.customers);
        assert_eq!(a.orders.iter().map(|p| p.num_rows()).sum::<usize>(), rows);
    }

    #[test]
    fn head_shares_whole_pages_and_slices_the_cut_page() {
        let d = Dataset::generate(5000, 64, 2);
        let h = d.head(150);
        assert_eq!(h.rows, 150);
        assert_eq!(
            h.orders.iter().map(|p| p.num_rows()).collect::<Vec<_>>(),
            [64, 64, 22]
        );
        let values = |p: &RecordBatch| p.column(1).as_primitive::<Int64Type>().values().as_ptr();
        assert_eq!(values(&h.orders[0]), values(&d.orders[0]));
        assert_eq!(values(&h.orders[2]), values(&d.orders[2]));
        assert_eq!(d.head(1).rows, 1);
        assert_eq!(d.head(1_000_000).rows, 5000);
        assert_eq!(h.id(149), d.id(149));
        assert_eq!(h.id(150), None);
    }

    #[test]
    fn pages_own_compact_buffers() {
        let (rows, page_rows) = (20_000, 1024);
        let d = Dataset::generate(rows, page_rows, 2);
        // id and country bytes plus their i32 offsets, then four 8-byte columns.
        let real = rows * (ID_BYTES + 4 + 2 + 4 + 4 * 8);
        let held: usize = d.orders.iter().map(|p| p.get_array_memory_size()).sum();
        assert!(
            (real..=real * 5 / 4).contains(&held),
            "pages hold {held} bytes for {real} bytes of data"
        );
    }

    #[test]
    fn columns_obey_their_contracts() {
        let rows = 5000;
        let d = Dataset::generate(rows, 64, 2);
        let mut keys = std::collections::HashSet::new();
        let mut ids = std::collections::HashSet::new();
        for p in &d.orders {
            let id = p.column(0).as_string::<i32>();
            let cust = p.column(1).as_primitive::<Int64Type>();
            let dept = p.column(2).as_primitive::<Int64Type>();
            let amt = p.column(3).as_primitive::<Float64Type>();
            let key = p.column(4).as_primitive::<Float64Type>();
            for i in 0..p.num_rows() {
                assert_eq!(id.value(i).len(), ID_BYTES);
                assert!((0..d.n_customers as i64).contains(&cust.value(i)));
                assert!((0..1000).contains(&dept.value(i)));
                assert_eq!(amt.value(i).fract(), 0.0);
                assert!((0.0..50_000.0).contains(&amt.value(i)));
                assert!(keys.insert(key.value(i).to_bits()));
                assert!(ids.insert(id.value(i).to_owned()));
            }
            assert_eq!(p.column(0).null_count(), 0);
        }
        assert_eq!(keys.len(), rows);
        assert_eq!(d.n_customers, 50);
    }

    #[test]
    fn page_ranges_tile_the_pages() {
        for (pages, n) in [(8, 4), (7, 3), (3, 8), (1, 1)] {
            let r: Vec<_> = (0..n).map(|t| page_range(pages, t, n)).collect();
            assert_eq!(r[0].start, 0);
            assert_eq!(r[n - 1].end, pages);
            assert!(r.windows(2).all(|w| w[0].end == w[1].start));
        }
    }
}
