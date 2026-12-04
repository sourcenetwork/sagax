// Expected behaviour: docs/plans/perf/1-scan-path.md "Lent storage (sagax-data)": a lent
// validity bitmap and a lent buffer read exactly what the copied form holds.

use ephyra::{Config, Source};
use sagax_data::{Buf, ValidityBitmap};
use sagax_pbt::check_source;

#[test]
fn prop_lent_validity_equals_the_copied_range() {
    check_source(&Config::default().tests(300), |g: &mut Source| {
        let nbytes = g.int(0usize..=200);
        let bytes: Vec<u8> = (0..nbytes).map(|_| g.int(0u8..=255)).collect();
        let first = g.int(0usize..=(nbytes * 8 + 8));
        let max_len = (nbytes * 8).saturating_sub(first);
        let len = g.int(0usize..=max_len);
        // An unpadded tail ends the slice at the last byte the window touches.
        let end = if g.bool() {
            bytes.len()
        } else {
            (first + len).div_ceil(8).min(bytes.len())
        };
        let host = &bytes[..end];

        let mut copy = vec![0u8; len.div_ceil(8)];
        for i in 0..len {
            let bit = first + i;
            if host.get(bit / 8).is_some_and(|b| (b >> (bit % 8)) & 1 == 1) {
                copy[i / 8] |= 1 << (i % 8);
            }
        }
        let want = ValidityBitmap::from_lsb_bytes(&copy, len);

        let mut lent = ValidityBitmap::default();
        // SAFETY: `host` outlives `lent`.
        unsafe { lent.lend(host, first, len) };
        assert_eq!(lent.is_all_valid(), want.is_all_valid());
        assert_eq!(lent.count_valid(), want.count_valid());
        for i in 0..len {
            assert_eq!(lent.is_valid(i), want.is_valid(i), "row {i}");
        }
        assert_eq!(lent, want);
        Ok(())
    });
}

#[test]
fn prop_lent_buf_reads_the_slice_and_copies_on_write() {
    check_source(&Config::default().tests(200), |g: &mut Source| {
        let n = g.int(0usize..=300);
        let host: Vec<i64> = (0..n).map(|_| g.int(-1000i64..=1000)).collect();
        let mut b = Buf::<i64>::new();
        // SAFETY: `host` outlives `b`.
        unsafe { b.lend(&host) };
        assert_eq!(&*b, &host[..]);
        assert_eq!(&*b.clone(), &host[..]);
        let extra = g.int(-5i64..=5);
        b.owned_mut().push(extra);
        assert_eq!(b.len(), n + 1);
        assert_eq!(&b[..n], &host[..]);
        assert_eq!(b[n], extra);
        Ok(())
    });
}
