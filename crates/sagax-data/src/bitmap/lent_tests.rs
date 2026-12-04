use super::*;

const LENS: [usize; 9] = [0, 1, 63, 64, 65, 127, 128, 129, 1000];

fn bytes_of(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// The copied form: rows `first..first + len` of `bytes` as a fresh LSB-first byte vector.
fn copied(bytes: &[u8], first: usize, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len.div_ceil(8)];
    for i in 0..len {
        let bit = first + i;
        if bytes
            .get(bit / 8)
            .is_some_and(|b| (b >> (bit % 8)) & 1 == 1)
        {
            out[i / 8] |= 1 << (i % 8);
        }
    }
    out
}

fn check(bytes: &[u8], first: usize, len: usize) {
    let mut lent = ValidityBitmap::default();
    // SAFETY: `bytes` outlives `lent`.
    unsafe { lent.lend(bytes, first, len) };
    let want = ValidityBitmap::from_lsb_bytes(&copied(bytes, first, len), len);
    assert_eq!(lent.len(), len);
    for i in 0..len {
        assert_eq!(
            lent.is_valid(i),
            want.is_valid(i),
            "row {i} first {first} len {len}"
        );
    }
    assert!(!lent.is_valid(len));
    for w in 0..len.div_ceil(64) {
        let m = tail_mask(len, w);
        assert_eq!(
            lent.word(w) & m,
            want.word(w) & m,
            "word {w} first {first} len {len}"
        );
    }
    assert_eq!(
        lent.count_valid(),
        want.count_valid(),
        "first {first} len {len}"
    );
    assert_eq!(
        lent.is_all_valid(),
        want.is_all_valid(),
        "first {first} len {len}"
    );
    assert_eq!(lent, want);
    assert_eq!(lent.clone(), want);
    assert!(!lent.clone().is_lent());
}

#[test]
fn lend_equals_the_copied_range_at_every_offset_and_length() {
    for off in 0..8 {
        for &len in &LENS {
            let exact = (off + len).div_ceil(8);
            let data = bytes_of(exact + 16, 0x9e37 + (off * 31 + len) as u64);
            // Padded tail: bytes past the window exist. Unpadded: the slice ends with it.
            check(&data, off, len);
            check(&data[..exact], off, len);
            // Host-side offset: the window starts whole bytes into the slice.
            check(&data, off + 24, len.min(data.len() * 8 - off - 24));
        }
    }
}

#[test]
fn lend_of_all_ones_is_all_valid_and_a_zero_bit_is_not() {
    for off in 0..8 {
        for &len in &LENS {
            let ones = vec![0xffu8; (off + len).div_ceil(8) + 1];
            let mut b = ValidityBitmap::default();
            // SAFETY: `ones` outlives `b`.
            unsafe { b.lend(&ones, off, len) };
            assert!(b.is_all_valid(), "off {off} len {len}");
            assert!(b.abi().0.is_null());
            if len > 0 {
                let mut holed = ones.clone();
                let bit = off + len - 1;
                holed[bit / 8] &= !(1 << (bit % 8));
                // SAFETY: `holed` outlives `b`.
                unsafe { b.lend(&holed, off, len) };
                assert!(!b.is_all_valid(), "off {off} len {len}");
                assert!(!b.is_valid(len - 1));
                assert!(!b.abi().0.is_null());
                assert_eq!(b.abi().1, off as u32);
            }
        }
    }
}

#[test]
fn word_reads_no_byte_past_the_end() {
    for nbytes in [1usize, 7, 8, 9, 16, 17, 25] {
        for off in 0..8 {
            let boxed: Box<[u8]> = bytes_of(nbytes, 7 + nbytes as u64).into_boxed_slice();
            let len = (nbytes * 8).saturating_sub(off);
            let mut b = ValidityBitmap::default();
            // SAFETY: `boxed` outlives `b`.
            unsafe { b.lend(&boxed, off, len) };
            for w in 0..len.div_ceil(64) + 2 {
                let got = b.word(w);
                let mut want = 0u64;
                for j in 0..64 {
                    let bit = off + 64 * w + j;
                    let set = boxed
                        .get(bit / 8)
                        .is_some_and(|x| (x >> (bit % 8)) & 1 == 1);
                    want |= u64::from(set) << j;
                }
                assert_eq!(got, want, "nbytes {nbytes} off {off} word {w}");
            }
        }
    }
}

#[test]
fn writing_a_lent_bitmap_copies_it_first() {
    let data = bytes_of(40, 3);
    for off in [0usize, 3, 7] {
        let len = 200;
        let want = ValidityBitmap::from_lsb_bytes(&copied(&data, off, len), len);
        let mut b = ValidityBitmap::default();
        // SAFETY: `data` outlives `b`.
        unsafe { b.lend(&data, off, len) };
        b.own();
        b.set(5, !want.is_valid(5));
        assert!(!b.is_lent());
        let mut w = want.clone();
        w.set(5, !want.is_valid(5));
        assert_eq!(b, w);

        // SAFETY: as above.
        unsafe { b.lend(&data, off, len) };
        b.push(true);
        b.push(false);
        let mut w = want.clone();
        w.push(true);
        w.push(false);
        assert!(!b.is_lent());
        assert_eq!(b, w);

        // SAFETY: as above.
        unsafe { b.lend(&data, off, len) };
        b.clear();
        assert!(!b.is_lent() && b.is_empty());
    }
}

fn lent_of(bytes: &[u8], first: usize, len: usize) -> ValidityBitmap {
    let mut b = ValidityBitmap::default();
    // SAFETY: every caller keeps `bytes` alive past the bitmap's last read.
    unsafe { b.lend(bytes, first, len) };
    b
}

#[test]
fn a_window_past_the_bytes_reads_null_row_by_row() {
    let bytes = [0xffu8, 0x0f];
    let b = lent_of(&bytes, 0, 200);
    for i in 0..200 {
        assert_eq!(b.is_valid(i), i < 12, "row {i}");
    }
    assert_eq!(b.count_valid(), 12);
    for w in 1..6 {
        assert_eq!(b.word(w), 0, "word {w}");
    }
    assert_eq!(b.word(usize::MAX / 4), 0);
    let mut want = ValidityBitmap::new_all_null(200);
    (0..12).for_each(|i| want.set(i, true));
    assert_eq!(b, want);
}

#[test]
fn word_ignores_bytes_after_the_lent_slice() {
    for n in [1usize, 7, 8, 9, 15, 16, 17] {
        for off in 0..8 {
            let mut data = vec![0u8; n];
            data[0] = 1;
            data.extend([0xffu8; 24]);
            let b = lent_of(&data[..n], off, (n * 8).saturating_sub(off).max(1));
            for w in 0..4 {
                let mut want = 0u64;
                for j in 0..64 {
                    let bit = off + 64 * w + j;
                    want |= u64::from(bit < n * 8 && (data[bit / 8] >> (bit % 8)) & 1 == 1) << j;
                }
                assert_eq!(b.word(w), want, "n {n} off {off} word {w}");
            }
        }
    }
}

#[test]
fn an_empty_validity_buffer_lent_reads_all_valid() {
    let b = lent_of(&[], 0, 5);
    assert!((0..5).all(|i| b.is_valid(i)));
    assert_eq!(b.count_valid(), 5);
    assert!(b.is_all_valid());
    let z = lent_of(&[], 0, 0);
    assert!(z.is_empty() && z.is_all_valid());
}

#[test]
fn equality_tells_rows_apart() {
    let data = [0b1111_0110u8, 0xff];
    let b = lent_of(&data, 0, 16);
    let mut other = b.clone();
    assert_eq!(b, other);
    other.set(0, true);
    assert_ne!(b, other);
    assert_ne!(b, ValidityBitmap::new_all_valid(16));
    assert_ne!(b, ValidityBitmap::new_all_valid(15));
    assert_ne!(lent_of(&data, 1, 8), lent_of(&data, 0, 8));
}

#[test]
fn owned_words_keep_bits_past_len_zero() {
    let mut data = vec![0xffu8; 16];
    data[0] = 0xfe;
    let lent = lent_of(&data, 0, 70);
    let tail = |b: &ValidityBitmap| *b.words().unwrap().last().unwrap();
    assert_eq!(tail(&lent.clone()), (1u64 << 6) - 1);
    let mut c = ValidityBitmap::new_all_null(70);
    c.copy_from(&lent);
    assert_eq!(tail(&c), (1u64 << 6) - 1);
    let mut o = lent_of(&data, 0, 70);
    o.own();
    assert!(!o.is_lent());
    assert_eq!(tail(&o), (1u64 << 6) - 1);
}

#[test]
fn bit_and_with_a_lent_operand_clears_its_nulls() {
    let host = [0b1111_1110u8];
    let lent = lent_of(&host, 0, 8);
    let mut a = ValidityBitmap::new_all_valid(8);
    a.bit_and(&lent);
    assert!(!a.is_valid(0));
    assert!((1..8).all(|i| a.is_valid(i)));
    assert_eq!(a.count_valid(), 7);

    let mut wide = vec![0xffu8; 20];
    wide[9] = 0;
    let lent = lent_of(&wide, 3, 130);
    let mut a = ValidityBitmap::new_all_valid(130);
    a.bit_and(&lent);
    assert_eq!(a, lent.clone());
}

#[test]
fn growing_a_lent_all_valid_bitmap_stays_consistent() {
    let host = [0xffu8, 0x00];
    let mut b = lent_of(&host, 0, 8);
    assert!(b.is_all_valid());
    b.push(true);
    assert!(b.is_valid(8));
    assert_eq!(b.count_valid(), 9);
    assert_eq!(b.word(0) & 0x1ff, 0x1ff);
    assert_eq!(b, ValidityBitmap::new_all_valid(9));

    let mut b = lent_of(&host, 0, 8);
    b.resize(12, true);
    assert_eq!(b.word(0) & 0xfff, 0xfff);
    assert_eq!(b, ValidityBitmap::new_all_valid(12));
}

#[test]
fn resize_and_words_mut_on_a_lent_bitmap_copy_it() {
    let data = bytes_of(40, 11);
    let want = ValidityBitmap::from_lsb_bytes(&copied(&data, 2, 150), 150);
    let mut b = lent_of(&data, 2, 150);
    b.resize(100, true);
    assert!(!b.is_lent());
    assert!((0..100).all(|i| b.is_valid(i) == want.is_valid(i)));
    let mut b = lent_of(&data, 2, 150);
    let words = b.words_mut().to_vec();
    assert!(!b.is_lent());
    assert_eq!(&words[..2], &want.words().unwrap()[..2]);
}

#[test]
fn recompute_all_valid_rescans_a_lent_bitmap_in_place() {
    let mut data = vec![0xffu8; 20];
    let mut b = lent_of(&data, 1, 130);
    b.recompute_all_valid();
    assert!(b.is_lent() && b.is_all_valid());
    data[8] = 0xf7;
    let mut b = lent_of(&data, 1, 130);
    b.recompute_all_valid();
    assert!(b.is_lent() && !b.is_all_valid());
    assert!(!b.is_valid(66));
    let mut e = ValidityBitmap::default();
    // SAFETY: `data` outlives `e`.
    unsafe { e.lend(&[], 0, 0) };
    e.recompute_all_valid();
    assert!(e.is_all_valid());
}

#[test]
fn owning_a_lent_bitmap_keeps_its_word_capacity() {
    let mut b = ValidityBitmap::new_all_null(64 * 100);
    let cap = b.words.capacity();
    let mut data = vec![0xffu8; 40];
    data[3] = 0;
    // SAFETY: `data` outlives `b`.
    unsafe { b.lend(&data, 0, 300) };
    assert!(b.words.capacity() >= cap);
    b.own();
    assert!(b.words.capacity() >= cap);
    assert_eq!(b.words.len(), 5);
}

#[test]
fn abi_of_an_owned_bitmap_is_null_when_all_valid() {
    let mut b = ValidityBitmap::new_all_valid(10);
    assert!(b.abi().0.is_null());
    b.set(3, false);
    let (p, off) = b.abi();
    assert!(!p.is_null());
    assert_eq!(off, 0);
}

#[test]
fn recompute_all_valid_keeps_a_lent_all_valid_bitmap_grown_by_push() {
    let mut b = lent_of(&[0xff, 0x00], 0, 8);
    b.push(true);
    b.recompute_all_valid();
    assert!(b.is_valid(8));
}

#[test]
fn recompute_all_valid_keeps_a_lent_all_valid_bitmap_grown_by_resize() {
    let mut b = lent_of(&[0xff, 0x00], 0, 8);
    b.resize(12, true);
    b.recompute_all_valid();
    assert_eq!(b.count_valid(), 12);
}

#[test]
fn a_short_lent_window_is_owned_so_abi_covers_it() {
    let bytes = [0x01u8];
    let mut b = ValidityBitmap::new_all_valid(0);
    // SAFETY: `bytes` outlives `b`; no writer runs.
    unsafe { b.lend(&bytes, 0, 64) };
    assert!(!b.is_lent());
    assert_ne!(b.abi().0, bytes.as_ptr());
    assert!(b.is_valid(0));
    assert!((1..64).all(|i| !b.is_valid(i)));
    // SAFETY: as above.
    unsafe { b.lend(&bytes, 0, 8) };
    assert!(b.is_lent());
    assert_eq!(b.abi().0, bytes.as_ptr());
}

#[test]
fn window_cover_check_does_not_overflow_near_the_address_limit() {
    use super::window_covered;
    // A 32-bit target holds buffers whose bit count wraps usize; the check compares in bytes.
    let nbytes = usize::MAX / 8 + 1;
    assert!(window_covered(nbytes, 7, usize::MAX - 7));
    assert!(!window_covered(usize::MAX / 8, 7, usize::MAX - 7));
    assert!(window_covered(nbytes, 1, usize::MAX));
    assert!(!window_covered(nbytes - 1, 1, usize::MAX));
    assert!(window_covered(2, 3, 13));
    assert!(!window_covered(2, 3, 14));
    assert!(window_covered(0, 0, 0));
}
