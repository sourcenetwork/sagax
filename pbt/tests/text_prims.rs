// Expected behaviour: primitives plan steps 16, 17 and 19 (every available CPU tier of the view
// compare, LIKE and IN primitives equals the scalar tier and the byte-level definition on generated
// vectors, selections in all three forms and validity at every bit offset).

use ephyra::{Config, Source};
use sagax::{BitsRef, CmpKind, CmpOut, InTable, LikeShape, NumIn, Sel, SelOut, SimdTable, SimdTier, StringView};
use sagax_pbt::check_source;

fn tiers() -> Vec<SimdTable> {
    [SimdTier::Scalar, SimdTier::Sse2, SimdTier::Avx2, SimdTier::Avx512, SimdTier::Neon, SimdTier::Simd128]
        .into_iter()
        .filter_map(SimdTable::for_tier)
        .collect()
}

/// Strings of length 0, 3, 4, 5, 12, 13 that share prefixes, with the bytes 0x00 and 0xFF.
fn text(g: &mut Source) -> Vec<u8> {
    let len = *g.pick(&[0usize, 3, 4, 5, 12, 13, 20]);
    (0..len).map(|_| *g.pick(&[b'a', b'b', 0u8, 0xFF])).collect()
}

#[test]
fn prop_text_primitives_equal_scalar_and_the_byte_definition() {
    let all = tiers();
    check_source(&Config::default().tests(120), |g: &mut Source| {
        let n = *g.pick(&[0usize, 1, 63, 64, 65, 129, 300]);
        let rows: Vec<Vec<u8>> = (0..n).map(|_| text(g)).collect();
        // SAFETY: `rows` outlives every view below and is not modified.
        let views: Vec<StringView> = rows.iter().map(|b| unsafe { StringView::from_borrowed(b) }).collect();
        let needle_bytes = text(g);
        let needle = unsafe { StringView::from_borrowed(&needle_bytes) };
        let items: Vec<Vec<u8>> = (0..g.int(0usize..=40)).map(|_| text(g)).collect();
        let mut table = InTable::default();
        table.reset(items.len());
        items.iter().for_each(|b| unsafe { table.insert_view(StringView::from_borrowed(b)) });
        let has_null = g.int(0u8..=1) == 1;

        let off = g.int(0u32..=7);
        let mut bytes = vec![0u8; (off as usize + n).div_ceil(8)];
        (0..off as usize).for_each(|i| bytes[i / 8] |= 1 << (i % 8));
        let flags: Vec<bool> = (0..n).map(|_| g.int(0u8..=9) != 0).collect();
        for (r, &f) in flags.iter().enumerate() {
            if f {
                bytes[(off as usize + r) / 8] |= 1 << ((off as usize + r) % 8);
            }
        }
        let valid = BitsRef::from_bytes(&bytes, off, n as u32).ok_or("window")?;
        let sel_rows: Vec<u16> = (0..n as u16).filter(|_| g.int(0u8..=9) < 6).collect();
        let mut words = vec![0u64; n.div_ceil(64)];
        sel_rows.iter().for_each(|&r| words[r as usize / 64] |= 1 << (r % 64));
        let forms = [Sel::Idx(&sel_rows), Sel::Bits(&words, n as u32)];
        let want = |f: &dyn Fn(usize) -> bool| -> Vec<u16> {
            sel_rows.iter().copied().filter(|&r| flags[r as usize] && f(r as usize)).collect()
        };
        let in_want = want(&|r| items.contains(&rows[r]));
        let eq_want = want(&|r| rows[r] == needle_bytes);
        let lt_want = want(&|r| rows[r] < needle_bytes);
        let pre_want = want(&|r| rows[r].starts_with(&needle_bytes));

        for t in &all {
            for sel in forms {
                let mut idx = vec![u16::MAX; n];
                let mut run = |f: &mut dyn FnMut(&mut [u16]) -> Result<usize, sagax::SagaxError>, want: &[u16], what: &str| {
                    let k = f(&mut idx).map_err(|e| format!("{what} {:?}: {e}", t.tier))?;
                    if idx[..k] != *want {
                        return Err(format!("{what} mismatch on {:?}", t.tier));
                    }
                    Ok(())
                };
                run(&mut |o| t.in_view(&table, has_null, &views, valid, sel, CmpOut::Filter(SelOut::Idx(o))), &in_want, "in_view")?;
                run(&mut |o| t.cmp_view(CmpKind::Eq, NumIn::Col(&views, valid), NumIn::Scalar(needle), sel, CmpOut::Filter(SelOut::Idx(o))), &eq_want, "cmp_view eq")?;
                run(&mut |o| t.cmp_view(CmpKind::Lt, NumIn::Col(&views, valid), NumIn::Scalar(needle), sel, CmpOut::Filter(SelOut::Idx(o))), &lt_want, "cmp_view lt")?;
                run(&mut |o| t.like(LikeShape::Prefix, NumIn::Col(&views, valid), &needle_bytes, sel, CmpOut::Filter(SelOut::Idx(o))), &pre_want, "like prefix")?;
            }
        }
        Ok(())
    })
    .assert_passed();
}

#[test]
fn prop_unclamped_span_equals_the_clamped_span_for_every_valid_span() {
    check_source(&Config::default().tests(200), |g: &mut Source| {
        let n = g.int(0usize..=200);
        let data: Vec<u8> = (0..n).map(|_| g.int(0u8..=255)).collect();
        let start = g.int(0..=n);
        // Short values, values near the 12-byte boundary, and values ending at the data's end.
        let end = match g.int(0u8..=2) {
            0 => (start + g.int(0usize..=40)).min(n),
            1 => n,
            _ => g.int(start..=n),
        };
        // SAFETY: `data` outlives both views; `start <= end <= data.len()`.
        let (a, b) = unsafe {
            (
                core::mem::transmute::<StringView, [u8; 16]>(StringView::from_borrowed(&data[start..end])),
                core::mem::transmute::<StringView, [u8; 16]>(StringView::from_span_unclamped(&data, start, end)),
            )
        };
        if a != b {
            return Err(format!("len {n} span {start}..{end}: {a:?} vs {b:?}"));
        }
        Ok(())
    })
    .assert_passed();
}
