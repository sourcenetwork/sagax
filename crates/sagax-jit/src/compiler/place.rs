//! Loop placement for x86-64 kernels: the Intel jump-conditional-code erratum keeps a loop out of
//! the decoded-uop cache when one of its jumps (or a compare fused with one) crosses or ends on a
//! 32-byte boundary, and Cranelift does no block alignment. The kernel is shifted by a short run
//! of no-ops at its start, chosen once at compile time, so no loop jump touches a boundary.
//!
//! The shift assumes the code is mapped at a multiple of 32 bytes, which holds for both loaders
//! (a page-aligned mapping). Every branch is relative, so a prefix leaves the code position
//! independent.

/// Window the jump-conditional-code erratum cares about, in bytes, and the boundary every entry of
/// a plan starts on so the placement chosen for it holds where it is laid out.
pub(super) const BOUNDARY: usize = 32;
/// Longest compare-and-test instruction that macro-fuses with the jump after it.
const FUSED_HEAD: usize = 4;
/// Longest single no-op the prefix uses.
const MAX_NOP: usize = 8;

/// Multi-byte no-op encodings, indexed by length minus one.
const NOPS: [&[u8]; MAX_NOP] = [
    &[0x90],
    &[0x66, 0x90],
    &[0x0F, 0x1F, 0x00],
    &[0x0F, 0x1F, 0x40, 0x00],
    &[0x0F, 0x1F, 0x44, 0x00, 0x00],
    &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
    &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
];

/// Byte spans (start, end) of the jumps in the loop blocks of `code`, one list per loop in code
/// order, each span widened by the compare that may fuse with a conditional jump. Loop blocks lie
/// between the target and the source of a back edge. A jump is recognised at a block's tail by its
/// displacement landing on a block start.
fn loop_branch_spans(
    code: &[u8],
    bb_starts: &[u32],
    bb_edges: &[(u32, u32)],
) -> Vec<Vec<(usize, usize)>> {
    let mut loops: Vec<(u32, u32)> = Vec::new();
    for &(from, to) in bb_edges.iter().filter(|&&(from, to)| to <= from) {
        match loops.iter_mut().find(|l| l.0 == to) {
            Some(l) => l.1 = l.1.max(from),
            None => loops.push((to, from)),
        }
    }
    loops.sort_unstable();
    let mut spans = vec![Vec::new(); loops.len()];
    let mut starts: Vec<usize> = bb_starts.iter().map(|&s| s as usize).collect();
    starts.sort_unstable();
    starts.dedup();
    let is_start = |off: i64| {
        off >= 0 && (off as usize == code.len() || starts.binary_search(&(off as usize)).is_ok())
    };
    for (i, &s) in starts.iter().enumerate() {
        let Some(lp) = loops
            .iter()
            .position(|&(to, from)| (to as usize) <= s && s <= from as usize)
        else {
            continue;
        };
        let e = starts.get(i + 1).copied().unwrap_or(code.len());
        let mut pos = e;
        while pos > s {
            let hit = [(2usize, 1usize, false), (5, 4, false), (6, 4, true)]
                .into_iter()
                .find(|&(len, disp, _)| {
                    let Some(ins) = pos
                        .checked_sub(len)
                        .filter(|&at| at >= s)
                        .map(|at| &code[at..pos])
                    else {
                        return false;
                    };
                    let op_ok = match len {
                        2 => ins[0] == 0xEB || (0x70..=0x7F).contains(&ins[0]),
                        5 => ins[0] == 0xE9,
                        _ => ins[0] == 0x0F && (0x80..=0x8F).contains(&ins[1]),
                    };
                    let d = &ins[len - disp..];
                    let rel = if disp == 1 {
                        i64::from(d[0] as i8)
                    } else {
                        i64::from(i32::from_le_bytes([d[0], d[1], d[2], d[3]]))
                    };
                    op_ok && is_start(pos as i64 + rel)
                })
                .map(|(len, _, cond)| (len, cond && !(len == 2 && code[pos - 2] == 0xEB)));
            let Some((len, cond)) = hit else { break };
            let start = pos - len;
            let from = if cond {
                start.saturating_sub(FUSED_HEAD).max(s)
            } else {
                start
            };
            spans[lp].push((from, pos));
            pos = start;
        }
    }
    spans
}

/// Whether a span placed at `shift` crosses or ends on a 32-byte boundary.
fn touches_boundary((a, b): (usize, usize), shift: usize) -> bool {
    let (a, b) = (a + shift, b + shift);
    a / BOUNDARY != (b - 1) / BOUNDARY || b % BOUNDARY == 0
}

/// Shift `code` by the run of no-ops (a multiple of `align`, under 32 bytes) that keeps the jumps
/// of the most loops off 32-byte boundaries, the earliest loop first: the kernels placed emit their
/// hot loop first, so it wins when no shift clears them all. The smallest such shift is taken; the
/// code is unchanged when that is none, and on another ISA.
pub(super) fn place_loops(
    mut code: Vec<u8>,
    bb_starts: &[u32],
    bb_edges: &[(u32, u32)],
    align: usize,
) -> Vec<u8> {
    if !cfg!(target_arch = "x86_64") {
        return code;
    }
    let spans = loop_branch_spans(&code, bb_starts, bb_edges);
    let rank = |p: usize| -> Vec<bool> {
        spans
            .iter()
            .map(|lp| lp.iter().any(|&s| touches_boundary(s, p)))
            .collect()
    };
    let shift = (0..BOUNDARY)
        .step_by(align.max(1))
        .min_by_key(|&p| (rank(p), p))
        .unwrap_or(0);
    if shift == 0 {
        return code;
    }
    let mut prefix = Vec::with_capacity(shift);
    let mut left = shift;
    while left > 0 {
        let n = left.min(MAX_NOP);
        prefix.extend_from_slice(NOPS[n - 1]);
        left -= n;
    }
    code.splice(0..0, prefix);
    code
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// A loop block at 0x10 whose back-edge `jmp rel8` straddles offset 0x60.
    fn straddling() -> (Vec<u8>, Vec<u32>, Vec<(u32, u32)>) {
        let mut code = vec![0x90; 0x5F];
        code.extend_from_slice(&[0xEB, 0xAF]); // jmp 0x10 from 0x61
        (code, vec![0, 0x10], vec![(0x10, 0x10)])
    }

    #[test]
    fn a_jump_across_a_boundary_is_shifted_clear_of_it() {
        let (code, starts, edges) = straddling();
        let placed = place_loops(code.clone(), &starts, &edges, 1);
        assert_eq!(placed.len(), code.len() + 1);
        assert_eq!(&placed[1..], &code[..]);
        let spans = loop_branch_spans(&code, &starts, &edges);
        assert_eq!(spans, vec![vec![(0x5F, 0x61)]]);
        assert!(touches_boundary(spans[0][0], 0));
        assert!(!touches_boundary(spans[0][0], 1));
    }

    #[test]
    fn the_shift_is_a_multiple_of_the_alignment() {
        let (code, starts, edges) = straddling();
        let placed = place_loops(code.clone(), &starts, &edges, 16);
        // 16 puts the jump at 0x6F..0x71, off every boundary.
        assert_eq!(placed.len(), code.len() + 16);
    }

    #[test]
    fn the_first_loop_is_cleared_when_no_shift_clears_both() {
        // Loop A: jmp rel8 at 0x1F..0x21 back to 0x10, loop B: jmp rel8 at 0x41..0x43 back to
        // 0x30; A needs a shift of 1 to 0x20 or more, B at 0x41+s must avoid 0x40 and 0x60.
        let mut code = vec![0x90; 0x43];
        code[0x1F..0x21].copy_from_slice(&[0xEB, 0xEF]);
        code[0x41..0x43].copy_from_slice(&[0xEB, 0xED]);
        let starts = [0, 0x10, 0x21, 0x30];
        let edges = [(0x10, 0x10), (0x30, 0x30)];
        let spans = loop_branch_spans(&code, &starts, &edges);
        assert_eq!(spans.len(), 2);
        let placed = place_loops(code.clone(), &starts, &edges, 1);
        let shift = placed.len() - code.len();
        assert!(!touches_boundary(spans[0][0], shift));
    }

    #[test]
    fn code_without_a_loop_is_left_alone() {
        let code = vec![0x90; 0x40];
        assert_eq!(place_loops(code.clone(), &[0], &[], 1), code);
    }

    #[test]
    fn the_prefix_is_executable_noops() {
        let (code, starts, edges) = straddling();
        let placed = place_loops(code, &starts, &edges, 16);
        assert_eq!(&placed[..8], NOPS[7]);
        assert_eq!(&placed[8..16], NOPS[7]);
    }
}
