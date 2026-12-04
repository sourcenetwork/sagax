//! Sampling of interpreted kernel calls: which calls are timed, and how.
//!
//! A kernel call is one `resume` of a run that holds no native entry (a single-document request is
//! one). A [`Sampler`] counts down to the call to time and draws the next gap uniformly from 1 to
//! `2 * SAMPLE_PERIOD - 1` with a xorshift state, so a plan whose run length divides the period is
//! not always timed at the same call. The draw is paid only when a sample is taken. A target
//! without a native tier compiles the countdown out: [`Sampler::start`] is then always `None`.

use sagax_core::SampleCounts;

/// Whether this target has a native tier, and so counts and times kernel calls.
pub const SAMPLING: bool = cfg!(any(target_arch = "x86_64", target_arch = "aarch64"));

/// The mean number of kernel calls per timed call on this target.
// vertexia: not measured yet; the smallest power of two of at least 2 at which no bench line is
// slower replaces it once the no-regression run has been made at S = 2, 4, 8 and up.
pub const SAMPLE_PERIOD: u32 = 8;

const SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// The countdown to the next timed kernel call and the state that draws the gap after it.
#[derive(Clone, Copy, Debug)]
pub struct Sampler {
    countdown: u32,
    state: u64,
}

impl Default for Sampler {
    fn default() -> Self {
        Self::new()
    }
}

impl Sampler {
    /// A sampler that draws its first gap at its first call.
    pub const fn new() -> Self {
        Self {
            countdown: 0,
            state: SEED,
        }
    }

    fn draw(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        1 + (x % u64::from(2 * SAMPLE_PERIOD - 1)) as u32
    }

    /// Count one kernel call; `true` when this is the call to time.
    #[inline]
    pub fn due(&mut self) -> bool {
        if !SAMPLING {
            return false;
        }
        if self.countdown == 0 {
            self.countdown = self.draw();
        }
        self.countdown -= 1;
        self.countdown == 0
    }

    /// Count one kernel call and, when it is the one to time, read the counter before it runs.
    #[inline]
    pub fn start(&mut self) -> Option<u64> {
        self.due().then(read_cycles)
    }
}

/// Close a timed call opened by [`Sampler::start`]: the counters one kernel call adds, `kernel_calls`
/// 1 and, when it was timed, the call and the cycles it took.
#[inline]
pub fn finish(start: Option<u64>) -> SampleCounts {
    SampleCounts {
        kernel_calls: 1,
        sampled_calls: u64::from(start.is_some()),
        sampled_cycles: start.map_or(0, |t| read_cycles().saturating_sub(t)),
    }
}

#[cfg(not(test))]
#[inline]
fn read_cycles() -> u64 {
    sagax_core::cycles()
}

#[cfg(test)]
thread_local! {
    static TEST_CYCLES: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

/// The test cycle source: each read is 10 cycles after the last.
#[cfg(test)]
fn read_cycles() -> u64 {
    TEST_CYCLES.with(|c| {
        c.set(c.get() + 10);
        c.get()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_target_with_a_native_tier_times_about_one_call_in_the_period() {
        let mut s = Sampler::new();
        let n = 100_000u32;
        let timed = (0..n).filter(|_| s.due()).count() as u32;
        if SAMPLING {
            let expect = n / SAMPLE_PERIOD;
            assert!(
                timed > expect * 9 / 10 && timed < expect * 11 / 10,
                "{timed}"
            );
        } else {
            assert_eq!(
                timed, 0,
                "a target without a native tier compiles no countdown"
            );
        }
    }

    #[test]
    fn every_gap_is_between_one_and_twice_the_period_less_one() {
        if !SAMPLING {
            return;
        }
        let mut s = Sampler::new();
        let mut gap = 0u32;
        for _ in 0..50_000 {
            gap += 1;
            if s.due() {
                assert!((1..2 * SAMPLE_PERIOD).contains(&gap), "{gap}");
                gap = 0;
            }
        }
    }

    #[test]
    fn sampled_calls_spread_uniformly_over_the_calls_of_each_run() {
        if !SAMPLING {
            return;
        }
        // The sampler lives across runs (the workspace keeps it), so the position of a timed
        // call inside a run is not tied to the run's length.
        const CALLS: usize = 7;
        let mut s = Sampler::new();
        let mut hist = [0u32; CALLS];
        for _ in 0..100_000 {
            for h in hist.iter_mut() {
                if s.due() {
                    *h += 1;
                }
            }
        }
        let total: u32 = hist.iter().sum();
        let mean = total / CALLS as u32;
        for h in hist {
            assert!(h > mean * 3 / 4 && h < mean * 5 / 4, "{hist:?}");
        }
    }

    #[test]
    fn n_interpreted_calls_count_n_kernel_calls_and_one_sample_per_drawn_gap() {
        if !SAMPLING {
            return;
        }
        let mut s = Sampler::new();
        let mut total = SampleCounts::default();
        let mut gaps = 0u64;
        for _ in 0..1_000 {
            let start = s.start();
            let c = finish(start);
            total.kernel_calls += c.kernel_calls;
            total.sampled_calls += c.sampled_calls;
            total.sampled_cycles += c.sampled_cycles;
            gaps += u64::from(start.is_some());
        }
        assert_eq!(total.kernel_calls, 1_000);
        assert_eq!(total.sampled_calls, gaps);
        assert!(gaps > 0);
        // Two reads of the test source are 10 cycles apart.
        assert_eq!(total.sampled_cycles, 10 * gaps);
    }
}
