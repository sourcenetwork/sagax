//! The cycle counter the compile policy samples interpreter time with, and the sampled-call
//! counters a run adds to its record.
//!
//! The counter feeds only the policy and never a result. It is a user-space register read (no
//! system call): `rdtsc` on x86_64 and `cntvct_el0` on aarch64. A target with neither reads 0, and
//! a sample that reads 0 on both sides adds no cycles, so the estimate stays unknown.

/// The current value of the cycle counter, or 0 on a target without one.
#[inline]
pub fn cycles() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `rdtsc` reads a register, touches no memory and has no preconditions.
        #[allow(unused_unsafe)]
        unsafe {
            core::arch::x86_64::_rdtsc()
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let v: u64;
        // SAFETY: `cntvct_el0` is readable from user space and touches no memory.
        unsafe {
            core::arch::asm!(
                "mrs {v}, cntvct_el0",
                v = out(reg) v,
                options(nomem, nostack, preserves_flags)
            );
        }
        v
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        0
    }
}

/// The frequency of the counter [`cycles`] reads, in hertz, where the architecture states it
/// (aarch64 `cntfrq_el0`); 0 where it does not (x86_64: the ratio is measured by the cache's jobs).
#[inline]
pub fn counter_hz() -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        let v: u64;
        // SAFETY: `cntfrq_el0` is readable from user space and touches no memory.
        unsafe {
            core::arch::asm!(
                "mrs {v}, cntfrq_el0",
                v = out(reg) v,
                options(nomem, nostack, preserves_flags)
            );
        }
        v
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        0
    }
}

/// What a run counted of its kernel calls: every call, how many of them were timed, and the
/// cycles those took. The estimate of the cycles the interpreter spent on a plan is
/// `sampled_cycles * kernel_calls / sampled_calls`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleCounts {
    /// Interpreted kernel calls (one `resume`, or one single-document request).
    pub kernel_calls: u64,
    /// Calls bracketed by two counter reads.
    pub sampled_calls: u64,
    /// Counter cycles the sampled calls took.
    pub sampled_cycles: u64,
}
