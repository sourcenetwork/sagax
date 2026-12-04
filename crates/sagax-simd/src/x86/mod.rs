//! x86_64 SIMD implementations split cleanly by tier (SSE2, AVX2, AVX-512).

pub(crate) mod avx2;
pub(crate) mod avx512;
pub(crate) mod sse2;

pub(crate) use avx2::avx2_table;
pub(crate) use avx512::avx512_table;
pub(crate) use sse2::sse2_table;
