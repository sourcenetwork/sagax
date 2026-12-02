//! x86_64 SIMD implementations split cleanly by tier (SSE2, AVX2, AVX-512).

pub mod avx2;
pub mod avx512;
pub mod sse2;

pub use avx2::avx2_table;
pub use avx512::avx512_table;
pub use sse2::sse2_table;
