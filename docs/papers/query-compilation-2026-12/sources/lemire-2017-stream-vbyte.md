https://arxiv.org/abs/1709.08990

Lemire, Kurz, Rupp. "Stream VByte: Faster Byte-Oriented Integer Compression". Information Processing Letters 130, 2018 (arXiv 2017). Abstract read 2026-12-01; body not read.

Load-bearing facts (abstract):
- Design: "separates the control stream from the encoded data", so a SIMD shuffle can decode several integers per step using a table indexed by a control byte.
- "up to twice as fast as varint-G8IU decoding over real data sets"; "On a 3.4GHz Haswell processor, it decodes more than 4 billion differentially-coded integers per second from RAM to L1 cache", "at times exceeding the speed of the memcpy function."

Not verified: NEON throughput (no published NEON figure found; a third-party Rust crate, svb, claims NEON support without ARM numbers). Masked VByte (Plaisance, Kurz, Lemire 2015) decodes classic LEB128-style varints with SIMD; its numbers were not read.

Relevance: classic varints interleave length and data per value, which serializes decoding; the SIMD gain of Stream VByte comes from a format change (control bytes apart). A decoder that must read a host's existing interleaved varint format cannot get the Stream VByte speed; it can only use Masked-VByte-style tricks.
