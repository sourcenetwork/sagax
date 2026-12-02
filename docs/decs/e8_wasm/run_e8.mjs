#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";

const dir = path.dirname(new URL(import.meta.url).pathname);

// Build a valid MVP WebAssembly module importing `env.memory` and exporting:
// filter3_i64(c0: i32, c1: i32, c2: i32, len: i32, p0: i64, p1: i64, p2: i64, out: i32) -> i32
function uleb(n) {
  const out = [];
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}

function section(id, payload) {
  return [id, ...uleb(payload.length), ...payload];
}

function str(s) {
  const b = Buffer.from(s, "utf8");
  return [...uleb(b.length), ...b];
}

function buildHandwrittenWasm() {
  const I32 = 0x7f;
  const I64 = 0x7e;
  const VOID = 0x40;

  // Type section: (i32, i32, i32, i32, i64, i64, i64, i32) -> (i32)
  const typeSec = section(1, [
    1,
    0x60,
    8, I32, I32, I32, I32, I64, I64, I64, I32,
    1, I32,
  ]);

  // Import section: env.memory min=1 (shared linear memory with main module)
  const importSec = section(2, [
    1,
    ...str("env"),
    ...str("memory"),
    0x02, // mem
    0x00, // flags: no max
    ...uleb(1),
  ]);

  // Function section: 1 func of type 0
  const funcSec = section(3, [1, 0]);

  // Export section: filter3_i64 -> func 0
  const exportSec = section(7, [
    1,
    ...str("filter3_i64"),
    0x00,
    0,
  ]);

  // Locals: 4 i32s: local 8 = i, 9 = hits, 10 = off, 11 = keep
  // Instructions:
  const body = [
    1, 4, I32, // 1 local decl of 4 x i32
    // if (len <= 0) return 0
    0x20, 3,          // local.get len
    0x41, 0,          // i32.const 0
    0x4c,             // i32.le_s
    0x04, VOID,       // if
      0x41, 0,        // i32.const 0
      0x0f,           // return
    0x0b,             // end
    0x03, VOID,       // loop $L
      // off = i * 8
      0x20, 8,        // local.get i
      0x41, 3,        // i32.const 3
      0x74,           // i32.shl
      0x21, 10,       // local.set off
      // keep = 0
      0x41, 0,
      0x21, 11,       // local.set keep
      // c0[off] >= p0
      0x20, 0, 0x20, 10, 0x6a, // i32.add (c0 + off)
      0x29, 0x03, 0x00,        // i64.load align=8 offset=0
      0x20, 4,                 // local.get p0
      0x59,                    // i64.ge_s
      0x04, VOID,              // if
        // c1[off] < p1
        0x20, 1, 0x20, 10, 0x6a,
        0x29, 0x03, 0x00,
        0x20, 5,               // local.get p1
        0x53,                  // i64.lt_s
        0x04, VOID,            // if
          // c2[off] == p2
          0x20, 2, 0x20, 10, 0x6a,
          0x29, 0x03, 0x00,
          0x20, 6,             // local.get p2
          0x51,                // i64.eq
          0x04, VOID,          // if
            0x41, 1,
            0x21, 11,          // keep = 1
            0x20, 9,
            0x41, 1,
            0x6a,
            0x21, 9,           // hits += 1
          0x0b,
        0x0b,
      0x0b,
      // out[i] = keep
      0x20, 7, 0x20, 8, 0x6a,  // out + i
      0x20, 11,                // keep
      0x3a, 0x00, 0x00,        // i32.store8 align=1 offset=0
      // i += 1
      0x20, 8, 0x41, 1, 0x6a, 0x22, 8, // local.tee i
      0x20, 3,                 // len
      0x49,                    // i32.lt_u
      0x0d, 0,                 // br_if 0 ($L)
    0x0b,                      // end loop
    0x20, 9,                   // local.get hits
    0x0b,                      // end func
  ];

  const codeSec = section(10, [
    1,
    ...uleb(body.length),
    ...body,
  ]);

  return Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...importSec,
    ...funcSec,
    ...exportSec,
    ...codeSec,
  ]);
}

function nowNs() {
  return Number(process.hrtime.bigint());
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

async function benchV8(speedWasmPath, sizeWasmPath, handBytes) {
  console.log("=== E8 Node.js V8 Benchmark (100,000 rows, 3-term i64 filter, ~10% selectivity) ===");
  const speedBytes = fs.readFileSync(speedWasmPath);
  const sizeBytes = fs.readFileSync(sizeWasmPath);

  console.log(`main wasm opt-level=3 size      : ${speedBytes.length} bytes (${(speedBytes.length / 1024).toFixed(1)} KiB)`);
  console.log(`main wasm opt-level=z size      : ${sizeBytes.length} bytes (${(sizeBytes.length / 1024).toFixed(1)} KiB)`);
  console.log(`handwritten query kernel size   : ${handBytes.length} bytes`);

  const n = 100_000;

  async function measureVariant(label, mainBytes) {
    const tc0 = nowNs();
    const mod = await WebAssembly.compile(mainBytes);
    const compileMs = (nowNs() - tc0) / 1e6;

    const inst = await WebAssembly.instantiate(mod, {});
    const { memory, alloc_bytes, run_sagax_interp_3pred, run_sagax_simd_slice_3pred } = inst.exports;

    const c0Ptr = alloc_bytes(n * 8);
    const c1Ptr = alloc_bytes(n * 8);
    const c2Ptr = alloc_bytes(n * 8);
    const outPtr = alloc_bytes(n);

    const view64 = new BigInt64Array(memory.buffer);
    const off0 = c0Ptr >>> 3;
    const off1 = c1Ptr >>> 3;
    const off2 = c2Ptr >>> 3;
    for (let i = 0; i < n; i++) {
      view64[off0 + i] = BigInt(18 + (i % 75));
      view64[off1 + i] = BigInt((i * 7) % 1000);
      view64[off2 + i] = BigInt(i % 5);
    }

    // Warmup + measure interpreter (`eval_filter_stage`)
    for (let w = 0; w < 3; w++) {
      run_sagax_interp_3pred(c0Ptr, c1Ptr, c2Ptr, n, 50n, 500n, 0n, outPtr);
    }
    const interpSamples = [];
    let hitsInterp = 0;
    for (let s = 0; s < 40; s++) {
      const t0 = nowNs();
      hitsInterp = run_sagax_interp_3pred(c0Ptr, c1Ptr, c2Ptr, n, 50n, 500n, 0n, outPtr);
      interpSamples.push((nowNs() - t0) / 1e6);
    }

    // Warmup + measure direct slice helper (`SimdTable`)
    for (let w = 0; w < 3; w++) {
      run_sagax_simd_slice_3pred(c0Ptr, c1Ptr, c2Ptr, n, 50n, 500n, 0n, outPtr);
    }
    const sliceSamples = [];
    let hitsSlice = 0;
    for (let s = 0; s < 40; s++) {
      const t0 = nowNs();
      hitsSlice = run_sagax_simd_slice_3pred(c0Ptr, c1Ptr, c2Ptr, n, 50n, 500n, 0n, outPtr);
      sliceSamples.push((nowNs() - t0) / 1e6);
    }

    // Compile + instantiate handwritten query module sharing `memory` on main thread
    const th0 = nowNs();
    const qMod = await WebAssembly.compile(handBytes);
    const qInst = await WebAssembly.instantiate(qMod, { env: { memory } });
    const qCompileMs = (nowNs() - th0) / 1e6;

    for (let w = 0; w < 3; w++) {
      qInst.exports.filter3_i64(c0Ptr, c1Ptr, c2Ptr, n, 50n, 500n, 0n, outPtr);
    }
    const handSamples = [];
    let hitsHand = 0;
    for (let s = 0; s < 40; s++) {
      const t0 = nowNs();
      hitsHand = qInst.exports.filter3_i64(c0Ptr, c1Ptr, c2Ptr, n, 50n, 500n, 0n, outPtr);
      handSamples.push((nowNs() - t0) / 1e6);
    }

    if (hitsInterp !== hitsSlice || hitsSlice !== hitsHand) {
      throw new Error(`Mismatch: interp=${hitsInterp} slice=${hitsSlice} hand=${hitsHand}`);
    }
    console.log(
      `[V8 ${label}] main_compile=${compileMs.toFixed(2)}ms | interp_chunked p50=${median(interpSamples).toFixed(3)}ms | scalar_slice p50=${median(sliceSamples).toFixed(3)}ms | handwritten_mod(compile=${qCompileMs.toFixed(3)}ms) p50=${median(handSamples).toFixed(3)}ms | hits=${hitsHand}`
    );
  }

  await measureVariant("opt=3", speedBytes);
  await measureVariant("opt=z", sizeBytes);
}

// Build Wasmtime harness: wrap a standalone wasmtime-runnable module that allocates, populates, runs N reps
function benchWasmtime(handPath, speedWasm, sizeWasm) {
  console.log("=== E8 Wasmtime Validation, Compile & Execution Benchmark ===");
  for (const [label, p] of [
    ["handwritten_filter.wasm", handPath],
    ["sagax_e8_wasm (opt=3)", speedWasm],
    ["sagax_e8_wasm (opt=z)", sizeWasm],
  ]) {
    const t0 = nowNs();
    execFileSync("wasmtime", ["compile", "-o", p + ".cwasm", p]);
    const compileMs = (nowNs() - t0) / 1e6;
    const cwasmSz = fs.statSync(p + ".cwasm").size;
    console.log(`wasmtime compile ${label.padEnd(26)} -> ${cwasmSz}B in ${compileMs.toFixed(2)}ms`);
  }
  // Execute `run_wasi_self_bench` inside Wasmtime (10 x 100k rows)
  const samples = [];
  for (let i = 0; i < 6; i++) {
    const t0 = nowNs();
    const out = execFileSync("wasmtime", ["run", "--invoke", "run_wasi_self_bench", speedWasm], {
      encoding: "utf8",
    });
    if (i === 0 && !out.includes("5332")) {
      throw new Error(`unexpected wasmtime output: ${out}`);
    }
    samples.push((nowNs() - t0) / 1e6);
  }
  console.log(
    `wasmtime CLI (load+JIT+run 10x100k interp): p50=${median(samples).toFixed(2)}ms (~${(median(samples) / 10).toFixed(3)}ms/100k amortized + startup)`
  );
}

async function main() {
  const handBytes = buildHandwrittenWasm();
  if (!WebAssembly.validate(handBytes)) {
    throw new Error("handwritten WASM failed WebAssembly.validate!");
  }
  const handPath = path.join(dir, "handwritten_filter.wasm");
  fs.writeFileSync(handPath, handBytes);

  const speedWasm = path.join(dir, "target/wasm32-unknown-unknown/release/sagax_e8_wasm.wasm");
  const sizeWasm = path.join(dir, "target/wasm32-unknown-unknown/size-opt/sagax_e8_wasm.wasm");
  if (!fs.existsSync(speedWasm) || !fs.existsSync(sizeWasm)) {
    console.error("Missing compiled wasm32 artifacts; build release & size-opt first.");
    process.exit(1);
  }

  await benchV8(speedWasm, sizeWasm, handBytes);
  const simdPath = "/tmp/e8_simd128/wasm32-unknown-unknown/release/sagax_e8_wasm.wasm";
  if (fs.existsSync(simdPath)) {
    console.log("=== E8 Node.js V8 with +simd128 ===");
    await benchV8(simdPath, sizeWasm, handBytes);
  }
  benchWasmtime(handPath, speedWasm, sizeWasm);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
