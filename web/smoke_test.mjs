// SPDX-License-Identifier: GPL-3.0-only
// Node.js smoke test for Momoku WebAssembly builds (single-thread and pthreads, classical and NNUE).
// Usage: node web/smoke_test.mjs <path/to/momoku-*.js> [--weight <path/to/mix9svq.bin.lz4>]

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const args = process.argv.slice(2);
if (args.length < 1) {
  console.error("Usage: node web/smoke_test.mjs <wasm-js-path> [--weight <nnue-weight-path>]");
  process.exit(2);
}

const modulePath = path.resolve(args[0]);
let weightPath = null;
for (let i = 1; i < args.length; i++) {
  if (args[i] === "--weight" && i + 1 < args.length) {
    weightPath = path.resolve(args[++i]);
  }
}

const require = createRequire(import.meta.url);
const MomokuModule = require(modulePath);

const lines = [];
const waiters = [];

function notifyWaiters(line) {
  for (let i = waiters.length - 1; i >= 0; i--) {
    const w = waiters[i];
    if (w.predicate(line)) {
      clearTimeout(w.timer);
      waiters.splice(i, 1);
      w.resolve(line);
    }
  }
}

function waitFor(predicate, label, timeoutMs = 30000) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      const idx = waiters.findIndex((w) => w.timer === timer);
      if (idx >= 0) waiters.splice(idx, 1);
      reject(new Error(`Timeout (${timeoutMs}ms) waiting for ${label}. Recent lines:\n${lines.slice(-10).join("\n")}`));
    }, timeoutMs);
    waiters.push({ predicate, resolve, timer });
  });
}

function assert(cond, msg) {
  if (!cond) {
    throw new Error(`Assertion failed: ${msg}`);
  }
}

async function main() {
  const mod = await MomokuModule({
    // Smoke test exercises at most Threads=2; cap the pre-warmed worker pool so
    // high-core hosts do not spawn dozens of idle worker_threads unnecessarily.
    pthreadPoolSize: 4,
    locateFile(file) {
      return path.join(path.dirname(modulePath), file);
    },
    onLine(line) {
      lines.push(line);
      notifyWaiters(line);
    },
    print(text) {
      // Ignore raw stdout unless debugging.
      if (process.env.MOMOKU_WASM_DEBUG) console.log("[stdout]", text);
    },
    printErr(text) {
      console.error("[stderr]", text);
    },
  });

  mod.ccall("momoku_init", null, [], []);
  const hasPthreads = mod.ccall("momoku_has_pthreads", "number", [], []);
  const isa = mod.ccall("momoku_isa", "string", [], []);
  assert(typeof mod._momoku_drain_lines === "function", "missing exported _momoku_drain_lines");
  mod._momoku_drain_lines();
  console.log(`Loaded ${path.basename(modulePath)}: isa="${isa}", pthreads=${hasPthreads}`);

  const send = (cmd) => mod.ccall("momoku_command", null, ["string"], [cmd]);
  const stopAsync = () => mod.ccall("momoku_stop", null, [], []);

  // 1. UCI handshake
  const uciDone = waitFor((l) => l === "uciok", "uciok");
  send("uci");
  await uciDone;
  assert(lines.includes("id name momoku"), "missing 'id name momoku'");

  // 2. Classical MultiPV + eval + policy
  send("setoption name Hash value 16");
  send("setoption name MultiPV value 3");
  const ready1 = waitFor((l) => l === "readyok", "readyok");
  send("isready");
  await ready1;
  const actualHashMb = mod.ccall("momoku_hash_mb", "number", [], []);
  assert(actualHashMb === 16, `expected momoku_hash_mb() === 16, got: ${actualHashMb}`);

  send("position startpos moves 7,7 8,8 6,7");
  const evalClassicalP = waitFor((l) => l.startsWith("info eval "), "classical eval");
  send("eval");
  const evalClassical = await evalClassicalP;
  assert(evalClassical.includes(" nnue 0"), `expected classical eval, got: ${evalClassical}`);

  const policyClassicalP = waitFor((l) => l.startsWith("info policy "), "classical policy");
  send("policy");
  const policyClassical = await policyClassicalP;
  assert(policyClassical.includes("nnue 0 "), `expected classical policy, got: ${policyClassical}`);

  const startIdx1 = lines.length;
  const bm1P = waitFor((l) => l.startsWith("bestmove "), "classical bestmove");
  send("go depth 5");
  const bm1 = await bm1P;
  assert(!bm1.endsWith("none"), `unexpected classical bestmove: ${bm1}`);
  const classicalInfos = lines.slice(startIdx1);
  assert(classicalInfos.some((l) => l.includes(" multipv 1 ")), "missing multipv 1 in classical search");
  assert(classicalInfos.some((l) => l.includes(" multipv 2 ")), "missing multipv 2 in classical search");
  console.log(`Classical depth 5 OK: ${bm1}`);

  // 3. Optional NNUE weight verification
  if (weightPath) {
    assert(fs.existsSync(weightPath), `weight not found: ${weightPath}`);
    const weightData = fs.readFileSync(weightPath);
    mod.FS.writeFile("/weights.bin.lz4", weightData);
    send("setoption name NNUEFile value /weights.bin.lz4");
    const readyNnue = waitFor((l) => l === "readyok", "readyok after NNUE load", 60000);
    send("isready");
    await readyNnue;
    const errLines = lines.filter((l) => l.startsWith("info string ") && !l.includes("nnue_isa"));
    assert(errLines.length === 0, `unexpected NNUE load diagnostics: ${errLines.join("; ")}`);

    const evalNnueP = waitFor((l) => l.startsWith("info eval "), "nnue eval");
    send("eval");
    const evalNnue = await evalNnueP;
    assert(evalNnue.includes(" nnue 1"), `expected NNUE eval, got: ${evalNnue}`);
    console.log(`NNUE eval OK: ${evalNnue}`);

    const policyNnueP = waitFor((l) => l.startsWith("info policy "), "nnue policy");
    send("policy");
    const policyNnue = await policyNnueP;
    assert(policyNnue.includes("nnue 1 "), `expected NNUE policy, got: ${policyNnue}`);
    console.log(`NNUE policy OK: ${policyNnue.slice(0, 90)}...`);

    const startIdx2 = lines.length;
    const bm2P = waitFor((l) => l.startsWith("bestmove "), "nnue bestmove", 60000);
    send("go depth 6");
    const bm2 = await bm2P;
    assert(!bm2.endsWith("none"), `unexpected NNUE bestmove: ${bm2}`);
    const nnueInfos = lines.slice(startIdx2);
    const lastInfo = [...nnueInfos].reverse().find((l) => l.startsWith("info depth "));
    console.log(`NNUE depth 6 OK: ${bm2} | ${lastInfo || ""}`);
  }

  // 4. Pthreads-specific async stop & multi-thread test
  if (hasPthreads) {
    send("setoption name Threads value 2");
    send("setoption name MultiPV value 2");
    const readyMt = waitFor((l) => l === "readyok", "readyok after Threads=2");
    send("isready");
    await readyMt;

    const bmStopP = waitFor((l) => l.startsWith("bestmove "), "bestmove after stop", 15000);
    send("go infinite");
    await new Promise((r) => setTimeout(r, 250));
    stopAsync();
    const bmStop = await bmStopP;
    assert(!bmStop.endsWith("none"), `unexpected bestmove after stop: ${bmStop}`);
    console.log(`Pthreads Threads=2 + go infinite + stop OK: ${bmStop}`);

    // Regression test for rapid 199-depth proven-loss info bursts (coalesced queue + drain):
    // Black threatens open three + jump three (L5 for White), so MultiPV=1 blasts through D=1..199 in ms.
    send("setoption name MultiPV value 1");
    const readyBurst = waitFor((l) => l === "readyok", "readyok before burst");
    send("isready");
    await readyBurst;
    send(
      "position startpos moves 7,7 9,7 8,5 8,4 6,6 9,5 10,6 9,6 9,4 7,6 9,8 8,8 6,9 8,9 8,10 5,10 4,7 6,7 5,8 3,6 4,8 7,8 5,6 9,10 10,11 11,4 3,8 10,5 8,7"
    );
    const burstStart = lines.length;
    const bmBurstP = waitFor((l) => l.startsWith("bestmove "), "bestmove after proven-loss burst", 15000);
    send("go movetime 500");
    const bmBurst = await bmBurstP;
    assert(!bmBurst.endsWith("none"), `unexpected burst bestmove: ${bmBurst}`);
    const burstInfos = lines.slice(burstStart).filter((l) => l.startsWith("info depth "));
    assert(burstInfos.length >= 5, `expected multiple info lines during burst, got ${burstInfos.length}`);
    console.log(`Pthreads proven-loss burst OK: ${bmBurst} (${burstInfos.length} info lines)`);
  }

  console.log("ALL WASM SMOKE CHECKS PASSED");
  process.exit(0);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
