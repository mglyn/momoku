// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.
//
// Browser-based Momoku SPSA volunteer contributor controller.
// Works seamlessly over both HTTPS (Cloudflare/GitHub Pages + CORS) and plain HTTP pure-IP
// (same-origin Coordinator --contribute-dir): uses single-thread WASM SIMD128, IndexedDB
// weight & pending-submit persistence, pure-JS SHA-256 fallback, capability negotiation,
// per-origin key scoping, and epoch-fenced keepalive lease release on tab close.

"use strict";

// ---------------------------------------------------------------------------
// Portable SHA-256 (crypto.subtle fast path + FIPS 180-4 pure-JS HTTP fallback)
// ---------------------------------------------------------------------------

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

function sha256HexPureJs(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const len = bytes.length;
  const bitLenHi = Math.floor(len / 0x20000000);
  const bitLenLo = (len << 3) >>> 0;
  const paddedLen = ((len + 9 + 63) & ~63);
  const buf = new Uint8Array(paddedLen);
  buf.set(bytes, 0);
  buf[len] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(paddedLen - 8, bitLenHi, false);
  dv.setUint32(paddedLen - 4, bitLenLo, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const w = new Uint32Array(64);
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i += 1) {
      w[i] = dv.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i += 1) {
      const w15 = w[i - 15];
      const w2 = w[i - 2];
      const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3);
      const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;

    for (let i = 0; i < 64; i += 1) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  const out = [h0, h1, h2, h3, h4, h5, h6, h7];
  return out.map((v) => v.toString(16).padStart(8, "0")).join("");
}

async function sha256Hex(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (
    typeof globalThis !== "undefined" &&
    globalThis.crypto &&
    globalThis.crypto.subtle &&
    typeof globalThis.crypto.subtle.digest === "function"
  ) {
    try {
      const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
      const view = new Uint8Array(digest);
      let hex = "";
      for (let i = 0; i < view.length; i += 1) {
        hex += view[i].toString(16).padStart(2, "0");
      }
      return hex;
    } catch {
      // Fall through to pure-JS implementation.
    }
  }
  return sha256HexPureJs(bytes);
}

// ---------------------------------------------------------------------------
// Pure Protocol / Safety Helpers (exported for Node.js verification)
// ---------------------------------------------------------------------------

function normalizeServerOrigin(rawUrl, fallbackOrigin = "") {
  const trimmed = String(rawUrl || fallbackOrigin || "").trim().replace(/\/+$/, "");
  if (!trimmed) return "";
  try {
    return new URL(trimmed).origin;
  } catch {
    return trimmed;
  }
}

function validateCoordinatorHealth(health) {
  if (!health || typeof health !== "object") {
    return { ok: false, reason: "Coordinator /api/health 返回格式无效" };
  }
  const caps = Array.isArray(health.capabilities) ? health.capabilities : [];
  if (!caps.includes("browser_spsa")) {
    return { ok: false, reason: "调度中心版本过旧，未声明 browser_spsa 能力（拒绝在旧版 Coordinator 上运行）" };
  }
  return { ok: true, reason: null };
}

function validateClaimedSpsaJob(job, wasmCommit, tasks = null) {
  if (!job || typeof job !== "object") return { ok: false, reason: "empty job" };
  if (job.kind !== "spsa") return { ok: false, reason: `unexpected job kind '${job.kind}'` };
  const cfg = job.config;
  if (!cfg || typeof cfg !== "object") return { ok: false, reason: "missing job config" };
  if (cfg.allow_browser !== true) {
    return { ok: false, reason: `job ${job.job_id} does not allow browser workers` };
  }
  if (String(cfg.engine_kind || "git") !== "git") {
    return { ok: false, reason: `unsupported engine_kind '${cfg.engine_kind}'` };
  }
  const pinnedCommit = String(cfg.engine_commit || "").trim().toLowerCase();
  if (!pinnedCommit || pinnedCommit !== String(wasmCommit || "").trim().toLowerCase()) {
    return { ok: false, reason: `engine_commit '${pinnedCommit}' != wasm_commit '${wasmCommit}'` };
  }
  if (Number(cfg.threads ?? 1) !== 1) {
    return { ok: false, reason: `unsupported threads=${cfg.threads}` };
  }
  const mode = String(cfg.mode || "");
  const nodestime = Number(cfg.nodestime || 0);
  const nodes = Number(cfg.nodes || 0);
  const deterministic =
    (mode === "nodes" && Number.isInteger(nodes) && nodes > 0) ||
    (mode === "clock" && Number.isInteger(nodestime) && nodestime > 0);
  if (!deterministic) {
    return { ok: false, reason: `non-deterministic budget mode='${mode}' nodestime=${nodestime} nodes=${nodes}` };
  }
  if (Array.isArray(tasks)) {
    for (const t of tasks) {
      if (!t || !t.spsa_payload || t.spsa_payload.browser_spsa !== true) {
        return {
          ok: false,
          reason: "claimed task missing spsa_payload.browser_spsa=true (Coordinator may have rolled back)",
        };
      }
    }
  }
  return { ok: true, reason: null };
}

function buildEpochReleaseItems(tasks) {
  const out = [];
  for (const t of tasks || []) {
    if (t && Number.isInteger(t.task_idx) && Number.isInteger(t.lease_epoch)) {
      out.push([t.task_idx, t.lease_epoch]);
    } else if (t && Number.isInteger(t.taskIdx) && Number.isInteger(t.leaseEpoch)) {
      out.push([t.taskIdx, t.leaseEpoch]);
    }
  }
  return out;
}

function classifySubmitError(status) {
  if (status === 401 || status === 403) return "auth_error";
  if (status === 409) return "protocol_conflict";
  if (status === 400 || status === 404) return "permanent_reject";
  return "retryable";
}

function isValidSubmitAck(resp) {
  return Boolean(
    resp &&
      typeof resp === "object" &&
      Number.isInteger(resp.accepted) &&
      Number.isInteger(resp.duplicates) &&
      Number.isInteger(resp.rejected)
  );
}

function extractRevokedTaskKeys(resp) {
  const out = new Set();
  const list = resp && Array.isArray(resp.revoked_tasks) ? resp.revoked_tasks : [];
  for (const item of list) {
    if (
      Array.isArray(item) &&
      item.length === 3 &&
      typeof item[0] === "string" &&
      item[0] &&
      Number.isInteger(item[1]) &&
      Number.isInteger(item[2])
    ) {
      out.add(`${item[0]}:${item[1]}:${item[2]}`);
    }
  }
  return out;
}

function shouldSendProgressHeartbeat(nowMs, lastSentMs, intervalMs, inFlight) {
  if (inFlight) return false;
  if (!Number.isFinite(nowMs) || !Number.isFinite(intervalMs) || intervalMs <= 0) return false;
  return !Number.isFinite(lastSentMs) || nowMs - lastSentMs >= intervalMs;
}

function escapePowerShellSingleQuoted(raw) {
  // PowerShell treats ASCII ' and Unicode smart single quotes (‘ ’ ‚ ‛) as single-quote delimiters.
  return String(raw ?? "")
    .replace(/[\r\n\0]+/g, "")
    .replace(/['\u2018\u2019\u201a\u201b]/g, (ch) => ch + ch);
}

function escapePosixSingleQuoted(raw) {
  return String(raw ?? "").replace(/[\r\n\0]+/g, "").replace(/'/g, "'\\''");
}

function classifyNativeServerTrust(targetUrl, pageOrigin = "") {
  const cleanTarget = String(targetUrl || "").trim().replace(/[\r\n\0]+/g, "").replace(/\/+$/, "");
  let targetOrigin = "";
  let isHttps = false;
  let isLoopback = false;
  try {
    const parsed = new URL(cleanTarget);
    targetOrigin = parsed.origin;
    isHttps = parsed.protocol === "https:";
    const host = String(parsed.hostname || "").toLowerCase();
    isLoopback = host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "[::1]";
  } catch {
    targetOrigin = cleanTarget;
  }
  const cleanPage = normalizeServerOrigin(pageOrigin);
  const sameOrigin = Boolean(!cleanPage || (targetOrigin && targetOrigin === cleanPage));
  return {
    targetOrigin,
    pageOrigin: cleanPage,
    sameOrigin,
    isHttps,
    isLoopback,
    requiresConfirm: Boolean(cleanPage && targetOrigin && !sameOrigin),
  };
}

function buildNativeJoinCommand({
  os = "windows",
  serverUrl = "",
  token = "",
  name = "",
  slots = 4,
  maskToken = false,
} = {}) {
  const normOs = String(os || "windows").trim().toLowerCase() === "unix" ? "unix" : "windows";
  const cleanServer =
    String(serverUrl || "")
      .trim()
      .replace(/[\r\n\0]+/g, "")
      .replace(/\/+$/, "") || "http://127.0.0.1:8765";
  const rawToken = String(token || "").trim().replace(/[\r\n\0]+/g, "");
  const displayToken = !rawToken ? "<YOUR_INVITE_KEY>" : maskToken ? "********" : rawToken;
  const cleanName = String(name || "").trim().replace(/[\r\n\0]+/g, "").slice(0, 48);
  const parsedSlots = Number.isFinite(Number(slots)) ? Math.round(Number(slots)) : 4;
  const safeSlots = Math.max(1, Math.min(128, parsedSlots));

  if (normOs === "windows") {
    const parts = [
      `$env:MOMOKU_SERVER='${escapePowerShellSingleQuoted(cleanServer)}'`,
      `$env:MOMOKU_KEY='${escapePowerShellSingleQuoted(displayToken)}'`,
    ];
    if (cleanName) {
      parts.push(`$env:MOMOKU_NAME='${escapePowerShellSingleQuoted(cleanName)}'`);
    }
    parts.push(`$env:MOMOKU_SLOTS='${safeSlots}'`);
    parts.push(`irm "$env:MOMOKU_SERVER/join.ps1" | iex`);
    return parts.join("; ");
  }

  const envParts = [
    `MOMOKU_SERVER='${escapePosixSingleQuoted(cleanServer)}'`,
    `MOMOKU_KEY='${escapePosixSingleQuoted(displayToken)}'`,
  ];
  if (cleanName) {
    envParts.push(`MOMOKU_NAME='${escapePosixSingleQuoted(cleanName)}'`);
  }
  envParts.push(`MOMOKU_SLOTS='${safeSlots}'`);
  return `${envParts.join(" ")} sh -c 'curl -fsSL "$MOMOKU_SERVER/join.sh" | sh'`;
}

const BROWSER_RECOMMENDED_MAX_SLOTS = 4;
const BROWSER_SLOW_NPS_THRESHOLD = 60000;
const BROWSER_SLOW_BATCH_S_THRESHOLD = 900;

function parseTcSpec(tcStr) {
  const m = /^\s*(\d+(?:\.\d+)?)\s*(?:\+\s*(\d+(?:\.\d+)?))?\s*$/.exec(String(tcStr || ""));
  if (!m) return null;
  const baseS = Number(m[1]);
  const incS = m[2] !== undefined ? Number(m[2]) : 0;
  if (!Number.isFinite(baseS) || baseS <= 0 || !Number.isFinite(incS) || incS < 0) return null;
  return { baseMs: baseS * 1000, incMs: incS * 1000 };
}

function estimateGameNodes(cfg) {
  if (!cfg || typeof cfg !== "object") return null;
  const mode = String(cfg.mode || "");
  if (mode === "clock") {
    const nt = Number(cfg.nodestime || 0);
    const tc = parseTcSpec(cfg.tc);
    if (Number.isFinite(nt) && nt > 0 && tc) {
      // Empirically calibrated on Freestyle Mix9SVQ SPSA (~28 search moves per side => base + 28*inc per side).
      return Math.max(1000, Math.round(2 * (tc.baseMs + 28 * tc.incMs) * nt));
    }
    return null;
  }
  if (mode === "nodes") {
    const nb = Number(cfg.nodes || 0);
    if (Number.isFinite(nb) && nb > 0) {
      return Math.max(1000, Math.round(52 * nb));
    }
  }
  return null;
}

function estimateSlotBatchProgress({
  totalGames = 2,
  gameIndex = 1,
  completedGameNodes = 0,
  gameNodes = 0,
  batchNodes = 0,
  elapsedS = 0,
  nps = 0,
  priorGameNodes = null,
} = {}) {
  const safeTotal = Math.max(1, Math.trunc(Number(totalGames) || 2));
  const safeIdx = Math.max(1, Math.min(safeTotal, Math.trunc(Number(gameIndex) || 1)));
  const completedGames = safeIdx - 1;
  const safeDoneNodes = Math.max(0, Number(completedGameNodes) || 0);
  const safeGameNodes = Math.max(0, Number(gameNodes) || 0);
  const safeBatchNodes = Math.max(safeDoneNodes + safeGameNodes, Math.max(0, Number(batchNodes) || 0));
  const safeElapsed = Math.max(0, Number(elapsedS) || 0);
  const safeNps = Math.max(0, Number(nps) || 0);
  const basePrior = Number.isFinite(Number(priorGameNodes)) && Number(priorGameNodes) > 0 ? Number(priorGameNodes) : null;

  let effGameNodes = basePrior;
  if (completedGames > 0 && safeDoneNodes > 0) {
    const avgDone = safeDoneNodes / completedGames;
    effGameNodes = basePrior ? (avgDone * completedGames + basePrior) / (completedGames + 1) : avgDone;
  }

  let curGameFrac = 0;
  if (effGameNodes && effGameNodes > 0 && safeGameNodes > 0) {
    curGameFrac = Math.min(0.95, Math.max(0, safeGameNodes / effGameNodes));
  }
  const pct = Math.max(0, Math.min(98, Math.round(((completedGames + curGameFrac) / safeTotal) * 100)));

  let effNps = 0;
  if (safeElapsed >= 10 && safeBatchNodes > 0) {
    effNps = safeBatchNodes / safeElapsed;
  } else if (safeNps > 0) {
    effNps = safeNps;
  } else if (safeElapsed > 1 && safeBatchNodes > 0) {
    effNps = safeBatchNodes / safeElapsed;
  }

  let estBatchTotalS = null;
  let etaRemainingS = null;
  if (effGameNodes && effGameNodes > 0 && effNps > 0) {
    const estTotalBatchNodes = effGameNodes * safeTotal;
    estBatchTotalS = Math.max(1, Math.round(estTotalBatchNodes / effNps));
    const remNodes = Math.max(0, estTotalBatchNodes - safeBatchNodes);
    etaRemainingS = Math.max(1, Math.round(remNodes / effNps));
  } else if (completedGames > 0 && safeElapsed > 0) {
    estBatchTotalS = Math.max(1, Math.round((safeElapsed / completedGames) * safeTotal));
    etaRemainingS = Math.max(1, Math.round(estBatchTotalS - safeElapsed));
  }

  return {
    pct,
    etaRemainingS,
    estBatchTotalS,
    effNps: Math.round(effNps),
  };
}

function formatDurationZh(seconds) {
  const s = Number(seconds);
  if (!Number.isFinite(s) || s <= 0) return "计算中";
  if (s < 60) return "约 <1 分钟";
  if (s < 600) return `约 ${(s / 60).toFixed(1)} 分钟`;
  if (s < 3600) return `约 ${Math.round(s / 60)} 分钟`;
  return `约 ${(s / 3600).toFixed(1)} 小时`;
}

function evaluateBrowserSlowWarning({
  running = false,
  targetSlots = 2,
  activeSlots = 0,
  avgPerSlotNps = 0,
  maxEstBatchTotalS = null,
  totalGames = 0,
} = {}) {
  const tSlots = Math.max(1, Math.trunc(Number(targetSlots) || 1));
  const aSlots = Math.max(0, Math.trunc(Number(activeSlots) || 0));
  const avgNps = Number(avgPerSlotNps) || 0;
  const maxBatchS = Number.isFinite(Number(maxEstBatchTotalS)) && Number(maxEstBatchTotalS) > 0 ? Number(maxEstBatchTotalS) : null;
  const games = Math.max(0, Math.trunc(Number(totalGames) || 0));

  if (running) {
    const isSlowNps = avgNps > 0 && avgNps < BROWSER_SLOW_NPS_THRESHOLD;
    const isLongBatch = maxBatchS !== null && maxBatchS >= BROWSER_SLOW_BATCH_S_THRESHOLD;
    if (isSlowNps || isLongBatch) {
      const npsPart = avgNps > 0 ? `单核均速 ${(avgNps / 1000).toFixed(1)} kN/s` : "单核速度偏慢";
      const batchPart =
        maxBatchS !== null
          ? `，预计每批${games > 0 ? `（${games} 盘）` : ""}需 ${formatDurationZh(maxBatchS)} 才能完成并入账`
          : "";
      const slotTip = aSlots > BROWSER_RECOMMENDED_MAX_SLOTS ? `（当前开了 ${aSlots} 核 WASM 争抢内存带宽）` : "";
      return {
        show: true,
        severity: "warn",
        reason: isSlowNps ? "slow_nps" : "long_batch",
        text: `网页 WASM 较慢：${npsPart}${slotTip}${batchPart}；切后台/息屏超 3 分钟会丢失未完成进度。强烈建议改用上方「命令行一键跑」（快 4–8×，后台锁屏不中断），或将网页核心数降到 2–4 核。`,
      };
    }
    if (aSlots > BROWSER_RECOMMENDED_MAX_SLOTS) {
      return {
        show: true,
        severity: "info",
        reason: "high_slots_running",
        text: `当前网页模式开了 ${aSlots} 核 WASM：浏览器高并发易争抢内存带宽，如发现单核速度偏慢，建议改用上方「命令行一键跑」或降为 2–4 核。`,
      };
    }
    return { show: false, severity: "none", reason: null, text: "" };
  }

  if (tSlots > BROWSER_RECOMMENDED_MAX_SLOTS) {
    return {
      show: true,
      severity: "info",
      reason: "high_slots_idle",
      text: `当前已选 ${tSlots} 核：用于上方「命令行一键跑」很合适；但若点下方网页版，超过 4 核 WASM 易因内存带宽争抢导致单核大降速，网页模式推荐 2–4 核或直接使用上方命令行。`,
    };
  }
  return { show: false, severity: "none", reason: null, text: "" };
}

// ---------------------------------------------------------------------------
// Browser UI Controller (guarded so Node.js can require() pure helpers)
// ---------------------------------------------------------------------------

if (typeof window !== "undefined" && typeof document !== "undefined") {
  const $ = (id) => document.getElementById(id);
  const esc = (t) =>
    String(t ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const safeInt = (v) => {
    const n = Number(v);
    return Number.isFinite(n) ? Math.trunc(n) : 0;
  };
  const safeFixed = (v, d = 1) => {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(d) : "0";
  };

  const BROWSER_CAPABILITIES = [
    "browser_spsa",
    "async_spsa",
    "nodestime",
    "draw_grace",
    "standard_rule",
    "renju_rule",
    "win_adjudication",
    "pause_resume",
    "anomaly_info",
  ];

  const KNOWN_WEIGHT_FILES = {
    "6bc0d1b0ff8e1d857f7f412923cd458f38f1a435087c91ae71fec3676c23ef62": "mix9svqfreestyle_bsmix.bin.lz4",
    "84334f5db96f45b3e36ebdde06d2259d878ae1eb347b7cf74574ac908b8d9e7d": "mix9svqstandard_bs15.bin.lz4",
    "7ab8c974c30da07717ce6a504616a62ac8c981500503f0ced0fadefd3f46c5ec": "mix9svqrenju_bs15_black.bin.lz4",
    "a31f318518d3b5630489054d9eb013fd5353c553999640c2bcfd8d95e6fe4e4e": "mix9svqrenju_bs15_white.bin.lz4",
  };

  const WASM_SIMD_PROBE = new Uint8Array([
    0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
  ]);
  const WASM_RELAXED_SIMD_PROBE = new Uint8Array([
    0, 97, 115, 109, 1, 0, 0, 0,
    1, 8, 1, 96, 3, 123, 123, 123, 1, 123,
    3, 2, 1, 0,
    10, 20, 1, 18, 0,
    0x20, 0, 0x20, 1, 0x20, 2, 0xfd, 0x85, 0x02,
    0x20, 1, 0x20, 2, 0xfd, 0x93, 0x02,
    0x0b,
  ]);

  function detectSimd128() {
    try {
      return typeof WebAssembly === "object" && WebAssembly.validate(WASM_SIMD_PROBE);
    } catch {
      return false;
    }
  }

  function detectRelaxedSimd() {
    try {
      return typeof WebAssembly === "object" && WebAssembly.validate(WASM_RELAXED_SIMD_PROBE);
    } catch {
      return false;
    }
  }

  function generateWorkerId() {
    const arr = new Uint8Array(6);
    if (window.crypto && typeof window.crypto.getRandomValues === "function") {
      window.crypto.getRandomValues(arr);
    } else {
      for (let i = 0; i < arr.length; i += 1) arr[i] = Math.floor(Math.random() * 256);
    }
    return "web-" + Array.from(arr, (b) => b.toString(16).padStart(2, "0")).join("");
  }

  function getOrCreateWorkerId() {
    let wid = localStorage.getItem("momoku_contrib_worker_id");
    if (!wid || !/^web-[0-9a-f]{8,24}$/.test(wid)) {
      wid = generateWorkerId();
      localStorage.setItem("momoku_contrib_worker_id", wid);
    }
    return wid;
  }

  // Per-origin credential storage so switching Coordinator URL never sends an old key to another host.
  const KEYS_BY_ORIGIN_STORAGE = "momoku_contrib_keys_by_origin";

  function loadOriginKeysMap() {
    try {
      const raw = localStorage.getItem(KEYS_BY_ORIGIN_STORAGE);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }

  function getStoredKeyForServer(serverUrl) {
    const origin = normalizeServerOrigin(serverUrl, window.location.origin);
    const map = loadOriginKeysMap();
    if (origin && typeof map[origin] === "string") return map[origin];
    // One-time migration from legacy single-key storage ONLY for the current page's own origin.
    if (origin === window.location.origin) {
      const legacy = localStorage.getItem("momoku_contrib_key");
      if (legacy) {
        saveStoredKeyForServer(serverUrl, legacy);
        localStorage.removeItem("momoku_contrib_key");
        return legacy;
      }
    }
    return "";
  }

  function saveStoredKeyForServer(serverUrl, token) {
    const origin = normalizeServerOrigin(serverUrl, window.location.origin);
    if (!origin) return;
    const map = loadOriginKeysMap();
    const clean = String(token || "").trim();
    if (clean) map[origin] = clean;
    else delete map[origin];
    localStorage.setItem(KEYS_BY_ORIGIN_STORAGE, JSON.stringify(map));
  }

  // IndexedDB persistence for verified Mix9SVQ weights AND pending unconfirmed SPSA submissions
  const IDB_NAME = "momoku_spsa_weights_v1";
  const IDB_WEIGHTS_STORE = "weights";
  const IDB_PENDING_STORE = "pending_submits";

  function openContribDb() {
    return new Promise((resolve, reject) => {
      if (typeof indexedDB === "undefined") {
        resolve(null);
        return;
      }
      const req = indexedDB.open(IDB_NAME, 2);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_WEIGHTS_STORE)) {
          db.createObjectStore(IDB_WEIGHTS_STORE);
        }
        if (!db.objectStoreNames.contains(IDB_PENDING_STORE)) {
          db.createObjectStore(IDB_PENDING_STORE, { keyPath: "key" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function idbGetWeight(sha) {
    try {
      const db = await openContribDb();
      if (!db) return null;
      return await new Promise((resolve) => {
        const tx = db.transaction(IDB_WEIGHTS_STORE, "readonly");
        const req = tx.objectStore(IDB_WEIGHTS_STORE).get(sha);
        req.onsuccess = () => resolve(req.result ? new Uint8Array(req.result) : null);
        req.onerror = () => resolve(null);
      });
    } catch {
      return null;
    }
  }

  async function idbPutWeight(sha, bytes) {
    try {
      const db = await openContribDb();
      if (!db) return;
      await new Promise((resolve) => {
        const tx = db.transaction(IDB_WEIGHTS_STORE, "readwrite");
        tx.objectStore(IDB_WEIGHTS_STORE).put(bytes, sha);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      });
    } catch {}
  }

  async function idbLoadPendingSubmits(serverOrigin) {
    try {
      const db = await openContribDb();
      if (!db) return [];
      return await new Promise((resolve) => {
        const tx = db.transaction(IDB_PENDING_STORE, "readonly");
        const req = tx.objectStore(IDB_PENDING_STORE).getAll();
        req.onsuccess = () => {
          const rows = Array.isArray(req.result) ? req.result : [];
          resolve(rows.filter((r) => r && r.serverOrigin === serverOrigin && r.workerId === workerId));
        };
        req.onerror = () => resolve([]);
      });
    } catch {
      return [];
    }
  }

  async function idbPutPendingSubmit(entry) {
    try {
      const db = await openContribDb();
      if (!db) return;
      await new Promise((resolve) => {
        const tx = db.transaction(IDB_PENDING_STORE, "readwrite");
        tx.objectStore(IDB_PENDING_STORE).put(entry);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      });
    } catch {}
  }

  async function idbDeletePendingSubmit(key) {
    try {
      const db = await openContribDb();
      if (!db) return;
      await new Promise((resolve) => {
        const tx = db.transaction(IDB_PENDING_STORE, "readwrite");
        tx.objectStore(IDB_PENDING_STORE).delete(key);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      });
    } catch {}
  }

  // Application state
  const workerId = getOrCreateWorkerId();
  const hwCores = Math.max(1, Number(navigator.hardwareConcurrency || 4));
  const maxSlots = Math.min(16, Math.max(1, hwCores));
  const defaultSlots = Math.min(4, Math.max(1, Math.floor(hwCores / 2)));

  const HEARTBEAT_INTERVAL_MS = 15000;
  const HEARTBEAT_TIMEOUT_MS = 12000;

  let running = false;
  let sessionSeq = 0;
  let activeServerUrl = window.location.origin;
  let activeToken = "";
  let wasmMeta = null;
  let wasmBundle = null; // { variant, scriptText, wasmBytes, wasmSha256, wasmCommit, isa }
  const weightCache = new Map(); // sha256 -> Uint8Array
  const failedWeightBackoff = new Map(); // sha256 -> retryAfterMs
  const pendingSubmits = new Map(); // key -> { key, serverOrigin, jobId, workerId, result, extraNodes, slotId, attempts, nextRetryAt }
  const slots = []; // { id, worker, busy, respawning, jobId, taskIdx, leaseEpoch, cancellingTaskKey, nps, label, ... }
  let hbTicker = null;
  let hbInFlight = false;
  let hbAbortCtrl = null;
  let lastHbSentAt = 0;
  let pollTimer = null;
  let lbTimer = null;
  let claimInFlight = false;
  let flushInFlight = false;
  let lastHealthCheckedAt = 0;
  let wakeLockSentinel = null;

  let sessionPairs = 0;
  let sessionBatches = 0;
  let sessionNodes = 0;
  let sessionFaults = 0;
  let sessionStartMs = 0;
  let latestLeaderboard = null;

  const logLines = [];
  function addLog(msg, level = "info") {
    const ts = new Date().toTimeString().slice(0, 8);
    logLines.push({ ts, msg, level });
    if (logLines.length > 80) logLines.shift();
    const box = $("log-box");
    if (box) {
      box.innerHTML = logLines
        .map((e) => `<div class="log-ln log-${esc(e.level)}"><span class="log-ts">${esc(e.ts)}</span> ${esc(e.msg)}</div>`)
        .join("");
      box.scrollTop = box.scrollHeight;
    }
  }

  function setStatus(text, kind = "idle") {
    const pill = $("status-pill");
    if (pill) {
      pill.textContent = text;
      pill.className = `pill pill-${kind}`;
    }
  }

  function getServerUrl() {
    return (activeServerUrl || window.location.origin).trim().replace(/\/+$/, "") || window.location.origin;
  }

  function getToken() {
    return (activeToken || "").trim();
  }

  function getNickname() {
    const el = $("input-name");
    const raw = (el ? el.value : "").trim();
    return (raw || workerId).slice(0, 48);
  }

  function getTargetSlots() {
    const el = $("input-slots");
    const v = Number((el ? el.value : "") || defaultSlots);
    return Math.max(1, Math.min(maxSlots, Math.round(v)));
  }

  async function apiRequest(
    path,
    { method = "GET", body = null, auth = false, keepalive = false, timeoutMs = 0, signal = null } = {}
  ) {
    const url = `${getServerUrl()}${path}`;
    const headers = { Accept: "application/json" };
    if (auth) {
      const tok = getToken();
      if (tok) headers.Authorization = `Bearer ${tok}`;
    }
    const opts = { method, headers, cache: "no-store" };
    if (keepalive) opts.keepalive = true;
    if (body !== null) {
      headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    let abortCtrl = null;
    let timeoutId = null;
    let onExtAbort = null;
    if ((timeoutMs > 0 || signal) && typeof AbortController === "function") {
      abortCtrl = new AbortController();
      opts.signal = abortCtrl.signal;
      if (signal) {
        if (signal.aborted) {
          abortCtrl.abort();
        } else {
          onExtAbort = () => {
            try { abortCtrl.abort(); } catch {}
          };
          signal.addEventListener("abort", onExtAbort, { once: true });
        }
      }
      if (timeoutMs > 0) {
        timeoutId = setTimeout(() => {
          try { abortCtrl.abort(); } catch {}
        }, timeoutMs);
      }
    } else if (signal) {
      opts.signal = signal;
    }
    try {
      const resp = await fetch(url, opts);
      const text = await resp.text();
      let parsed = null;
      try {
        parsed = text ? JSON.parse(text) : {};
      } catch {
        parsed = { error: text };
      }
      if (!resp.ok) {
        const err = new Error(parsed && parsed.error ? parsed.error : `HTTP ${resp.status}`);
        err.status = resp.status;
        throw err;
      }
      return parsed;
    } finally {
      if (timeoutId !== null) clearTimeout(timeoutId);
      if (signal && onExtAbort) {
        try { signal.removeEventListener("abort", onExtAbort); } catch {}
      }
    }
  }

  async function verifyCoordinatorCapabilities({ force = false } = {}) {
    const now = Date.now();
    if (!force && now - lastHealthCheckedAt < 30000) return true;
    const health = await apiRequest("/api/health", { method: "GET" });
    const chk = validateCoordinatorHealth(health);
    if (!chk.ok) {
      throw new Error(chk.reason);
    }
    lastHealthCheckedAt = now;
    return true;
  }

  // Parse #key=...&server=...&name=... from URL hash and scrub immediately from address bar
  let nativeConfirmedOrigin = "";

  function updateNativeJoinUI() {
    const pre = $("native-cmd-pre");
    if (!pre) return;
    const osEl = $("native-os");
    const warnBox = $("native-xorigin-warn");
    const warnTxt = $("native-xorigin-text");
    const confirmChk = $("native-confirm-xorigin");
    const confirmLbl = $("native-xorigin-confirm-label");
    const copyBtn = $("btn-copy-native");
    const httpNote = $("native-http-note");
    const guideWin = $("native-guide-win");
    const guideUnix = $("native-guide-unix");
    const osVal = osEl ? osEl.value : "windows";
    if (guideWin) guideWin.classList.toggle("hidden", osVal !== "windows");
    if (guideUnix) guideUnix.classList.toggle("hidden", osVal === "windows");

    const srvUrl = getServerUrl();
    const trust = classifyNativeServerTrust(srvUrl, window.location.origin);

    if (trust.requiresConfirm) {
      if (nativeConfirmedOrigin !== trust.targetOrigin && confirmChk) {
        confirmChk.checked = false;
      }
      const confirmed = Boolean(confirmChk && confirmChk.checked);
      if (warnBox) warnBox.classList.remove("hidden");
      if (warnTxt) {
        warnTxt.textContent = `注意：目标调度中心 ${trust.targetOrigin} 与当前页面来源 (${trust.pageOrigin}) 不同！原生命令将直接从该跨源地址下载并执行脚本，请先确认可信。`;
      }
      if (confirmLbl) {
        confirmLbl.textContent = `我确认信任跨源主机 ${trust.targetOrigin}，允许生成并复制一键命令`;
      }
      if (copyBtn) copyBtn.disabled = !confirmed;
      if (!confirmed) {
        pre.textContent = `# 目标地址 ${trust.targetOrigin} 为跨源调度中心，请先勾选上方信任确认后再显示与复制命令。`;
        if (httpNote) httpNote.classList.toggle("hidden", trust.isHttps || trust.isLoopback);
        return;
      }
    } else {
      nativeConfirmedOrigin = "";
      if (warnBox) warnBox.classList.add("hidden");
      if (confirmChk) confirmChk.checked = false;
      if (copyBtn) copyBtn.disabled = false;
    }

    if (httpNote) {
      httpNote.classList.toggle("hidden", trust.isHttps || trust.isLoopback);
    }

    pre.textContent = buildNativeJoinCommand({
      os: osVal,
      serverUrl: srvUrl,
      token: getToken(),
      name: getNickname(),
      slots: getTargetSlots(),
      maskToken: true,
    });
  }

  function initConfigFromHashAndStorage() {
    const rawHash = window.location.hash ? window.location.hash.slice(1) : "";
    let hashServer = "";
    let hashKey = "";
    if (rawHash) {
      const params = new URLSearchParams(rawHash);
      if (params.get("server")) {
        hashServer = params.get("server").trim().replace(/\/+$/, "");
      }
      if (params.get("key")) {
        hashKey = params.get("key").trim();
      }
      if (params.get("name")) {
        localStorage.setItem("momoku_contrib_name", params.get("name").trim());
      }
      try {
        window.history.replaceState(null, "", window.location.pathname + window.location.search);
      } catch {}
    }

    activeServerUrl = hashServer || window.location.origin;
    if (hashKey) {
      saveStoredKeyForServer(activeServerUrl, hashKey);
    }
    activeToken = getStoredKeyForServer(activeServerUrl);

    const missingKeyWarn = $("missing-key-warn");
    if (missingKeyWarn) missingKeyWarn.classList.toggle("hidden", Boolean(activeToken));

    $("input-name").value = localStorage.getItem("momoku_contrib_name") || workerId;

    const savedSlots = Number(localStorage.getItem("momoku_contrib_slots") || defaultSlots);
    const clampedSlots = Math.max(1, Math.min(maxSlots, Number.isFinite(savedSlots) ? savedSlots : defaultSlots));
    $("input-slots").max = String(maxSlots);
    $("input-slots").value = String(clampedSlots);
    $("slots-val").textContent = `${clampedSlots} 核 (当前设备 ${hwCores} 线程)`;

    $("worker-id-badge").textContent = workerId;

    $("input-name").onchange = () => {
      localStorage.setItem("momoku_contrib_name", getNickname());
      updateNativeJoinUI();
    };
    $("input-name").oninput = () => updateNativeJoinUI();
    $("input-slots").oninput = () => {
      const v = getTargetSlots();
      $("slots-val").textContent = `${v} 核 (当前设备 ${hwCores} 线程)`;
      localStorage.setItem("momoku_contrib_slots", String(v));
      updateSessionStatsUI();
      updateNativeJoinUI();
    };
    const osSel = $("native-os");
    if (osSel) {
      const ua = String(navigator.userAgent || navigator.platform || "").toLowerCase();
      osSel.value = ua.includes("win") ? "windows" : "unix";
      osSel.onchange = () => updateNativeJoinUI();
    }
    const xoriginChk = $("native-confirm-xorigin");
    if (xoriginChk) {
      xoriginChk.onchange = () => {
        const trust = classifyNativeServerTrust(getServerUrl(), window.location.origin);
        nativeConfirmedOrigin = xoriginChk.checked ? trust.targetOrigin : "";
        updateNativeJoinUI();
      };
    }
    const copyBtn = $("btn-copy-native");
    if (copyBtn) {
      copyBtn.onclick = async () => {
        const srvUrl = getServerUrl();
        const trust = classifyNativeServerTrust(srvUrl, window.location.origin);
        if (trust.requiresConfirm && !(xoriginChk && xoriginChk.checked)) {
          return;
        }
        const cmd = buildNativeJoinCommand({
          os: osSel ? osSel.value : "windows",
          serverUrl: srvUrl,
          token: getToken(),
          name: getNickname(),
          slots: getTargetSlots(),
          maskToken: false,
        });
        try {
          await navigator.clipboard.writeText(cmd);
          copyBtn.textContent = "已复制 ✓";
          setTimeout(() => {
            copyBtn.textContent = "复制一键命令";
          }, 1600);
        } catch {
          window.prompt("请手动复制以下一键原生启动命令：", cmd);
        }
      };
    }
    const jumpBtn = $("btn-jump-native");
    if (jumpBtn) {
      jumpBtn.onclick = () => {
        const hero = $("hero-avx-card");
        if (hero && typeof hero.scrollIntoView === "function") {
          hero.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      };
    }
    updateNativeJoinUI();

    if (!window.isSecureContext) {
      const hint = $("http-hint");
      if (hint) hint.classList.remove("hidden");
    }
  }

  async function loadWasmBundle() {
    if (wasmBundle) return wasmBundle;
    addLog("正在读取 ./wasm/meta.json …");
    const metaResp = await fetch("./wasm/meta.json", { cache: "no-store" });
    if (!metaResp.ok) {
      throw new Error(`无法加载 ./wasm/meta.json (HTTP ${metaResp.status})，请联系管理员部署 WASM 构建包`);
    }
    wasmMeta = await metaResp.json();
    const commit = String(wasmMeta.commit || "").trim().toLowerCase();
    if (!/^[0-9a-f]{40}$/.test(commit)) {
      throw new Error(`wasm/meta.json 中的 commit 无效: ${commit}`);
    }

    const simd = detectSimd128();
    const relaxed = simd && detectRelaxedSimd();
    const order = relaxed
      ? ["single-relaxed-simd128", "single-simd128", "single"]
      : simd
      ? ["single-simd128", "single"]
      : ["single"];

    const variants = wasmMeta.variants || {};
    let chosen = null;
    for (const v of order) {
      if (variants[v] && variants[v].js && variants[v].wasm) {
        chosen = { variant: v, ...variants[v] };
        break;
      }
    }
    if (!chosen) {
      throw new Error("wasm/meta.json 未包含可用的单线程 WASM 变体");
    }

    addLog(`正在下载 WASM 引擎 (${chosen.variant}, commit ${commit.slice(0, 7)})…`);
    const verQ = `?v=${commit.slice(0, 8)}`;
    const [jsResp, wasmResp] = await Promise.all([
      fetch(`./wasm/${chosen.js}${verQ}`),
      fetch(`./wasm/${chosen.wasm}${verQ}`),
    ]);
    if (!jsResp.ok) throw new Error(`下载 ${chosen.js} 失败 (HTTP ${jsResp.status})`);
    if (!wasmResp.ok) throw new Error(`下载 ${chosen.wasm} 失败 (HTTP ${wasmResp.status})`);

    const [scriptText, wasmBuf] = await Promise.all([jsResp.text(), wasmResp.arrayBuffer()]);
    const wasmBytes = new Uint8Array(wasmBuf);
    const actualSha = await sha256Hex(wasmBytes);
    if (chosen.sha256 && chosen.sha256.toLowerCase() !== actualSha) {
      throw new Error(`WASM SHA-256 校验失败: 期望 ${chosen.sha256.slice(0, 12)}, 实际 ${actualSha.slice(0, 12)}`);
    }

    wasmBundle = {
      variant: chosen.variant,
      scriptText,
      wasmBytes,
      wasmSha256: actualSha,
      wasmCommit: commit,
      isa: chosen.variant,
    };
    $("wasm-info").textContent = `${chosen.variant} · ${commit.slice(0, 7)}`;
    addLog(`WASM 就绪 (${chosen.variant}, ${(wasmBytes.byteLength / 1024).toFixed(0)} KB, sha=${actualSha.slice(0, 12)})`, "ok");
    return wasmBundle;
  }

  async function ensureWeightLoaded(sha256) {
    const sha = String(sha256 || "").trim().toLowerCase();
    if (!/^[0-9a-f]{64}$/.test(sha)) return null;
    if (weightCache.has(sha)) return weightCache.get(sha);

    const cached = await idbGetWeight(sha);
    if (cached) {
      const checkSha = await sha256Hex(cached);
      if (checkSha === sha) {
        weightCache.set(sha, cached);
        failedWeightBackoff.delete(sha);
        addLog(`命中本地 IndexedDB 权重缓存 (${sha.slice(0, 12)}, ${(cached.byteLength / 1048576).toFixed(1)} MB)`, "ok");
        return cached;
      }
    }

    const urls = [];
    const tok = getToken();
    urls.push({
      url: `${getServerUrl()}/api/artifacts/weights/${encodeURIComponent(sha)}`,
      headers: tok ? { Authorization: `Bearer ${tok}` } : {},
      label: "Coordinator",
    });
    if (KNOWN_WEIGHT_FILES[sha]) {
      urls.push({
        url: `./weights/${KNOWN_WEIGHT_FILES[sha]}`,
        headers: {},
        label: "静态镜像",
      });
    }

    let lastErr = null;
    for (const src of urls) {
      try {
        addLog(`正在下载 Mix9SVQ 权重 (${sha.slice(0, 12)}) ← ${src.label}…`);
        const resp = await fetch(src.url, { headers: src.headers });
        if (!resp.ok) {
          throw new Error(`HTTP ${resp.status}`);
        }
        const buf = await resp.arrayBuffer();
        const bytes = new Uint8Array(buf);
        const gotSha = await sha256Hex(bytes);
        if (gotSha !== sha) {
          throw new Error(`SHA-256 不匹配 (${gotSha.slice(0, 12)})`);
        }
        weightCache.set(sha, bytes);
        failedWeightBackoff.delete(sha);
        await idbPutWeight(sha, bytes);
        addLog(`权重校验通过并已缓存 (${sha.slice(0, 12)}, ${(bytes.byteLength / 1048576).toFixed(1)} MB)`, "ok");
        return bytes;
      } catch (err) {
        lastErr = err;
      }
    }
    throw new Error(`无法下载权重 ${sha.slice(0, 12)}: ${lastErr ? lastErr.message : "unknown"}`);
  }

  async function prefetchWeightsForBrowserJobs(lbData) {
    if (!lbData || !Array.isArray(lbData.browser_jobs) || !wasmBundle) return;
    const now = Date.now();
    const needed = new Set();
    for (const j of lbData.browser_jobs) {
      if (j.status !== "running" && j.status !== "queued") continue;
      if (String(j.engine_commit || "").toLowerCase() !== wasmBundle.wasmCommit) continue;
      if (!j.use_nnue) continue;
      if (j.nnue_sha256) needed.add(String(j.nnue_sha256).toLowerCase());
      if (j.nnue_black_sha256) needed.add(String(j.nnue_black_sha256).toLowerCase());
      if (j.nnue_white_sha256) needed.add(String(j.nnue_white_sha256).toLowerCase());
    }
    // Isolate each weight download with 60s failure backoff so one missing weight never blocks other runnable jobs.
    for (const sha of needed) {
      if (weightCache.has(sha)) continue;
      const retryAfter = failedWeightBackoff.get(sha) || 0;
      if (now < retryAfter) continue;
      try {
        await ensureWeightLoaded(sha);
      } catch (err) {
        failedWeightBackoff.set(sha, Date.now() + 60000);
        addLog(`权重预取失败（60s 后重试，不影响其他可执行任务）: ${err.message}`, "warn");
      }
    }
  }

  function getCurrentServerOrigin() {
    return normalizeServerOrigin(getServerUrl(), window.location.origin);
  }

  function getPendingEntriesForCurrentOrigin() {
    const curOrigin = getCurrentServerOrigin();
    const out = [];
    for (const entry of pendingSubmits.values()) {
      if (entry && entry.serverOrigin === curOrigin) out.push(entry);
    }
    return out;
  }

  function getActiveTasksList() {
    const out = [];
    const seen = new Set();
    for (const s of slots) {
      if (s.busy && s.jobId && s.taskIdx !== null && s.leaseEpoch !== null) {
        const k = `${s.jobId}:${s.taskIdx}:${s.leaseEpoch}`;
        if (!seen.has(k)) {
          seen.add(k);
          out.push([s.jobId, s.taskIdx, s.leaseEpoch]);
        }
      }
    }
    // Keep renewing leases of completed results awaiting network delivery for the active Coordinator only.
    for (const p of getPendingEntriesForCurrentOrigin()) {
      const tidx = p.result && p.result.task_idx;
      const ep = p.result && p.result.lease_epoch;
      if (p.jobId && Number.isInteger(tidx) && Number.isInteger(ep)) {
        const k = `${p.jobId}:${tidx}:${ep}`;
        if (!seen.has(k)) {
          seen.add(k);
          out.push([p.jobId, tidx, ep]);
        }
      }
    }
    return out;
  }

  function getAggregateNps() {
    let total = 0;
    let count = 0;
    for (const s of slots) {
      if (s.nps > 0) {
        total += s.nps;
        count += 1;
      }
    }
    return { totalNps: total, avgPerSlot: count > 0 ? Math.round(total / count) : 0 };
  }

  function createHeartbeatTicker(intervalMs, onTick) {
    // Dedicated Web Worker timer avoids Chrome/Edge 60s background-tab Intensive Wake Up Throttling
    // so long SPSA batches keep renewing leases reliably even when the user switches tabs.
    const ms = Math.max(1000, Math.trunc(intervalMs));
    let fallbackId = null;
    let blobUrl = null;
    let worker = null;
    let stopped = false;

    function startFallback() {
      if (stopped || fallbackId !== null) return;
      fallbackId = setInterval(() => onTick(), ms);
    }

    if (
      typeof Worker === "function" &&
      typeof Blob === "function" &&
      typeof URL !== "undefined" &&
      typeof URL.createObjectURL === "function"
    ) {
      try {
        const code = `self.postMessage("ready"); setInterval(() => self.postMessage("tick"), ${ms});`;
        blobUrl = URL.createObjectURL(new Blob([code], { type: "application/javascript" }));
        worker = new Worker(blobUrl);
        let ready = false;
        worker.onmessage = (ev) => {
          if (stopped) return;
          if (ev.data === "ready") {
            ready = true;
            if (blobUrl) {
              try { URL.revokeObjectURL(blobUrl); } catch {}
              blobUrl = null;
            }
            return;
          }
          onTick();
        };
        worker.onerror = () => {
          if (worker) {
            try { worker.terminate(); } catch {}
            worker = null;
          }
          if (blobUrl) {
            try { URL.revokeObjectURL(blobUrl); } catch {}
            blobUrl = null;
          }
          if (!stopped) startFallback();
        };
      } catch {
        if (blobUrl) {
          try { URL.revokeObjectURL(blobUrl); } catch {}
          blobUrl = null;
        }
        startFallback();
      }
    } else {
      startFallback();
    }

    return {
      stop() {
        stopped = true;
        if (fallbackId !== null) {
          clearInterval(fallbackId);
          fallbackId = null;
        }
        if (worker) {
          try { worker.terminate(); } catch {}
          worker = null;
        }
        if (blobUrl) {
          try { URL.revokeObjectURL(blobUrl); } catch {}
          blobUrl = null;
        }
      },
    };
  }

  async function sendHeartbeat({ force = false } = {}) {
    if (!running || !wasmBundle || hbInFlight) return;
    const now = Date.now();
    if (!force && lastHbSentAt > 0 && now - lastHbSentAt < HEARTBEAT_INTERVAL_MS - 500) {
      return;
    }
    const mySession = sessionSeq;
    const reqCtrl = typeof AbortController === "function" ? new AbortController() : null;
    hbInFlight = true;
    hbAbortCtrl = reqCtrl;
    lastHbSentAt = now;
    const active = getActiveTasksList();
    const { avgPerSlot } = getAggregateNps();
    const slotCount = slots.length || getTargetSlots();
    const payload = {
      worker_id: workerId,
      name: getNickname(),
      platform: "Browser",
      arch: "WASM",
      isa: wasmBundle.isa || wasmBundle.variant,
      cpu_count: hwCores,
      max_threads: slotCount,
      slots: slotCount,
      busy_slots: slots.filter((s) => s.busy).length,
      current_job_id: active.length > 0 ? active[0][0] : null,
      last_nps: avgPerSlot,
      lease_ttl_s: 600,
      active_tasks: active,
      capabilities: BROWSER_CAPABILITIES,
      nnue_sha256s: Array.from(weightCache.keys()),
      wasm_commit: wasmBundle.wasmCommit,
    };
    try {
      const resp = await apiRequest("/api/workers/heartbeat", {
        method: "POST",
        body: payload,
        auth: true,
        timeoutMs: HEARTBEAT_TIMEOUT_MS,
        signal: reqCtrl ? reqCtrl.signal : null,
      });
      if (!running || mySession !== sessionSeq) return;
      const cancelSet = new Set(resp.cancel_jobs || []);
      const revokedSet = extractRevokedTaskKeys(resp);
      if (cancelSet.size > 0 || revokedSet.size > 0) {
        for (const s of slots) {
          if (!s.busy || !s.jobId || s.taskIdx === null || s.leaseEpoch === null) continue;
          const tk = `${s.jobId}:${s.taskIdx}:${s.leaseEpoch}`;
          if (cancelSet.has(s.jobId)) {
            if (s.cancellingTaskKey !== tk) {
              s.cancellingTaskKey = tk;
              s.worker.postMessage({ type: "cancel", taskKey: tk });
            }
          } else if (revokedSet.has(tk)) {
            if (s.cancellingTaskKey !== tk) {
              s.cancellingTaskKey = tk;
              s.worker.postMessage({ type: "cancel", taskKey: tk });
              addLog(`槽 #${s.id + 1} 的 batch #${s.taskIdx} 租约已被回收，已中止无效计算并准备拉取新任务`, "warn");
            }
          }
        }
      }
    } catch (err) {
      if (mySession !== sessionSeq) return;
      addLog(`心跳失败: ${err.message}`, "warn");
      if (err.status === 401 || err.status === 403) {
        addLog("邀请 Key 无效或已被撤销，已自动停止", "err");
        await stopContributing();
      }
    } finally {
      if (mySession === sessionSeq) {
        if (hbAbortCtrl === reqCtrl) hbAbortCtrl = null;
        hbInFlight = false;
      }
    }
  }

  async function flushPendingSubmits() {
    const curOrigin = getCurrentServerOrigin();
    const pendingNow = getPendingEntriesForCurrentOrigin();
    if (flushInFlight || pendingNow.length === 0) return;
    flushInFlight = true;
    try {
      const now = Date.now();
      for (const entry of pendingNow) {
        if (getCurrentServerOrigin() !== curOrigin) return;
        const key = entry.key;
        if (now < (entry.nextRetryAt || 0)) continue;
        try {
          const resp = await apiRequest("/api/tasks/submit", {
            method: "POST",
            body: {
              worker_id: entry.workerId,
              job_id: entry.jobId,
              results: [entry.result],
            },
            auth: true,
          });
          if (!isValidSubmitAck(resp)) {
            throw new Error("unexpected non-JSON or malformed submit acknowledgement");
          }
          pendingSubmits.delete(key);
          await idbDeletePendingSubmit(key);
          const r = entry.result;
          const slotLabel = entry.slotId != null ? `槽 #${entry.slotId + 1} ` : "";
          if (!r.fault && !r.forfeit && resp.accepted > 0) {
            sessionBatches += 1;
            sessionPairs += Number(r.spsa_pairs || 1);
            sessionNodes += Number(entry.extraNodes || 0);
            addLog(
              `${slotLabel}提交成功: batch #${r.task_idx} (+${r.wins} / =${r.draws} / -${r.losses}, ${r.duration_s}s)`,
              "ok"
            );
          } else if (r.fault || r.forfeit) {
            sessionFaults += 1;
            addLog(`${slotLabel}上报异常已安全隔离重排: ${r.fault || "time_forfeit"}`, "warn");
          } else {
            addLog(
              `${slotLabel}batch #${r.task_idx} 已确认 (dup=${resp.duplicates}, rej=${resp.rejected})`,
              "warn"
            );
          }
          updateSessionStatsUI();
          refreshLeaderboard();
        } catch (err) {
          const kind = classifySubmitError(err.status);
          if (kind === "permanent_reject") {
            sessionFaults += 1;
            pendingSubmits.delete(key);
            await idbDeletePendingSubmit(key);
            addLog(`batch #${entry.result.task_idx} 被服务端永久拒绝 (HTTP ${err.status}): ${err.message}`, "err");
          } else if (kind === "auth_error") {
            addLog(`提交认证失败 (HTTP ${err.status})，待提交记录已保留在本地，请检查 Key 后重启`, "err");
            await stopContributing();
            return;
          } else {
            if (kind === "protocol_conflict") {
              // Coordinator may have temporarily rolled back (trigger 409): re-check capabilities and keep record!
              lastHealthCheckedAt = 0;
            }
            entry.attempts = Number(entry.attempts || 0) + 1;
            const backoffMs = Math.min(30000, 2000 * Math.pow(2, Math.min(4, entry.attempts - 1)));
            entry.nextRetryAt = Date.now() + backoffMs;
            await idbPutPendingSubmit(entry);
            addLog(
              `batch #${entry.result.task_idx} 提交暂时失败 (${kind === "protocol_conflict" ? "HTTP 409 协议/版本冲突" : err.message})，保留本地缓存并在 ${(backoffMs / 1000).toFixed(0)}s 后重试`,
              "warn"
            );
          }
        }
      }
    } finally {
      flushInFlight = false;
      updateSessionStatsUI();
    }
  }

  async function enqueueTaskSubmit(slot, jobId, result, extraNodes) {
    const serverOrigin = normalizeServerOrigin(getServerUrl(), window.location.origin);
    const key = `${serverOrigin}|${jobId}|${result.task_idx}|${result.lease_epoch}`;
    const entry = {
      key,
      serverOrigin,
      jobId,
      workerId,
      slotId: slot ? slot.id : null,
      result,
      extraNodes: Number(extraNodes || 0),
      attempts: 0,
      nextRetryAt: 0,
      createdAt: Date.now(),
    };
    pendingSubmits.set(key, entry);
    await idbPutPendingSubmit(entry);

    if (slot) {
      resetSlotProgress(slot);
      updateSlotCardUI(slot, { redrawBoard: true });
    }
    updateSessionStatsUI();
    await flushPendingSubmits();
    if (running && getPendingEntriesForCurrentOrigin().length === 0) {
      setTimeout(() => claimAndDispatch(), 50);
    }
  }

  async function releaseTasksWithEpochs(jobId, tasks) {
    const items = buildEpochReleaseItems(tasks);
    if (!jobId || items.length === 0) return;
    try {
      await apiRequest("/api/tasks/release", {
        method: "POST",
        body: {
          worker_id: workerId,
          job_id: jobId,
          task_indices: items,
        },
        auth: true,
      });
    } catch {}
  }

  async function claimAndDispatch() {
    if (!running || !wasmBundle || claimInFlight) return;
    const pendingForOrigin = getPendingEntriesForCurrentOrigin();
    if (pendingForOrigin.length > 0) {
      await flushPendingSubmits();
      const remaining = getPendingEntriesForCurrentOrigin().length;
      if (remaining > 0) {
        setStatus(`网络/版本重试中 · 待确认 ${remaining} 批`, "busy");
        return;
      }
    }
    const idleSlots = slots.filter((s) => !s.busy && !s.respawning);
    if (idleSlots.length === 0) return;

    claimInFlight = true;
    try {
      await verifyCoordinatorCapabilities();
      await prefetchWeightsForBrowserJobs(latestLeaderboard);
      const slotCount = slots.length || getTargetSlots();
      const claimPayload = {
        worker_id: workerId,
        max_tasks: idleSlots.length,
        max_threads: slotCount,
        slots: slotCount,
        worker_platform: "Browser/WASM",
        has_nnue: weightCache.size > 0,
        nnue_sha256: weightCache.size > 0 ? Array.from(weightCache.keys())[0] : null,
        nnue_sha256s: Array.from(weightCache.keys()),
        capabilities: BROWSER_CAPABILITIES,
        wasm_commit: wasmBundle.wasmCommit,
      };
      const resp = await apiRequest("/api/tasks/claim", {
        method: "POST",
        body: claimPayload,
        auth: true,
      });
      if (resp.quarantined) {
        addLog("当前节点因连续故障被自动隔离，已停止拉取任务", "err");
        await stopContributing();
        return;
      }
      const job = resp.job;
      const tasks = resp.tasks || [];
      if (!job || tasks.length === 0) {
        setStatus("在线空闲 · 等待允许浏览器的 SPSA 任务", "idle");
        return;
      }

      // Client-side defense-in-depth guard: refuse incompatible jobs or rolled-back tasks missing browser_spsa stamp.
      const jobCheck = validateClaimedSpsaJob(job, wasmBundle.wasmCommit, tasks);
      if (!jobCheck.ok) {
        await releaseTasksWithEpochs(job.job_id, tasks);
        addLog(`拒绝执行不兼容任务 (${jobCheck.reason})，已按 epoch 归还并停止`, "err");
        await stopContributing();
        return;
      }

      const cfg = job.config || {};
      const weights = {};
      try {
        if (cfg.use_nnue !== false) {
          if (cfg.nnue_black_sha256 && cfg.nnue_white_sha256) {
            weights.black = await ensureWeightLoaded(cfg.nnue_black_sha256);
            weights.white = await ensureWeightLoaded(cfg.nnue_white_sha256);
          } else if (cfg.nnue_sha256) {
            weights.single = await ensureWeightLoaded(cfg.nnue_sha256);
          }
        }
      } catch (wErr) {
        await releaseTasksWithEpochs(job.job_id, tasks);
        throw wErr;
      }

      if (!running) {
        await releaseTasksWithEpochs(job.job_id, tasks);
        return;
      }

      const freshIdle = slots.filter((s) => !s.busy && !s.respawning);
      const dispatchCount = Math.min(tasks.length, freshIdle.length);
      if (dispatchCount < tasks.length) {
        await releaseTasksWithEpochs(job.job_id, tasks.slice(dispatchCount));
      }
      if (dispatchCount === 0) return;

      setStatus(`计算中 · ${job.name}`, "run");
      const priorGameNodes = estimateGameNodes(cfg);
      for (let i = 0; i < dispatchCount; i += 1) {
        const slot = freshIdle[i];
        const task = tasks[i];
        const openingsList = Array.isArray(task.spsa_openings) ? task.spsa_openings : [];
        const totalGames = Math.max(2, openingsList.length * 2);
        slot.busy = true;
        slot.jobId = job.job_id;
        slot.taskIdx = task.task_idx;
        slot.leaseEpoch = task.lease_epoch;
        slot.cancellingTaskKey = null;
        slot.label = `${job.name} · batch #${task.task_idx}`;
        slot.totalGames = totalGames;
        slot.priorGameNodes = priorGameNodes;
        slot.batchStartMs = Date.now();
        slot.batchElapsedS = 0;
        slot.gameIndex = 1;
        slot.gameNodes = 0;
        slot.completedGameNodes = 0;
        slot.batchNodes = 0;
        slot.ply = 0;
        slot.depth = null;
        slot.score = null;
        slot.moves = [];
        slot.estBatchTotalS = null;
        slot.etaRemainingS = null;
        updateSlotCardUI(slot, { redrawBoard: true });
        slot.worker.postMessage({
          type: "runTask",
          slotId: slot.id,
          job,
          task,
          weights,
        });
      }
      updateSessionStatsUI();
    } catch (err) {
      addLog(`领取任务失败: ${err.message}`, "warn");
      if (err.status === 401 || err.status === 403 || /browser_spsa/.test(String(err.message || ""))) {
        addLog("认证或调度中心能力检查失败，已自动停止", "err");
        await stopContributing();
      }
    } finally {
      claimInFlight = false;
    }
  }

  async function respawnSlotWorker(slotIndex) {
    if (!running || !wasmBundle) return;
    try {
      const replacement = await createSlotWorker(slotIndex);
      if (!running) {
        try { replacement.worker.terminate(); } catch {}
        return;
      }
      const pos = slots.findIndex((s) => s.id === slotIndex);
      if (pos >= 0) slots[pos] = replacement;
      else slots.push(replacement);
      ensureSlotBoardsUI();
      updateSlotCardUI(replacement, { redrawBoard: true });
      addLog(`槽 #${slotIndex + 1} 已自动重建恢复`, "ok");
      updateSessionStatsUI();
    } catch (err) {
      addLog(`槽 #${slotIndex + 1} 重建失败: ${err.message}`, "err");
    }
  }

  async function createSlotWorker(id) {
    return await new Promise((resolve, reject) => {
      const w = new Worker(`./spsa_worker.js?v=${wasmBundle.wasmCommit.slice(0, 8)}`);
      const slot = {
        id,
        worker: w,
        busy: false,
        respawning: false,
        jobId: null,
        taskIdx: null,
        leaseEpoch: null,
        cancellingTaskKey: null,
        nps: 0,
        label: "初始化中",
        totalGames: 0,
        priorGameNodes: null,
        batchStartMs: 0,
        batchElapsedS: 0,
        gameIndex: 0,
        gameNodes: 0,
        completedGameNodes: 0,
        batchNodes: 0,
        ply: 0,
        depth: null,
        score: null,
        moves: [],
        estBatchTotalS: null,
        etaRemainingS: null,
      };
      let initialized = false;
      w.onmessage = (ev) => {
        const msg = ev.data || {};
        if (msg.type === "ready" && !initialized) {
          initialized = true;
          if (msg.isa) wasmBundle.isa = msg.isa;
          slot.label = "空闲";
          resolve(slot);
          return;
        }
        if (msg.type === "progress") {
          if (msg.nps > 0) slot.nps = msg.nps;
          if (Number.isInteger(msg.totalGames) && msg.totalGames > 0) {
            slot.totalGames = msg.totalGames;
          }
          if (Number.isInteger(msg.gameIndex) && msg.gameIndex > 0) {
            slot.gameIndex = msg.gameIndex;
          }
          if (Number.isFinite(Number(msg.gameNodes)) && Number(msg.gameNodes) >= 0) {
            slot.gameNodes = Number(msg.gameNodes);
          }
          if (Number.isFinite(Number(msg.batchNodes)) && Number(msg.batchNodes) >= 0) {
            slot.batchNodes = Number(msg.batchNodes);
            slot.completedGameNodes = Math.max(0, slot.batchNodes - slot.gameNodes);
          }
          if (Number.isFinite(Number(msg.batchElapsedS)) && Number(msg.batchElapsedS) >= 0) {
            slot.batchElapsedS = Number(msg.batchElapsedS);
          } else if (slot.batchStartMs > 0) {
            slot.batchElapsedS = Math.max(0, (Date.now() - slot.batchStartMs) / 1000);
          }
          slot.ply = safeInt(msg.ply);
          slot.depth = msg.depth ?? null;
          slot.score = msg.score ?? null;
          slot.moves = Array.isArray(msg.moves) ? msg.moves : [];
          updateSlotCardUI(slot, { redrawBoard: true });
          updateSessionStatsUI();
          if (running && shouldSendProgressHeartbeat(Date.now(), lastHbSentAt, HEARTBEAT_INTERVAL_MS, hbInFlight)) {
            sendHeartbeat();
          }
        } else if (msg.type === "taskDone") {
          if (msg.avgNps > 0) slot.nps = msg.avgNps;
          enqueueTaskSubmit(slot, msg.jobId, msg.result, msg.nodes);
        } else if (msg.type === "taskFault") {
          addLog(`槽 #${slot.id + 1} 执行异常: ${msg.error}`, "err");
          enqueueTaskSubmit(
            slot,
            msg.jobId,
            {
              task_idx: msg.taskIdx,
              lease_epoch: msg.leaseEpoch,
              fault: `browser_wasm_error: ${msg.error}`,
            },
            0
          );
        } else if (msg.type === "taskCancelled") {
          const sameTask =
            slot.jobId === msg.jobId &&
            slot.taskIdx === msg.taskIdx &&
            (msg.leaseEpoch == null || slot.leaseEpoch === msg.leaseEpoch);
          if (sameTask) {
            resetSlotProgress(slot);
            updateSlotCardUI(slot, { redrawBoard: true });
            updateSessionStatsUI();
            if (running) setTimeout(() => claimAndDispatch(), 50);
          }
        } else if (msg.type === "error") {
          if (!initialized) {
            reject(new Error(msg.error || "Worker init error"));
          } else {
            addLog(`槽 #${slot.id + 1} 引擎错误: ${msg.error}`, "err");
          }
        }
      };
      w.onerror = (err) => {
        const message = err && err.message ? err.message : "Worker crashed";
        if (!initialized) {
          reject(new Error(message));
          return;
        }
        addLog(`槽 #${slot.id + 1} Worker 崩溃: ${message}，正在上报故障并重建槽位`, "err");
        const crashedJob = slot.jobId;
        const crashedTask = slot.taskIdx;
        const crashedEpoch = slot.leaseEpoch;
        resetSlotProgress(slot);
        slot.respawning = true;
        updateSlotCardUI(slot, { redrawBoard: true });
        try { w.terminate(); } catch {}
        if (crashedJob && Number.isInteger(crashedTask) && Number.isInteger(crashedEpoch)) {
          enqueueTaskSubmit(
            null,
            crashedJob,
            {
              task_idx: crashedTask,
              lease_epoch: crashedEpoch,
              fault: `browser_worker_crash: ${message}`,
            },
            0
          );
        }
        respawnSlotWorker(slot.id);
      };
      w.postMessage({
        type: "init",
        slotId: id,
        variant: wasmBundle.variant,
        scriptText: wasmBundle.scriptText,
        wasmBytes: wasmBundle.wasmBytes,
        wasmSha256: wasmBundle.wasmSha256,
        wasmCommit: wasmBundle.wasmCommit,
      });
    });
  }

  async function requestWakeLock() {
    if (!navigator.wakeLock || typeof navigator.wakeLock.request !== "function") return;
    try {
      wakeLockSentinel = await navigator.wakeLock.request("screen");
    } catch {}
  }

  function releaseWakeLock() {
    if (wakeLockSentinel) {
      try { wakeLockSentinel.release(); } catch {}
      wakeLockSentinel = null;
    }
  }

  function releaseActiveTasksKeepalive() {
    const byJob = new Map();
    for (const s of slots) {
      if (s.busy && s.jobId && Number.isInteger(s.taskIdx) && Number.isInteger(s.leaseEpoch)) {
        if (!byJob.has(s.jobId)) byJob.set(s.jobId, []);
        byJob.get(s.jobId).push([s.taskIdx, s.leaseEpoch]);
      }
    }
    const tok = getToken();
    if (!tok || byJob.size === 0) return;
    for (const [jid, items] of byJob.entries()) {
      try {
        fetch(`${getServerUrl()}/api/tasks/release`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${tok}`,
          },
          body: JSON.stringify({
            worker_id: workerId,
            job_id: jid,
            task_indices: items,
          }),
          keepalive: true,
        });
      } catch {}
    }
  }

  async function startContributing() {
    if (running) return;
    if (!getToken()) {
      const warn = $("missing-key-warn");
      if (warn) warn.classList.remove("hidden");
      addLog("未检测到邀请凭证：请直接打开群里分享的完整邀请链接（带 #key=）", "err");
      return;
    }
    localStorage.setItem("momoku_contrib_name", getNickname());
    saveStoredKeyForServer(getServerUrl(), getToken());

    $("btn-start").disabled = true;
    setStatus("正在校验调度中心与 WASM 引擎…", "busy");
    const mySession = ++sessionSeq;
    hbInFlight = false;
    lastHbSentAt = 0;

    try {
      await verifyCoordinatorCapabilities({ force: true });
      if (mySession !== sessionSeq) return;
      await loadWasmBundle();
      if (mySession !== sessionSeq) return;
      await refreshLeaderboard();
      if (mySession !== sessionSeq) return;

      // Restore any unconfirmed SPSA results saved for THIS Coordinator origin only.
      pendingSubmits.clear();
      const serverOrigin = getCurrentServerOrigin();
      const savedPending = await idbLoadPendingSubmits(serverOrigin);
      if (mySession !== sessionSeq) return;
      for (const item of savedPending) {
        if (item && item.key && item.serverOrigin === serverOrigin && !pendingSubmits.has(item.key)) {
          item.nextRetryAt = 0;
          pendingSubmits.set(item.key, item);
        }
      }
      if (pendingSubmits.size > 0) {
        addLog(`恢复 ${pendingSubmits.size} 条待确认提交记录，将优先补交`, "warn");
      }

      const count = getTargetSlots();
      addLog(`正在启动 ${count} 个并行 WASM 核心（每核含 +/- 双引擎）…`);
      for (let i = 0; i < count; i += 1) {
        const slot = await createSlotWorker(i);
        if (mySession !== sessionSeq) {
          try { slot.worker.terminate(); } catch {}
          return;
        }
        slots.push(slot);
      }

      running = true;
      sessionStartMs = Date.now();
      $("btn-start").classList.add("hidden");
      $("btn-stop").classList.remove("hidden");
      $("input-slots").disabled = true;
      ensureSlotBoardsUI();
      updateSessionStatsUI();

      await requestWakeLock();
      if (!running || mySession !== sessionSeq) return;
      addLog(`已启动 ${slots.length} 核心 (${wasmBundle.isa})，开始拉取 SPSA 任务`, "ok");
      await sendHeartbeat({ force: true });
      if (!running || mySession !== sessionSeq) return;
      await flushPendingSubmits();
      if (!running || mySession !== sessionSeq) return;
      await claimAndDispatch();
      if (!running || mySession !== sessionSeq) return;

      if (hbTicker) { hbTicker.stop(); hbTicker = null; }
      if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
      hbTicker = createHeartbeatTicker(HEARTBEAT_INTERVAL_MS, () => {
        if (!running || mySession !== sessionSeq) return;
        sendHeartbeat();
        if (getPendingEntriesForCurrentOrigin().length > 0) {
          flushPendingSubmits();
        }
        if (slots.some((s) => !s.busy && !s.respawning)) {
          claimAndDispatch();
        }
      });
      pollTimer = setInterval(async () => {
        if (!running || mySession !== sessionSeq) return;
        for (const s of slots) {
          if (s.busy) updateSlotCardUI(s, { redrawBoard: false });
        }
        updateSessionStatsUI();
        await flushPendingSubmits();
        await claimAndDispatch();
      }, 5000);
    } catch (err) {
      if (mySession !== sessionSeq) return;
      addLog(`启动失败: ${err.message}`, "err");
      setStatus("启动失败", "err");
      await stopContributing();
    } finally {
      if (mySession === sessionSeq) {
        $("btn-start").disabled = false;
      }
    }
  }

  async function stopContributing() {
    running = false;
    sessionSeq += 1;
    $("btn-start").disabled = false;
    if (hbAbortCtrl) {
      try { hbAbortCtrl.abort(); } catch {}
      hbAbortCtrl = null;
    }
    hbInFlight = false;
    if (hbTicker) { hbTicker.stop(); hbTicker = null; }
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    lastHbSentAt = 0;
    releaseWakeLock();
    releaseActiveTasksKeepalive();

    while (slots.length > 0) {
      const s = slots.pop();
      try { s.worker.terminate(); } catch {}
    }

    $("btn-start").classList.remove("hidden");
    $("btn-stop").classList.add("hidden");
    $("input-slots").disabled = false;
    ensureSlotBoardsUI();
    setStatus("已停止", "idle");
    updateSessionStatsUI();
    addLog("已停止贡献，在途任务已按 epoch 归还队列");
  }

  function resetSlotProgress(slot) {
    slot.busy = false;
    slot.jobId = null;
    slot.taskIdx = null;
    slot.leaseEpoch = null;
    slot.cancellingTaskKey = null;
    slot.totalGames = 0;
    slot.priorGameNodes = null;
    slot.batchStartMs = 0;
    slot.batchElapsedS = 0;
    slot.gameIndex = 0;
    slot.gameNodes = 0;
    slot.completedGameNodes = 0;
    slot.batchNodes = 0;
    slot.ply = 0;
    slot.depth = null;
    slot.score = null;
    slot.moves = [];
    slot.estBatchTotalS = null;
    slot.etaRemainingS = null;
  }

  function drawMiniBoard(canvas, moves) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const W = canvas.width;
    const pad = 11;
    const step = (W - pad * 2) / 14;

    ctx.fillStyle = "#c99b5b";
    ctx.fillRect(0, 0, W, W);

    ctx.strokeStyle = "#4a3319";
    ctx.lineWidth = 0.85;
    for (let i = 0; i < 15; i += 1) {
      const p = pad + i * step;
      ctx.beginPath();
      ctx.moveTo(pad, p);
      ctx.lineTo(W - pad, p);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(p, pad);
      ctx.lineTo(p, W - pad);
      ctx.stroke();
    }
    ctx.fillStyle = "#4a3319";
    for (const [sx, sy] of [[3, 3], [3, 11], [7, 7], [11, 3], [11, 11]]) {
      ctx.beginPath();
      ctx.arc(pad + sx * step, pad + sy * step, 2.0, 0, Math.PI * 2);
      ctx.fill();
    }

    if (!Array.isArray(moves) || moves.length === 0) return;
    const r = step * 0.43;
    for (let i = 0; i < moves.length; i += 1) {
      const parts = String(moves[i]).split(",");
      const x = Number(parts[0]);
      const y = Number(parts[1]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      const cx = pad + x * step;
      const cy = pad + y * step;
      const isBlack = i % 2 === 0;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fillStyle = isBlack ? "#181818" : "#f4f4f4";
      ctx.fill();
      ctx.strokeStyle = isBlack ? "#000" : "#777";
      ctx.lineWidth = 0.8;
      ctx.stroke();
      if (i === moves.length - 1) {
        ctx.beginPath();
        ctx.arc(cx, cy, 2.2, 0, Math.PI * 2);
        ctx.fillStyle = "#ef4444";
        ctx.fill();
      }
    }
  }

  function ensureSlotBoardsUI() {
    const grid = $("boards-grid");
    const emptyEl = $("boards-empty");
    const sumEl = $("boards-summary");
    if (!grid) return;

    if (!running || slots.length === 0) {
      grid.innerHTML = "";
      if (emptyEl) emptyEl.classList.remove("hidden");
      if (sumEl) sumEl.textContent = "等待启动";
      return;
    }

    if (emptyEl) emptyEl.classList.add("hidden");
    const wantedIds = new Set(slots.map((s) => String(s.id)));
    Array.from(grid.children).forEach((child) => {
      if (!wantedIds.has(child.dataset.slotId)) child.remove();
    });

    for (const slot of slots) {
      let card = grid.querySelector(`.mini-board-card[data-slot-id="${slot.id}"]`);
      if (!card) {
        card = document.createElement("div");
        card.className = "mini-board-card";
        card.dataset.slotId = String(slot.id);
        card.innerHTML = `
          <div class="mini-board-top">
            <strong class="mb-title">核心 #${slot.id + 1}</strong>
            <span class="mb-badge">空闲</span>
          </div>
          <canvas class="mini-board-canvas" width="180" height="180"></canvas>
          <div class="mini-board-meta"><span class="mb-meta">等待分配任务…</span><span class="mb-nps">—</span></div>
          <div class="mini-board-eta"><span class="mb-eta">进度 —</span><span class="mb-pct">0%</span></div>
          <div class="mini-prog"><i class="mb-prog" style="width:0%"></i></div>
        `;
        grid.appendChild(card);
        drawMiniBoard(card.querySelector("canvas"), []);
      }
      slot.cardEl = card;
      slot.canvasEl = card.querySelector("canvas");
      slot.badgeEl = card.querySelector(".mb-badge");
      slot.metaEl = card.querySelector(".mb-meta");
      slot.npsEl = card.querySelector(".mb-nps");
      slot.etaEl = card.querySelector(".mb-eta");
      slot.pctEl = card.querySelector(".mb-pct");
      slot.progEl = card.querySelector(".mb-prog");
    }
  }

  function updateSlotCardUI(slot, { redrawBoard = false } = {}) {
    if (!slot || !slot.cardEl) return;
    slot.cardEl.classList.toggle("busy", Boolean(slot.busy));
    if (redrawBoard && slot.canvasEl) {
      drawMiniBoard(slot.canvasEl, slot.busy ? slot.moves : []);
    }
    if (slot.respawning) {
      if (slot.badgeEl) slot.badgeEl.textContent = "重建中";
      if (slot.metaEl) slot.metaEl.textContent = "异常恢复中…";
      if (slot.npsEl) slot.npsEl.textContent = "—";
      if (slot.etaEl) slot.etaEl.textContent = "请稍候";
      if (slot.pctEl) slot.pctEl.textContent = "0%";
      if (slot.progEl) slot.progEl.style.width = "0%";
      return;
    }
    if (!slot.busy) {
      if (slot.badgeEl) slot.badgeEl.textContent = "空闲";
      if (slot.metaEl) slot.metaEl.textContent = "等待分配下一批…";
      if (slot.npsEl) slot.npsEl.textContent = slot.nps > 0 ? `${(slot.nps / 1000).toFixed(1)}k` : "—";
      if (slot.etaEl) slot.etaEl.textContent = "就绪";
      if (slot.pctEl) slot.pctEl.textContent = "0%";
      if (slot.progEl) slot.progEl.style.width = "0%";
      return;
    }

    const totalGames = Math.max(2, safeInt(slot.totalGames) || 2);
    const gameIdx = Math.max(1, Math.min(totalGames, safeInt(slot.gameIndex) || 1));
    const wallElapsedS =
      slot.batchStartMs > 0 ? Math.max(slot.batchElapsedS || 0, (Date.now() - slot.batchStartMs) / 1000) : slot.batchElapsedS || 0;
    const est = estimateSlotBatchProgress({
      totalGames,
      gameIndex: gameIdx,
      completedGameNodes: slot.completedGameNodes,
      gameNodes: slot.gameNodes,
      batchNodes: slot.batchNodes,
      elapsedS: wallElapsedS,
      nps: slot.nps,
      priorGameNodes: slot.priorGameNodes,
    });
    slot.estBatchTotalS = est.estBatchTotalS;
    slot.etaRemainingS = est.etaRemainingS;

    if (slot.badgeEl) {
      slot.badgeEl.textContent = `#${safeInt(slot.taskIdx)} · ${gameIdx}/${totalGames}盘`;
    }
    if (slot.metaEl) {
      const evalStr = slot.score != null ? (slot.score > 0 ? `+${slot.score}` : String(slot.score)) : "—";
      slot.metaEl.textContent = slot.ply > 0 ? `第${slot.ply}手 · ${evalStr}` : "开局计算中…";
    }
    if (slot.npsEl) {
      const dispNps = slot.nps || est.effNps;
      slot.npsEl.textContent = dispNps > 0 ? `${(dispNps / 1000).toFixed(1)}k` : "—";
    }
    if (slot.etaEl) {
      slot.etaEl.textContent = est.etaRemainingS != null ? `余 ${formatDurationZh(est.etaRemainingS)}` : "估算剩余时间…";
    }
    if (slot.pctEl) slot.pctEl.textContent = `${est.pct}%`;
    if (slot.progEl) slot.progEl.style.width = `${est.pct}%`;
  }

  function updateSlowWarningUI() {
    const box = $("browser-slow-warn");
    const txt = $("browser-slow-warn-text");
    if (!box || !txt) return;
    const { avgPerSlot } = getAggregateNps();
    let maxEstBatchTotalS = null;
    let maxGames = 0;
    for (const s of slots) {
      if (!s.busy) continue;
      if (s.estBatchTotalS != null && (maxEstBatchTotalS === null || s.estBatchTotalS > maxEstBatchTotalS)) {
        maxEstBatchTotalS = s.estBatchTotalS;
      }
      if (s.totalGames > maxGames) maxGames = s.totalGames;
    }
    const evalWarn = evaluateBrowserSlowWarning({
      running,
      targetSlots: getTargetSlots(),
      activeSlots: slots.length,
      avgPerSlotNps: avgPerSlot,
      maxEstBatchTotalS,
      totalGames: maxGames,
    });
    if (!evalWarn.show) {
      box.classList.add("hidden");
      return;
    }
    txt.textContent = evalWarn.text;
    box.className = evalWarn.severity === "warn" ? "notice warn" : "notice";
  }

  function updateSessionStatsUI() {
    const busyCnt = slots.filter((s) => s.busy).length;
    const pendingCnt = getPendingEntriesForCurrentOrigin().length;
    const { totalNps, avgPerSlot } = getAggregateNps();
    const elapsedMin = sessionStartMs > 0 ? Math.max(0.01, (Date.now() - sessionStartMs) / 60000) : 0;
    $("stat-pairs").textContent = String(sessionPairs);
    $("stat-batches").textContent =
      pendingCnt > 0 ? `${sessionBatches} (+${pendingCnt}待传)` : String(sessionBatches);
    $("stat-nps").textContent = totalNps > 0 ? `${(totalNps / 1000).toFixed(1)} kN/s` : "—";
    $("stat-slots").textContent = `${busyCnt} / ${slots.length || getTargetSlots()}`;
    $("stat-nodes").textContent = sessionNodes >= 1e6 ? `${(sessionNodes / 1e6).toFixed(2)}M` : `${(sessionNodes / 1e3).toFixed(0)}k`;
    $("stat-rate").textContent = running && elapsedMin > 0.2 ? `${(sessionPairs / elapsedMin).toFixed(1)} 对/分` : "—";
    const sumEl = $("boards-summary");
    if (sumEl && running) {
      const avgTxt = avgPerSlot > 0 ? ` · 单核均速 ${(avgPerSlot / 1000).toFixed(1)} kN/s` : "";
      sumEl.textContent = `运行中 ${busyCnt}/${slots.length} 核${avgTxt}`;
    }
    updateSlowWarningUI();
  }

  function renderLeaderboard(data) {
    latestLeaderboard = data;
    const jobsBox = $("browser-jobs-list");
    const jobs = Array.isArray(data && data.browser_jobs) ? data.browser_jobs : [];
    const curCommit = wasmBundle ? wasmBundle.wasmCommit : wasmMeta ? String(wasmMeta.commit || "").toLowerCase() : "";

    if (jobs.length === 0) {
      jobsBox.innerHTML = `<div class="empty-hint">当前队列中没有开放浏览器参与的 SPSA 任务（原生任务仅由服务器/PC 节点运行）。</div>`;
    } else {
      jobsBox.innerHTML = jobs
        .map((j) => {
          const pairsDone = safeInt(j.pairs_done);
          const totalPairs = safeInt(j.total_pairs);
          const pct = totalPairs > 0 ? Math.max(0, Math.min(100, (pairsDone / totalPairs) * 100)) : 0;
          const commitShort = esc(String(j.engine_commit || "").slice(0, 7));
          const commitMatch = !curCommit || String(j.engine_commit || "").toLowerCase() === curCommit;
          const commitTag = commitMatch
            ? `<span class="tag tag-ok">${commitShort}</span>`
            : `<span class="tag tag-warn" title="当前页面 WASM 版本与任务提交不一致，需刷新或更新构建">${commitShort} 版本不匹配</span>`;
          const batchPairs = safeInt(j.pairs_per_batch);
          const batchInfo = batchPairs > 0 ? ` · 每批 ${batchPairs} 对 (${batchPairs * 2} 盘)` : "";
          return `<div class="job-item">
            <div class="job-top">
              <strong>${esc(j.name)}</strong>
              <span><span class="tag">${esc(j.rule)}</span> ${commitTag} <span class="tag">${esc(j.status)}</span></span>
            </div>
            <div class="job-sub">${esc(j.budget_label)}${batchInfo} · 进度 ${pairsDone} / ${totalPairs} 对 (${pct.toFixed(1)}%)</div>
            <div class="prog"><i style="width:${pct.toFixed(1)}%"></i></div>
          </div>`;
        })
        .join("");
    }

    $("cluster-summary").textContent = `全网在线 ${safeInt(data && data.online_workers)} 节点（浏览器 ${safeInt(data && data.online_browser_workers)} 人 / ${safeInt(data && data.online_browser_slots)} 槽）· 实时 ${safeFixed(data && data.pairs_per_min, 2)} 对/分`;
    const engBadge = $("native-engine-badge");
    if (engBadge) {
      const engCnt = safeInt(data && data.engine_artifacts_count);
      if (engCnt > 0) {
        engBadge.textContent = `已托管 ${engCnt} 个预编译引擎`;
        engBadge.className = "tag tag-ok";
      } else {
        engBadge.textContent = "暂未托管预编译引擎";
        engBadge.className = "tag tag-warn";
      }
    }

    const tbody = $("lb-tbody");
    const rows = Array.isArray(data && data.leaderboard) ? data.leaderboard : [];
    if (rows.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-hint">暂无算力贡献记录</td></tr>`;
    } else {
      tbody.innerHTML = rows
        .slice(0, 30)
        .map((r, idx) => {
          const typeTag = r.is_browser ? `<span class="tag tag-web">Web</span>` : `<span class="tag">PC</span>`;
          const onlineDot = r.online ? `<span class="dot dot-on"></span>` : `<span class="dot"></span>`;
          const hrs = (Math.max(0, Number(r.compute_seconds) || 0) / 3600).toFixed(2);
          const busySlots = safeInt(r.busy_slots);
          const onlineSlots = safeInt(r.online_slots);
          const rankCls = idx < 3 ? `rank-num rank-${idx + 1}` : "rank-num";
          return `<tr>
            <td><span class="${rankCls}">${idx + 1}</span></td>
            <td>${onlineDot}<strong>${esc(r.name)}</strong> ${typeTag}</td>
            <td>${safeInt(r.pairs_done)}</td>
            <td>${esc(hrs)} h</td>
            <td>${r.online ? `${busySlots}/${onlineSlots} 槽` : "离线"}</td>
          </tr>`;
        })
        .join("");
    }
  }

  async function refreshLeaderboard() {
    try {
      const data = await apiRequest("/api/leaderboard", { method: "GET" });
      renderLeaderboard(data);
    } catch (err) {
      $("cluster-summary").textContent = `连接调度中心失败: ${err.message}`;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initConfigFromHashAndStorage();
    ensureSlotBoardsUI();
    updateSessionStatsUI();
    $("btn-start").onclick = () => startContributing();
    $("btn-stop").onclick = () => stopContributing();
    $("btn-refresh-lb").onclick = () => refreshLeaderboard();

    window.addEventListener("beforeunload", (ev) => {
      if (!running) return;
      ev.preventDefault();
      ev.returnValue = "";
    });
    window.addEventListener("pagehide", () => {
      if (running) releaseActiveTasksKeepalive();
    });
    document.addEventListener("visibilitychange", () => {
      if (running && document.visibilityState === "visible") {
        requestWakeLock();
        sendHeartbeat({ force: true });
      }
    });
    window.addEventListener("online", () => {
      if (running) {
        sendHeartbeat({ force: true });
        flushPendingSubmits();
      }
    });

    fetch("./wasm/meta.json", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((m) => {
        if (m && m.commit) {
          wasmMeta = m;
          $("wasm-info").textContent = `就绪 · ${String(m.commit).slice(0, 7)}`;
        }
      })
      .catch(() => {});

    refreshLeaderboard();
    lbTimer = setInterval(() => refreshLeaderboard(), 15000);
  });
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    sha256HexPureJs,
    sha256Hex,
    normalizeServerOrigin,
    validateCoordinatorHealth,
    validateClaimedSpsaJob,
    buildEpochReleaseItems,
    classifySubmitError,
    isValidSubmitAck,
    extractRevokedTaskKeys,
    shouldSendProgressHeartbeat,
    escapePowerShellSingleQuoted,
    escapePosixSingleQuoted,
    classifyNativeServerTrust,
    buildNativeJoinCommand,
    parseTcSpec,
    estimateGameNodes,
    estimateSlotBatchProgress,
    formatDurationZh,
    evaluateBrowserSlowWarning,
  };
}
