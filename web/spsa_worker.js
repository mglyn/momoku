// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.
//
// Dedicated single-thread WASM Web Worker for Momoku Browser SPSA volunteer compute.
// Hosts two independent MomokuModule instances (plus / minus) and mirrors scripts/momoku_tune.py
// rules, UCI error handling, NNUE verification, nodestime virtual clock, and draw/win adjudication 1:1.

"use strict";

const BOARD_SIZE = 15;
const BOARD_CELLS = BOARD_SIZE * BOARD_SIZE;
const MATE_SCORE_THRESHOLD = 30000;
const FIVE_DIRS = [
  [1, 0],
  [0, 1],
  [1, 1],
  [1, -1],
];

function normalizeRule(rule) {
  const r = String(rule || "freestyle").trim().toLowerCase();
  if (r === "freestyle" || r === "standard" || r === "renju") return r;
  return "freestyle";
}

function parseCoord(token) {
  const parts = String(token || "").split(",");
  if (parts.length !== 2) return null;
  const x = Number(parts[0]);
  const y = Number(parts[1]);
  if (!Number.isInteger(x) || !Number.isInteger(y)) return null;
  if (x < 0 || x >= BOARD_SIZE || y < 0 || y >= BOARD_SIZE) return null;
  return [x, y];
}

function inBounds(x, y) {
  return x >= 0 && x < BOARD_SIZE && y >= 0 && y < BOARD_SIZE;
}

function runBounds(board, x, y, dx, dy, color) {
  let neg = 0;
  let nx = x - dx;
  let ny = y - dy;
  while (inBounds(nx, ny) && board[nx * BOARD_SIZE + ny] === color) {
    neg += 1;
    nx -= dx;
    ny -= dy;
  }
  let pos = 0;
  nx = x + dx;
  ny = y + dy;
  while (inBounds(nx, ny) && board[nx * BOARD_SIZE + ny] === color) {
    pos += 1;
    nx += dx;
    ny += dy;
  }
  return [neg, pos];
}

function formsWin(board, x, y, color, rule) {
  const effRule = normalizeRule(rule);
  const exactFive = effRule === "standard" || (effRule === "renju" && color === 0);
  for (let d = 0; d < FIVE_DIRS.length; d += 1) {
    const [dx, dy] = FIVE_DIRS[d];
    const [neg, pos] = runBounds(board, x, y, dx, dy, color);
    const run = 1 + neg + pos;
    if (exactFive ? run === 5 : run >= 5) return true;
  }
  return false;
}

function isRenjuForbidden(board, x, y) {
  if (!inBounds(x, y) || board[x * BOARD_SIZE + y] !== -1) return false;

  let hasOverline = false;
  for (let d = 0; d < FIVE_DIRS.length; d += 1) {
    const [dx, dy] = FIVE_DIRS[d];
    const [neg, pos] = runBounds(board, x, y, dx, dy, 0);
    const runLen = 1 + neg + pos;
    if (runLen === 5) return false;
    if (runLen >= 6) hasOverline = true;
  }
  if (hasOverline) return true;

  board[x * BOARD_SIZE + y] = 0;
  try {
    let fours = 0;
    const openThreeCandidates = [];

    for (let d = 0; d < FIVE_DIRS.length; d += 1) {
      const [dx, dy] = FIVE_DIRS[d];
      const f5Offsets = [];
      for (const sign of [-1, 1]) {
        for (let step = 1; step <= 4; step += 1) {
          const k = sign * step;
          const px = x + k * dx;
          const py = y + k * dy;
          if (!inBounds(px, py)) break;
          const cell = board[px * BOARD_SIZE + py];
          if (cell === 1) break;
          if (cell === -1) {
            const [neg, pos] = runBounds(board, px, py, dx, dy, 0);
            const lo = k - neg;
            const hi = k + pos;
            if (hi - lo + 1 === 5 && lo <= 0 && 0 <= hi) {
              f5Offsets.push(k);
            }
          }
        }
      }

      if (f5Offsets.length > 0) {
        f5Offsets.sort((a, b) => a - b);
        if (
          f5Offsets.length >= 2 &&
          (f5Offsets.length >= 3 || f5Offsets[f5Offsets.length - 1] - f5Offsets[0] < 5)
        ) {
          return true;
        }
        fours += 1;
        if (fours >= 2) return true;
        continue;
      }

      const f4Points = [];
      for (const sign of [-1, 1]) {
        for (let step = 1; step <= 3; step += 1) {
          const k = sign * step;
          const px = x + k * dx;
          const py = y + k * dy;
          if (!inBounds(px, py)) break;
          const cell = board[px * BOARD_SIZE + py];
          if (cell === 1) break;
          if (cell === -1) {
            board[px * BOARD_SIZE + py] = 0;
            const [neg, pos] = runBounds(board, x, y, dx, dy, 0);
            board[px * BOARD_SIZE + py] = -1;
            const lo = -neg;
            const hi = pos;
            if (hi - lo + 1 === 4 && lo <= k && k <= hi) {
              const lx = x + (lo - 1) * dx;
              const ly = y + (lo - 1) * dy;
              const rx = x + (hi + 1) * dx;
              const ry = y + (hi + 1) * dy;
              const llx = lx - dx;
              const lly = ly - dy;
              const rrx = rx + dx;
              const rry = ry + dy;
              if (
                inBounds(lx, ly) &&
                inBounds(rx, ry) &&
                board[lx * BOARD_SIZE + ly] === -1 &&
                board[rx * BOARD_SIZE + ry] === -1 &&
                (!inBounds(llx, lly) || board[llx * BOARD_SIZE + lly] !== 0) &&
                (!inBounds(rrx, rry) || board[rrx * BOARD_SIZE + rry] !== 0)
              ) {
                f4Points.push([px, py]);
              }
            }
          }
        }
      }
      if (f4Points.length > 0) {
        openThreeCandidates.push([dx, dy, f4Points]);
      }
    }

    if (openThreeCandidates.length < 2) return false;

    const hasPerpF5 = (px, py, lineDx, lineDy) => {
      for (let d = 0; d < FIVE_DIRS.length; d += 1) {
        const [odx, ody] = FIVE_DIRS[d];
        if (odx === lineDx && ody === lineDy) continue;
        const [neg, pos] = runBounds(board, px, py, odx, ody, 0);
        if (1 + neg + pos === 5) return true;
      }
      return false;
    };

    let validThrees = 0;
    for (let i = 0; i < openThreeCandidates.length; i += 1) {
      const [dx, dy, f4Points] = openThreeCandidates[i];
      let ok = false;
      for (let j = 0; j < f4Points.length; j += 1) {
        const [px, py] = f4Points[j];
        if (!hasPerpF5(px, py, dx, dy) && !isRenjuForbidden(board, px, py)) {
          ok = true;
          break;
        }
      }
      if (ok) {
        validThrees += 1;
        if (validThrees >= 2) return true;
      }
    }
    return false;
  } finally {
    board[x * BOARD_SIZE + y] = -1;
  }
}

function hasRenjuBlackLegalMove(board) {
  for (let x = 0; x < BOARD_SIZE; x += 1) {
    for (let y = 0; y < BOARD_SIZE; y += 1) {
      if (board[x * BOARD_SIZE + y] === -1 && !isRenjuForbidden(board, x, y)) {
        return true;
      }
    }
  }
  return false;
}

function drawDecisiveTier(score, bound, graceCp) {
  if (score === null || score === undefined || !Number.isInteger(score)) return 0;
  let confirmed = 0;
  if (bound === null || bound === undefined) {
    confirmed = Math.abs(score);
  } else if (bound === "l" && score > 0) {
    confirmed = score;
  } else if (bound === "u" && score < 0) {
    confirmed = -score;
  }
  if (confirmed >= MATE_SCORE_THRESHOLD) return 2;
  if (graceCp > 0 && confirmed >= graceCp) return 1;
  return 0;
}

function stepDrawAdjudication(totalPlies, score, bound, drawRun, drawAdj, prevDecisive = 0) {
  if (!drawAdj || totalPlies >= BOARD_CELLS) {
    return { drawRun: 0, curDecisive: 0, endReason: null };
  }
  let nextRun = drawRun;
  if (score !== null && score !== undefined && bound === null && Math.abs(score) <= drawAdj.max_cp) {
    nextRun += 1;
  } else {
    nextRun = 0;
  }
  const maxPly = Number(drawAdj.max_ply);
  const graceMaxPly =
    drawAdj.grace_max_ply !== undefined && drawAdj.grace_max_ply !== null
      ? Number(drawAdj.grace_max_ply)
      : maxPly;
  const graceCp = Number(drawAdj.grace_cp || 0);
  const graceEnabled = Object.prototype.hasOwnProperty.call(drawAdj, "grace_max_ply") && graceMaxPly > maxPly;
  const curDecisive = graceEnabled ? drawDecisiveTier(score, bound, graceCp) : 0;
  if (totalPlies >= Number(drawAdj.min_ply) && nextRun >= Number(drawAdj.consec_plies)) {
    return { drawRun: nextRun, curDecisive, endReason: "draw_adjudicated_score" };
  }
  if (totalPlies >= maxPly) {
    if (!graceEnabled) {
      return { drawRun: nextRun, curDecisive, endReason: "draw_adjudicated_ply" };
    }
    const activeTier = Math.max(curDecisive, prevDecisive || 0);
    if (activeTier >= 2) {
      return { drawRun: nextRun, curDecisive, endReason: null };
    }
    if (activeTier >= 1 && totalPlies < graceMaxPly) {
      return { drawRun: nextRun, curDecisive, endReason: null };
    }
    return { drawRun: nextRun, curDecisive, endReason: "draw_adjudicated_ply" };
  }
  return { drawRun: nextRun, curDecisive, endReason: null };
}

function stepWinAdjudication(
  totalPlies,
  moverSide,
  score,
  bound,
  winSide,
  winScoreRun,
  winMateRun,
  winAdj
) {
  if (!winAdj || totalPlies >= BOARD_CELLS) {
    return { winSide: null, winScoreRun: 0, winMateRun: 0, endReason: null };
  }
  let confirmedSide = null;
  let confirmedCp = 0;
  if (score !== null && score !== undefined && Number.isInteger(score)) {
    if (score > 0 && (bound === null || bound === "l")) {
      confirmedSide = moverSide;
      confirmedCp = score;
    } else if (score < 0 && (bound === null || bound === "u")) {
      confirmedSide = moverSide === "black" ? "white" : "black";
      confirmedCp = -score;
    }
  }
  const isMate = confirmedSide !== null && confirmedCp >= MATE_SCORE_THRESHOLD;
  const isScore = confirmedSide !== null && (isMate || confirmedCp >= Number(winAdj.min_cp));
  if (!isScore || confirmedSide === null) {
    return { winSide: null, winScoreRun: 0, winMateRun: 0, endReason: null };
  }
  let nextSide = winSide;
  let nextScoreRun = winScoreRun;
  let nextMateRun = winMateRun;
  if (confirmedSide === winSide) {
    nextScoreRun += 1;
    nextMateRun = isMate ? nextMateRun + 1 : 0;
  } else {
    nextSide = confirmedSide;
    nextScoreRun = 1;
    nextMateRun = isMate ? 1 : 0;
  }
  const mateConsec = Number(winAdj.mate_consec_plies || 0);
  if (mateConsec > 0 && nextMateRun >= mateConsec) {
    return { winSide: nextSide, winScoreRun: nextScoreRun, winMateRun: nextMateRun, endReason: "win_adjudicated_mate" };
  }
  if (totalPlies >= Number(winAdj.min_ply) && nextScoreRun >= Number(winAdj.consec_plies)) {
    return { winSide: nextSide, winScoreRun: nextScoreRun, winMateRun: nextMateRun, endReason: "win_adjudicated_score" };
  }
  return { winSide: nextSide, winScoreRun: nextScoreRun, winMateRun: nextMateRun, endReason: null };
}

function parseSearchInfo(lines) {
  const info = { depth: null, seldepth: null, score: null, bound: null, nodes: null, pv: [] };
  const last = lines.length > 0 ? lines[lines.length - 1].trim().split(/\s+/) : [];
  const bestmove = last.length >= 2 && last[0] === "bestmove" ? last[1] : null;
  for (let li = 0; li < lines.length; li += 1) {
    const ln = lines[li];
    if (!ln.startsWith("info ") || ln.startsWith("info string ")) continue;
    const ws = ln.trim().split(/\s+/);
    const nodesIdx = ws.indexOf("nodes");
    if (nodesIdx >= 0 && nodesIdx + 1 < ws.length) {
      const n = Number(ws[nodesIdx + 1]);
      if (Number.isInteger(n) && n >= 0) info.nodes = n;
    }
    const pvStart = ws.indexOf("pv");
    if (pvStart < 0) continue;
    const pv = ws.slice(pvStart + 1);
    if (pv.length === 0 || (bestmove !== null && pv[0] !== bestmove)) continue;
    info.depth = null;
    info.seldepth = null;
    info.score = null;
    info.bound = null;
    info.pv = pv;
    let i = 1;
    while (i < pvStart) {
      const key = ws[i];
      if ((key === "depth" || key === "seldepth") && i + 1 < pvStart) {
        const v = Number(ws[i + 1]);
        if (Number.isInteger(v)) info[key] = v;
        i += 2;
      } else if (key === "score" && i + 2 < pvStart && (ws[i + 1] === "cp" || ws[i + 1] === "mate")) {
        const raw = Number(ws[i + 2]);
        let val = Number.isInteger(raw) ? raw : null;
        if (ws[i + 1] === "mate" && val !== null) {
          val = (32000 - Math.abs(val)) * (val > 0 ? 1 : -1);
        }
        info.score = val;
        info.bound = null;
        i += 3;
      } else if (key === "lowerbound" || key === "upperbound") {
        info.bound = key[0];
        i += 1;
      } else {
        i += 1;
      }
    }
  }
  return info;
}

function parseTc(tcStr) {
  const raw = String(tcStr ?? "10+0.1");
  const m = /^\s*(\d+(?:\.\d+)?)\s*(?:\+\s*(\d+(?:\.\d+)?))?\s*$/.exec(raw);
  if (!m) throw new Error(`Invalid TC format: ${raw}`);
  const baseMs = Number(m[1]) * 1000.0;
  const incMs = m[2] !== undefined ? Number(m[2]) * 1000.0 : 0.0;
  if (!(baseMs > 0) || !(incMs >= 0)) throw new Error(`Invalid TC values: ${raw}`);
  return { baseMs, incMs };
}

function parseEvalNnueFlag(lines) {
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const ln = lines[i];
    if (!ln.startsWith("info eval ")) continue;
    const m = /\bnnue\s+([01])\b/.exec(ln);
    if (m) return m[1] === "1";
  }
  return null;
}

// ---------------------------------------------------------------------------
// Core SPSA Worker Runtime (usable both in WebWorker and in Node.js unit tests)
// ---------------------------------------------------------------------------

function createSpsaWorkerRuntime({ postMessage, createModule, nowMs = () => performance.now() }) {
  let slotId = 0;
  let wasmVariant = "";
  let wasmSha256 = "";
  let wasmCommit = "";
  let engineIsa = "";
  let engPlus = null;
  let engMinus = null;
  let configuredKey = "";
  let configuredJobId = "";
  let cancelledTaskKey = null;

  function invalidateEngines() {
    engPlus = null;
    engMinus = null;
    configuredKey = "";
    configuredJobId = "";
  }

  function runCmd(eng, line, expectPrefix, { allowInfoString = false } = {}) {
    eng.lines.length = 0;
    eng.mod.ccall("momoku_command", null, ["string"], [line]);
    const out = eng.lines.slice();
    // Mirror scripts/momoku_tune.py:787-790 — any non-diagnostic info string is a protocol/config error.
    if (!allowInfoString) {
      for (let i = 0; i < out.length; i += 1) {
        const ln = out[i];
        if (ln.startsWith("info string ") && !ln.startsWith("info string nnue_isa ")) {
          throw new Error(`engine protocol error on '${line}': ${ln}`);
        }
      }
    }
    if (expectPrefix) {
      let matched = false;
      for (let i = out.length - 1; i >= 0; i -= 1) {
        if (out[i] === expectPrefix || out[i].startsWith(expectPrefix)) {
          matched = true;
          break;
        }
      }
      if (!matched) {
        throw new Error(`Engine command '${line}' did not emit '${expectPrefix}' (got ${out.slice(-3).join(" | ")})`);
      }
    }
    return out;
  }

  async function createEngineInstance() {
    const state = { mod: null, lines: [] };
    const mod = await createModule((line) => {
      state.lines.push(String(line));
    });
    state.mod = mod;
    mod.ccall("momoku_init", null, [], []);
    runCmd(state, "uci", "uciok", { allowInfoString: true });
    runCmd(state, "isready", "readyok");
    return state;
  }

  function verifyEngineNnueMode(eng, expectNnue) {
    runCmd(eng, "position startpos");
    const lines = runCmd(eng, "eval", "info eval ");
    const active = parseEvalNnueFlag(lines);
    if (active === null) {
      throw new Error("Engine 'eval' output missing 'nnue 0|1' indicator");
    }
    if (active !== Boolean(expectNnue)) {
      throw new Error(
        `Engine NNUE mode mismatch after configuration: expected nnue=${expectNnue ? 1 : 0}, got nnue=${active ? 1 : 0}`
      );
    }
  }

  function loadWeightIntoEngine(eng, cfg, weights) {
    const useNnue = cfg.use_nnue !== false;
    if (!useNnue) {
      runCmd(eng, "setoption name NNUEFile value <internal>");
      runCmd(eng, "isready", "readyok");
      verifyEngineNnueMode(eng, false);
      return;
    }
    const isDual = Boolean(cfg.nnue_black_sha256 && cfg.nnue_white_sha256);
    if (isDual) {
      if (!weights || !weights.black || !weights.white) {
        throw new Error("Missing dual Renju NNUE weight buffers");
      }
      try {
        eng.mod.FS.writeFile("/weights_black.bin.lz4", new Uint8Array(weights.black));
        eng.mod.FS.writeFile("/weights_white.bin.lz4", new Uint8Array(weights.white));
        runCmd(eng, "setoption name NNUEBlackFile value /weights_black.bin.lz4");
        runCmd(eng, "setoption name NNUEWhiteFile value /weights_white.bin.lz4");
        runCmd(eng, "isready", "readyok");
      } finally {
        try { eng.mod.FS.unlink("/weights_black.bin.lz4"); } catch {}
        try { eng.mod.FS.unlink("/weights_white.bin.lz4"); } catch {}
      }
      verifyEngineNnueMode(eng, true);
      return;
    }
    if (!weights || !weights.single) {
      throw new Error("Missing single NNUE weight buffer");
    }
    try {
      eng.mod.FS.writeFile("/weights.bin.lz4", new Uint8Array(weights.single));
      runCmd(eng, "setoption name NNUEFile value /weights.bin.lz4");
      runCmd(eng, "isready", "readyok");
    } finally {
      try { eng.mod.FS.unlink("/weights.bin.lz4"); } catch {}
    }
    verifyEngineNnueMode(eng, true);
  }

  function verifyEngineHash(eng, expectedHashMb) {
    let actualHash = null;
    try {
      actualHash = eng.mod.ccall("momoku_hash_mb", "number", [], []);
    } catch {
      actualHash = null;
    }
    if (typeof actualHash === "number" && Number.isFinite(actualHash) && actualHash !== expectedHashMb) {
      throw new Error(
        `Engine Hash allocation mismatch: job requires Hash=${expectedHashMb}MB, WASM allocated ${actualHash}MB`
      );
    }
  }

  async function ensureConfigured(job, weights) {
    const cfg = job.config;
    const rule = normalizeRule(cfg.rule);
    const rawHash = Number(cfg.hash_mb ?? 16);
    if (!Number.isInteger(rawHash) || rawHash < 1) {
      throw new Error(`Invalid SPSA hash_mb: ${cfg.hash_mb}`);
    }
    const hashMb = rawHash;
    const nodestime = Number(cfg.nodestime || 0);
    const mode = String(cfg.mode || "");
    if (!(mode === "nodes" || (mode === "clock" && nodestime > 0))) {
      throw new Error(`Browser SPSA worker refuses non-deterministic mode=${mode} nodestime=${nodestime}`);
    }
    const useNnue = cfg.use_nnue !== false;
    const key = JSON.stringify({
      job_id: job.job_id,
      rule,
      hashMb,
      useNnue,
      nnue: cfg.nnue_sha256 || null,
      nnueB: cfg.nnue_black_sha256 || null,
      nnueW: cfg.nnue_white_sha256 || null,
      mode,
      nodestime,
      baseOpts: cfg.base_opts || {},
    });
    if (configuredKey === key && engPlus && engMinus) return;

    try {
      if (!engPlus || !engMinus || (configuredJobId && configuredJobId !== job.job_id)) {
        engPlus = await createEngineInstance();
        engMinus = await createEngineInstance();
      }

      const baseOpts = cfg.base_opts || {};
      for (const eng of [engPlus, engMinus]) {
        runCmd(eng, `setoption name Rule value ${rule}`);
        runCmd(eng, "setoption name Threads value 1");
        runCmd(eng, `setoption name Hash value ${hashMb}`);
        runCmd(eng, "isready", "readyok");
        verifyEngineHash(eng, hashMb);
        loadWeightIntoEngine(eng, cfg, weights);
        if (mode === "clock" && nodestime > 0) {
          runCmd(eng, `setoption name nodestime value ${nodestime}`);
        }
        for (const [k, v] of Object.entries(baseOpts)) {
          const lk = String(k).trim().toLowerCase();
          if (lk === "threads" || lk === "hash" || lk === "rule" || lk === "nodestime") continue;
          runCmd(eng, `setoption name ${k} value ${v}`);
        }
        runCmd(eng, "isready", "readyok");
      }

      configuredKey = key;
      configuredJobId = job.job_id;
    } catch (err) {
      // Never reuse partially configured engine instances after a configuration failure.
      invalidateEngines();
      throw err;
    }
  }

  function applySideOptions(eng, opts) {
    try {
      for (const [k, v] of Object.entries(opts || {})) {
        runCmd(eng, `setoption name ${k} value ${v}`);
      }
      runCmd(eng, "isready", "readyok");
    } catch (err) {
      invalidateEngines();
      throw err;
    }
  }

  function yieldTick() {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }

  async function playSingleGame({
    openingMoves,
    blackEng,
    whiteEng,
    cfg,
    rule,
    taskKey,
    taskIdx,
    pairIdx,
    gameLabel,
    gameIndex = 1,
    totalGames = 2,
    batchNodesBefore = 0,
    batchStartMs = null,
  }) {
    const mode = String(cfg.mode || "");
    const nodestime = Number(cfg.nodestime || 0);
    const nodesBudget = Number(cfg.nodes || 0);
    if (mode === "nodes") {
      if (!Number.isInteger(nodesBudget) || nodesBudget <= 0) {
        throw new Error(`Invalid nodes budget: ${cfg.nodes}`);
      }
    } else if (mode === "clock") {
      if (!Number.isInteger(nodestime) || nodestime <= 0) {
        throw new Error(`Browser SPSA clock mode requires positive integer nodestime, got ${cfg.nodestime}`);
      }
    } else {
      throw new Error(`Unsupported browser SPSA mode: ${mode}`);
    }

    runCmd(blackEng, "ucinewgame");
    runCmd(whiteEng, "ucinewgame");
    runCmd(blackEng, "isready", "readyok");
    runCmd(whiteEng, "isready", "readyok");

    const board = new Int8Array(BOARD_CELLS);
    board.fill(-1);
    const moves = [];
    for (let i = 0; i < openingMoves.length; i += 1) {
      const pt = parseCoord(openingMoves[i]);
      if (!pt) throw new Error(`Invalid opening move ${openingMoves[i]}`);
      board[pt[0] * BOARD_SIZE + pt[1]] = i % 2;
      moves.push(`${pt[0]},${pt[1]}`);
    }

    const drawAdj = cfg.draw_adjudication || null;
    const winAdj = cfg.win_adjudication || null;
    let baseMs = 0;
    let incMs = 0;
    if (mode === "clock") {
      const parsedTc = parseTc(cfg.tc);
      baseMs = parsedTc.baseMs;
      incMs = parsedTc.incMs;
    }
    const clock = { black: baseMs, white: baseMs };

    let winner = null;
    let winSide = null;
    let winScoreRun = 0;
    let winMateRun = 0;
    let { drawRun, curDecisive: prevDecisive, endReason } = stepDrawAdjudication(
      moves.length,
      null,
      null,
      0,
      drawAdj,
      0
    );
    const searchLog = [];
    let forfeit = null;
    const depths = [];
    const npsSamples = [];
    let totalNodes = 0;

    while (endReason === null && moves.length < BOARD_CELLS) {
      if (cancelledTaskKey === taskKey) {
        return { cancelled: true };
      }
      const side = moves.length % 2 === 0 ? "black" : "white";
      const eng = side === "black" ? blackEng : whiteEng;
      const posCmd = moves.length > 0 ? `position startpos moves ${moves.join(" ")}` : "position startpos";
      runCmd(eng, posCmd);

      const goCmd =
        mode === "clock"
          ? `go btime ${Math.trunc(clock.black)} wtime ${Math.trunc(clock.white)} binc ${Math.trunc(incMs)} winc ${Math.trunc(incMs)}`
          : `go nodes ${nodesBudget}`;

      const t0 = nowMs();
      const lines = runCmd(eng, goCmd, "bestmove ");
      const elapsedMs = Math.max(0.001, nowMs() - t0);
      runCmd(eng, "isready", "readyok");

      const info = parseSearchInfo(lines);
      if (mode === "clock") {
        const clockBefore = clock[side];
        if (info.nodes === null || info.nodes < 0) {
          throw new Error(`${side} omitted valid node count in nodestime mode (ply ${moves.length})`);
        }
        const clockSpentMs = info.nodes / nodestime;
        clock[side] -= clockSpentMs;
        if (clock[side] < 0) {
          forfeit = {
            side,
            ms: Number(clockSpentMs.toFixed(4)),
            clock_before: clockBefore,
            nodes: info.nodes,
            nodestime,
          };
          break;
        }
        clock[side] += incMs;
      }

      const lastParts = lines[lines.length - 1].trim().split(/\s+/);
      if (lastParts.length < 2 || lastParts[1] === "none") {
        throw new Error(`${side} returned '${lines[lines.length - 1]}' on non-full board (ply ${moves.length})`);
      }
      const pt = parseCoord(lastParts[1]);
      if (!pt || board[pt[0] * BOARD_SIZE + pt[1]] !== -1) {
        throw new Error(`${side} played illegal move ${lastParts[1]} at ply ${moves.length}`);
      }
      if (rule === "renju" && side === "black" && isRenjuForbidden(board, pt[0], pt[1])) {
        throw new Error(`black played Renju forbidden move ${lastParts[1]} at ply ${moves.length}`);
      }
      if (mode === "nodes") {
        if (info.nodes === null || info.nodes > nodesBudget) {
          throw new Error(`${side} node budget violated: ${info.nodes} > ${nodesBudget}`);
        }
      }

      searchLog.push({
        depth: info.depth,
        seldepth: info.seldepth,
        score: info.score,
        bound: info.bound,
        nodes: info.nodes,
        pv: info.pv.slice(0, 6),
      });

      if (info.depth !== null) depths.push(info.depth);
      let moveNps = 0;
      if (info.nodes !== null && info.nodes > 0) {
        totalNodes += info.nodes;
        moveNps = (info.nodes * 1000.0) / elapsedMs;
        npsSamples.push(moveNps);
      }

      const color = side === "black" ? 0 : 1;
      board[pt[0] * BOARD_SIZE + pt[1]] = color;
      moves.push(`${pt[0]},${pt[1]}`);

      postMessage({
        type: "progress",
        slotId,
        taskIdx,
        pairIdx,
        gameLabel,
        gameIndex,
        totalGames,
        gameNodes: totalNodes,
        batchNodes: batchNodesBefore + totalNodes,
        batchElapsedS: batchStartMs != null ? Number(((nowMs() - batchStartMs) / 1000.0).toFixed(1)) : null,
        moves: moves.slice(),
        side,
        ply: moves.length,
        score: info.score,
        depth: info.depth,
        nodes: info.nodes,
        nps: Math.round(moveNps),
      });

      if (formsWin(board, pt[0], pt[1], color, rule)) {
        winner = side;
        endReason = "five";
        break;
      }
      if (rule === "renju" && side === "white" && moves.length < BOARD_CELLS && !hasRenjuBlackLegalMove(board)) {
        winner = "white";
        endReason = "no_legal_moves";
        break;
      }

      const wRes = stepWinAdjudication(
        moves.length,
        side,
        info.score,
        info.bound,
        winSide,
        winScoreRun,
        winMateRun,
        winAdj
      );
      winSide = wRes.winSide;
      winScoreRun = wRes.winScoreRun;
      winMateRun = wRes.winMateRun;
      if (wRes.endReason !== null) {
        winner = winSide;
        endReason = wRes.endReason;
        break;
      }

      const dRes = stepDrawAdjudication(
        moves.length,
        info.score,
        info.bound,
        drawRun,
        drawAdj,
        prevDecisive
      );
      drawRun = dRes.drawRun;
      prevDecisive = dRes.curDecisive;
      endReason = dRes.endReason;

      await yieldTick();
    }

    if (forfeit !== null) {
      winner = forfeit.side === "black" ? "white" : "black";
      endReason = "time_forfeit";
    } else if (endReason === null) {
      endReason = winner ? "five" : "board_full";
    }

    const avgDepth = depths.length > 0 ? depths.reduce((a, b) => a + b, 0) / depths.length : null;
    const avgNps = npsSamples.length > 0 ? npsSamples.reduce((a, b) => a + b, 0) / npsSamples.length : null;

    return {
      cancelled: false,
      game: {
        winner,
        end: endReason,
        moves,
        search: searchLog,
      },
      forfeit,
      avgDepth,
      avgNps,
      totalNodes,
    };
  }

  async function runSpsaTask(msg) {
    const { job, task, weights } = msg;
    const cfg = job.config || {};
    if (job.kind !== "spsa" || cfg.allow_browser !== true) {
      throw new Error(`Browser SPSA worker refuses non-allow_browser job ${job.job_id} (kind=${job.kind})`);
    }
    if (!task || !task.spsa_payload || task.spsa_payload.browser_spsa !== true) {
      throw new Error(`Browser SPSA worker refuses task without spsa_payload.browser_spsa=true (possible rolled-back Coordinator)`);
    }
    if (String(cfg.engine_kind || "git") !== "git" || String(cfg.engine_commit || "").toLowerCase() !== wasmCommit) {
      throw new Error(`Browser SPSA engine_commit mismatch (${cfg.engine_commit} != ${wasmCommit})`);
    }
    const rule = normalizeRule(cfg.rule);
    const taskKey = `${job.job_id}:${task.task_idx}:${task.lease_epoch}`;
    const t0 = nowMs();

    await ensureConfigured(job, weights);
    applySideOptions(engPlus, task.spsa_payload.plus_opts);
    applySideOptions(engMinus, task.spsa_payload.minus_opts);

    const openings = task.spsa_openings || [];
    const totalGames = Math.max(2, openings.length * 2);
    const basePairIdx = Number(task.pair_idx || 0);
    let wins = 0;
    let draws = 0;
    let losses = 0;
    const depthsA = [];
    const depthsB = [];
    const npsA = [];
    const npsB = [];
    let batchNodes = 0;
    let forfeit = null;
    const spsaGames = [];

    for (let i = 0; i < openings.length; i += 1) {
      if (cancelledTaskKey === taskKey) {
        postMessage({ type: "taskCancelled", slotId, jobId: job.job_id, taskIdx: task.task_idx, leaseEpoch: task.lease_epoch });
        return;
      }
      const op = openings[i];
      const opMoves = (op.moves || []).map(String);
      const pairIdx = basePairIdx + i;

      const r1 = await playSingleGame({
        openingMoves: opMoves,
        blackEng: engPlus,
        whiteEng: engMinus,
        cfg,
        rule,
        taskKey,
        taskIdx: task.task_idx,
        pairIdx,
        gameLabel: `Pair #${pairIdx} (+Black vs -White)`,
        gameIndex: i * 2 + 1,
        totalGames,
        batchNodesBefore: batchNodes,
        batchStartMs: t0,
      });
      if (r1.cancelled) {
        postMessage({ type: "taskCancelled", slotId, jobId: job.job_id, taskIdx: task.task_idx, leaseEpoch: task.lease_epoch });
        return;
      }
      batchNodes += r1.totalNodes;
      if (r1.avgDepth !== null) depthsA.push(r1.avgDepth);
      if (r1.avgNps !== null) npsA.push(r1.avgNps);
      if (r1.forfeit) {
        forfeit = r1.forfeit;
        break;
      }

      const r2 = await playSingleGame({
        openingMoves: opMoves,
        blackEng: engMinus,
        whiteEng: engPlus,
        cfg,
        rule,
        taskKey,
        taskIdx: task.task_idx,
        pairIdx,
        gameLabel: `Pair #${pairIdx} (-Black vs +White)`,
        gameIndex: i * 2 + 2,
        totalGames,
        batchNodesBefore: batchNodes,
        batchStartMs: t0,
      });
      if (r2.cancelled) {
        postMessage({ type: "taskCancelled", slotId, jobId: job.job_id, taskIdx: task.task_idx, leaseEpoch: task.lease_epoch });
        return;
      }
      batchNodes += r2.totalNodes;
      if (r2.avgDepth !== null) depthsB.push(r2.avgDepth);
      if (r2.avgNps !== null) npsB.push(r2.avgNps);
      if (r2.forfeit) {
        forfeit = r2.forfeit;
        break;
      }

      for (const [g, plusColor] of [
        [r1.game, "black"],
        [r2.game, "white"],
      ]) {
        if (g.winner === null) draws += 1;
        else if (g.winner === plusColor) wins += 1;
        else losses += 1;
      }

      spsaGames.push({
        opening_id: String(op.id),
        game_plus_black: r1.game,
        game_plus_white: r2.game,
      });
    }

    const durationS = Number(((nowMs() - t0) / 1000.0).toFixed(3));
    const allNps = [...npsA, ...npsB];
    const mean = (arr) => (arr.length > 0 ? arr.reduce((a, b) => a + b, 0) / arr.length : null);
    const meanNps = mean(allNps);

    if (forfeit) {
      postMessage({
        type: "taskDone",
        slotId,
        jobId: job.job_id,
        nodes: batchNodes,
        avgNps: meanNps ? Math.round(meanNps) : 0,
        result: {
          task_idx: task.task_idx,
          lease_epoch: task.lease_epoch,
          pair_idx: basePairIdx,
          matchup_id: 0,
          opening_id: task.opening_id,
          rule,
          spsa_pairs: openings.length,
          wins,
          draws,
          losses,
          forfeit,
          duration_s: durationS,
          worker_platform: "Browser/WASM",
        },
      });
      return;
    }

    const useNnue = cfg.use_nnue !== false;
    const isDual = useNnue && Boolean(cfg.nnue_black_sha256 && cfg.nnue_white_sha256);
    const nodestime = Number(cfg.nodestime || 0);
    const result = {
      task_idx: task.task_idx,
      lease_epoch: task.lease_epoch,
      pair_idx: basePairIdx,
      matchup_id: 0,
      opening_id: task.opening_id,
      rule,
      spsa_pairs: openings.length,
      wins,
      draws,
      losses,
      forfeit: null,
      avg_depth_a: depthsA.length ? Number(mean(depthsA).toFixed(2)) : null,
      avg_depth_b: depthsB.length ? Number(mean(depthsB).toFixed(2)) : null,
      avg_nps_a: npsA.length ? Number(mean(npsA).toFixed(1)) : null,
      avg_nps_b: npsB.length ? Number(mean(npsB).toFixed(1)) : null,
      duration_s: durationS,
      tc_scale: 1.0,
      worker_nps: nodestime > 0 ? null : Math.max(1, Math.round(meanNps || 1)),
      worker_platform: "Browser/WASM",
      base_sha256: wasmSha256,
      cand_sha256: wasmSha256,
      base_source: `git:${wasmCommit}`,
      cand_source: `git:${wasmCommit}`,
      base_nnue_mode: useNnue ? "nnue" : "classical",
      cand_nnue_mode: useNnue ? "nnue" : "classical",
      base_nnue_sha256: useNnue && !isDual ? cfg.nnue_sha256 : null,
      cand_nnue_sha256: useNnue && !isDual ? cfg.nnue_sha256 : null,
      spsa_games: spsaGames,
    };
    if (cfg.win_adjudication != null) {
      result.win_adjudication = cfg.win_adjudication;
    }
    if (nodestime > 0) {
      result.nodestime = nodestime;
    }
    if (isDual) {
      result.base_nnue_black_sha256 = cfg.nnue_black_sha256;
      result.base_nnue_white_sha256 = cfg.nnue_white_sha256;
      result.cand_nnue_black_sha256 = cfg.nnue_black_sha256;
      result.cand_nnue_white_sha256 = cfg.nnue_white_sha256;
    }

    postMessage({
      type: "taskDone",
      slotId,
      jobId: job.job_id,
      nodes: batchNodes,
      avgNps: meanNps ? Math.round(meanNps) : 0,
      result,
    });
  }

  async function initRuntime(msg) {
    slotId = Number(msg.slotId || 0);
    wasmVariant = String(msg.variant || "");
    wasmSha256 = String(msg.wasmSha256 || "").toLowerCase();
    wasmCommit = String(msg.wasmCommit || "").toLowerCase();
    engPlus = await createEngineInstance();
    engMinus = await createEngineInstance();
    engineIsa = engPlus.mod.ccall("momoku_isa", "string", [], []);
    postMessage({
      type: "ready",
      slotId,
      variant: wasmVariant,
      isa: engineIsa,
    });
  }

  function cancelTask(taskKey) {
    cancelledTaskKey = taskKey || "__all__";
  }

  function getStateForTest() {
    return { configuredKey, configuredJobId, hasEngines: Boolean(engPlus && engMinus) };
  }

  return {
    initRuntime,
    ensureConfigured,
    applySideOptions,
    playSingleGame,
    runSpsaTask,
    cancelTask,
    invalidateEngines,
    getStateForTest,
  };
}

// ---------------------------------------------------------------------------
// WebWorker Bootstrap (guarded so Node.js can require() helpers & runtime)
// ---------------------------------------------------------------------------

if (typeof self !== "undefined" && typeof importScripts === "function") {
  let compiledModule = null;
  const runtime = createSpsaWorkerRuntime({
    postMessage: (payload) => self.postMessage(payload),
    createModule: async (onLine) =>
      await self.MomokuModule({
        instantiateWasm(imports, successCallback) {
          WebAssembly.instantiate(compiledModule, imports)
            .then((instance) => successCallback(instance, compiledModule))
            .catch((err) => {
              self.postMessage({ type: "error", error: `WASM instantiate failed: ${err}` });
            });
          return {};
        },
        onLine,
        print() {},
        printErr() {},
      }),
  });

  self.onmessage = async (ev) => {
    const msg = ev.data || {};
    try {
      if (msg.type === "init") {
        if (typeof self.MomokuModule !== "function") {
          const blobUrl = URL.createObjectURL(
            new Blob([msg.scriptText], { type: "application/javascript" })
          );
          try {
            importScripts(blobUrl);
          } finally {
            URL.revokeObjectURL(blobUrl);
          }
        }
        if (typeof self.MomokuModule !== "function") {
          throw new Error("MomokuModule factory missing after loading WASM JS glue");
        }
        compiledModule = await WebAssembly.compile(msg.wasmBytes);
        await runtime.initRuntime(msg);
      } else if (msg.type === "cancel") {
        runtime.cancelTask(msg.taskKey);
      } else if (msg.type === "runTask") {
        runtime.cancelTask(null);
        await runtime.runSpsaTask(msg);
      }
    } catch (err) {
      const detail = err && err.message ? err.message : String(err);
      if (msg.type === "runTask" && msg.job && msg.task) {
        self.postMessage({
          type: "taskFault",
          slotId: Number(msg.slotId || 0),
          jobId: msg.job.job_id,
          taskIdx: msg.task.task_idx,
          leaseEpoch: msg.task.lease_epoch,
          error: detail,
        });
      } else {
        self.postMessage({ type: "error", slotId: Number(msg.slotId || 0), error: detail });
      }
    }
  };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    BOARD_SIZE,
    MATE_SCORE_THRESHOLD,
    normalizeRule,
    parseCoord,
    formsWin,
    isRenjuForbidden,
    hasRenjuBlackLegalMove,
    stepDrawAdjudication,
    stepWinAdjudication,
    parseSearchInfo,
    parseTc,
    parseEvalNnueFlag,
    createSpsaWorkerRuntime,
  };
}
