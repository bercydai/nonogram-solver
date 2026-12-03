// Nonogram solver — entry for make.fun "Build the best nonogram solver".
//
// Reads  /input/<id>/puzzle.txt   (env MAKEFUN_INPUT_DIR overrides /input)
// Writes /output/<id>/solution.txt (env MAKEFUN_OUTPUT_DIR overrides /output)
//
// puzzle.txt: first line "W H", then H row-clue lines (top to bottom), then
// W column-clue lines (left to right). A clue line holds space-separated
// block lengths; an empty line (or "0") means no blocks.
// solution.txt: one line per row, '#' for a filled cell, '.' for an empty
// one, a newline after each line.
//
// Method: exact forward/backward DP line solving (O(n*k) reachability, no
// placement enumeration), worklist propagation to fixpoint, 1-ply cell
// probing at the root, then deterministic MRV depth-first search. The first
// complete grid that satisfies every clue is the answer (any one counts).
//
// Determinism: the search is bounded by counted work, never by the clock.
// A monotonic-clock fuse is kept only as a last-resort guard against the
// 60 s wall; it is sized so the work budget binds long before it can.
//
// Node 22, standard library only, no network, no installs.

import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const DEBUG = !!process.env.NONOGRAM_DEBUG;
function dbg(...args: unknown[]): void {
  if (DEBUG) console.error(...args);
}

// ---------------------------------------------------------------- puzzles

type Puzzle = {
  W: number;
  H: number;
  rows: number[][]; // H clues
  cols: number[][]; // W clues
};

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  let p = 0;
  while (p < lines.length && lines[p].trim() === '') p++;
  if (p >= lines.length) throw new Error('empty puzzle file');
  const head = lines[p++].trim().split(/[\s,]+/).filter((s) => s !== '').map(Number);
  const W = head[0] | 0;
  const H = head[1] | 0;
  if (!(W > 0) || !(H > 0)) throw new Error('bad dimensions');
  const readClue = (): number[] => {
    if (p >= lines.length) return [];
    const raw = lines[p++].trim();
    if (raw === '') return [];
    return raw
      .split(/[\s,]+/)
      .filter((s) => s !== '')
      .map(Number)
      .filter((v) => Number.isFinite(v) && v > 0)
      .map((v) => v | 0);
  };
  const rows: number[][] = [];
  for (let r = 0; r < H; r++) rows.push(readClue());
  const cols: number[][] = [];
  for (let c = 0; c < W; c++) cols.push(readClue());
  return { W, H, rows, cols };
}

// Clues of a finished grid, for verification.
function cluesOfRow(grid: Int8Array, W: number, r: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let c = 0; c < W; c++) {
    if (grid[r * W + c] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function gridSatisfies(puz: Puzzle, grid: Int8Array): boolean {
  const { W, H } = puz;
  for (let r = 0; r < H; r++) {
    const cl = cluesOfRow(grid, W, r);
    const want = puz.rows[r];
    if (cl.length !== want.length) return false;
    for (let i = 0; i < cl.length; i++) if (cl[i] !== want[i]) return false;
  }
  for (let c = 0; c < W; c++) {
    const want = puz.cols[c];
    let idx = 0;
    let run = 0;
    for (let r = 0; r < H; r++) {
      if (grid[r * W + c] === FILLED) run++;
      else if (run > 0) {
        if (idx >= want.length || want[idx] !== run) return false;
        idx++; run = 0;
      }
    }
    if (run > 0) {
      if (idx >= want.length || want[idx] !== run) return false;
      idx++;
    }
    if (idx !== want.length) return false;
  }
  return true;
}

// ------------------------------------------------------- line DP (scratch)

const CAP = 1000000000; // placement-count cap for statistics

const S = {
  canF: new Uint8Array(0),
  canE: new Uint8Array(0),
  preBadF: new Int32Array(0), // preBadF[i+1] = #cells in [0,i] that cannot be FILLED
  preBadE: new Int32Array(0), // preBadE[i+1] = #cells in [0,i] that cannot be EMPTY
  F: new Uint8Array(0), // forward feasibility, (n+1) x (k+1)
  B: new Uint8Array(0), // backward feasibility
  CF: new Float64Array(0), // forward placement counts
  CB: new Float64Array(0), // backward placement counts
  diff: new Float64Array(0),
  forced: new Int8Array(0),
  filledCnt: new Float64Array(0),
  emptyCnt: new Float64Array(0),
  line: new Int8Array(0), // extracted line cells
};

function growScratch(n: number, k: number): void {
  if (S.canF.length < n) {
    const nn = Math.max(n, S.canF.length * 2, 16);
    S.canF = new Uint8Array(nn);
    S.canE = new Uint8Array(nn);
    S.preBadF = new Int32Array(nn + 1);
    S.preBadE = new Int32Array(nn + 1);
    S.diff = new Float64Array(nn + 1);
    S.forced = new Int8Array(nn);
    S.filledCnt = new Float64Array(nn);
    S.emptyCnt = new Float64Array(nn);
    S.line = new Int8Array(nn);
  }
  if (S.F.length < (n + 1) * (k + 1)) {
    const nn = Math.max((n + 1) * (k + 1), S.F.length * 2, 64);
    S.F = new Uint8Array(nn);
    S.B = new Uint8Array(nn);
    S.CF = new Float64Array(nn);
    S.CB = new Float64Array(nn);
  }
}

// Pre-grow every scratch buffer to this puzzle's largest line and clue, so
// no reallocation can happen mid-solve (several routines hold views into
// the scratch arrays across calls).
function primeScratch(puz: Puzzle): void {
  let maxK = 0;
  for (const cl of puz.rows) if (cl.length > maxK) maxK = cl.length;
  for (const cl of puz.cols) if (cl.length > maxK) maxK = cl.length;
  growScratch(Math.max(puz.W, puz.H), maxK);
}

// Fill canF/canE/prefix tables and the boolean forward/backward feasibility
// tables F and B for one line. Returns false when no placement of the clue
// blocks is consistent with the known cells.
function prepareLine(clue: number[], cells: Int8Array, n: number): boolean {
  const k = clue.length;
  growScratch(n, k);
  const { canF, canE, preBadF, preBadE, F, B } = S;
  for (let i = 0; i < n; i++) {
    const v = cells[i];
    canF[i] = v !== EMPTY ? 1 : 0;
    canE[i] = v !== FILLED ? 1 : 0;
    preBadF[i + 1] = preBadF[i] + (v === EMPTY ? 1 : 0);
    preBadE[i + 1] = preBadE[i] + (v === FILLED ? 1 : 0);
  }
  const Wd = k + 1;
  // F[i*Wd + m]: the first i cells can realise the first m blocks.
  F[0] = 1;
  for (let m = 1; m <= k; m++) F[m] = 0;
  for (let i = 1; i <= n; i++) {
    const base = i * Wd;
    const prev = base - Wd;
    for (let m = 0; m <= k; m++) {
      let v = 0;
      if (canE[i - 1] && F[prev + m]) v = 1;
      if (m > 0) {
        const L = clue[m - 1];
        const s = i - L;
        if (s >= 0 && preBadF[i] - preBadF[s] === 0) {
          if (s === 0) {
            if (m === 1) v = 1;
          } else if (canE[s - 1] && F[(s - 1) * Wd + (m - 1)]) v = 1;
        }
      }
      F[base + m] = v;
    }
  }
  if (!F[n * Wd + k]) return false;
  // B[i*Wd + j]: cells i..n-1 can realise blocks j..k-1.
  const nBase = n * Wd;
  B[nBase + k] = 1;
  for (let j = 0; j < k; j++) B[nBase + j] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * Wd;
    const next = base + Wd;
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (canE[i] && B[next + j]) v = 1;
      if (j < k) {
        const L = clue[j];
        const e = i + L;
        if (e <= n && preBadF[e] - preBadF[i] === 0) {
          if (e === n) {
            if (j === k - 1) v = 1;
          } else if (canE[e] && B[(e + 1) * Wd + (j + 1)]) v = 1;
        }
      }
      B[base + j] = v;
    }
  }
  return true;
}

// After prepareLine: per-cell forced values. Returns a view of S.forced
// (0 = still free, FILLED, EMPTY), or null on contradiction. Consume the
// view before the next prepareLine call.
function forcedFromPrepared(clue: number[], n: number): Int8Array | null {
  const k = clue.length;
  const { canF, canE, preBadF, F, B, diff, forced } = S;
  const Wd = k + 1;
  for (let j = 0; j <= n; j++) diff[j] = 0;
  // Mark every cell any feasible block placement can cover (range adds).
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      const e = s + L;
      if (preBadF[e] - preBadF[s] !== 0) continue;
      const before = s === 0 ? j === 0 : !!(canE[s - 1] && F[(s - 1) * Wd + j]);
      if (!before) continue;
      const after = e === n ? j === k - 1 : !!(canE[e] && B[(e + 1) * Wd + (j + 1)]);
      if (!after) continue;
      diff[s] += 1;
      diff[e] -= 1;
    }
  }
  let run = 0;
  for (let t = 0; t < n; t++) {
    run += diff[t];
    let canEmpty = 0;
    if (canE[t]) {
      const fb = t * Wd;
      const bb = (t + 1) * Wd;
      for (let m = 0; m <= k; m++) {
        if (F[fb + m] && B[bb + m]) { canEmpty = 1; break; }
      }
    }
    const canFill = canF[t] && run > 0 ? 1 : 0;
    if (!canFill && !canEmpty) return null;
    forced[t] = canFill && !canEmpty ? FILLED : canEmpty && !canFill ? EMPTY : UNKNOWN;
  }
  return forced;
}

// After prepareLine: capped placement count for the line and, per cell,
// capped counts of placements with the cell filled / empty. Used only for
// branching decisions. Results are views into scratch arrays.
function statsFromPrepared(clue: number[], n: number): { total: number; filledCnt: Float64Array; emptyCnt: Float64Array } {
  const k = clue.length;
  const { canE, preBadF, CF, CB, diff, filledCnt, emptyCnt } = S;
  const Wd = k + 1;
  CF[0] = 1;
  for (let m = 1; m <= k; m++) CF[m] = 0;
  for (let i = 1; i <= n; i++) {
    const base = i * Wd;
    const prev = base - Wd;
    for (let m = 0; m <= k; m++) {
      let v = 0;
      if (canE[i - 1]) v += CF[prev + m];
      if (m > 0) {
        const L = clue[m - 1];
        const s = i - L;
        if (s >= 0 && preBadF[i] - preBadF[s] === 0) {
          if (s === 0) {
            if (m === 1) v += 1;
          } else if (canE[s - 1]) v += CF[(s - 1) * Wd + (m - 1)];
        }
      }
      CF[base + m] = v > CAP ? CAP : v;
    }
  }
  const nBase = n * Wd;
  CB[nBase + k] = 1;
  for (let j = 0; j < k; j++) CB[nBase + j] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * Wd;
    const next = base + Wd;
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (canE[i]) v += CB[next + j];
      if (j < k) {
        const L = clue[j];
        const e = i + L;
        if (e <= n && preBadF[e] - preBadF[i] === 0) {
          if (e === n) {
            if (j === k - 1) v += 1;
          } else if (canE[e]) v += CB[(e + 1) * Wd + (j + 1)];
        }
      }
      CB[base + j] = v > CAP ? CAP : v;
    }
  }
  const total = CF[nBase + k];
  for (let j = 0; j <= n; j++) diff[j] = 0;
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      const e = s + L;
      if (preBadF[e] - preBadF[s] !== 0) continue;
      const pre = s === 0 ? (j === 0 ? 1 : 0) : canE[s - 1] ? CF[(s - 1) * Wd + j] : 0;
      if (pre === 0) continue;
      const suf = e === n ? (j === k - 1 ? 1 : 0) : canE[e] ? CB[(e + 1) * Wd + (j + 1)] : 0;
      if (suf === 0) continue;
      let w = pre * suf;
      if (w > CAP) w = CAP;
      diff[s] += w;
      diff[e] -= w;
    }
  }
  let run = 0;
  for (let t = 0; t < n; t++) {
    run += diff[t];
    filledCnt[t] = run > CAP ? CAP : run;
    let ec = 0;
    if (canE[t]) {
      const fb = t * Wd;
      const bb = (t + 1) * Wd;
      for (let m = 0; m <= k; m++) {
        ec += CF[fb + m] * CB[bb + m];
        if (ec > CAP) { ec = CAP; break; }
      }
    }
    emptyCnt[t] = ec;
  }
  return { total, filledCnt, emptyCnt };
}

// ------------------------------------------------------------- solver core

type Ctx = {
  puz: Puzzle;
  work: number; // counted work units spent on this puzzle
  workCap: number; // deterministic per-puzzle budget
  deadline: number; // monotonic-clock fuse (ms); backstop only
  fuseHit: boolean;
  best: Int8Array; // most-decided grid seen (for partial output)
  bestKnown: number;
  nodes: number; // search nodes visited (diagnostics)
  probes: number;
  nodeLimit: number; // absolute node count at which a search attempt restarts
  belief: Float64Array | null; // BP filled-probabilities, when available
  lineCache: Map<string, Int8Array | null>; // memoised line-solve outcomes
  propCap: number; // max line solves per propagate() call (dfs caps it)
  workLimit: number; // absolute work ceiling for a bounded attempt (RESTART) // probing trials run (diagnostics)
};

const BUDGET = { marker: true }; // thrown to unwind on budget/fuse exhaustion
const RESTART = { marker: 'restart' }; // thrown to unwind a search attempt at its node limit

function spend(ctx: Ctx, units: number): void {
  ctx.work += units;
  if (ctx.work > ctx.workCap) throw BUDGET;
  if (ctx.work > ctx.workLimit) throw RESTART; // bounded attempt ceiling
  if ((ctx.work & 8191) < units) {
    // check the clock fuse only every ~8192 work units
    if (performance.now() > ctx.deadline) {
      ctx.fuseHit = true;
      throw BUDGET;
    }
  }
}

function noteBest(ctx: Ctx, grid: Int8Array): void {
  let known = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) known++;
  if (known > ctx.bestKnown) {
    ctx.bestKnown = known;
    ctx.best.set(grid);
  }
}

function countUnknown(grid: Int8Array): number {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
  return u;
}

// Worklist propagation to fixpoint. seedCells === null seeds every line;
// otherwise only the lines through those cells (the grid must already be at
// a fixpoint apart from them). Returns 0 ok, 1 contradiction. Throws BUDGET.
function propagate(ctx: Ctx, grid: Int8Array, seedCells: number[] | null): number {
  const { W, H, rows, cols } = ctx.puz;
  const rowQ: number[] = [];
  const colQ: number[] = [];
  const inR = new Uint8Array(H);
  const inC = new Uint8Array(W);
  if (seedCells === null) {
    for (let r = 0; r < H; r++) { rowQ.push(r); inR[r] = 1; }
    for (let c = 0; c < W; c++) { colQ.push(c); inC[c] = 1; }
  } else {
    for (const pos of seedCells) {
      const r = (pos / W) | 0;
      const c = pos % W;
      if (!inR[r]) { rowQ.push(r); inR[r] = 1; }
      if (!inC[c]) { colQ.push(c); inC[c] = 1; }
    }
  }
  const line = S.line;
  let solves = 0;
  while (rowQ.length > 0 || colQ.length > 0) {
    // A capped propagation stops early and returns "ok" with fewer
    // deductions: still sound (every deduction made is genuine), just
    // incomplete — the search branches more instead. dfs uses this to
    // keep node costs bounded on dense residues.
    if (solves >= ctx.propCap) return 0;
    solves++;
    let isRow: boolean;
    let idx: number;
    if (rowQ.length > 0) { isRow = true; idx = rowQ.pop() as number; inR[idx] = 0; }
    else { isRow = false; idx = colQ.pop() as number; inC[idx] = 0; }
    const n = isRow ? W : H;
    const clue = isRow ? rows[idx] : cols[idx];
    if (isRow) {
      const base = idx * W;
      for (let j = 0; j < n; j++) line[j] = grid[base + j];
    } else {
      for (let j = 0; j < n; j++) line[j] = grid[j * W + idx];
    }
    spend(ctx, (n + 1) * (clue.length + 1));
    // Memoised line solving: the outcome for a line depends only on its
    // clue and current cell states, and search revisits the same line
    // states across sibling subtrees constantly. A hit replays the
    // recorded deductions (or the contradiction) without the DP. Work
    // is charged at the full rate either way, so the deterministic
    // budget accounting is unchanged; only wall-clock time drops.
    let key: string | null = null;
    const cache = ctx.lineCache;
    if (cache !== null) {
      let s = isRow ? 'r' : 'c';
      s += idx + ':';
      for (let j = 0; j < n; j++) s += line[j] === UNKNOWN ? '0' : line[j] === FILLED ? '1' : '2';
      key = s;
      const hit = cache.get(key);
      if (hit !== undefined) {
        if (hit === null) return 1;
        for (let j = 0; j < n; j++) {
          const f = hit[j];
          if (f === UNKNOWN) continue;
          const pos = isRow ? idx * W + j : j * W + idx;
          if (grid[pos] === UNKNOWN) {
            grid[pos] = f;
            if (isRow) {
              if (!inC[j]) { colQ.push(j); inC[j] = 1; }
            } else if (!inR[j]) { rowQ.push(j); inR[j] = 1; }
          }
        }
        continue;
      }
    }
    let forcedArr: Int8Array | null = null;
    if (prepareLine(clue, line, n)) {
      const f = forcedFromPrepared(clue, n);
      if (f !== null) forcedArr = Int8Array.from(f.subarray(0, n));
    }
    if (key !== null && cache !== null) {
      if (cache.size > 300000) cache.clear();
      cache.set(key, forcedArr);
    }
    if (forcedArr === null) return 1;
    const forced = forcedArr;
    for (let j = 0; j < n; j++) {
      const f = forced[j];
      if (f === UNKNOWN) continue;
      const pos = isRow ? idx * W + j : j * W + idx;
      if (grid[pos] === UNKNOWN) {
        grid[pos] = f;
        if (isRow) {
          if (!inC[j]) { colQ.push(j); inC[j] = 1; }
        } else if (!inR[j]) { rowQ.push(j); inR[j] = 1; }
      }
    }
  }
  return 0;
}

// -------------------------------------------------------------- probing

// Enumerate the placements (block start positions) of a line that are
// consistent with its known cells, up to `cap` of them. Returns the list,
// or null when there are more than cap. Generation order is deterministic:
// starts ascend block by block.
function enumeratePlacements(clue: number[], cells: Int8Array, n: number, cap: number): number[][] | null {
  const k = clue.length;
  const canF = new Uint8Array(n);
  const canE = new Uint8Array(n);
  for (let j = 0; j < n; j++) {
    canF[j] = cells[j] !== EMPTY ? 1 : 0;
    canE[j] = cells[j] !== FILLED ? 1 : 0;
  }
  const suffixMin = new Int32Array(k + 1); // min length of blocks j..k-1 plus separators
  for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j] + 1;
  const out: number[][] = [];
  const starts = new Int32Array(k);
  let over = false;
  const rec = (j: number, pos: number): void => {
    if (over) return;
    if (j === k) {
      for (let t = pos; t < n; t++) if (!canE[t]) return;
      out.push(Array.from(starts));
      if (out.length > cap) over = true;
      return;
    }
    const L = clue[j];
    const last = n - suffixMin[j] + 1;
    for (let s = pos; s <= last; s++) {
      if (j > 0 && !canE[s - 1]) break; // separator before this block stays in every later gap too
      let ok = true;
      for (let t = pos; t < s; t++) if (!canE[t]) { ok = false; break; }
      if (ok) {
        for (let t = s; t < s + L; t++) if (!canF[t]) { ok = false; break; }
      }
      if (!ok) continue;
      const sep = s + L;
      if (sep < n && !canE[sep]) continue; // trailing separator must be empty-able
      starts[j] = s;
      rec(j + 1, s + L + 1);
      if (over) return;
    }
  };
  rec(0, 0);
  return over ? null : out;
}

function applyPlacement(grid: Int8Array, W: number, isRow: boolean, idx: number, clue: number[], starts: number[]): number[] {
  const n = isRow ? W : (grid.length / W) | 0;
  const changed: number[] = [];
  for (let j = 0; j < n; j++) {
    const pos = isRow ? idx * W + j : j * W + idx;
    grid[pos] = EMPTY;
    changed.push(pos);
  }
  for (let b = 0; b < starts.length; b++) {
    for (let t = starts[b]; t < starts[b] + clue[b]; t++) {
      const pos = isRow ? idx * W + t : t * W + idx;
      grid[pos] = FILLED;
    }
  }
  return changed;
}

// Candidate branch/probe cells: unknown cells of the lines with the fewest
// remaining placements, most-constrained line first. A cheap unknown-count
// pass over all lines shortlists the few lines worth a full counting DP.
// Returns up to `cap` cell positions in a fixed deterministic order.
function constrainedCells(ctx: Ctx, grid: Int8Array, cap: number, mask?: Uint8Array): number[] {
  const { W, H, rows, cols } = ctx.puz;
  type LineRef = { isRow: boolean; idx: number; unknowns: number };
  const refs: LineRef[] = [];
  for (let r = 0; r < H; r++) {
    let u = 0;
    const base = r * W;
    for (let j = 0; j < W; j++) if (grid[base + j] === UNKNOWN) u++;
    if (u > 0) refs.push({ isRow: true, idx: r, unknowns: u });
  }
  for (let c = 0; c < W; c++) {
    let u = 0;
    for (let j = 0; j < H; j++) if (grid[j * W + c] === UNKNOWN) u++;
    if (u > 0) refs.push({ isRow: false, idx: c, unknowns: u });
  }
  refs.sort((a, b) => a.unknowns - b.unknowns || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
  const shortlist = refs.slice(0, 10);
  type Cand = { count: number; isRow: boolean; idx: number; cells: number[] };
  const cands: Cand[] = [];
  const line = S.line;
  for (const ref of shortlist) {
    const n = ref.isRow ? W : H;
    const clue = ref.isRow ? rows[ref.idx] : cols[ref.idx];
    if (ref.isRow) {
      const base = ref.idx * W;
      for (let j = 0; j < n; j++) line[j] = grid[base + j];
    } else {
      for (let j = 0; j < n; j++) line[j] = grid[j * W + ref.idx];
    }
    spend(ctx, (n + 1) * (clue.length + 1) * 2);
    if (!prepareLine(clue, line, n)) continue; // inconsistent: propagation will surface it
    const st = statsFromPrepared(clue, n);
    const cells: number[] = [];
    for (let j = 0; j < n; j++) {
      if (line[j] === UNKNOWN) cells.push(ref.isRow ? ref.idx * W + j : j * W + ref.idx);
    }
    cands.push({ count: st.total, isRow: ref.isRow, idx: ref.idx, cells });
  }
  cands.sort((a, b) => a.count - b.count || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
  const out: number[] = [];
  const seen = new Uint8Array(grid.length);
  for (const cand of cands) {
    for (const pos of cand.cells) {
      if (seen[pos]) continue;
      seen[pos] = 1;
      if (mask && !mask[pos]) continue;
      out.push(pos);
      if (out.length >= cap) return out;
    }
  }
  return out;
}

// One probing round over the candidate cells. For each candidate: assume
// FILLED and propagate a copy, assume EMPTY and propagate a copy. A
// contradiction on one side fixes the other value; deductions common to
// both sides hold unconditionally and are applied too. Returns the number
// of cells newly fixed in `grid` (which is left propagated), or -1 when the
// grid is contradictory. Throws BUDGET.
function probeRound(ctx: Ctx, grid: Int8Array, maxProbes: number, mask?: Uint8Array): number {
  const candidates = constrainedCells(ctx, grid, maxProbes * 2, mask);
  let probes = 0;
  for (const pos of candidates) {
    if (probes >= maxProbes) break;
    if (grid[pos] !== UNKNOWN) continue;
    probes++;
    ctx.probes++;
    const gA = Int8Array.from(grid);
    gA[pos] = FILLED;
    const stA = propagate(ctx, gA, [pos]);
    if (stA === 1) {
      grid[pos] = EMPTY;
      if (propagate(ctx, grid, [pos]) === 1) return -1;
      noteBest(ctx, grid);
      return 1;
    }
    const gB = Int8Array.from(grid);
    gB[pos] = EMPTY;
    const stB = propagate(ctx, gB, [pos]);
    if (stB === 1) {
      grid[pos] = FILLED;
      if (propagate(ctx, grid, [pos]) === 1) return -1;
      noteBest(ctx, grid);
      return 1;
    }
    // Both sides survive: intersect their deductions.
    let fixed = 0;
    const changed: number[] = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
        grid[i] = gA[i];
        changed.push(i);
        fixed++;
      }
    }
    if (fixed > 0) {
      if (propagate(ctx, grid, changed) === 1) return -1;
      noteBest(ctx, grid);
      return fixed;
    }
  }
  return 0;
}

// ---------------------------------------------------------------- search

// A branch decision: either fix a whole line to one of its few remaining
// placements, or set one cell of the most constrained line.
type Branch =
  | { kind: 'line'; isRow: boolean; idx: number; clue: number[]; placements: number[][] }
  | { kind: 'cell'; pos: number; first: number };

const LINE_BRANCH_CAP = 40;

// Choose the branch: shortlist lines by fewest unknown cells and by
// smallest clue slack (both cheap), run the counting DP on the shortlist
// only, and take the line with the fewest remaining placements (MRV). If
// that line has at most LINE_BRANCH_CAP placements, branch over them;
// otherwise branch on its most balanced unknown cell (the side with more
// placements first, FILLED on a tie). Fixed order everywhere.
function chooseBranch(ctx: Ctx, grid: Int8Array, mask?: Uint8Array): Branch | null {
  const { W, H, rows, cols } = ctx.puz;
  type LineRef = { isRow: boolean; idx: number; unknowns: number; slack: number };
  const refs: LineRef[] = [];
  const addRef = (isRow: boolean, idx: number): void => {
    const n = isRow ? W : H;
    const clue = isRow ? rows[idx] : cols[idx];
    let u = 0;
    if (isRow) {
      const base = idx * W;
      for (let j = 0; j < W; j++) if (grid[base + j] === UNKNOWN && (!mask || mask[base + j])) u++;
    } else {
      for (let j = 0; j < H; j++) if (grid[j * W + idx] === UNKNOWN && (!mask || mask[j * W + idx])) u++;
    }
    if (u === 0) return;
    let sum = 0;
    for (const b of clue) sum += b;
    const slack = clue.length === 0 ? n : n - (sum + clue.length - 1);
    refs.push({ isRow, idx, unknowns: u, slack });
  };
  for (let r = 0; r < H; r++) addRef(true, r);
  for (let c = 0; c < W; c++) addRef(false, c);
  if (refs.length === 0) return null;
  const byUnknown = [...refs].sort((a, b) => a.unknowns - b.unknowns || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
  const bySlack = [...refs].sort((a, b) => a.slack - b.slack || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
  const seen = new Set<string>();
  const shortlist: LineRef[] = [];
  for (const ref of [...byUnknown.slice(0, 8), ...bySlack.slice(0, 8)]) {
    const key = (ref.isRow ? 'r' : 'c') + ref.idx;
    if (seen.has(key)) continue;
    seen.add(key);
    shortlist.push(ref);
  }
  const line = S.line;
  let best: { ref: LineRef; total: number; balance: number; pos: number; first: number } | null = null;
  for (const ref of shortlist) {
    const n = ref.isRow ? W : H;
    const clue = ref.isRow ? rows[ref.idx] : cols[ref.idx];
    if (ref.isRow) {
      const base = ref.idx * W;
      for (let j = 0; j < n; j++) line[j] = grid[base + j];
    } else {
      for (let j = 0; j < n; j++) line[j] = grid[j * W + ref.idx];
    }
    spend(ctx, (n + 1) * (clue.length + 1) * 2);
    if (!prepareLine(clue, line, n)) continue;
    const st = statsFromPrepared(clue, n);
    if (st.total < 2) continue; // 0: contradiction (propagation catches it); 1: fully forced already
    for (let j = 0; j < n; j++) {
      if (line[j] !== UNKNOWN) continue;
      const pos = ref.isRow ? ref.idx * W + j : j * W + ref.idx;
      if (mask && !mask[pos]) continue;
      const fc = st.filledCnt[j];
      const ec = st.emptyCnt[j];
      const balance = Math.max(fc, ec);
      if (best === null || st.total < best.total || (st.total === best.total && balance < best.balance)) {
        best = {
          ref,
          total: st.total,
          balance,
          pos,
          first: fc >= ec ? FILLED : EMPTY,
        };
      }
    }
  }
  if (best === null) {
    // No shortlisted line yielded stats (all forced or inconsistent):
    // fall back to the first unknown cell of the most open line.
    const ref = byUnknown[0];
    const n = ref.isRow ? W : H;
    for (let j = 0; j < n; j++) {
      const pos = ref.isRow ? ref.idx * W + j : j * W + ref.idx;
      if (grid[pos] === UNKNOWN && (!mask || mask[pos])) return { kind: 'cell', pos, first: FILLED };
    }
    return null;
  }
  // Placement branching pays only when the remaining scope is small:
  // on a large scope each placement child triggers a grid-wide cascade,
  // so the cap stays tight there and widens as the scope shrinks.
  const scopeUnknowns = countUnknownInScope(grid, mask);
  const lineCap = scopeUnknowns <= 700 ? LINE_BRANCH_CAP : 12;
  if (best.total <= lineCap) {
    const ref = best.ref;
    const n = ref.isRow ? W : H;
    const clue = ref.isRow ? rows[ref.idx] : cols[ref.idx];
    const cells = new Int8Array(n);
    if (ref.isRow) {
      const base = ref.idx * W;
      for (let j = 0; j < n; j++) cells[j] = grid[base + j];
    } else {
      for (let j = 0; j < n; j++) cells[j] = grid[j * W + ref.idx];
    }
    const placements = enumeratePlacements(clue, cells, n, lineCap);
    if (placements !== null && placements.length >= 2) {
      if (ctx.belief !== null) {
        // Try the placements BP likes best first: score each placement
        // by the summed log-belief of the line it induces.
        const belief = ctx.belief;
        const scored = placements.map((starts) => {
          const lineArr = new Int8Array(n).fill(EMPTY);
          for (let b = 0; b < clue.length; b++) {
            for (let j = starts[b]; j < starts[b] + clue[b]; j++) lineArr[j] = FILLED;
          }
          let s = 0;
          for (let j = 0; j < n; j++) {
            const pos = ref.isRow ? ref.idx * W + j : j * W + ref.idx;
            const p = Math.min(0.999, Math.max(0.001, belief[pos]));
            s += lineArr[j] === FILLED ? Math.log(p) : Math.log(1 - p);
          }
          return { starts, s };
        });
        scored.sort((a, b) => b.s - a.s);
        return { kind: 'line', isRow: ref.isRow, idx: ref.idx, clue, placements: scored.map((x) => x.starts) };
      }
      return { kind: 'line', isRow: ref.isRow, idx: ref.idx, clue, placements };
    }
  }
  let first = best.first;
  if (ctx.belief !== null) {
    const b = ctx.belief[best.pos];
    if (Math.abs(b - 0.5) >= 0.25) first = b >= 0.5 ? FILLED : EMPTY;
  }
  return { kind: 'cell', pos: best.pos, first };
}

let solution: Int8Array | null = null;

function dfs(ctx: Ctx, grid: Int8Array, depth: number, mask?: Uint8Array): boolean {
  ctx.nodes++;
  if (ctx.nodes >= ctx.nodeLimit) throw RESTART;
  noteBest(ctx, grid);
  if (countUnknownInScope(grid, mask) === 0) {
    solution = grid; // scope fully decided; the caller lifts the cells it owns
    return true;
  }
  if (depth > 4000) return false; // unreachable in practice; keeps the stack bounded
  // Bounded probing at the node when the remaining scope is small enough
  // for it to pay: it collapses subtrees that pure branching would crawl.
  // Each probe costs two full propagations, so the budget stays tiny.
  if (countUnknownInScope(grid, mask) <= 300) {
    for (let round = 0; round < 1; round++) {
      const fixed = probeRound(ctx, grid, 2, mask);
      if (fixed < 0) return false;
      if (fixed === 0) break;
      noteBest(ctx, grid);
      if (countUnknownInScope(grid, mask) === 0) {
        solution = grid;
        return true;
      }
    }
  }
  const branch = chooseBranch(ctx, grid, mask);
  if (branch === null) return false;
  if (branch.kind === 'line') {
    for (const starts of branch.placements) {
      const g2 = Int8Array.from(grid);
      const changed = applyPlacement(g2, ctx.puz.W, branch.isRow, branch.idx, branch.clue, starts);
      const st = propagate(ctx, g2, changed);
      if (st === 1) continue;
      if (dfs(ctx, g2, depth + 1, mask)) return true;
    }
    return false;
  }
  const order = branch.first === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const val of order) {
    const g2 = Int8Array.from(grid);
    g2[branch.pos] = val;
    const st = propagate(ctx, g2, [branch.pos]);
    if (st === 1) continue;
    if (dfs(ctx, g2, depth + 1, mask)) return true;
  }
  return false;
}

function countUnknownInScope(grid: Int8Array, mask?: Uint8Array): number {
  if (!mask) return countUnknown(grid);
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (mask[i] && grid[i] === UNKNOWN) u++;
  return u;
}

// Connected components of the unknown cells, where two unknown cells are
// linked when they share a row or a column. Every line's unknown cells lie
// inside one component, so components are independent sub-puzzles: solving
// one can never affect another's feasibility. Returns the components'
// cell lists, smallest first.
function componentsOf(grid: Int8Array, W: number, H: number): number[][] {
  const parent = new Int32Array(grid.length).fill(-1);
  const find = (x: number): number => {
    let root = x;
    while (parent[root] !== root) root = parent[root];
    while (parent[x] !== root) { const nxt = parent[x]; parent[x] = root; x = nxt; }
    return root;
  };
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) parent[i] = i;
  const unionWith = (anchor: number, x: number): void => {
    const ra = find(anchor);
    const rx = find(x);
    if (ra !== rx) parent[rx] = ra;
  };
  for (let r = 0; r < H; r++) {
    let anchor = -1;
    const base = r * W;
    for (let c = 0; c < W; c++) {
      const pos = base + c;
      if (grid[pos] !== UNKNOWN) continue;
      if (anchor < 0) anchor = pos;
      else unionWith(anchor, pos);
    }
  }
  for (let c = 0; c < W; c++) {
    let anchor = -1;
    for (let r = 0; r < H; r++) {
      const pos = r * W + c;
      if (grid[pos] !== UNKNOWN) continue;
      if (anchor < 0) anchor = pos;
      else unionWith(anchor, pos);
    }
  }
  const byRoot = new Map<number, number[]>();
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const root = find(i);
    let arr = byRoot.get(root);
    if (!arr) { arr = []; byRoot.set(root, arr); }
    arr.push(i);
  }
  const comps = [...byRoot.values()];
  comps.sort((a, b) => a.length - b.length);
  return comps;
}

// ------------------------------------------------- belief propagation
//
// For the sparse regime (where exact line propagation decides almost
// nothing) the solver runs belief propagation over the row/column factors:
// each line factor is a chain whose exact marginals, given per-cell
// weights from the perpendicular factors, come from a weighted
// forward-backward DP in the log domain. Messages are extrinsic log-odds,
// damped and clamped. Decimation then fixes the most certain cells in
// batches (with backtracking), while exact propagation stays the sound
// backbone: every fixed cell is re-checked by the exact DP, and any
// contradiction unwinds the batch that caused it.

const NEG_INF = -Infinity;

const BPS = {
  LA: new Float64Array(0),
  LB: new Float64Array(0),
  logwF: new Float64Array(0),
  logwE: new Float64Array(0),
  logPF: new Float64Array(0),
  zeroF: new Int32Array(0),
  lo: new Float64Array(0), // per-cell input log-odds for the current line
  marg: new Float64Array(0), // per-cell filled probability for the current line
  diffP: new Float64Array(0), // linear-space difference array for marginals
};

function growBPScratch(n: number, k: number): void {
  if (BPS.LA.length < (n + 1) * (k + 1)) {
    const nn = Math.max((n + 1) * (k + 1), BPS.LA.length * 2, 64);
    BPS.LA = new Float64Array(nn);
    BPS.LB = new Float64Array(nn);
  }
  if (BPS.logwF.length < n) {
    const nn = Math.max(n, BPS.logwF.length * 2, 16);
    BPS.logwF = new Float64Array(nn);
    BPS.logwE = new Float64Array(nn);
    BPS.logPF = new Float64Array(nn + 1);
    BPS.zeroF = new Int32Array(nn + 1);
    BPS.lo = new Float64Array(nn);
    BPS.marg = new Float64Array(nn);
    BPS.diffP = new Float64Array(nn + 1);
  }
}

function logsumexp2(a: number, b: number): number {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  const m = a > b ? a : b;
  const d = a > b ? a - b : b - a;
  return m + Math.log1p(Math.exp(-d));
}

// Weighted line DP. cells[] holds hard states (UNKNOWN/FILLED/EMPTY);
// BPS.lo holds the incoming extrinsic log-odds per cell (ignored for hard
// cells). On success BPS.marg holds the factor's filled-probability per
// cell and the return value holds the extrinsic log-odds per cell (what
// this factor tells each cell beyond what it was told). Returns null when
// the line is infeasible under the hard cells.
function lineMarginals(clue: number[], cells: Int8Array, n: number): Float64Array | null {
  const k = clue.length;
  growBPScratch(n, k);
  const { LA, LB, logwF, logwE, logPF, zeroF, lo, marg } = BPS;
  for (let t = 0; t < n; t++) {
    const v = cells[t];
    if (v === FILLED) { logwF[t] = 0; logwE[t] = NEG_INF; }
    else if (v === EMPTY) { logwF[t] = NEG_INF; logwE[t] = 0; }
    else {
      const x = lo[t];
      if (x >= 0) {
        const e = Math.log1p(Math.exp(-x));
        logwF[t] = -e;
        logwE[t] = -x - e;
      } else {
        const e = Math.log1p(Math.exp(x));
        logwF[t] = x - e;
        logwE[t] = -e;
      }
    }
    logPF[t + 1] = logPF[t] + (logwF[t] === NEG_INF ? 0 : logwF[t]);
    zeroF[t + 1] = zeroF[t] + (logwF[t] === NEG_INF ? 1 : 0);
  }
  const spanProd = (s: number, e: number): number =>
    zeroF[e] - zeroF[s] > 0 ? NEG_INF : logPF[e] - logPF[s];
  const Wd = k + 1;
  LA[0] = 0;
  for (let j = 1; j <= k; j++) LA[j] = NEG_INF;
  for (let i = 1; i <= n; i++) {
    const base = i * Wd;
    const prev = base - Wd;
    for (let j = 0; j <= k; j++) {
      let a = NEG_INF;
      if (logwE[i - 1] !== NEG_INF && LA[prev + j] !== NEG_INF) a = LA[prev + j] + logwE[i - 1];
      let b = NEG_INF;
      if (j > 0) {
        const L = clue[j - 1];
        const s = i - L;
        if (s >= 0) {
          const sp = spanProd(s, i);
          if (sp !== NEG_INF) {
            if (s === 0) {
              if (j === 1) b = sp;
            } else if (logwE[s - 1] !== NEG_INF && LA[(s - 1) * Wd + (j - 1)] !== NEG_INF) {
              b = LA[(s - 1) * Wd + (j - 1)] + logwE[s - 1] + sp;
            }
          }
        }
      }
      LA[base + j] = logsumexp2(a, b);
    }
  }
  const logZ = LA[n * Wd + k];
  if (logZ === NEG_INF) return null;
  const nBase = n * Wd;
  LB[nBase + k] = 0;
  for (let j = 0; j < k; j++) LB[nBase + j] = NEG_INF;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * Wd;
    const next = base + Wd;
    for (let j = 0; j <= k; j++) {
      let a = NEG_INF;
      if (logwE[i] !== NEG_INF && LB[next + j] !== NEG_INF) a = LB[next + j] + logwE[i];
      let b = NEG_INF;
      if (j < k) {
        const L = clue[j];
        const e = i + L;
        if (e <= n) {
          const sp = spanProd(i, e);
          if (sp !== NEG_INF) {
            if (e === n) {
              if (j === k - 1) b = sp;
            } else if (logwE[e] !== NEG_INF && LB[(e + 1) * Wd + (j + 1)] !== NEG_INF) {
              b = LB[(e + 1) * Wd + (j + 1)] + logwE[e] + sp;
            }
          }
        }
      }
      LB[base + j] = logsumexp2(a, b);
    }
  }
  // Marginals in linear space: each block placement's posterior weight is
  // computed once (one exp) and range-added over the cells it covers with
  // a difference array; empty weights are a short sum per cell. This is
  // several times cheaper than per-cell log-domain accumulation.
  const diff = BPS.diffP;
  for (let j = 0; j <= n; j++) diff[j] = 0;
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      const e = s + L;
      const sp = spanProd(s, e);
      if (sp === NEG_INF) continue;
      let pre = NEG_INF;
      if (s === 0) pre = j === 0 ? 0 : NEG_INF;
      else if (logwE[s - 1] !== NEG_INF && LA[(s - 1) * Wd + j] !== NEG_INF) pre = LA[(s - 1) * Wd + j] + logwE[s - 1];
      if (pre === NEG_INF) continue;
      let suf = NEG_INF;
      if (e === n) suf = j === k - 1 ? 0 : NEG_INF;
      else if (logwE[e] !== NEG_INF && LB[(e + 1) * Wd + (j + 1)] !== NEG_INF) suf = LB[(e + 1) * Wd + (j + 1)] + logwE[e];
      if (suf === NEG_INF) continue;
      const w = Math.exp(pre + sp + suf - logZ);
      diff[s] += w;
      diff[e] -= w;
    }
  }
  const out = new Float64Array(n); // extrinsic log-odds per cell
  let runW = 0;
  for (let t = 0; t < n; t++) {
    runW += diff[t];
    let p = runW;
    if (p > 1) p = 1;
    else if (p < 0) p = 0;
    marg[t] = p;
    let emptyP = 0;
    if (logwE[t] !== NEG_INF) {
      const fb = t * Wd;
      const bb = (t + 1) * Wd;
      for (let m = 0; m <= k; m++) {
        if (LA[fb + m] === NEG_INF || LB[bb + m] === NEG_INF) continue;
        emptyP += Math.exp(LA[fb + m] + logwE[t] + LB[bb + m] - logZ);
      }
      if (emptyP > 1) emptyP = 1;
    }
    if (cells[t] !== UNKNOWN) {
      out[t] = 0;
    } else if (p === 0 && emptyP === 0) {
      out[t] = 0; // numeric dead zone; leave the message alone
    } else if (p === 0) {
      out[t] = -40;
    } else if (emptyP === 0) {
      out[t] = 40;
    } else {
      out[t] = Math.log(p) - Math.log(emptyP) - lo[t];
    }
  }
  return out;
}

type BPState = {
  msgR: Float64Array; // row factor -> cell, log-odds
  msgC: Float64Array; // column factor -> cell, log-odds
};

// Deterministic PRNG for BP message initialisation (fixed seeds, so both
// grader executions see identical numbers).
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Run BP sweeps (rows then columns per sweep) until the largest message
// change in a sweep drops below 0.002 or maxSweeps is reached. Messages
// persist across calls, so later calls warm-start. When initSeed is given,
// messages start from a deterministic pseudo-random perturbation instead
// of zero — agreement between differently perturbed runs is far more
// trustworthy than one run's confidence. Returns -1 when a line factor
// is infeasible under the grid's hard cells, else 0. Throws BUDGET.
function bpRun(ctx: Ctx, grid: Int8Array, bp: BPState, maxSweeps: number, initSeed?: number): number {
  const { W, H, rows, cols } = ctx.puz;
  const DAMP = 0.5;
  const lineCells = S.line;
  const polHistory: number[] = [];
  if (initSeed !== undefined) {
    const rng = mulberry32(initSeed);
    for (let i = 0; i < grid.length; i++) {
      bp.msgR[i] = (rng() * 2 - 1) * 0.6;
      bp.msgC[i] = (rng() * 2 - 1) * 0.6;
    }
  }
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxChange = 0;
    // rows: input is the column message
    for (let r = 0; r < H; r++) {
      const clue = rows[r];
      const base = r * W;
      for (let c = 0; c < W; c++) {
        lineCells[c] = grid[base + c];
        BPS.lo[c] = bp.msgC[base + c];
      }
      spend(ctx, (W + 1) * (clue.length + 1) * 3);
      const out = lineMarginals(clue, lineCells, W);
      if (out === null) return -1;
      for (let c = 0; c < W; c++) {
        const pos = base + c;
        if (grid[pos] !== UNKNOWN) continue;
        let nv = bp.msgR[pos] + DAMP * (out[c] - bp.msgR[pos]);
        if (nv > 25) nv = 25;
        else if (nv < -25) nv = -25;
        const ch = Math.abs(nv - bp.msgR[pos]);
        if (ch > maxChange) maxChange = ch;
        bp.msgR[pos] = nv;
      }
    }
    // columns: input is the row message
    for (let c = 0; c < W; c++) {
      const clue = cols[c];
      for (let r = 0; r < H; r++) {
        lineCells[r] = grid[r * W + c];
        BPS.lo[r] = bp.msgR[r * W + c];
      }
      spend(ctx, (H + 1) * (clue.length + 1) * 3);
      const out = lineMarginals(clue, lineCells, H);
      if (out === null) return -1;
      for (let r = 0; r < H; r++) {
        const pos = r * W + c;
        if (grid[pos] !== UNKNOWN) continue;
        let nv = bp.msgC[pos] + DAMP * (out[r] - bp.msgC[pos]);
        if (nv > 25) nv = 25;
        else if (nv < -25) nv = -25;
        const ch = Math.abs(nv - bp.msgC[pos]);
        if (ch > maxChange) maxChange = ch;
        bp.msgC[pos] = nv;
      }
    }
    if (maxChange < 0.002) break;
    // Polarisation is what decimation actually needs; once most beliefs
    // are firm, or they stop firming up, further sweeps buy nothing.
    let pol = 0;
    let unk = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      unk++;
      const p = bpProb(bp, i);
      if (p >= 0.9 || p <= 0.1) pol++;
    }
    const frac = unk === 0 ? 1 : pol / unk;
    if (frac >= 0.85) break;
    if (sweep >= 11 && frac - polHistory[polHistory.length - 3] < 0.003) break;
    polHistory.push(frac);
  }
  return 0;
}

function bpProb(bp: BPState, pos: number): number {
  const lo = bp.msgR[pos] + bp.msgC[pos];
  if (lo >= 0) return 1 / (1 + Math.exp(-lo));
  const e = Math.exp(lo);
  return e / (1 + e);
}

// Try to commit a batch of BP-suggested fixings: apply them all to a copy
// and propagate; if that is consistent, keep it. Otherwise split the
// batch and retry each half against the current grid, so a few wrong
// suggestions cannot veto the rest. A singleton that contradicts is
// simply skipped (BP was wrong about it; the exact search will decide
// it later). Returns the number of cells fixed. `ctrl.attempts` bounds
// the total propagation tries.
function applyConsistent(ctx: Ctx, grid: Int8Array, batch: { pos: number; val: number }[], ctrl: { attempts: number }): number {
  if (batch.length === 0 || ctrl.attempts <= 0) return 0;
  ctrl.attempts--;
  const copy = Int8Array.from(grid);
  const seeds: number[] = [];
  for (const b of batch) {
    copy[b.pos] = b.val;
    seeds.push(b.pos);
  }
  const st = propagate(ctx, copy, seeds);
  if (st === 0) {
    grid.set(copy);
    return batch.length;
  }
  if (batch.length === 1) return 0;
  const mid = batch.length >> 1;
  return (
    applyConsistent(ctx, grid, batch.slice(0, mid), ctrl) +
    applyConsistent(ctx, grid, batch.slice(mid), ctrl)
  );
}

// BP-guided solving: run BP, fix the cells it is most certain about
// (highest thresholds first, re-running BP warm between rounds), with
// exact propagation vetting every batch. Returns true when the grid is
// complete (the caller still verifies it). On any sign that a committed
// batch was wrong — a later line turning infeasible — the grid is
// restored to its entry state and false is returned, leaving the exact
// search a clean problem.
function bpSolve(ctx: Ctx, grid: Int8Array): boolean {
  const snap = Int8Array.from(grid);
  const bp: BPState = { msgR: new Float64Array(grid.length), msgC: new Float64Array(grid.length) };
  if (bpRun(ctx, grid, bp, 45) < 0) {
    grid.set(snap);
    return false;
  }
  const thresholds = [0.99, 0.98, 0.97];
  for (const th of thresholds) {
    if (countUnknown(grid) === 0) return true;
    const unkBefore = countUnknown(grid);
    const batch: { pos: number; val: number; cert: number }[] = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const p = bpProb(bp, i);
      const cert = p >= 0.5 ? p : 1 - p;
      if (cert >= th) batch.push({ pos: i, val: p >= 0.5 ? FILLED : EMPTY, cert });
    }
    if (batch.length === 0) continue;
    batch.sort((a, b) => b.cert - a.cert || a.pos - b.pos);
    const ctrl = { attempts: 48 };
    const fixed = applyConsistent(ctx, grid, batch, ctrl);
    noteBest(ctx, grid);
    dbg('BP threshold', th, 'batch', batch.length, 'fixed', fixed, 'unknowns', countUnknown(grid), 'work', ctx.work);
    if (countUnknown(grid) === 0) return true;
    // Diminishing returns: the residue is a job for the exact search.
    if (fixed < Math.max(10, unkBefore * 0.05)) break;
    if (bpRun(ctx, grid, bp, 12) < 0) {
      grid.set(snap);
      return false;
    }
  }
  return countUnknown(grid) === 0;
}

// One attempt of the BP-guided exact search (see the wrapper below).
// Throws RESTART when ctx.nodeLimit is reached.
function bpGuidedAttempt(ctx: Ctx, grid: Int8Array, order: number[], belief: Float64Array): boolean {
  type Dec = { pos: number; flipped: boolean; snap: Int8Array };
  const stack: Dec[] = [];
  let st = propagate(ctx, grid, null);
  if (st === 1) return false;
  noteBest(ctx, grid);
  for (;;) {
    if (countUnknown(grid) === 0) {
      solution = Int8Array.from(grid);
      return true;
    }
    let pos = -1;
    for (const cand of order) {
      if (grid[cand] === UNKNOWN) { pos = cand; break; }
    }
    if (pos < 0) return false;
    ctx.nodes++;
    if (ctx.nodes >= ctx.nodeLimit) throw RESTART;
    stack.push({ pos, flipped: false, snap: Int8Array.from(grid) });
    grid[pos] = belief[pos] >= 0.5 ? FILLED : EMPTY;
    st = propagate(ctx, grid, [pos]);
    if (st !== 1) {
      noteBest(ctx, grid);
      continue;
    }
    // Contradiction: unwind to the newest decision with an untried value.
    let resumed = false;
    while (stack.length > 0) {
      const top = stack.pop() as Dec;
      if (top.flipped) continue;
      top.flipped = true;
      grid.set(top.snap);
      grid[top.pos] = belief[top.pos] >= 0.5 ? EMPTY : FILLED;
      stack.push(top);
      st = propagate(ctx, grid, [top.pos]);
      if (st === 1) continue;
      resumed = true;
      break;
    }
    if (!resumed) return false;
    noteBest(ctx, grid);
  }
}

// BP-guided exact search: a complete backtracking search whose branch
// order is BP's belief ranking (most certain cell first, BP's preferred
// value first). BP's mistakes cost backtracks, not correctness — unlike
// committing its fixings, which a handful of wrong cells would poison.
// The search runs as a series of attempts with geometrically growing
// node budgets; each new attempt shuffles the branch order within
// certainty bands (deterministically, from a fixed seed). Randomised
// restarts are the standard cure for the heavy-tailed thrashing a single
// static ordering exhibits on near-phase-transition instances.
function bpGuidedSearch(ctx: Ctx, grid: Int8Array, order: number[], belief: Float64Array): boolean {
  const entry = Int8Array.from(grid);
  const budgets = [250, 750, 2250, 6750, 20000, 60000];
  for (let attempt = 0; ; attempt++) {
    grid.set(entry);
    let ord = order;
    if (attempt > 0) {
      ord = order.slice();
      const rng = mulberry32(100003 * attempt + 17);
      // Shuffle within bands of near-equal certainty: cells whose
      // |belief - 0.5| differ by less than 0.03 swap freely.
      let i = 0;
      while (i < ord.length) {
        let j = i + 1;
        while (j < ord.length && Math.abs(Math.abs(belief[ord[j]] - 0.5) - Math.abs(belief[ord[i]] - 0.5)) < 0.03) j++;
        for (let a = j - 1; a > i; a--) {
          const b = i + Math.floor(rng() * (a - i + 1));
          const tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp;
        }
        i = j;
      }
    }
    const prevLimit = ctx.nodeLimit;
    ctx.nodeLimit = attempt < budgets.length ? ctx.nodes + budgets[attempt] : Infinity;
    try {
      return bpGuidedAttempt(ctx, grid, ord, belief);
    } catch (e) {
      if (e !== RESTART) throw e;
    } finally {
      ctx.nodeLimit = prevLimit;
    }
  }
}

// dfs with propagation capped per call: on dense residues a full
// fixpoint cascade per node costs ~250 line solves; capping trades a
// few more nodes for far cheaper ones.
function dfsCapped(ctx: Ctx, grid: Int8Array, mask?: Uint8Array): boolean {
  const prev = ctx.propCap;
  ctx.propCap = 40;
  try {
    return dfs(ctx, grid, 0, mask);
  } finally {
    ctx.propCap = prev;
  }
}

// Exact phase: per-component probing + DFS, then a global DFS for
// anything left. Returns true when the grid ends complete.
function exactPhaseOn(ctx: Ctx, grid: Int8Array): boolean {
  const puz = ctx.puz;
  if (countUnknown(grid) !== 0) {
    const comps = componentsOf(grid, puz.W, puz.H);
    dbg('components:', comps.map((c) => c.length).join(','));
    for (const comp of comps) {
      if (countUnknown(grid) === 0) break;
      const mask = new Uint8Array(grid.length);
      for (const pos of comp) mask[pos] = 1;
      if (comp.length <= 400) {
        for (let round = 0; round < 10; round++) {
          const fixed = probeRound(ctx, grid, 24, mask);
          if (fixed <= 0) break;
          if (countUnknownInScope(grid, mask) === 0) break;
        }
      }
      if (countUnknownInScope(grid, mask) === 0) continue;
      solution = null;
      const ok = dfsCapped(ctx, grid, mask);
      if (ok && solution !== null) {
        for (const pos of comp) grid[pos] = solution[pos];
        propagate(ctx, grid, comp);
        noteBest(ctx, grid);
      }
    }
  }
  if (countUnknown(grid) !== 0) {
    solution = null;
    return dfsCapped(ctx, grid);
  }
  return true;
}

// Decimation search: apply BP's most certain cells in batches (each
// batch vetted by exact propagation, which salvages the consistent
// subset), and let the exact search close the residue. Batches are
// decisions on a stack: when the residue proves infeasible, the newest
// batch is revoked and its cells are distrusted — excluded from future
// batches and left to the exact search. This keeps BP's speed (one
// propagation per batch instead of per cell) without its correlated
// errors becoming permanent. Returns true when the grid ends complete.
function decimateSearch(ctx: Ctx, grid: Int8Array, belief: Float64Array): boolean {
  type Batch = { snap: Int8Array; cells: number[] };
  const stack: Batch[] = [];
  const distrusted = new Uint8Array(grid.length);
  const bel = Float64Array.from(belief);
  let bpState: BPState | null = null;
  let refreshes = 0;
  let lowYield = 0;
  let batchCount = 0;
  let attemptFirst = true; // alternate exact attempts with batch rounds
  const BATCH = 48;
  for (;;) {
    if (countUnknown(grid) === 0) return true;
    const unknowns = countUnknown(grid);
    if (unknowns <= 1200 && attemptFirst) {
      // Exact attempt on the residue, bounded in nodes AND work while
      // batches remain revocable: exhaustion proves the batch stack
      // poisoned; hitting a bound means the residue needs fresher
      // beliefs (or more decimation) first.
      const prevLimit = ctx.nodeLimit;
      const prevWorkLimit = ctx.workLimit;
      ctx.nodeLimit = stack.length > 0 ? ctx.nodes + 4000 : Infinity;
      ctx.workLimit = stack.length > 0 ? ctx.work + 8000000 : Infinity;
      let verdict: boolean | null = null;
      try {
        verdict = exactPhaseOn(ctx, grid);
      } catch (e) {
        if (e !== RESTART) throw e;
      } finally {
        ctx.nodeLimit = prevLimit;
        ctx.workLimit = prevWorkLimit;
      }
      if (verdict === true) return true;
      if (verdict === false) {
        if (stack.length === 0) return false;
        const top = stack.pop() as Batch;
        grid.set(top.snap);
        for (const pos of top.cells) distrusted[pos] = 1;
        continue;
      }
      // Bounds hit: refresh beliefs with BP on the current (partially
      // decimated) grid — its messages focus on exactly the contested
      // residue — then decimate a batch before attempting again.
      // Bounded refreshes; after that, one unbounded exact attempt.
      if (refreshes < 10) {
        refreshes++;
        if (bpState === null) bpState = { msgR: new Float64Array(grid.length), msgC: new Float64Array(grid.length) };
        const rc = bpRun(ctx, grid, bpState, 14);
        if (rc < 0) {
          // A line factor is infeasible under the decimated cells:
          // the batch stack is poisoned.
          if (stack.length === 0) return false;
          const top = stack.pop() as Batch;
          grid.set(top.snap);
          for (const pos of top.cells) distrusted[pos] = 1;
          bpState = null;
          continue;
        }
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && !distrusted[i]) bel[i] = bpProb(bpState, i);
        }
        dbg('BP refresh', refreshes, 'unknowns', unknowns, 'work', ctx.work);
        attemptFirst = false;
      } else {
        return exactPhaseOn(ctx, grid);
      }
    }
    // Pick the next batch: the most certain undistrusted unknown cells.
    // The certainty threshold steps down as the sure cells run out —
    // riskier batches are acceptable because they are revocable.
    let batch: { pos: number; val: number; cert: number }[] = [];
    for (const thresh of [0.9, 0.8, 0.7, 0.6]) {
      const cands: { pos: number; val: number; cert: number }[] = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN || distrusted[i]) continue;
        const p = bel[i];
        const cert = p >= 0.5 ? p : 1 - p;
        if (cert >= thresh) cands.push({ pos: i, val: p >= 0.5 ? FILLED : EMPTY, cert });
      }
      if (cands.length >= 8 || thresh === 0.6) {
        cands.sort((a, b) => b.cert - a.cert || a.pos - b.pos);
        batch = cands.slice(0, BATCH);
        break;
      }
    }
    if (batch.length === 0) {
      // Nothing BP is sure about: hand everything to the exact search.
      return exactPhaseOn(ctx, grid);
    }
    stack.push({ snap: Int8Array.from(grid), cells: batch.map((c) => c.pos) });
    const fixed = applyConsistent(ctx, grid, batch, { attempts: 12 });
    noteBest(ctx, grid);
    attemptFirst = true;
    dbg('decimate batch: fixed', fixed, 'unknowns', countUnknown(grid), 'stack', stack.length, 'work', ctx.work);
    if (fixed === 0) {
      // The whole batch was rejected: distrust it and move on.
      const top = stack.pop() as Batch;
      for (const pos of top.cells) distrusted[pos] = 1;
    }
    // Yield guard: when batches stop paying (BP's beliefs are too weak
    // on this instance — most of each batch gets rejected), further
    // batching just burns the budget on vetting. Hand over to the
    // exact search instead.
    if (fixed < batch.length * 0.3) lowYield++;
    else lowYield = 0;
    batchCount++;
    if (lowYield >= 3 || batchCount >= 60) {
      dbg('decimate: yield guard tripped, going exact');
      return exactPhaseOn(ctx, grid);
    }
  }
}

export type SolveResult = {
  solved: boolean;
  grid: Int8Array; // best grid found; complete and valid when solved
  work: number;
  fuseHit: boolean;
  budgetHit: boolean;
  nodes: number;
  probes: number;
};

// Solve one puzzle. opts.workCap bounds counted work (deterministic);
// opts.deadline is a performance.now() timestamp used only as a fuse.
export function solvePuzzle(puz: Puzzle, opts?: { workCap?: number; deadline?: number }): SolveResult {
  primeScratch(puz);
  const grid = new Int8Array(puz.W * puz.H);
  const ctx: Ctx = {
    puz,
    work: 0,
    workCap: opts && opts.workCap !== undefined ? opts.workCap : 320000000,
    deadline: opts && opts.deadline !== undefined ? opts.deadline : Infinity,
    fuseHit: false,
    best: Int8Array.from(grid),
    bestKnown: 0,
    nodes: 0, nodeLimit: Infinity, belief: null, lineCache: new Map(), propCap: Infinity, workLimit: Infinity,
    probes: 0,
  };
  solution = null;
  let solved = false;
  let bpHandled = false; // the BP phase already ran its final fallback
  const exactPhase = (): boolean => exactPhaseOn(ctx, grid);
  try {
    const st = propagate(ctx, grid, null);
    if (st === 0) {
      noteBest(ctx, grid);
      dbg('after propagation: unknowns=', countUnknown(grid), 'work=', ctx.work);
      if (countUnknown(grid) !== 0) {
        // Belief propagation, agreement style: run BP three times from
        // differently perturbed message initialisations. Cells where all
        // runs agree with high confidence are committed (exact
        // propagation still vets the batches); contested cells — where
        // runs pick different phases of an ambiguous region — stay
        // unknown for the exact search, which follows the mean belief
        // as its branch ordering. A single run's confidence is not
        // trusted: measured on a 65x68 instance, one run was certain
        // (p = 1.0000) about a whole cluster of wrong cells.
        const runBeliefs: Float64Array[] = [];
        for (let r = 0; r < 2; r++) {
          const bp: BPState = { msgR: new Float64Array(grid.length), msgC: new Float64Array(grid.length) };
          const rc = r === 0 ? bpRun(ctx, grid, bp, 40) : bpRun(ctx, grid, bp, 40, 7919 * r + 13);
          if (rc < 0) break;
          const bel = new Float64Array(grid.length);
          for (let i = 0; i < grid.length; i++) bel[i] = bpProb(bp, i);
          runBeliefs.push(bel);
        }
        if (runBeliefs.length > 0) {
          // Effective belief per cell: the runs' mean, pulled to 0.5
          // where the runs disagree on the value — contested cells are
          // never decimated and get no value-order preference.
          const mean = new Float64Array(grid.length);
          for (let i = 0; i < grid.length; i++) {
            let sum = 0;
            let val = -1;
            for (const bel of runBeliefs) {
              sum += bel[i];
              const v = bel[i] >= 0.5 ? FILLED : EMPTY;
              if (val === -1) val = v;
              else if (v !== val) val = -2;
            }
            mean[i] = val === -2 ? 0.5 : sum / runBeliefs.length;
          }
          // The solve is decimation-with-backtracking over these
          // beliefs: batches of the most certain cells are applied as
          // revocable decisions (see decimateSearch). Correlated BP
          // errors — all runs picking the same wrong phase of an
          // ambiguous region — are revoked batch by batch when the
          // exact residue search proves them infeasible, and the
          // distrusted cells fall to the exact search.
          const rootSnap = Int8Array.from(grid);
          ctx.belief = mean;
          solved = decimateSearch(ctx, grid, mean);
          bpHandled = true;
          dbg('after decimate search: solved=', solved, 'work=', ctx.work, 'nodes=', ctx.nodes);
          if (!solved) {
            grid.set(rootSnap);
          }
        }
      }
      if (!solved && !bpHandled) {
        solved = countUnknown(grid) === 0 ? true : exactPhase();
      }
    }
  } catch (e) {
    if (e !== BUDGET) throw e;
  }
  // Trust only a grid verified against every clue.
  let finalGrid: Int8Array | null = null;
  if (solution !== null && gridSatisfies(puz, solution)) finalGrid = solution;
  else if (countUnknown(grid) === 0 && gridSatisfies(puz, grid)) finalGrid = grid;
  if (finalGrid !== null) {
    return { solved: true, grid: finalGrid, work: ctx.work, fuseHit: ctx.fuseHit, budgetHit: false, nodes: ctx.nodes, probes: ctx.probes };
  }
  const partial = Int8Array.from(ctx.bestKnown > 0 ? ctx.best : grid);
  for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  return { solved: false, grid: partial, work: ctx.work, fuseHit: ctx.fuseHit, budgetHit: true, nodes: ctx.nodes, probes: ctx.probes };
}

// Propagation only (no probing, no search): the "line solving alone"
// baseline used by the test harness and the generator filter.
export function lineSolveOnly(puz: Puzzle): { complete: boolean; grid: Int8Array } {
  primeScratch(puz);
  const grid = new Int8Array(puz.W * puz.H);
  const ctx: Ctx = {
    puz,
    work: 0,
    workCap: Infinity,
    deadline: Infinity,
    fuseHit: false,
    best: grid,
    bestKnown: 0,
    nodes: 0, nodeLimit: Infinity, belief: null, lineCache: new Map(), propCap: Infinity, workLimit: Infinity,
    probes: 0,
  };
  const st = propagate(ctx, grid, null);
  return { complete: st === 0 && countUnknown(grid) === 0, grid };
}

export { parsePuzzle, gridSatisfies };
export type { Puzzle };

// Test hooks (used by tests/unit.mjs; not on the entry path).
export function lineForcedForTest(clue: number[], cells: Int8Array): Int8Array | null {
  growScratch(cells.length, clue.length);
  if (!prepareLine(clue, cells, cells.length)) return null;
  const f = forcedFromPrepared(clue, cells.length);
  return f === null ? null : Int8Array.from(f.subarray(0, cells.length));
}

export function lineStatsForTest(clue: number[], cells: Int8Array): { total: number; filledCnt: number[]; emptyCnt: number[] } {
  growScratch(cells.length, clue.length);
  prepareLine(clue, cells, cells.length);
  const st = statsFromPrepared(clue, cells.length);
  return {
    total: st.total,
    filledCnt: Array.from(st.filledCnt.subarray(0, cells.length)),
    emptyCnt: Array.from(st.emptyCnt.subarray(0, cells.length)),
  };
}

export function placementsForTest(clue: number[], cells: Int8Array, cap: number): number[][] | null {
  return enumeratePlacements(clue, cells, cells.length, cap);
}

// Weighted-DP test hook: per-cell filled probabilities for one line under
// the given hard cells and incoming extrinsic log-odds, or null when the
// line is infeasible.
export function lineMarginalsForTest(clue: number[], cells: Int8Array, logOdds: number[]): number[] | null {
  growBPScratch(cells.length, clue.length);
  for (let i = 0; i < cells.length; i++) BPS.lo[i] = logOdds[i];
  const out = lineMarginals(clue, cells, cells.length);
  if (out === null) return null;
  return Array.from(BPS.marg.subarray(0, cells.length));
}

// BP diagnostic hook: run sweeps on a fresh BP state and report, per sweep,
// the largest message change and the fraction of unknown cells whose
// belief is at least 0.9 certain.
export function bpDiagForTest(puz: Puzzle, maxSweeps: number): { maxChange: number; polarized: number }[] {
  primeScratch(puz);
  const grid = new Int8Array(puz.W * puz.H);
  const ctx: Ctx = {
    puz, work: 0, workCap: Infinity, deadline: Infinity, fuseHit: false,
    best: grid, bestKnown: 0, nodes: 0, probes: 0, nodeLimit: Infinity, belief: null, lineCache: new Map(), propCap: Infinity, workLimit: Infinity,
  };
  propagate(ctx, grid, null);
  const bp: BPState = { msgR: new Float64Array(grid.length), msgC: new Float64Array(grid.length) };
  const out: { maxChange: number; polarized: number }[] = [];
  // Re-implement the sweep loop here in miniature to observe it: call the
  // real bpRun one sweep at a time (messages persist between calls).
  for (let s = 0; s < maxSweeps; s++) {
    const before = Float64Array.from(bp.msgR);
    if (bpRun(ctx, grid, bp, 1) < 0) { out.push({ maxChange: -1, polarized: 0 }); break; }
    let mc = 0;
    for (let i = 0; i < before.length; i++) mc = Math.max(mc, Math.abs(before[i] - bp.msgR[i]));
    let pol = 0;
    let unk = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      unk++;
      const p = bpProb(bp, i);
      if (Math.abs(p - 0.5) >= 0.4) pol++;
    }
    out.push({ maxChange: mc, polarized: unk === 0 ? 1 : pol / unk });
  }
  return out;
}

// Diagnostic hook: the grid after exact propagation + the agreement-BP
// commit phase of solvePuzzle (before any search), for feasibility checks.
export function agreementGridForTest(puz: Puzzle): Int8Array {
  primeScratch(puz);
  const grid = new Int8Array(puz.W * puz.H);
  const ctx: Ctx = {
    puz, work: 0, workCap: 200000000, deadline: Infinity, fuseHit: false,
    best: grid, bestKnown: 0, nodes: 0, probes: 0, nodeLimit: Infinity, belief: null, lineCache: new Map(), propCap: Infinity, workLimit: Infinity,
  };
  if (propagate(ctx, grid, null) !== 0 || countUnknown(grid) === 0) return grid;
  const runBeliefs: Float64Array[] = [];
  for (let r = 0; r < 3; r++) {
    const bp: BPState = { msgR: new Float64Array(grid.length), msgC: new Float64Array(grid.length) };
    const rc = r === 0 ? bpRun(ctx, grid, bp, 40) : bpRun(ctx, grid, bp, 40, 7919 * r + 13);
    if (rc < 0) break;
    const bel = new Float64Array(grid.length);
    for (let i = 0; i < grid.length; i++) bel[i] = bpProb(bp, i);
    runBeliefs.push(bel);
  }
  const commits: { pos: number; val: number; cert: number }[] = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    let val = -1;
    let minCert = 1;
    for (const bel of runBeliefs) {
      const v = bel[i] >= 0.5 ? FILLED : EMPTY;
      const cert = bel[i] >= 0.5 ? bel[i] : 1 - bel[i];
      if (cert < minCert) minCert = cert;
      if (val === -1) val = v;
      else if (v !== val) { val = -2; break; }
    }
    if (val > 0 && minCert >= 0.97) commits.push({ pos: i, val, cert: minCert });
  }
  commits.sort((a, b) => b.cert - a.cert || a.pos - b.pos);
  if (commits.length > 0) applyConsistent(ctx, grid, commits, { attempts: 64 });
  return grid;
}

// Diagnostic hook: run the BP-guided search on a puzzle and report
// progress (nodes visited, most-decided grid seen) every `every` nodes.
export function bpSearchTraceForTest(puz: Puzzle, workCap: number): { solved: boolean; trace: { nodes: number; bestKnown: number; work: number }[] } {
  primeScratch(puz);
  const grid = new Int8Array(puz.W * puz.H);
  const ctx: Ctx = {
    puz, work: 0, workCap, deadline: Infinity, fuseHit: false,
    best: grid, bestKnown: 0, nodes: 0, probes: 0, nodeLimit: Infinity, belief: null, lineCache: new Map(), propCap: Infinity, workLimit: Infinity,
  };
  const trace: { nodes: number; bestKnown: number; work: number }[] = [];
  let solved = false;
  try {
    if (propagate(ctx, grid, null) !== 0) return { solved: false, trace };
    const bp: BPState = { msgR: new Float64Array(grid.length), msgC: new Float64Array(grid.length) };
    bpRun(ctx, grid, bp, 40);
    const belief = new Float64Array(grid.length);
    for (let i = 0; i < grid.length; i++) belief[i] = bpProb(bp, i);
    const order = Array.from({ length: grid.length }, (_, i) => i);
    order.sort((a, b) => Math.abs(belief[b] - 0.5) - Math.abs(belief[a] - 0.5) || a - b);
    solved = bpGuidedSearch(ctx, grid, order, belief);
  } catch (e) {
    if (e !== BUDGET) throw e;
  }
  trace.push({ nodes: ctx.nodes, bestKnown: ctx.bestKnown, work: ctx.work });
  return { solved, trace };
}

// Diagnostic hook: exact feasibility of a puzzle plus pre-decided cells
// (givens), via propagation + plain DFS only.
export function feasibleWithGivensForTest(puz: Puzzle, givens: Int8Array): boolean {
  primeScratch(puz);
  const grid = Int8Array.from(givens);
  const ctx: Ctx = {
    puz, work: 0, workCap: 200000000, deadline: Infinity, fuseHit: false,
    best: grid, bestKnown: 0, nodes: 0, probes: 0, nodeLimit: Infinity, belief: null, lineCache: new Map(), propCap: Infinity, workLimit: Infinity,
  };
  solution = null;
  if (propagate(ctx, grid, null) !== 0) return false;
  if (countUnknown(grid) === 0) return gridSatisfies(puz, grid);
  return dfs(ctx, grid, 0);
}

// Diagnostic hook: BP beliefs (filled probability per cell) after exact
// propagation + one BP run, so tests can score BP's confidence calibration.
export function bpBeliefsForTest(puz: Puzzle): Float64Array {
  primeScratch(puz);
  const grid = new Int8Array(puz.W * puz.H);
  const ctx: Ctx = {
    puz, work: 0, workCap: Infinity, deadline: Infinity, fuseHit: false,
    best: grid, bestKnown: 0, nodes: 0, probes: 0, nodeLimit: Infinity, belief: null, lineCache: new Map(), propCap: Infinity, workLimit: Infinity,
  };
  propagate(ctx, grid, null);
  const bp: BPState = { msgR: new Float64Array(grid.length), msgC: new Float64Array(grid.length) };
  bpRun(ctx, grid, bp, 45);
  const out = new Float64Array(grid.length);
  for (let i = 0; i < grid.length; i++) out[i] = grid[i] === UNKNOWN ? bpProb(bp, i) : grid[i] === FILLED ? 1 : 0;
  return out;
}

// ------------------------------------------------------------------ main

function renderGrid(puz: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let r = 0; r < puz.H; r++) {
    let s = '';
    const base = r * puz.W;
    for (let c = 0; c < puz.W; c++) s += grid[base + c] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const PLANNED_MS = 54000; // plan against 50 s of the 60 s wall
  // Deterministic set-level work budget: the primary limiter. Counted
  // work is machine-independent, so both grader executions stop at the
  // same point and write identical bytes. The clock fuse below is only
  // a backstop for a much slower machine; sized so the work budget
  // binds first at roughly 12M work units/second or better.
  const TOTAL_WORK = 1100000000;
  const t0 = performance.now();
  let workUsed = 0;

  type Inst = { id: string; dir: string };
  const instances: Inst[] = [];
  try {
    const entries = fs.readdirSync(inputDir, { withFileTypes: true });
    entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    for (const e of entries) {
      if (e.isDirectory() && fs.existsSync(path.join(inputDir, e.name, 'puzzle.txt'))) {
        instances.push({ id: e.name, dir: path.join(inputDir, e.name) });
      }
    }
  } catch {
    // no input directory: nothing to answer
  }
  if (instances.length === 0 && fs.existsSync(path.join(inputDir, 'puzzle.txt'))) {
    instances.push({ id: '', dir: inputDir });
  }
  // Solve smaller puzzles first so the big ones inherit leftover budget.
  const sized = instances.map((inst) => {
    let cells = 0;
    try {
      const pz = parsePuzzle(fs.readFileSync(path.join(inst.dir, 'puzzle.txt'), 'utf8'));
      cells = pz.W * pz.H;
    } catch { /* handled again below */ }
    return { inst, cells };
  });
  sized.sort((a, b) => a.cells - b.cells || (a.inst.id < b.inst.id ? -1 : 1));

  const total = sized.length;
  for (let i = 0; i < total; i++) {
    const { inst } = sized[i];
    try {
      const text = fs.readFileSync(path.join(inst.dir, 'puzzle.txt'), 'utf8');
      const puz = parsePuzzle(text);
      const now = performance.now();
      const remaining = PLANNED_MS - (now - t0);
      const slice = Math.max(250, (remaining * 0.85) / (total - i));
      const deadline = Math.min(now + slice, t0 + PLANNED_MS + 4000);
      const workSlice = Math.max(2000000, ((TOTAL_WORK - workUsed) * 0.85) / (total - i));
      const res = solvePuzzle(puz, { deadline, workCap: workSlice });
      workUsed += res.work;
      const outDir = inst.id === '' ? outputDir : path.join(outputDir, inst.id);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'solution.txt'), renderGrid(puz, res.grid), 'utf8');
      dbg(inst.id, 'solved=' + res.solved, 'work=' + res.work, 'fuse=' + res.fuseHit);
    } catch (err) {
      dbg('instance failed', inst.id, String(err));
      // Leave the instance unanswered rather than fail the whole run.
    }
  }
}

const invokedAsScript = ((): boolean => {
  try {
    if (!process.argv[1]) return false;
    return path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
  } catch {
    return false;
  }
})();

if (invokedAsScript) main();
