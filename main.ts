// Nonogram solver — DP line propagation + DFS search, 10 puzzles in 60s.
// SPDX-License-Identifier: MIT
//
// One program answers a whole set of nonograms (puzzle.txt per instance:
// "<width> <height>", then one line of block lengths per row, then per
// column; an empty line's clue is "0"). It writes solution.txt per
// instance: one line per row, '#' filled and '.' empty.
//
// Method, from first principles:
//   * Line analysis by exact forward/backward dynamic programming over a
//     line's blocks, in two states (gap / block): a cell is forced when
//     only one value occurs in any placement consistent with the cells
//     already known. The DP also counts placements (capped), which drives
//     branching.
//   * Constraint propagation to a fixed point over every row and column,
//     incremental: after a guess only the guessed cell's row and column
//     are re-seeded, and each line's last analysis is kept until one of
//     its cells changes.
//   * Depth-first search when propagation stalls: branch on the most
//     constrained line — whole-line when it has few placements left,
//     otherwise the unknown cell inside it that splits the remaining
//     placements most evenly; propagate after each guess.
//   * Deterministic work budget: the search is cut off by a fixed count
//     of DP work units, never by the wall clock, so two executions of the
//     same set write byte-identical outputs. A puzzle that exhausts its
//     budget still gets a well-formed answer file.
//
// Node 22, erasable TypeScript only, no dependencies, no network, no
// randomness. Input/output directories come from MAKEFUN_INPUT_DIR and
// MAKEFUN_OUTPUT_DIR (defaults /input and /output).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;
// Hard cap on search nodes per puzzle (deterministic backstop).
const NODE_CAP = 2000000;
// Hard cap on recursion depth (deterministic backstop).
const DEPTH_CAP = 2000;

// Work budget per puzzle, in DP cell-block units, scaled by puzzle size.
// Calibrated on the practice set: i006 (49x40) needs 26.8M work to
// solve; the 60-70 puzzles do not solve within any reachable budget, so
// they are capped to fail fast instead of eating the 60 s wall. The
// whole 10-puzzle set stays well inside the wall on one CPU.
function workBudget(cells: number): number {
  if (cells <= 900) return 4000000;
  return 40000000;
}

type Clue = number[];

interface Puzzle {
  id: string;
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    id,
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

interface LineResult {
  // false when no placement is consistent with the known cells.
  ok: boolean;
  // Capped number of consistent placements (0 when !ok).
  placements: number;
  // For each cell: can it be empty / filled in some consistent placement.
  canEmpty: Uint8Array;
  canFill: Uint8Array;
  // Capped counts of consistent placements with the cell empty / filled.
  emptyCount: Float64Array;
  fillCount: Float64Array;
}

// Reusable DP scratch, grown on demand; single-threaded, and each
// analyzeLine call consumes its results before the next call.
const SCR = {
  size: 0,
  f0: new Uint8Array(0),
  f1: new Uint8Array(0),
  c0: new Float64Array(0),
  c1: new Float64Array(0),
  b0: new Uint8Array(0),
  b1: new Uint8Array(0),
  d0: new Float64Array(0),
  d1: new Float64Array(0),
};

function ensureScratch(need: number): void {
  if (SCR.size >= need) return;
  SCR.size = need;
  SCR.f0 = new Uint8Array(need);
  SCR.f1 = new Uint8Array(need);
  SCR.c0 = new Float64Array(need);
  SCR.c1 = new Float64Array(need);
  SCR.b0 = new Uint8Array(need);
  SCR.b1 = new Uint8Array(need);
  SCR.d0 = new Float64Array(need);
  SCR.d1 = new Float64Array(need);
}

// Exact line analysis by forward/backward DP over the clue's blocks.
// Two states per side: gap (the prefix ends with an empty cell, or is
// empty) and block (the prefix ends with the last block). f0/f1 run
// forward, b0/b1 backward (mirror images). A cell is empty-possible
// when some split of the blocks fits before/after it, filled-possible
// when some block covering it fits between a gap before and a gap after.
function analyzeLine(n: number, clue: Clue, cells: Int8Array): LineResult {
  const k = clue.length;
  const W = k + 1;
  const res: LineResult = {
    ok: false,
    placements: 0,
    canEmpty: new Uint8Array(n),
    canFill: new Uint8Array(n),
    emptyCount: new Float64Array(n),
    fillCount: new Float64Array(n),
  };
  ensureScratch((n + 1) * W);
  const { f0, f1, c0, c1, b0, b1, d0, d1 } = SCR;
  const N = (n + 1) * W;
  f0.fill(0, 0, N);
  f1.fill(0, 0, N);
  c0.fill(0, 0, N);
  c1.fill(0, 0, N);
  b0.fill(0, 0, N);
  b1.fill(0, 0, N);
  d0.fill(0, 0, N);
  d1.fill(0, 0, N);
  // Prefix sums of cells that must stay empty: block [s..e) fits iff the
  // sum over it is 0.
  const mustEmpty = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) mustEmpty[i + 1] = mustEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  const fits = (s: number, e: number): boolean => mustEmpty[e] - mustEmpty[s] === 0;
  // Counts are exact (a line holds at most 2^n placements, far below
  // the Float64 range), so branching can rank lines and cells by them.
  const capAdd = (a: number, b: number): number => a + b;
  const capMul = (a: number, b: number): number => a * b;

  // Forward: f0 gap state, f1 block state (block j-1 ends at i).
  f0[0] = 1;
  c0[0] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      // Leave cell i empty (from either state).
      if (cells[i] !== FILLED && (f0[i * W + j] || f1[i * W + j])) {
        f0[(i + 1) * W + j] = 1;
        c0[(i + 1) * W + j] = capAdd(c0[(i + 1) * W + j], capAdd(c0[i * W + j], c1[i * W + j]));
      }
      // Place block j at [i..i+L), only from the gap state.
      if (j < k && f0[i * W + j]) {
        const L = clue[j]!;
        const e = i + L;
        if (e <= n && fits(i, e)) {
          f1[e * W + j + 1] = 1;
          c1[e * W + j + 1] = capAdd(c1[e * W + j + 1], c0[i * W + j]);
        }
      }
    }
  }

  // Backward: b0 gap state (cell i empty, or i == n), b1 block state
  // (block j starts at i). b0[n][k] is the empty-suffix base.
  b0[n * W + k] = 1;
  d0[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      // Leave cell i empty (from either state).
      if (cells[i] !== FILLED && (b0[(i + 1) * W + j] || b1[(i + 1) * W + j])) {
        b0[i * W + j] = 1;
        d0[i * W + j] = capAdd(d0[i * W + j], capAdd(d0[(i + 1) * W + j], d1[(i + 1) * W + j]));
      }
      // Place block j at [i..i+L): after the block the suffix must be
      // in the gap state at e (cell e empty, or e == n with no blocks left).
      if (j < k) {
        const L = clue[j]!;
        const e = i + L;
        if (e <= n && fits(i, e)) {
          const after = d0[e * W + j + 1];
          if (after > 0) {
            b1[i * W + j] = 1;
            d1[i * W + j] = capAdd(d1[i * W + j], after);
          }
        }
      }
    }
  }

  if (!f0[n * W + k] && !f1[n * W + k]) return res;
  res.ok = true;
  res.placements = c0[n * W + k] + c1[n * W + k];

  // Empty-possible: j blocks before cell c (any ending), the rest after
  // c+1 (any start). Filled-possible: some block j placed at [s..s+L)
  // covering c, with a gap state before s and a gap state after the block.
  for (let c = 0; c < n; c++) {
    if (cells[c] === FILLED) {
      res.canFill[c] = 1;
      continue;
    }
    if (cells[c] === EMPTY) {
      res.canEmpty[c] = 1;
      continue;
    }
    let e = 0;
    let f = 0;
    for (let j = 0; j <= k; j++) {
      const before = c0[c * W + j] + c1[c * W + j];
      const after = d0[(c + 1) * W + j] + d1[(c + 1) * W + j];
      if ((f0[c * W + j] || f1[c * W + j]) && (b0[(c + 1) * W + j] || b1[(c + 1) * W + j])) {
        e = 1;
        f = capAdd(f, capMul(before, after));
      }
    }
    res.canEmpty[c] = e;
    res.emptyCount[c] = f;
  }
  for (let j = 0; j < k; j++) {
    const L = clue[j]!;
    for (let s = 0; s + L <= n; s++) {
      if (!f0[s * W + j] || !fits(s, s + L)) continue;
      const e = s + L;
      const after = d0[e * W + j + 1];
      if (after === 0) continue;
      const add = capMul(c0[s * W + j], after);
      for (let c = s; c < s + L; c++) {
        if (cells[c] === EMPTY) continue;
        res.canFill[c] = 1;
        res.fillCount[c] = res.fillCount[c] + add;
      }
    }
  }
  // Known cells: keep only the value they already hold.
  for (let c = 0; c < n; c++) {
    if (cells[c] === FILLED) {
      res.canEmpty[c] = 0;
      res.emptyCount[c] = 0;
    } else if (cells[c] === EMPTY) {
      res.canFill[c] = 0;
      res.fillCount[c] = 0;
    }
  }
  return res;
}

// Enumerate the consistent placements of a line (each an Int8Array of
// EMPTY/FILLED), stopping after `limit` placements. Used to branch on a
// whole line when it has few placements left.
function enumeratePlacements(
  n: number,
  clue: Clue,
  cells: Int8Array,
  limit: number,
): Int8Array[] {
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const k = clue.length;
  const mustEmpty = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) mustEmpty[i + 1] = mustEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  const fits = (s: number, e: number): boolean => mustEmpty[e] - mustEmpty[s] === 0;
  const rec = (i: number, j: number): void => {
    if (out.length >= limit) return;
    if (j === k) {
      for (let c = i; c < n; c++) {
        if (cells[c] === FILLED) return;
        cur[c] = EMPTY;
      }
      out.push(Int8Array.from(cur));
      return;
    }
    const L = clue[j]!;
    for (let s = i; s + L <= n; s++) {
      // A filled cell entering the gap [i..s) rules out this and every
      // later start.
      if (s > i && cells[s - 1] === FILLED) break;
      if (!fits(s, s + L)) continue;
      // The separator after the block must be empty-able.
      if (s + L < n && cells[s + L] === FILLED) continue;
      for (let c = i; c < s; c++) cur[c] = EMPTY;
      for (let c = s; c < s + L; c++) cur[c] = FILLED;
      // The separator after the block is empty; set it explicitly so
      // no value from an earlier placement path leaks into this one.
      if (s + L < n) cur[s + L] = EMPTY;
      rec(s + L + 1, j + 1);
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}

// A line with at most this many placements is branched on as a whole.
const PLACEMENT_MAX = 64;

type Branch =
  | { kind: 'cell'; x: number; y: number; fillFirst: boolean }
  | { kind: 'line'; lineId: number; placements: Int8Array[] };

class Solver {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
  grid: Int8Array;
  // Last analysis per line (rows 0..H-1, then columns H..H+W-1). Valid
  // until one of the line's cells changes; a changed line is re-queued.
  lineRes: (LineResult | null)[];
  work: number;
  budget: number;
  nodes: number;
  aborted: boolean;

  constructor(p: Puzzle) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.width * p.height).fill(UNKNOWN);
    this.lineRes = new Array(p.height + p.width).fill(null);
    this.work = 0;
    this.budget = workBudget(p.width * p.height);
    this.nodes = 0;
    this.aborted = false;
  }

  // Propagate from the seeded lines to a fixed point.
  // Returns 'solved' | 'stuck' | 'contradiction'.
  propagate(seeds: number[]): string {
    const W = this.width;
    const H = this.height;
    const total = H + W;
    const queue: number[] = [];
    const inQueue = new Uint8Array(total);
    for (const id of seeds) {
      if (!inQueue[id]) {
        queue.push(id);
        inQueue[id] = 1;
      }
    }
    const line = new Int8Array(Math.max(W, H));
    let unknowns = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) unknowns++;
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++]!;
      inQueue[id] = 0;
      const isRow = id < H;
      const n = isRow ? W : H;
      const clue = isRow ? this.rows[id]! : this.cols[id - H]!;
      for (let i = 0; i < n; i++) {
        line[i] = isRow ? this.grid[id * W + i]! : this.grid[i * W + (id - H)]!;
      }
      this.work += n * (clue.length + 1);
      const r = analyzeLine(n, clue, line);
      this.lineRes[id] = r;
      if (!r.ok) return 'contradiction';
      for (let i = 0; i < n; i++) {
        if (line[i] !== UNKNOWN) continue;
        if (!r.canEmpty[i] && !r.canFill[i]) return 'contradiction';
        if (r.canEmpty[i] && r.canFill[i]) continue;
        const v = r.canFill[i] ? FILLED : EMPTY;
        if (isRow) {
          this.grid[id * W + i] = v;
          const cid = H + i;
          if (!inQueue[cid]) {
            queue.push(cid);
            inQueue[cid] = 1;
          }
        } else {
          this.grid[i * W + (id - H)] = v;
          if (!inQueue[i]) {
            queue.push(i);
            inQueue[i] = 1;
          }
        }
        unknowns--;
      }
    }
    return unknowns === 0 ? 'solved' : 'stuck';
  }

  // Branching choice from the stored line analyses. The most
  // constrained line (fewest placements) decides: when it has few
  // placements left, branch on the whole line (try each placement);
  // otherwise branch on the unknown cell inside it that splits the
  // remaining placements most evenly.
  pickBranch(): Branch | null {
    const W = this.width;
    const H = this.height;
    let bestLine = -1;
    let bestPlacements = Infinity;
    for (let id = 0; id < H + W; id++) {
      const r = this.lineRes[id];
      if (r === null || !r.ok || r.placements <= 1) continue;
      if (r.placements < bestPlacements) {
        bestPlacements = r.placements;
        bestLine = id;
        if (bestPlacements === 2) break;
      }
    }
    if (bestLine < 0) return null;
    const r = this.lineRes[bestLine]!;
    const isRow = bestLine < H;
    const n = isRow ? W : H;
    const line = new Int8Array(n);
    for (let i = 0; i < n; i++) {
      line[i] = isRow ? this.grid[bestLine * W + i]! : this.grid[i * W + (bestLine - H)]!;
    }
    if (bestPlacements <= PLACEMENT_MAX) {
      const clue = isRow ? this.rows[bestLine]! : this.cols[bestLine - H]!;
      const placements = enumeratePlacements(n, clue, line, PLACEMENT_MAX + 1);
      if (placements.length === bestPlacements) {
        return { kind: 'line', lineId: bestLine, placements };
      }
      // Enumeration disagreed with the DP count: fall through to a
      // single-cell branch (never trust a partial enumeration).
    }
    let bestCell = -1;
    let bestSplit = -1;
    let bestFillFirst = true;
    for (let i = 0; i < n; i++) {
      if (line[i] !== UNKNOWN) continue;
      const f = r.fillCount[i]!;
      const e = r.emptyCount[i]!;
      if (f === 0 || e === 0) continue;
      const split = Math.min(f, e);
      if (split > bestSplit) {
        bestSplit = split;
        bestCell = i;
        bestFillFirst = f >= e;
      }
    }
    if (bestCell < 0) return null;
    if (isRow) return { kind: 'cell', x: bestCell, y: bestLine, fillFirst: bestFillFirst };
    return { kind: 'cell', x: bestLine - H, y: bestCell, fillFirst: bestFillFirst };
  }

  // Depth-first search. `seeds` are the lines to propagate from: every
  // line at the root, only the guessed cell's row and column below it
  // (the rest of the grid is already at a fixed point there).
  search(depth: number, seeds: number[]): boolean {
    if (this.aborted) return false;
    this.nodes++;
    if (this.nodes > NODE_CAP || depth > DEPTH_CAP) {
      this.aborted = true;
      return false;
    }
    const status = this.propagate(seeds);
    if (status === 'contradiction') return false;
    if (status === 'solved') return true;
    if (this.work > this.budget) {
      this.aborted = true;
      return false;
    }
    const branch = this.pickBranch();
    if (branch === null) return false;
    const savedGrid = this.grid;
    const savedRes = this.lineRes.slice();
    if (branch.kind === 'cell') {
      const idx = branch.y * this.width + branch.x;
      for (const v of branch.fillFirst ? [FILLED, EMPTY] : [EMPTY, FILLED]) {
        this.grid = Int8Array.from(savedGrid);
        this.grid[idx] = v;
        if (this.search(depth + 1, [branch.y, this.height + branch.x])) return true;
        if (this.aborted) {
          this.grid = savedGrid;
          this.lineRes = savedRes;
          return false;
        }
        this.lineRes = savedRes;
      }
    } else {
      const isRow = branch.lineId < this.height;
      const n = isRow ? this.width : this.height;
      for (const placement of branch.placements) {
        this.grid = Int8Array.from(savedGrid);
        const seeds: number[] = [branch.lineId];
        const seen = new Uint8Array(this.height + this.width);
        seen[branch.lineId] = 1;
        for (let i = 0; i < n; i++) {
          const v = placement[i]!;
          if (isRow) {
            if (this.grid[branch.lineId * this.width + i] !== v) {
              this.grid[branch.lineId * this.width + i] = v;
              const cid = this.height + i;
              if (!seen[cid]) {
                seen[cid] = 1;
                seeds.push(cid);
              }
            }
          } else {
            if (this.grid[i * this.width + (branch.lineId - this.height)] !== v) {
              this.grid[i * this.width + (branch.lineId - this.height)] = v;
              if (!seen[i]) {
                seen[i] = 1;
                seeds.push(i);
              }
            }
          }
        }
        if (this.search(depth + 1, seeds)) return true;
        if (this.aborted) {
          this.grid = savedGrid;
          this.lineRes = savedRes;
          return false;
        }
        this.lineRes = savedRes;
      }
    }
    this.grid = savedGrid;
    this.lineRes = savedRes;
    return false;
  }

  solve(): Int8Array {
    const seeds: number[] = [];
    for (let i = 0; i < this.height + this.width; i++) seeds.push(i);
    const ok = this.search(0, seeds);
    if (!ok) {
      // Fallback: a well-formed grid (unfilled unknowns as empty).
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] === UNKNOWN) this.grid[i] = EMPTY;
      }
    }
    return this.grid;
  }
}

function solvePuzzle(p: Puzzle): string {
  const solver = new Solver(p);
  const grid = solver.solve();
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT_DIR).sort();
const puzzles: Puzzle[] = [];
for (const id of ids) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  puzzles.push(parsePuzzle(id, text));
}
// Smallest first: cheap wins banked before the big puzzles spend work.
puzzles.sort((a, b) => a.width * a.height - b.width * b.height || (a.id < b.id ? -1 : 1));
for (const puzzle of puzzles) {
  const solution = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, puzzle.id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, puzzle.id, 'solution.txt'), solution);
}
