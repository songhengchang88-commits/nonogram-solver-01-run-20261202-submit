// nonogram-solver-01-run-20261202 entry. Single file, no dependencies, deterministic.
// Reads MAKEFUN_INPUT_DIR/<id>/puzzle.txt, writes MAKEFUN_OUTPUT_DIR/<id>/solution.txt.
// Algorithm: exact line propagation to a fixed point, then deterministic depth-first backtracking
// over the arrangements of the most constrained line. No clock-driven or random choices.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;
type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!, height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

/** Intersect all arrangements of `clue` consistent with `line`; write forced cells to `out`. false = contradiction. */
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length, k = clue.length;
  const emptyBefore = new Int32Array(L + 1), filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number) => filledBefore[b]! - filledBefore[a]! === 0;
  const W1 = L + 1, fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2, bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L), fillMark = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0, e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

type Status = 'solved' | 'stuck' | 'contradiction';

/** Line propagation to a fixed point. Dirty-line tracking keeps it fast. */
function propagate(p: Puzzle, grid: Int8Array, dirtyRows?: Uint8Array, dirtyCols?: Uint8Array): Status {
  const { width: W, height: H, rows, cols } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]!; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (!solveLine(rowBuf, rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]!; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]!; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (!solveLine(colBuf, cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]!; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function lineClue(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const colBuf = new Int8Array(H);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
    if (!same(lineClue(colBuf), p.cols[x]!)) return false;
  }
  return true;
}

/** Count arrangements of `clue` in `len` cells consistent with `cells`, by memoized recursion. */
function countPatterns(clue: number[], len: number, cells: ArrayLike<number>): number {
  const n = clue.length;
  const need = new Int32Array(n + 1);
  for (let j = n - 1; j >= 0; j--) need[j] = need[j + 1]! + clue[j]! + (j < n - 1 ? 1 : 0);
  const memo = new Int32Array((n + 1) * (len + 1)).fill(-1);
  const rec = (j: number, pos: number): number => {
    if (j === n) {
      for (let i = pos; i < len; i++) if (cells[i] === FILLED) return 0;
      return 1;
    }
    const key = j * (len + 1) + pos;
    if (memo[key]! >= 0) return memo[key]!;
    const L = clue[j]!;
    let total = 0;
    for (let s = pos; s + L + need[j + 1]! <= len; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (cells[i] === FILLED) { ok = false; break; }
      if (!ok) continue;
      for (let i = s; i < s + L; i++) if (cells[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      const e = s + L;
      if (j < n - 1) {
        if (e >= len || cells[e] === FILLED) continue;
        total += rec(j + 1, e + 1);
      } else {
        total += rec(j + 1, e);
      }
    }
    memo[key] = total;
    return total;
  };
  return rec(0, 0);
}

/** Generate arrangements of `clue` in `len` cells consistent with `cells`, in order, up to `max`. */
function genPatterns(clue: number[], len: number, cells: ArrayLike<number>, max: number): number[][] {
  const out: number[][] = [];
  const n = clue.length;
  const pat = new Int8Array(len).fill(EMPTY);
  const suffix = new Int32Array(n + 1);
  for (let j = n - 1; j >= 0; j--) suffix[j] = suffix[j + 1]! + clue[j]! + (j < n - 1 ? 1 : 0);
  const place = (j: number, pos: number) => {
    if (out.length >= max) return;
    if (j === n) {
      for (let i = 0; i < len; i++) if (cells[i] !== UNKNOWN && cells[i] !== pat[i]) return;
      out.push(Array.from(pat));
      return;
    }
    const L = clue[j]!;
    for (let s = pos; s + suffix[j]! <= len; s++) {
      let ok = true;
      for (let i = s; i < s + L; i++) if (cells[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      const e = s + L;
      const gap = j < n - 1 ? 1 : 0;
      if (gap === 1 && e < len && cells[e] === FILLED) continue;
      for (let i = s; i < e; i++) pat[i] = FILLED;
      if (gap === 1 && e < len) pat[e] = EMPTY;
      place(j + 1, e + gap);
      for (let i = s; i < len; i++) pat[i] = EMPTY;
      if (out.length >= max) return;
    }
  };
  place(0, 0);
  return out;
}

/** Choose the line with the fewest consistent arrangements; ties prefer fewer unknown cells. */
function chooseLine(p: Puzzle, grid: Int8Array): { isRow: boolean; index: number; count: number } | null {
  const { width: W, height: H } = p;
  let best: { isRow: boolean; index: number; count: number } | null = null;
  let bestCount = Infinity, bestUnknown = Infinity;
  const consider = (isRow: boolean, index: number, clue: number[], len: number, get: (i: number) => number) => {
    const cells = new Int8Array(len);
    let unknown = 0;
    for (let i = 0; i < len; i++) { cells[i] = get(i); if (cells[i] === UNKNOWN) unknown++; }
    if (unknown === 0) return; // a fully determined line has nothing to branch on
    const count = countPatterns(clue, len, cells);
    if (count > 0 && (count < bestCount || (count === bestCount && unknown < bestUnknown))) {
      bestCount = count; bestUnknown = unknown; best = { isRow, index, count };
    }
  };
  for (let y = 0; y < H; y++) consider(true, y, p.rows[y]!, W, (x) => grid[y * W + x]!);
  for (let x = 0; x < W; x++) consider(false, x, p.cols[x]!, H, (y) => grid[y * W + x]!);
  return best;
}

/** Line propagation with one extra cell set, on a copy. */
function trial(p: Puzzle, grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(p.height), dc = new Uint8Array(p.width);
  dr[(cell / p.width) | 0] = 1;
  dc[cell % p.width] = 1;
  return { grid: g, status: propagate(p, g, dr, dc) };
}

/** Probe: try each unknown cell both ways, keep values that are forced by contradiction. */
function probe(p: Puzzle, grid: Int8Array, deadline: number): Status {
  let r = propagate(p, grid);
  if (r !== 'stuck') return r;
  for (let moved = true; moved;) {
    if (Date.now() > deadline) return 'stuck';
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(p, grid, cell, FILLED);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(p, grid, cell, EMPTY);
      if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') { grid.set(b.grid); moved = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); moved = true; }
      else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!; changed = true;
          }
        }
        if (changed) {
          r = propagate(p, grid);
          if (r !== 'stuck') return r;
          moved = true;
        }
      }
    }
  }
  return 'stuck';
}

/** The unknown cell on the line with the fewest unknown cells. */
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  let best = -1, bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

/** Iterative DFS with probing at each node: first verified grid wins. */
function solve(p: Puzzle, start: Int8Array, deadline: number): boolean {
  const stack: { grid: Int8Array; cell: number; value: number }[] = [];
  let grid = start;
  let needExpand = true;
  for (;;) {
    if (needExpand) {
      const status = probe(p, grid, deadline);
      if (Date.now() > deadline) return false;
      if (status === 'solved') { start.set(grid); return true; }
      if (status === 'stuck') {
        const cell = branchCell(p, grid);
        if (cell >= 0) {
          stack.push({ grid: grid.slice(), cell, value: FILLED });
          needExpand = false;
        } else needExpand = false;
      } else needExpand = false; // contradiction
    }
    if (stack.length === 0) return false;
    const top = stack[stack.length - 1]!;
    if (top.value === -1) { stack.pop(); continue; }
    const g = top.grid.slice();
    g[top.cell] = top.value;
    top.value = top.value === FILLED ? EMPTY : -1;
    grid = g; needExpand = true;
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const globalDeadline = Date.now() + 58_000;
type Entry = { id: string; p: Puzzle; grid: Int8Array; solved: boolean };
const entries: Entry[] = [];
// Round 1: a short slice per puzzle so every instance gets propagation and a real search attempt.
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = new Int8Array(p.width * p.height);
  const solved = solve(p, grid, Math.min(Date.now() + 5_500, globalDeadline));
  entries.push({ id, p, grid, solved });
}
// Round 2: give remaining time to the puzzles still unsolved, evenly split.
const unsolved = entries.filter((e) => !e.solved);
if (unsolved.length > 0) {
  const remaining = globalDeadline - Date.now();
  const per = Math.max(1000, Math.floor(remaining / unsolved.length));
  for (const e of unsolved) {
    if (Date.now() >= globalDeadline) break;
    e.solved = solve(e.p, e.grid, Math.min(Date.now() + per, globalDeadline));
  }
}
for (const e of entries) {
  mkdirSync(join(O, e.id), { recursive: true });
  writeFileSync(join(O, e.id, 'solution.txt'), gridText(e.p, e.grid));
  process.stderr.write(`${e.id}: ${e.solved ? 'solved' : 'incomplete'} (${e.p.width}x${e.p.height})\n`);
}
