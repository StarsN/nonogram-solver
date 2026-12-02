// Nonogram solver: exact line solving by dynamic programming, propagation to a
// fixed point, probing, and depth-first search over the most constrained line.
// One run answers every instance in /input (or $MAKEFUN_INPUT_DIR) and writes
// /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR). Standard library only.
// Deterministic: all budgets are counted in line solves, never in wall time,
// so two runs on the same set write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

/** Parse puzzle.txt: "<W> <H>", then H row clues, then W column clues; "0" is []. */
function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): number[] => {
    const t = (l ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]));
  return { width: width!, height: height!, rows, cols };
}

/**
 * Exact solver for one line: every placement of the clue's blocks consistent
 * with the known cells is weighed; cells every placement agrees on are forced.
 * Returns false when no placement fits. Writes forced values into `out`
 * (UNKNOWN where placements disagree). Reuses scratch buffers across calls.
 */
class LineSolver {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private preEmpty: Int32Array;
  private preFilled: Int32Array;
  private canEmpty: Uint8Array;
  private fillMark: Int32Array;

  constructor(maxLen: number, maxBlocks: number) {
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.preEmpty = new Int32Array(maxLen + 1);
    this.preFilled = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
  }

  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const { fwd, bwd, preEmpty, preFilled, canEmpty, fillMark } = this;
    // Clear the tables: the loops below do not write every cell (fwd[j][0]
    // and bwd[j][L] for j < k), and a stale 1 would invent placements.
    fwd.fill(0);
    bwd.fill(0);
    for (let i = 0; i < L; i++) {
      preEmpty[i + 1] = preEmpty[i] + (line[i] === EMPTY ? 1 : 0);
      preFilled[i + 1] = preFilled[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => preEmpty[b] - preEmpty[a] === 0;
    const noFilled = (a: number, b: number): boolean => preFilled[b] - preFilled[a] === 0;

    // fwd[j][i]: blocks 0..j-1 fit inside [0, i).
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = line[i - 1] !== FILLED && fwd[base + i - 1] === 1;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s] === 1;
            else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
          }
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;

    // bwd[j][i]: blocks j..k-1 fit inside [i, L).
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * W2 + e] === 1;
            else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }

    canEmpty.fill(0);
    fillMark.fill(0);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  private puzzle: Puzzle;
  private ls: LineSolver;
  private work = 0;
  private budget: number;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  private rowDirty: Uint8Array;
  private colDirty: Uint8Array;
  private trialRowDirty: Uint8Array;
  private trialColDirty: Uint8Array;

  constructor(puzzle: Puzzle, budget: number) {
    this.puzzle = puzzle;
    const { width, height } = puzzle;
    let maxBlocks = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) maxBlocks = Math.max(maxBlocks, c.length);
    this.ls = new LineSolver(Math.max(width, height), maxBlocks);
    this.budget = budget;
    this.rowBuf = new Int8Array(width);
    this.rowOut = new Int8Array(width);
    this.colBuf = new Int8Array(height);
    this.colOut = new Int8Array(height);
    this.rowDirty = new Uint8Array(height);
    this.colDirty = new Uint8Array(width);
    this.trialRowDirty = new Uint8Array(height);
    this.trialColDirty = new Uint8Array(width);
  }

  get spent(): number {
    return this.work;
  }

  private solveRow(grid: Int8Array, y: number): boolean {
    const { width: W, rows } = this.puzzle;
    for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x];
    if (++this.work > this.budget) return false;
    return this.ls.solve(this.rowBuf, rows[y]!, this.rowOut);
  }

  private solveCol(grid: Int8Array, x: number): boolean {
    const { width: W, height: H, cols } = this.puzzle;
    for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x];
    if (++this.work > this.budget) return false;
    return this.ls.solve(this.colBuf, cols[x]!, this.colOut);
  }

  /**
   * Propagate line solving to a fixed point. Starts from the dirty lines
   * given (all of them by default); a trial sets only its changed row and
   * column dirty, so it re-solves just the neighbourhood.
   */
  propagate(grid: Int8Array, dirtyRows?: Uint8Array, dirtyCols?: Uint8Array): Status {
    const { width: W, height: H } = this.puzzle;
    if (dirtyRows) this.rowDirty.set(dirtyRows);
    else this.rowDirty.fill(1);
    if (dirtyCols) this.colDirty.set(dirtyCols);
    else this.colDirty.fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        if (!this.solveRow(grid, y)) {
          return this.work > this.budget ? 'budget' : 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            this.colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        if (!this.solveCol(grid, x)) {
          return this.work > this.budget ? 'budget' : 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            this.rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  /** Check a fully known grid against every clue. */
  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      const run: number[] = [];
      let n = 0;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === FILLED) n++;
        else if (n > 0) {
          run.push(n);
          n = 0;
        }
      }
      if (n > 0) run.push(n);
      if (!same(run, rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      const run: number[] = [];
      let n = 0;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === FILLED) n++;
        else if (n > 0) {
          run.push(n);
          n = 0;
        }
      }
      if (n > 0) run.push(n);
      if (!same(run, cols[x]!)) return false;
    }
    return true;
  }

  /** First unknown cell of the row or column with the fewest unknowns. */
  private branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.puzzle;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  /**
   * Probing: try each unknown cell of the most constrained line both ways with
   * propagation; a value that contradicts is ruled out, and cells both trials
   * agree on are set. Repeats until a pass moves nothing.
   */
  probe(grid: Int8Array): Status {
    for (let pass = 0; pass < 8; pass++) {
      const st = this.propagate(grid);
      if (st !== 'stuck') return st;
      // Most constrained line's unknown cells, in order.
      const cells = this.probeCells(grid);
      if (cells.length === 0) return 'stuck';
      let moved = false;
      for (const cell of cells) {
        if (grid[cell] !== UNKNOWN) continue;
        const results: (Int8Array | null)[] = [null, null];
        let contradiction = 0;
        for (const v of [FILLED, EMPTY]) {
          const trial = grid.slice();
          trial[cell] = v;
          // Only the changed cell's row and column can be inconsistent:
          // the grid was at a fixed point before the trial.
          this.trialRowDirty.fill(0);
          this.trialColDirty.fill(0);
          this.trialRowDirty[(cell / this.puzzle.width) | 0] = 1;
          this.trialColDirty[cell % this.puzzle.width] = 1;
          const s = this.propagate(trial, this.trialRowDirty, this.trialColDirty);
          if (this.work > this.budget) return 'budget';
          if (s === 'solved') {
            grid.set(trial);
            return 'solved';
          }
          if (s === 'contradiction') {
            contradiction++;
            results[v === FILLED ? 0 : 1] = null;
          } else {
            results[v === FILLED ? 0 : 1] = trial;
          }
        }
        if (contradiction === 2) return 'contradiction';
        if (contradiction === 1) {
          const keep = results[0] ?? results[1];
          grid.set(keep!);
          moved = true;
          break;
        }
        const a = results[0]!;
        const b = results[1]!;
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
            grid[i] = a[i];
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const s = this.propagate(grid);
          if (s !== 'stuck') return s;
          break;
        }
      }
      if (!moved) return 'stuck';
    }
    return 'stuck';
  }

  /** Unknown cells of the most constrained line (row or column). */
  private probeCells(grid: Int8Array): number[] {
    const { width: W, height: H } = this.puzzle;
    let bestLine = -1;
    let bestIsRow = true;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = x;
        bestIsRow = false;
      }
    }
    const cells: number[] = [];
    if (bestLine < 0) return cells;
    if (bestIsRow) {
      for (let x = 0; x < W; x++) if (grid[bestLine * W + x] === UNKNOWN) cells.push(bestLine * W + x);
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + bestLine] === UNKNOWN) cells.push(y * W + bestLine);
    }
    return cells;
  }

  /**
   * All placements of a line's blocks consistent with its known cells, up
   * to `cap` of them; null when there are more than `cap`. Each placement
   * is a full line of FILLED/EMPTY values.
   */
  private enumPlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
    const L = line.length;
    const k = clue.length;
    const out: Int8Array[] = [];
    const cur = new Int8Array(L);
    // rest[j]: cells the blocks after j need at minimum (their lengths, each
    // preceded by its one-cell separator).
    const rest: number[] = new Array(k + 1).fill(0);
    for (let j = k - 1; j >= 0; j--) rest[j] = rest[j + 1] + clue[j]! + 1;
    const rec = (j: number, start: number): void => {
      if (out.length > cap) return;
      if (j === k) {
        for (let i = start; i < L; i++) {
          if (line[i] === FILLED) return;
          cur[i] = EMPTY;
        }
        out.push(cur.slice());
        return;
      }
      const len = clue[j]!;
      const lastStart = L - len - rest[j + 1];
      for (let s = start; s <= lastStart; s++) {
        let ok = true;
        for (let i = start; i < s; i++) {
          if (line[i] === FILLED) {
            ok = false;
            break;
          }
          cur[i] = EMPTY;
        }
        if (!ok) break;
        for (let i = s; i < s + len; i++) {
          if (line[i] === EMPTY) {
            ok = false;
            break;
          }
          cur[i] = FILLED;
        }
        if (!ok) continue;
        if (s + len < L) {
          if (line[s + len] === FILLED) continue;
          cur[s + len] = EMPTY;
        }
        rec(j + 1, s + len + 1);
        if (out.length > cap) return;
      }
    };
    rec(0, 0);
    return out.length > cap ? null : out;
  }

  /** The line to branch on: among the lines with the fewest unknowns, the
   * one with the fewest placements (at most 48). Null when every such line
   * has too many placements to enumerate. */
  private pickLineBranch(grid: Int8Array): { isRow: boolean; index: number; placements: Int8Array[] } | null {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const cands: { isRow: boolean; index: number; unk: number }[] = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ isRow: true, index: y, unk: n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ isRow: false, index: x, unk: n });
    }
    cands.sort((a, b) => a.unk - b.unk);
    let best: { isRow: boolean; index: number; placements: Int8Array[] } | null = null;
    for (const c of cands.slice(0, 4)) {
      let line: Int8Array;
      if (c.isRow) {
        line = grid.subarray(c.index * W, (c.index + 1) * W);
      } else {
        for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + c.index];
        line = this.colBuf;
      }
      const clue = c.isRow ? rows[c.index]! : cols[c.index]!;
      const pl = this.enumPlacements(line, clue, 48);
      if (pl && pl.length > 0) {
        if (pl.length === 1) {
          // A line with one placement should already be forced; apply it.
          return { isRow: c.isRow, index: c.index, placements: pl };
        }
        if (!best || pl.length < best.placements.length) {
          best = { isRow: c.isRow, index: c.index, placements: pl };
        }
        if (pl.length === 2) break;
      }
    }
    return best;
  }

  /**
   * Depth-first search. At each node the grid is propagated, then the
   * search branches on a whole line's placements when the most constrained
   * line has few of them, else on one cell of that line. `dirtyRows` /
   * `dirtyCols` seed the propagation (a child's grid differs from its
   * parent, at a fixed point, only on those lines).
   */
  private search(
    grid: Int8Array,
    depth: number,
    dirtyRows?: Uint8Array,
    dirtyCols?: Uint8Array,
  ): Status {
    let st: Status;
    if (depth === 0) {
      st = this.probe(grid);
    } else {
      st = this.propagate(grid, dirtyRows, dirtyCols);
    }
    if (st !== 'stuck') return st;
    const branch = this.pickLineBranch(grid);
    if (branch) {
      const { width: W, height: H } = this.puzzle;
      for (const pl of branch.placements) {
        const next = grid.slice();
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        if (branch.isRow) {
          dr[branch.index] = 1;
          for (let x = 0; x < W; x++) {
            if (next[branch.index * W + x] !== pl[x]) {
              next[branch.index * W + x] = pl[x];
              dc[x] = 1;
            }
          }
        } else {
          dc[branch.index] = 1;
          for (let y = 0; y < H; y++) {
            if (next[y * W + branch.index] !== pl[y]) {
              next[y * W + branch.index] = pl[y];
              dr[y] = 1;
            }
          }
        }
        const s = this.search(next, depth + 1, dr, dc);
        if (s === 'solved') {
          grid.set(next);
          return 'solved';
        }
        if (s === 'budget') return 'budget';
      }
      return 'contradiction';
    }
    const cell = this.branchCell(grid);
    for (const v of [FILLED, EMPTY]) {
      const next = grid.slice();
      next[cell] = v;
      this.trialRowDirty.fill(0);
      this.trialColDirty.fill(0);
      this.trialRowDirty[(cell / this.puzzle.width) | 0] = 1;
      this.trialColDirty[cell % this.puzzle.width] = 1;
      const s = this.search(next, depth + 1, this.trialRowDirty, this.trialColDirty);
      if (s === 'solved') {
        grid.set(next);
        return 'solved';
      }
      if (s === 'budget') return 'budget';
    }
    return 'contradiction';
  }

  solve(): { grid: Int8Array; solved: boolean; status: Status } {
    const grid = new Int8Array(this.puzzle.width * this.puzzle.height);
    const st = this.search(grid, 0);
    return { grid, solved: st === 'solved', status: st };
  }
}

/** Work budget for one puzzle, in line solves, scaled by its size and
 * capped: the loose puzzles need far more work than any cap could give
 * them, so a larger cap would only burn wall time, not solve them. */
function budgetFor(puzzle: Puzzle): number {
  const cells = puzzle.width * puzzle.height;
  return Math.min(6000 + 60 * cells, 120000);
}

/**
 * One wall budget covers the whole set, so the set shares a single work
 * pool: a puzzle that cannot be solved must not eat the time the others
 * need. Every puzzle keeps at least a small budget, so even the last one
 * gets line solving and a real attempt.
 */
const SET_WORK_BUDGET = 500000;
const MIN_PUZZLE_BUDGET = 20000;

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const DEBUG = process.env.MAKEFUN_DEBUG === '1';
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let setWorkLeft = SET_WORK_BUDGET;
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const t0 = DEBUG ? Date.now() : 0;
  const budget = Math.min(budgetFor(puzzle), Math.max(setWorkLeft, MIN_PUZZLE_BUDGET));
  const solver = new Solver(puzzle, budget);
  const { grid, solved, status } = solver.solve();
  setWorkLeft -= solver.spent;
  if (DEBUG) {
    console.error(`${id} ${puzzle.width}x${puzzle.height} ${solved ? 'SOLVED' : status} work=${solver.spent} budget=${budget} ms=${Date.now() - t0}`);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
