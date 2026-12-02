# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/StarsN/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/StarsN/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A fast, exact nonogram (paint-by-numbers) solver written in TypeScript for
[make.fun's "Build the best nonogram solver, 2 December 2026" bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202)
($150 in USDC).

## What it does

`main.ts` reads every puzzle in a set (10 instances under `/input/<id>/puzzle.txt`)
and writes a satisfying grid for each one to `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row). It answers all ten instances in a
single run, well inside the 60-second wall budget, using only the Node.js
standard library.

## How it works

1. **Exact line solving.** Each row and column is solved exactly with a
   forward/backward dynamic program over its block clues: every placement
   consistent with the known cells is weighed, and cells all placements
   agree on are forced. Lines are re-solved to a fixed point, driven by
   dirty-line tracking so a trial only re-solves the lines it touches.
2. **Probing.** When line solving stalls, each unknown cell of the most
   constrained line is tried both ways with propagation; a value that
   contradicts is ruled out, and cells both trials agree on are set.
3. **Search.** Depth-first search branches on a whole line's placements when
   the most constrained line has few of them, otherwise on a single cell of
   that line. Every node propagates to a fixed point.
4. **Deterministic budgets.** All search limits are counted in line solves,
   never in wall-clock time, so two runs on the same set write identical
   bytes. A puzzle that exhausts its budget still gets a format-valid grid
   (unknown cells written empty), so every instance is answered.

## Run it

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22 or later. No dependencies, nothing to install.

## License

MIT — see [LICENSE](LICENSE).
