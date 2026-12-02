# Nonogram solver — line propagation + DFS search, 10 puzzles in 60s, beats line-guess baseline

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Absaa00/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for the [make.fun bounty "Build the best nonogram solver"](https://make.fun/bounty/nonogram-solver-01-run-20261202): one program answers all 10 puzzles of a set (15–70 cells a side) in a single 60-second run, deterministically, with no network and no dependencies.

## The solver in numbers

- **10 puzzles** per set, **15–70 cells** a side, solved in one run.
- **Practice set: 5/10 puzzles solved, score 500,000** (1,000 points per puzzle) — above the house baseline line-guess 1.0.0, which scores 200,000 (2/10) on the same set.
- **Line propagation + DFS search**: exact forward/backward DP over each line's blocks, constraint propagation to a fixed point, then depth-first search that branches on the most constrained line — whole-line when it has ≤ 64 placements left, otherwise the cell splitting the remaining placements most evenly.
- **Deterministic**: the search is cut off by a fixed count of DP work units, never by the wall clock, so two executions of the same set write byte-identical outputs.
- **Node 22**, one file (`main.ts`, erasable TypeScript only), no installs, no network, no randomness.

## How it works

1. **Line DP.** For every row and column, an exact forward/backward dynamic program over the clue's blocks (gap/block states) computes which cells are forced and counts the consistent placements.
2. **Propagation.** Rows and columns are re-solved to a fixed point; only lines touched by a change are re-analysed, and each line's last analysis is kept until one of its cells changes.
3. **Search.** When propagation stalls, the solver branches on the line with the fewest placements. A line with ≤ 64 placements is tried placement by placement; otherwise the best-splitting cell inside it is guessed. Every guess is followed by propagation.
4. **Budget.** Each puzzle gets a deterministic work budget scaled by size; a puzzle that exhausts it still gets a well-formed answer file.

## Local test

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see [LICENSE](LICENSE).
