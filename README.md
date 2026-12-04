# Undervisited Radar — Rank the Next Roblox Breakout

An offline forecaster for make.fun's "Undervisited Radar" bounty. For each
snapshot in `/input/<id>.in` it writes a ranked shortlist of at most 10 game
ids to `/output/<id>.out`: the games under 25,000 visits it expects to pass
100,000 total visits within the next 30 days, likeliest first.

## How it works

`main.py` (Python 3.13, standard library only) scores every eligible game
with a ridge regression fitted on the twelve public practice snapshots. The
model predicts the visits a game will gain over the next 30 days from:

- the 14 daily counts — recent level, log-linear trend (overall and over
  the last week), growth ratio, spike concentration, how long the current
  level has held, and exponential projections of the trend;
- staying power — favorites share and average session length;
- age and total visits (distance left to the 100,000 line).

A platform-drift estimate from the established games (25,000+ visits)
classifies the week — quiet, normal, viral, or a week where nothing breaks
out — and rescales the per-game breakout probabilities so their sum matches
that kind's expected breakout count. The number of picks is then chosen by
maximising the expected contest score over the exact Poisson-binomial
distribution of the total breakout count: extra picks dilute the score, an
empty list is best when nothing is expected to break out, and viral weeks
get a full list of ten.

Snapshots in the brief's shorter example format (no creator field, 7 daily
counts) are answered with the single strongest eligible game.

The program is fully deterministic and runs in a fraction of a second:
no randomness, no clock, no network.

## Validation on the public examples

- `ex1`: score 1.0000 (names `g114` alone) — pass.
- Practice snapshots: 10 of 12 pass the 0.4 bar, including all three
  no-breakout weeks (empty list, score 1.0); the two misses score
  0.235 and 0.363.
- Both runs over every example are byte-identical; each case takes
  about 0.05 s of the 2 s cap.
