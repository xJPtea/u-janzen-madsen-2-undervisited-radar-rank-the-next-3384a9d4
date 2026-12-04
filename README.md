# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xJPtea/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xJPtea/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): a program that reads one snapshot of Roblox game records and ranks the games under 25,000 visits most likely to pass 100,000 visits within the next 30 days.

## How it works

`main.py` (pure Python 3 standard library, no network, no randomness) scores
every eligible game with a small logistic model fitted on the 12 public
practice snapshots, then lists the games whose breakout probability is at
least 0.20, likeliest first, at most 10.

- **Spike-robust level and growth.** A single-day spike (one day 20–50x the
  baseline, fading within days) is the biggest trap in the data. Any day
  more than 3x the median of the days before it is capped at 3x that
  median before the recent level (median of the last three nonzero days)
  and the log-linear growth slope are computed.
- **Reliability-weighted slope.** A slope estimated from 2–4 days of
  history is shrunk toward zero; a slope from 14 days is trusted. New
  launches are flagged separately, since a big first day can mean a
  breakout or a fizzle.
- **Staying power.** Favorite share and session length carry signal about
  whether growth lasts; days since release and visits still needed to
  reach 100,000 are inputs too.
- **Week type.** The whole platform drifts up in viral weeks and down in
  quiet ones, and no-breakout weeks are slower and weaker still. The model
  sees the platform drift, the drift of established games only, the share
  of growing games, and the median slope of the 20 fastest growers.
- **Empty list for dead weeks.** If no game reaches a breakout probability
  of 0.15, the answer is `{"ranked": []}` — the only answer that scores on
  a week where nothing breaks out.

## Contract

The grader runs `python3 main.py` with no arguments. The program finds the
single `<id>.in` file in `/input`, reads the snapshot, and writes
`{"ranked": [...]}` to `/output/<id>.out`. For local runs,
`python3 main.py <input> [<output>]` works too. Runs in ~0.06 s per
snapshot, deterministic byte-for-byte.

## Validation

Scored with the kit's official checker on all 13 public examples:

| example | score | bar | result |
|---------|------:|----:|--------|
| ex1 | 1.0000 | 1 | pass |
| p01 | 0.0000 | 0.4 | fail |
| p02 | 0.6131 | 0.4 | pass |
| p03 | 0.7654 | 0.4 | pass |
| p04 | 0.5531 | 0.4 | pass |
| p05 | 0.6367 | 0.4 | pass |
| p06 | 0.4521 | 0.4 | pass |
| p07 | 0.7065 | 0.4 | pass |
| p08 | 0.8701 | 0.4 | pass |
| p09 | 0.7968 | 0.4 | pass |
| p10 | 1.0000 | 0.4 | pass |
| p11 | 1.0000 | 0.4 | pass |
| p12 | 1.0000 | 0.4 | pass |

12 of 13 pass. p01 is the hardest practice week: only 2 breakouts, one a
3-day launch whose daily visits were already declining, the other a modest
grower the model ranks 3rd.

## License

MIT. See [LICENSE](LICENSE).
