# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Dungkrawww/undervisited-radar-20261205/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Dungkrawww/undervisited-radar-20261205/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Competition: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

Entry for make.fun competition `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, closes 7 Dec 2026 03:00 WIB). Program only.

## What it does

`main.py` (Python 3.13, stdlib only) reads one snapshot JSON
(`MAKEFUN_INPUT_DIR/<id>.in`, default `/input`) and writes a ranked shortlist
of at most 10 eligible game ids (`MAKEFUN_OUTPUT_DIR/<id>.out`, default
`/output`) predicted to pass 100,000 visits within 30 days after the snapshot.
Deterministic, ~0.06 s per test (cap 2 s), no network.

## Method

Fitted on the 12 public practice snapshots (ground truth included in the kit).

1. **Smooth growth is the signal.** Per game, fit a log-linear trend to its
   nonzero daily visits → slope and R². Smooth exponential growth (slope > 0,
   high R²) keeps growing; a noisy/jumpy rise is usually a one-day spike that
   fades within days. Breakout growers have median R² 0.95 vs 0.61 for
   non-breakout growers.
2. **Required forward ratio.** `r_req = ((100000 − visits) / 30) / recent
   level` — how many times its current daily rate a game must sustain.
   Smooth growers with r_req ≤ 5 break out ~50% of the time; r_req > 15
   almost never.
3. **Staying power** (favorites share, session length) and a **new-launch
   prior** (games with ≤ 4 days of history, judged by their early level).
   A logistic regression over 19 such features gives P(breakout) per game.
4. **Last-day momentum (v2).** `last_max` = last day's visits / 14-day peak.
   A game whose last day is far below its peak is a fading one-day spike:
   0/563 games with last/max < 0.5 broke out in the practice set, vs 8.0%
   at last/max ≥ 0.95. This demotes spike-faders (e.g. p06's top-ranked
   miss, which jumped to 1250 then fell 724 → 574) and promotes games
   still at their peak. Weight +0.68, second-largest in the model.
5. **Week fingerprint.** A week where nothing broke out has almost no smooth
   growers (≤ 3 in the practice set, vs ≥ 10 in a quiet week), so with ≥ 100
   eligible games and ≤ 3 smooth growers the answer is the empty list — the
   only way to score on a no-breakout week.
6. Otherwise list the games above a week-type P threshold (v3),
   likeliest first, at most 10: P ≥ 0.20 in a hot week (≥ 20 smooth
   growers) and P ≥ 0.30 in a quiet week. The smooth-grower count
   predicts the breakout count, so the marginal pick in a hot week is
   likelier a hit.

## Scores (official checker, `node examples/reference/checker/pack/main.ts`)

### v3 (current — `main.py`, same 19-feature weights as v2, week-type threshold)

- **Leave-one-snapshot-out (honest generalization, model re-trained on 11
  snapshots per test): avg 0.690, 11/12 pass @0.4, 11/12 pass @0.2, 10/12
  pass @0.6, 88/96 dev points.** Per-test LOSO: p01 0.000, p02 0.613, p03
  0.765, p04 0.655, p05 0.494, p06 0.610, p07 0.650, p08 0.768, p09 0.719,
  p10–p12 1.000. Expected hidden set ≈ 84/100 (vs ≈ 82 for v2).
- **In-sample (final model trained on all 12): avg 0.700, 11/12 @0.4,
  10/13 @0.6, 96/104 dev points.** Optimistic — the model saw these
  snapshots in training.
- **`makefun grade-local --driver process`: 92/100, 12/13 tests passed**
  (only p01 fails at the dev bar 0.4; same pass count as v2).
- **Caveat:** the 20-grower split and the 0.20/0.30 levels were chosen
  with knowledge of the P-threshold grid, so the +0.021 LOSO gain over
  v2 is partly selection bias — the honest hidden-set gain is likely
  smaller. Counter-evidence for robustness: every nearby split
  (15/18/20/22/25) also beats v2 (LOSO 0.679–0.694), and the gain comes
  from 3 snapshots (p02 +0.144, p06 +0.091, p07 +0.067) against 1 loss
  (p05 −0.059, the one hot week whose smooth growers under-delivered).
- **Rejected v3 variants (all LOSO, same judge):** adaptive k by
  expected-score MC 0.648/0.652/0.623 (miscalibrated P overstates the
  breakout count in quiet weeks); +`early_slope` for new games 0.654;
  +interactions `sg×fav`/`sg×sess`/`last_max×sg` 0.665; dropping
  `spike_hi`/`spike_mid` 0.669 (no change).

### v2 (superseded — `main.py` weights unchanged in v3, fixed P ≥ 0.25)

- **Leave-one-snapshot-out (honest generalization, model re-trained on 11
  snapshots per test): avg 0.669, 11/12 pass @0.4, 11/12 pass @0.2, 7/12
  pass @0.6, 88/96 dev points.** Per-test LOSO: p01 0.000, p02 0.469, p03
  0.765, p04 0.655, p05 0.553, p06 0.519, p07 0.583, p08 0.768, p09 0.719,
  p10–p12 1.000. Expected hidden set ≈ 82/100 (vs ≈ 72 for v1).
- **In-sample (final model trained on all 12): avg 0.696, 11/12 @0.4,
  9/13 @0.6, 96/104 dev points.** Optimistic — the model saw these
  snapshots in training.
- **`makefun grade-local --driver process`: 92/100, 12/13 tests passed**
  (only p01 fails at the dev bar 0.4; p06 flipped to pass).

### v1 (superseded — `main-v1.py`, 18 features, no `last_max`)

- **Leave-one-snapshot-out: avg 0.595, 8/12 pass @0.4, 11/12 pass @0.2,
  6/12 pass @0.6, 64/96 dev points.** Roughly 60–70/100 expected on the
  hidden set.
- **In-sample: avg 0.631, 10/12 @0.4.**
- **`makefun grade-local --driver process`: 84/100, 11/13 tests passed**
  (p01 and p06 fail at the dev bar 0.4).

## Known weaknesses

- Quiet weeks are the hardest: p01 scores 0.000 (its 2 breakouts are a
  declining new launch and a modest-slope game with low favorites — neither
  stands out in the snapshot).
- Some flat games start rising only inside the 30 days after the snapshot;
  the rules state nothing in the snapshot shows that — those are
  unpredictable by construction.
- The no-breakout fingerprint (smooth-grower count ≤ 3) has a wide margin in
  the practice set (max 2 vs min 10) but was tuned on those 12 snapshots.

## Files

- `main.py` — the program (weights embedded, 19-feature logistic regression).
- `main-v1.py` — the v1 program (18 features), kept as backup/reference.
- `LICENSE` — MIT.
