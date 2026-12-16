# Results as of 2026-12-08

All win rates use the same 2,048 held-out Anthropic helpfulness test prompts, the
gpt-oss-20b judge and the fixed candidate position seed 42. Intervals are
Wilson 95 percent. Every contrast is a paired exact McNemar test on the same
prompts against the stated reference. `make_canonical.py` recomputes the main
table from the raw judge files in this directory and writes
`canonical_numbers.json`. `make_protocol.py` recomputes the protocol table and
writes `protocol_numbers.json`. The definitions follow Section 3 of the methodology.

## Protocol B, against the untrained base model

| arm | win rate [CI] | median len | contrast |
| --- | --- | --- | --- |
| anchor 9.8k, seed 42 | 78.96% [77.14, 80.67] | 246 | reference |
| anchor 9.8k, seed 13 | 82.03% [80.31, 83.63] | 286 | reference for the seed |
| anchor 9.8k, seed 7 | 80.03% [78.24, 81.70] | 258 | reference for the seed |
| HS 769 + 9.8k, seed 42 | 86.77% [85.23, 88.17] | 318 | +7.81 vs anchor, p=2.9e-15; +1.86 vs 98k, p=0.051 |
| HS 769 + 9.8k, seed 13 | 84.86% [83.25, 86.35] | 294 | +2.83 vs anchor 13, p=0.0041 |
| HS 769 + 9.8k, seed 7 | 84.03% [82.38, 85.56] | 297 | +4.00 vs anchor 7, p=7.7e-05 |
| SH 769, HH | 50.54% [48.37, 52.70] | 119 | -28.42 vs anchor, p=1.2e-113 |
| SH 769, HelpSteer3 | 50.54% [48.37, 52.70] | 118 | -28.42 vs anchor, p=2.7e-115 |
| HH 769 + 769 | 51.76% [49.59, 53.92] | 152 | -27.20 vs anchor, p=1.3e-99 |
| synthetic SFT only | 52.25% [50.08, 54.40] | 120 | -26.71 vs anchor, p=6.0e-105 |
| HH SFT only | 49.66% [47.50, 51.82] | 149 | reference |
| HS 384 + 9.8k | 78.91% [77.09, 80.62] | 286 | -0.05 vs anchor, p=1 |
| HS 576 + 9.8k | 81.59% [79.85, 83.21] | 260 | +2.64 vs anchor, p=0.013 |
| HS 692 + 9.8k, 1.0k dollars | 86.08% [84.52, 87.52] | 308 | +7.13 vs anchor, p=1.5e-12; +1.17 vs 98k, p=0.22 |
| HS 640 + 16,470, 1.0k dollars | 88.72% [87.28, 90.02] | 306 | +9.77 vs anchor, p=3.0e-23; +3.81 vs 98k, p=3.8e-05; +1.95 vs 769+9.8k, p=0.017 |
| HS 576 + 24,627, 1.0k dollars | 85.64% [84.06, 87.10] | 311 | +6.69 vs anchor, p=4.4e-11; +0.73 vs 98k, p=0.47 |
| HS 576 + 24,627, seed 13 | 84.96% [83.35, 86.44] | 412 | +2.93 vs anchor 13, p=0.0029; +0.05 vs 98k, p=1 |
| HS 384 + 49k, 1.0k dollars | 79.20% [77.39, 80.90] | 396 | -5.71 vs 98k, p=7.8e-08 |
| HS 769 + 49k, 1.5k dollars | 88.96% [87.53, 90.25] | 314 | +4.05 vs 98k, p=5.5e-06; -0.24 vs 640 tier, p=0.81 |
| SS 98k, 1.0k dollars | 84.91% [83.30, 86.40] | 264 | +5.96 vs anchor, p=2.8e-10 |
| HS 640 + 16,470, seed 13 | 87.60% [86.10, 88.96] | 307 | +5.57 vs anchor 13, p=2.6e-9; +2.69 vs 98k, p=0.0045 |
| HS 640 + 16,470, seed 7 | 88.87% [87.43, 90.16] | 313 | +8.84 vs anchor 7, p=2.8e-20; +3.96 vs 98k, p=1.6e-5 |
| HH 769 repeated to 9,997 | 80.62% [78.85, 82.27] | 279 | +1.66 vs anchor, p=0.13; -6.15 vs HS, p=6.6e-10 |
| HS 1536 + 9.8k | 84.08% [82.43, 85.60] | 303 | +5.13 vs anchor, p=6.9e-07 |
| HS HelpSteer3 769 + 9.8k | 85.21% [83.60, 86.68] | 599 | +6.25 vs anchor, p=4.3e-10 |
| HH 769 + 9,800, equal steps | 75.29% [73.38, 77.11] | 234 | -11.47 vs HS, p=4e-30; -3.66 vs anchor, p=0.00086 |
| SH 9,800 + 9,800, equal steps | 69.68% [67.65, 71.63] | 186.5 | -17.09 vs HS, p=6.7e-55; -9.28 vs anchor, p=6.0e-17 |

## Three protocols on the same generated responses

| arm | A, human chosen | B, base | C, 98k |
| --- | --- | --- | --- |
| SS anchor 9.8k | 79.05 | 78.96 | 44.58 |
| HS 769 + 9.8k | 86.67 | 86.77 | 55.18 |
| HS 769 + 49k | 89.31 | 88.96 | 58.01 |
| HS 576 + 9.8k | 80.76 | 81.59 | 44.58 |
| HS 692 + 9.8k | 85.60 | 86.08 | 51.07 |
| HS 640 + 16,470 | 88.23 | 88.72 | 57.62 |
| HS 576 + 24,627 | 86.28 | 85.64 | 52.88 |
| HH 769 + 9,800 | 74.80 | 75.29 | 33.15 |
| SH 9,800 + 9,800 | 69.87 | 69.68 | 27.64 |
| SS 98k | 85.60 | 84.91 | -- |

## What the tables say

- The reproduction lands at 78.96 percent against the base and at 79.05 against
  the human chosen response, and the earlier study reports about 0.79 for this
  model, task and budget. Both historical protocols agree within a tenth of a
  point, as Proposition 2 predicts for a Bradley-Terry judge.
- Moving the same human pairs from the preference stage to the supervised stage
  flips the sign, at three training seeds (+7.81, +2.83, +4.00) and under
  all three protocols on seed 42 (+7.62 against the chosen response, +7.81
  against the base, and 55.18 against the 98k arm).
- At exactly the reference budget of 1,000 dollars the cross-stage arrangement
  wins once the human supervised tier reaches 640 pairs (88.72, +3.81, p=3.8e-5)
  and reaches parity at 692 and at 576 with a larger synthetic set.
- Doubling the synthetic side above the reference recipe buys nothing measurable:
  769 + 49k at 1.5k dollars is 0.24 points above 640 + 16.5k at 1.0k
  dollars (p=0.81), and 769 + 9.8k at 1.1k dollars is 1.95 points below it.
- Equal-step controls exclude optimization effort as the explanation. With the
  preference stage at 9,800 pairs, human DPO loses 11.47 points to synthetic
  DPO on the same human supervised set, and with the supervised stage synthetic,
  the human preference arm stays 17.09 points below the cross-stage arm.
- The intervals of the 1,000 dollar arms overlap at 576, 640 and 692, so the
  choice among them comes from point estimates; the 640 tier is the only one that
  separates from the all-synthetic reference in the paired test at that budget.

The void arm `INVALID_LEAK` (HH test prompts in training) is excluded from
every table and kept only for audit. The seed aliases (`hh_train13` and similar)
are symlinks to the same data, so a seed is a training seed and not a data
draw.

## Selection, confirmation and equivalence

The two thousand and forty eight prompts are split once, by the fixed seed
20261207, into a validation half and a locked half of one thousand and twenty
four prompts each. The allocation rule selects the tier on the validation half
and the locked half is read only for confirmation. `split_and_equivalence.py`
recomputes every number of this section from the raw files.

| tier | win rate on validation | win rate on locked | locked contrast vs 98k | p |
| --- | --- | --- | --- | --- |
| 640 + 16,470 | 88.48 | 88.96 | +3.61 | 0.0063 |
| 692 + 9,800 | 85.94 | 86.23 | +0.88 | 0.55 |
| 576 + 24,627 | 85.55 | 85.74 | +0.39 | 0.82 |
| 384 + 49,000 | 79.10 | 79.30 | -6.05 | 5.6e-05 |
| SS 98k | 84.47 | 85.35 | reference | -- |

The selection on the validation half returns the 640 tier, which is also the
largest value there, and the locked half confirms it with a paired gain of 3.61
points (n01 = 69, n10 = 106).

The two tiers that do not separate from the all-synthetic reference are reported
with an equivalence test rather than with a word. Against the ninety eight
thousand pair arm the paired difference is 1.17 points for 692 + 9.8k and
0.73 points for 576 + 24.6k, and the smallest margin at which a two one
sided test rejects at the five percent level is 2.7 and 2.3 points. The
data therefore exclude a margin of about two and a half points and do not
exclude a larger one.

For the selected tier against the all-synthetic reference, a logistic model of
the win indicator with an arm indicator and the response length in hundreds of
characters leaves an arm coefficient of 0.328 with a standard error of 0.093
(p = 4.5e-04), and the paired gain across the four quartiles of the pooled
length is +2.15, +5.27, +3.91 and +3.91 points.

The tier that wins the reference budget is stable across seeds. The same tier at
seeds thirteen and seven wins 87.60 and 88.87 percent, which is 5.57 and
8.84 points above the same-seed anchor and 2.69 and 3.96 points above the
ninety eight thousand pair arm. The three seeds span 87.60 to 88.87 percent.
The repetition control reads the same seven hundred and sixty nine human pairs
thirteen times and wins 80.62 percent, 6.15 points below the cross-stage arm
at the same preference step count, so steps on a repeated human set do not
reproduce the cross-stage level.
The five hundred and seventy six tier at seed thirteen wins 84.96 percent, 2.93 above its same-seed anchor and 0.05 from the ninety eight thousand pair arm, so that tier stays level with the reference at both seeds.

## The preference-stage dose

An arm holds the synthetic supervised set at 9,800 and raises the human
preference set to 2,048 pairs, which costs 2.8 thousand dollars. It wins
53.17 percent [51.01, 55.33], which is 25.78 points below the same-seed
anchor and 2.64 points above the 769 pair arm (p = 0.011), so a set
nearly three times the reference tier stays at the level of the base model.

An arm at 4,096 human preference pairs, five times the reference tier and
5.4 thousand dollars, wins 60.79 percent [58.66, 62.88]. It is 7.62
points above the 2,048 arm (p = 6.2e-12), 10.25 above the 769 arm
(p = 3.0e-20), 18.16 below its anchor and 24.12 below the 98k reference
at five times its cost, and 25.98 below the cross-stage arm at the same
supervised set. Scale therefore lifts the preference-stage arm by about ten
points over the range and the stage still separates the arms by more than
twenty points.

## Mixing within a stage

The mixed supervised arm buys the same pools as the cross-stage arm (769 human
and 9,800 synthetic pairs, 1,099.66 dollars) and reads both at the
supervised stage, with the synthetic preference stage unchanged. It wins 69.29
percent [67.25, 71.25], which is 9.67 below the same-seed anchor
(p = 4.7e-18), 15.62 below the 98k reference and 17.48 below the
cross-stage arm of the same purchases (p = 1.1e-55), and 17.04 above the
synthetic supervised-only arm. Adding the synthetic rows to a supervised set
that already carries the human rows therefore costs more than it buys.

The mixed preference arm buys the same pools (1,091.82 dollars) and reads
both at the preference stage. It wins 77.98 percent [76.13, 79.72], which
is 0.98 below the same-seed anchor (p = 0.30, level), 6.93 below the 98k
reference, 8.79 below the cross-stage arm (p = 8.6e-19), 27.44 above the
human-only preference arm, and 8.69 above the mixed supervised arm
(p = 1.1e-15). Neither mixture reaches the cross-stage arrangement, the
preference-stage mixture comes closer, and a mixture buys at most the level of
the source that dominates it.

## Budget line, same-purchases stage contrast, training time (2026-12-10)

Contrasts of the six budget-line arms against the 98k reference on the same
prompts, written by `experiment/budget_contrasts.py` to
`budget_contrasts.json`.

- 384 + 49k: 79.20, -5.71 points, discordant 177 and 294, p = 7.8e-8
- 640 + 16.5k: 88.72, +3.81, 215 and 137, p = 3.8e-5
- 692 + 9.8k: 86.08, +1.17, 190 and 166, p = 0.22
- 576 + 24.6k: 85.64, +0.73, 192 and 177, p = 0.47
- 769 + 49k: 88.96, +4.05, 206 and 123, p = 5.5e-6
- 769 + 9.8k: 86.77, +1.86, 199 and 161, p = 0.051

The same purchases read at the two stages, 769 human and 9,800 synthetic
pairs for the same dollars, give +36.23 points for the supervised-stage
assignment, discordant counts 795 and 53, p = 8.1e-171.

Training hours, from the runtime that the trainer writes to `out/*.csv`: anchor
0.9 + 1.1 (2.0 h), 98k reference 9.4 + 10.9 (20.3 h), cross-stage 769
0.07 + 1.1 (1.2 h), 692 0.07 + 1.1 (1.2 h), 640 + 16.5k 0.07 + 1.9
(1.9 h), 576 + 24.6k 0.06 + 2.8 (2.8 h), mixed supervised 1.0 + 1.1
(2.1 h). Every arm also runs one generation pass and one judge pass over the
same 2,048 prompts.
