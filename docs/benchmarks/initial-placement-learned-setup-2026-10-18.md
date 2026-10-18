# Learned setup placement vs current setup (initial placement, rung 2)

Date: 2026-10-18. Branch `initial-placement`. All seven head-to-heads were
official runs: `src/` was clean and the specs were committed. Not promoted.

## What was tested

`LearnedSetup` (`src/catan_engine/initial_placement_learned.py`) changes only
the two setup settlements. In C&K the second setup piece is a city, and the
city is placed by the same rule. For each setup piece it scores every legal
vertex with its mode's fitted win-model weights from the rung-1b conditional
logit, with the setup-position terms dropped. The features come from the same
extraction code that wrote the training rows. It takes the highest score.
Setup roads and ships, and every later decision, come from the unchanged room
Builder.

Each game is 4 players: 2 learned-setup seats against 2 current-setup seats
(the room Builder's own setup), under all seat rotations. Boards are seeded
random boards, the same way rooms now start. Board seeds are disjoint from all
training data. CIs are 95% board-bootstrap intervals. The expected win rate of
either arm is 25%.

The weights were fitted two ways:
- **fixedw**: the rung-1 data on the fixed shipped New Shores layout.
- **randomw**: new data on random New Shores boards, 4000 Seafarers and 2000
  combined games, made by the same exploring sampler.

## Results (learned − current)

| mode / weights | games | win rate | VP at round 19 | other |
|---|---|---|---|---|
| Base (base-builder) | 2000 | **+3.9pp** [+1.8, +5.9] | +0.24 [+0.15, +0.33] | |
| C&K (ck-builder) | 2000 | **+8.7pp** [+6.5, +11.0] | +0.39 [+0.24, +0.54] | cities lost to barbarians −0.08 [−0.11, −0.05] |
| New Shores, fixedw | 2000 | +6.6pp [+4.0, +9.1] | **−0.64** [−0.79, −0.49] | 78% of openings out of support |
| New Shores, randomw | 2000 | **+14.5pp** [+12.2, +16.8] | +0.58 [+0.43, +0.72] | reached a new island +19.6pp |
| Seafarers + C&K, fixedw | 1500 | +5.9pp [+3.1, +8.9] | +0.08 [−0.12, +0.27] | reached a new island −7.4pp; 61% out of support |
| Seafarers + C&K, randomw | 1500 | **+7.9pp** [+5.2, +10.6] | +0.30 [+0.11, +0.49] | reached a new island +3.1pp |
| Four Islands, NS randomw (transfer) | 1000 | **+15.8pp** [+12.3, +19.1] | +0.44 [+0.24, +0.64] | reached a new island +14.6pp |

"Out of support" is the share of the learned arm's openings with a resource
above the 99th percentile of that resource in the training data. Every
randomw and Base/C&K arm stayed between 2.5% and 4.8%, about the same as the
current setup.

Full per-run tables: [`all.md`](initial-placement-learned-setup-2026-10-18/all.md).

## Readings

- **The learned setup wins in every mode.** It also scores more VP by round 19
  in every mode, except where the weights came from the wrong board
  distribution.
- **Fixed-board weights do not transfer to random boards.** They encode New
  Shores' grain- and ore-poor home island. On random boards they chase ore and
  grain far outside the training range. They still win more, but they are
  slower: −0.64 VP at round 19 on New Shores, and fewer islands reached in the
  combined game. Use randomw.
- **Random New Shores weights** (log-odds per pip): ore 0.28, grain 0.23,
  lumber 0.10, wool 0.07, brick 0.05. Island distance is −0.25 per route step
  [−0.28, −0.21]. On the fixed board wool was negative; on random boards it is
  positive but still below grain and ore. The Seafarers-specific signal is
  being close to another island, not lumber or wool pips as such. The sea
  access flag is negative (−0.15), probably because coastal vertices touch
  fewer land hexes.
- **The New Shores randomw weights carry over to Four Islands**
  (+15.8pp, +14.6pp islands reached). A per-map refit may not be needed for
  Seafarers.
- **C&K**: the learned setup also loses fewer cities to barbarians.
- **Combined** gains the least among the randomw arms, and island reach barely
  moves.

## Caveats

- **These gains are measured against the current setup at the same table.**
  Part of a head-to-head gain can come from taking the good spots before the
  other arm. Against four learned seats, or against humans, the gain could be
  smaller.
- **The weights are fitted to the room Builder's play after setup.** The rung-1
  MCTS sensitivity check found the same resource order under MCTS, but no
  learned-setup head-to-head under MCTS was run.
- **The first settlement is scored alone**, with no planning of the second.
  Sea access and island distance are measured when the settlement is placed;
  training measured them at the end of setup.
- **Setup routes are unchanged.**

## Possible next steps

1. A promotion decision, per mode, for the room default (the user's call).
   Base, C&K and Seafarers + C&K would use their own weights; Seafarers maps
   would use the New Shores randomw weights.
2. A robustness check with four learned seats, and with MCTS after setup.
3. A setup-route arm that uses the learned island-distance term.
