# C&K progress cards: from rollout headroom to a Builder rule

Status: **official runs complete: PASS** (4p +3.3pp [+2.2, +4.4]; 3p guard +3.9pp [+2.2, +5.7]), 2 December 2026, pre-registered (dd2e5c5). The diagnosis and the
pre-registration below were committed before the official runs. Branch
`ck-progress-rule` (from `ck-headroom`). Nothing is promoted.

Follows `ck-headroom-2026-12-02.md`: the progress-card hybrid (Builder rollouts
overruling only progress-card decisions) beat the room Builder by +5.9pp
[+1.6, +10.3].

## Diagnosis: what the progress hybrid overruled

**Data.** `hybrid_progress_logged` logs every searched decision (Builder choice,
candidates, rollout means, hybrid choice). Spec
`experiments/specs/ck-progress-diagnosis-2026-12-02.json` replays the official
arm: 320/320 games have the same winner, so this is the measured +5.9pp run.
Analysis: `scripts/ck_progress_diagnosis.py`. 640 hybrid seat-games; 13,405
decisions searched; 4,655 overruled (7.3 per seat-game).

| Pattern | Overrules | Per seat-game | Share |
|---|---|---|---|
| **hold**: Builder plays card X, hybrid does something else | 1,848 | 2.89 | 40% |
| **target**: same card, other hex/player/resource/dice | 1,135 | 1.77 | 24% |
| **play**: Builder plays no card, hybrid plays one | 935 | 1.46 | 20% |
| other: Road Building routes, Commercial Harbor offers | 565 | 0.88 | 12% |
| swap: a different card | 172 | 0.27 | 4% |

**Timing (hold/play, 60%) looks like near-ties, not a rule.** Holds are spread
over every card at about 20–30% of the Builder's plays. The hold rate does not
move with what is held (1–4 cards: 21%, 21%, 21%, 21%), barbarian distance
(18–24%), game stage, or what the alternative is (end_turn 25%, trade 19%,
route 20%, improvement 14%). Most holds just end the turn with the card
(Merchant → end_turn 173, Alchemist → plain roll 108). "Play" overrules mostly
replace a knight activation (Merchant, Warlord, Spy instead of
activate_knight). The rollout mean gain of the chosen action over the Builder's
is 0.83–0.94 VP in *every* pattern. That uniformity is the signature of
best-of-four selection on noisy means (winner's curse), so it cannot rank the
patterns by value.

**Target choices: two cards stand out.** Overrule share of the Builder's
plays: Resource Monopoly 36% (245 of 684), Bishop 32%, Trade Monopoly 27%,
Deserter 27%, Spy 20%, Merchant 12%. A probe
(`scripts/ck_progress_probe.py`, 120 fresh games, 566 Resource Monopoly /
Trade Monopoly / Bishop decisions) recorded public features of every candidate:

- **Resource Monopoly.** Rivals hold on average only 2.9 cards of the resource
  the Builder names, and none in 13% of plays. The Builder ranks by its own
  shortfall plus rival *production*, and ignores the rivals' *holdings*, which
  are exact public information: supply − bank − own hand. Target overrules
  went to a resource rivals hold more of 61 times and less 23 times. Across all
  candidate pairs, the one rivals hold more of has the higher rollout mean
  465 / 715 (65%).
- **Trade Monopoly.** Same pattern: 25% of the Builder's plays take a commodity
  no rival holds. Overrules went to more-held 32 times, less-held 14 times;
  pairwise 245 / 367 (67%).
- **Bishop.** No public feature separates the hybrid's choices. Block value,
  victims, victim cards and victim scores all agree with the rollout means only
  45–62% of the time. Treated as noise.

**Conclusion.** The clearest above-noise pattern is the monopoly target. It is
a small share of overrules (Resource + Trade Monopoly targets: 347 of 4,655,
7%; with their holds about 10%). So even a perfect fix is expected to recover
only part of the +5.9pp. The timing overrules (60%) show no usable regularity
in this data. Encoding them would need a value model, not a rule.

## The rule: `monopoly_policy='holdings'`

`ExpansionBuilder(monopoly_policy='holdings')`. The default is `'legacy'`, which
leaves behaviour unchanged. The rule is in `expansion_cards.monopoly_take` and
`monopoly_bonus`.

- **Take:** cards the monopoly can take = min(rivals' exact holdings of the
  material, Σ over rivals of min(cap, their public hand count)). The cap is 2
  per rival for Resource Monopoly and 1 for Trade Monopoly.
- **Template bonus** (replaces need + rival production): taken cards a purchase
  target is short of count 1 each; the rest count 0.25 each (about a card at a
  4:1 bank rate).
- **Holding:** if the card can take nothing, it scores −1 and is kept. The
  exception is a hand at the 4-card progress limit, where it is played as
  before rather than forcing a discard.

Arm: `builder_models.ck_room_builder_monopoly` = the room Builder (learned
setup, Aqueduct need-picks) + `monopoly_policy='holdings'`. Tests:
`tests/test_ck_monopoly.py`. They cover the take caps, holdings preference,
holding when empty, the progress limit, Trade Monopoly, invalid option, and
that the same factory without the option plays a full game exactly like
`ck_room_builder`.

## Pre-registered evaluation

- **Primary.** `experiments/specs/ck-monopoly-4p-2026-12-02.json`:
  `ck_room_builder_monopoly` × 2 vs `ck_room_builder` × 2, 4 players, 1000 fresh
  random boards × 4 rotations = 4000 games, seed 2026120210, rust backend, 4
  workers. Statistic: arm − control win share per seat-game, 95%
  board-clustered bootstrap (10,000 draws, `scripts/ck_leaks_compare.py RUN
  ck_room_builder_monopoly ck_room_builder`). **PASS if the CI lower bound is
  above 0.**
- **Guard (3 players).** `experiments/specs/ck-monopoly-guard3p-2026-12-02.json`:
  arm × 1 vs `ck_room_builder` × 2, 600 boards × 3 rotations = 1800 games, seed
  2026120220. Guard holds if the CI lower bound is above −3pp.
- **Secondary.** Resource/Trade Monopoly plays per seat-game and their
  play/draw share, from the box scores. Expected size: small, because about
  1.6 monopoly cards are drawn per seat-game.
- Nothing is promoted.

## Results

Official runs 2 December 2026, 06:04–06:22 (4 workers). Run directories
`work/ck-progress-rule/runs/` (not committed). Integrity: 4000 + 1800 games,
all completed, 0 truncated, 0 errored, all box scores ok.

**Primary (4 players): PASS.** `ck_room_builder_monopoly` 26.7% (2133 / 8000
seat-games) vs `ck_room_builder` 23.3% (1867 / 8000): **+3.3pp [+2.2, +4.4]**
(board bootstrap, 1000 boards).

**Guard (3 players): holds, and is positive.** Arm 35.9% (647 / 1800) vs
control 32.0% (1153 / 3600): **+3.9pp [+2.2, +5.7]** (600 boards).

Secondary, per seat-game (arm / control):

| | 4p arm | 4p control | 3p arm | 3p control |
|---|---|---|---|---|
| Mean final VP | 8.52 | 8.26 | 9.22 | 8.93 |
| Resource Monopoly drawn / share played | 1.15 / 96% | 1.13 / 96% | 1.11 / 97% | 1.09 / 98% |
| Trade Monopoly drawn / share played | 0.57 / 95% | 0.56 / 96% | 0.54 / 95% | 0.56 / 96% |

Mean game length 86.7 turns (4p), 80.6 (3p). The arm plays its monopolies just
as often. The "hold when nothing to take" branch changes timing only slightly;
the gain comes from *what* the cards take. The box score does not record cards
taken per play, so that is inferred, not measured.

**Reading.** One public-information fix to two cards recovers +3.3pp, more than
half of the rollout hybrid's +5.9pp, at Builder speed. That is larger than the
7–10% share of overrules suggested. Monopolies are decisive when they hit, and
the legacy rule often named a resource nobody held.

## Follow-up after Codex review: estimated take (pre-registered before its run)

Codex (review against `ck-headroom`) pointed out that the `'holdings'` take,
min(total, Σ per-rival caps), is an **upper bound**. Six ORE all in one hand
yield 2, not 6, so the rule can rank a concentrated material above a spread
one that takes more. The evaluated `'holdings'` rule is kept unchanged (its
docstring now says "upper bound"). A variant `monopoly_policy='expected'`
estimates the split instead. Each held copy is in rival *i*'s hand with
probability proportional to *i*'s public hand count, and the take is
Σᵢ E[min(capᵢ, Binomial(total, pᵢ), handᵢ)]. Everything else is the same.

- Spec `experiments/specs/ck-monopoly-expected-4p-2026-12-02.json`:
  `ck_room_builder_monopoly_expected` × 2 vs `ck_room_builder` × 2, 4 players,
  1000 fresh boards × 4 = 4000 games, seed 2026120230. Same statistic. **PASS if
  the CI lower bound is above 0.**
- To choose between the two variants: prefer `'expected'` only if its point
  estimate is at least as high as `'holdings'`' +3.3pp, since it is the more
  correct model. Otherwise keep `'holdings'`. The two runs use different boards,
  so this compares point estimates, not a head-to-head test.

**Result: PASS.** 4000 games, all completed, 0 errored.
`ck_room_builder_monopoly_expected` 26.6% (2124 / 8000) vs `ck_room_builder`
23.5% (1876 / 8000): **+3.1pp [+2.0, +4.2]** (1000 boards). Its point estimate
is below `'holdings'`' +3.3pp, so by the rule above **`'holdings'` stays the
recommended variant**. The two are statistically indistinguishable, and the
gain does not depend on modelling the per-rival split. What matters is
naming a material rivals actually hold.

## Recommendation

Promote `monopoly_policy='holdings'` into the Base + C&K room Builder
(`builder_models.playable_builder`, C&K mode). That is the user's decision;
nothing is changed here. It is also worth checking the same option on the
combined (Seafarers + C&K) room, which is unmeasured. The remaining progress
headroom (about 2.6pp) sits in timing overrules that showed no simple
regularity. A value model, or the hybrid's logs as training data, would be
the next step there, not another hand rule.
