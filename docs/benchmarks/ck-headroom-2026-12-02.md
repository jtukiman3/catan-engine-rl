# Cities & Knights headroom by decision category (oracle substitution)

Status: **official runs complete**, 2 December 2026 (pre-registered). This section was committed
(cb1cd94) before any official game was played. Branch `ck-headroom`; nothing is
promoted.

Amendment before results (same day): an early Codex review found two defects
while the first arm was ~15 minutes in. The partial run was stopped and deleted
unread, both were fixed, and all five arms were restarted from scratch with
the design otherwise unchanged: (a) `displace_knight` was missing from the
knight category; (b) during a progress choice every queued seat was exempt
from re-sampling, keeping hidden cards; now only what the choice shows the
actor is kept (the Master Merchant target's materials, the Spy target's
progress cards).

## Question

Weight tuning of the C&K Builder is exhausted, metropolis focus was null, and the
levers that worked were narrow (learned setup +8.7pp, scored progress cards
+15pp, Aqueduct need-picks +4.0pp). Before building anything new: **which
decision types still have headroom?** For each category we let a stronger but
slower decider overrule the room Builder on that category only, and measure
how much the win rate moves.

## Design

Baseline: `builder_models.ck_room_builder` (learned setup + checkpoint Builder +
Aqueduct need-picks), the Base + C&K room bot.

Hybrid (`src/catan_engine/ck_headroom.py`, `HybridPolicy`): the room Builder
everywhere, except that at decisions where at least one legal action belongs to
the arm's category, Builder rollouts may overrule it.

| Arm | Category | Legal-action types |
|---|---|---|
| `hybrid_build` | 1. main build/buy | build_city, build_settlement, build_route, build_wall, improve_city (action phase) |
| `hybrid_trade` | 2. bank trades | maritime_trade |
| `hybrid_knight` | 3. robber + knights | move_token, steal, build_knight, activate_knight, promote_knight, move_knight, displace_knight, chase_token, retreat_knight |
| `hybrid_progress` | 4. progress-card play | play_progress (roll or action phase), commercial_harbor_offer, Road Building's free routes |
| `hybrid_forced` | 5. discards / forced choices | discard, choose_city_loss, choose_aqueduct, progress_choice, discard_progress, choose_progress |

Knight purchases (build/activate/promote) sit in category 3, not 1, because
the brief puts "knight actions" there; category 1 is the non-knight economy.

**Decider: Builder rollouts, not `expansion_mcts.SearchPolicy`.** SearchPolicy
searches only own-turn construction and bank trades (its SAFE set) and returns
every robber, knight, progress-card and forced decision to the Builder, so it
could not test categories 3–5 at all, and it is ≈ the room Builder overall
(−0.8pp) at ~9x the cost. Rollouts treat all five categories the same way and
are the decider that found Seafarers' tempo headroom (+6–11pp).

Decision rule (same for every arm):

- Candidates: the Builder's choice; if that choice is in the category, the
  Builder's best action *outside* it ("do less of it"); then the Builder-ranked
  best actions of the category, up to 4 in total. Count-based choices (discard,
  Saboteur/Wedding give, Master Merchant take) are expanded into concrete card
  sets ranked by the Builder's own target valuation (`_Context.target_value`).
- Each candidate is played on 4 determinizations, then Builder self-play (all
  seats) for 2 rounds; common random numbers across candidates.
- Leaf value: `expansion_mcts.public_value` (10 = 1 VP; score, production,
  improvements, metropolis race, barbarian exposure, hand, route race) minus
  0.5 × 10 × best rival's true VP; ±50 for a finished game.
- The best mean replaces the Builder's choice only if it beats it by more than
  2.0 units (0.2 VP) per determinization.
- Immediate wins are played as the Builder finds them (no search).

**Information.** Rollouts start from the live game (the env is bound to the
hybrid by `headless.play_game`), so the position's structure is exact.
Hidden information is re-sampled per determinization from what the seat could
know: opponents' resources + commodities are pooled and re-dealt by public hand
counts; progress decks are reshuffled with opponents' cards of the same track
(opponents keep their public per-track counts); the dice stream is re-seeded.
Only what a pending progress choice shows the acting seat (the Master
Merchant target's materials, the Spy target's progress cards) is kept. So the oracle's advantage is search, not clairvoyance —
except that the random re-deal is *less* informed than a careful card counter.

**Caveat on what "headroom" means here.** A positive arm says "better choices in
this category, as judged by 2-round Builder rollouts, win more games". A null
arm does not prove the category is optimal: the rollout decider may be too
myopic (2 rounds) or the leaf value miss what matters there. Negative arms are
possible and mean the decider is worse than the Builder's rule in that category.

## Evaluation (pre-registered)

- Five specs `experiments/specs/ck-headroom-{forced,progress,trade,build,knight}-2026-12-02.json`
  (written by `scripts/ck_headroom_specs.py`): each 2 hybrid seats vs 2
  `ck_room_builder`, 4 players, all 4 seat rotations, random boards, shared
  board seed 2026120201 (every arm plays the same boards), 13 VP, paired turns,
  rust backend. **80 boards × 4 = 320 games per arm; the knight arm (costliest,
  ~2.5x per game in the smoke run) 60 boards × 4 = 240 games.** Sized from a
  smoke run to finish in ~5–6 h on 3 workers.
- **Primary statistic per arm:** hybrid win share − control win share (per
  seat-game, the two share every game), 95% board-clustered bootstrap (10,000
  draws, `scripts/ck_leaks_compare.py RUN hybrid_<arm> ck_room_builder`).
- **This is an exploratory ranking**, five comparisons. Report every arm. An arm
  "shows headroom" if its CI lower bound is above 0; with five arms, one such
  arm at ~+4pp could be chance (family-wise ~23% chance of at least one false
  positive at 95%), so a Bonferroni view (98.99% CI, i.e. 0.5%–99.5% quantiles)
  is reported alongside, and the ranking by point estimate is the main output.
- **Secondary, per arm:** decisions with a category action legal, decisions
  searched, override rate (hybrid choice ≠ Builder choice), overrides by the
  Builder's action type, overrides into/out of the category, search seconds per
  game (from each row's `policy_reports`); game length; truncations/errors.
- **Recommendation rule:** recommend for a targeted fix the 1–2 categories with
  the highest point estimates among those whose CI excludes 0, or, if none
  does, the highest point estimates with a positive point estimate and a high
  override rate, flagged as weak evidence.
- Nothing is promoted; no room default changes.

## Results

Official runs 2 December 2026, 01:22–05:08 (3.8 h on 3 workers, sharing the
machine). Run directories `work/ck-headroom-20261202/runs/<arm>` (not
committed); `python scripts/ck_headroom_compare.py work/ck-headroom-20261202/runs`.
Integrity: 1,520 games, all completed (0 truncated, 0 errored, box scores
verified); no live-game mismatches, no unbound seats, no illegal
determinizations.

### Primary: win-share excess, hybrid − room Builder (board-clustered bootstrap)

| Rank | Arm | Games | Hybrid | Control | Excess | 95% CI | Bonferroni 99% CI |
|---|---|---|---|---|---|---|---|
| 1 | **progress** (4) | 320 | 28.0% | 22.0% | **+5.9pp** | **[+1.6, +10.3]** | **[+0.6, +11.6]** |
| 2 | forced (5) | 320 | 26.1% | 23.9% | +2.2pp | [−2.2, +6.6] | [−3.4, +8.1] |
| 3 | knight (3) | 240 | 25.8% | 24.2% | +1.7pp | [−3.8, +7.1] | [−5.4, +8.8] |
| 4= | trade (2) | 320 | 25.5% | 24.5% | +0.9pp | [−3.4, +5.3] | [−4.7, +6.6] |
| 4= | build (1) | 320 | 25.5% | 24.5% | +0.9pp | [−2.8, +4.7] | [−4.1, +5.9] |

Only the progress-card arm shows headroom, and it survives the Bonferroni
correction for five arms. Every point estimate is ≥ 0 (the rollout decider
never hurt), but four of five intervals include 0. Mean game length is
82–84 turns in every arm.

### Secondary: how much the decider was used (per hybrid seat-game)

| Arm | Category decisions | Searched | Overruled | Override rate | into / out of category | Search s |
|---|---|---|---|---|---|---|
| progress | 21.0 | 21.0 | 7.3 | 35% | 1.8 / 3.0 | 11.7 |
| forced | 13.9 | 11.7 | 5.1 | 43% | – | 8.4 |
| knight | 44.9 | 43.4 | 11.5 | 27% | 6.9 / 2.1 | 21.9 |
| trade | 22.3 | 22.1 | 8.0 | 36% | 4.8 / 1.6 | 14.2 |
| build | 22.6 | 22.5 | 5.1 | 22% | 1.8 / 2.2 | 10.2 |

"into" = the Builder chose something outside the category and the hybrid
played a category action instead; "out of" = the Builder chose a category
action and the hybrid played the best non-category action instead.

Overrules by the Builder's own choice, top entries:

- **progress**: play_progress 3,155 of 8,872 searched (36%), activate_knight
  385, build_route 259, improve_city 175, commercial_harbor_offer 147 of 443.
- **forced**: choose_aqueduct 1,427 of 3,172 (45%), progress_choice 852 of
  2,292, discard 561 of 1,192 (47%), choose_progress 319 of 614,
  choose_city_loss 19 of 122.
- **knight**: activate_knight 1,175 of 4,442, play_progress 1,045, end_turn
  772 of 3,231, move_token 539 of 1,277 (42%), steal 260 of 969.
- **trade**: maritime_trade 2,064 of 5,295 (39%), play_progress 1,262.
- **build**: build_route 809 of 2,602, improve_city 640 of 4,316,
  build_settlement 387 of 1,334.

High override rates do not track win-rate gains: the forced arm overruled the
Builder most often (43%, including nearly half of the Aqueduct picks and
discards) for +2.2pp, the trade arm 36% for +0.9pp. Many overrules are
between near-equivalent options.

**What the progress arm changed.** Card-level box scores (640 hybrid vs 640
control seat-games): draws per seat-game are equal, and the hybrid plays
*slightly fewer* cards (12.4 vs 12.8 per seat-game; lower play/draw share
notably for Wedding 0.79 vs 0.90, Medicine 0.68 vs 0.74, Master Merchant 0.78
vs 0.83, Crane 0.80 vs 0.85). Its overrules hold a card for later 3.0× and
play one ahead of a non-card action 1.8× per seat-game, and the rest change
*which* card or target (hex, victim, resource) the Builder picked. The study
does not separate timing from targeting; that is the next measurement.

## Recommendation

1. **Progress-card play (category 4): build a targeted fix.** It is the only
   category with demonstrated headroom (+5.9pp [+1.6, +10.3], Bonferroni-
   robust), even after the +15pp scored-card work. First instrument the
   overrules (timing — hold vs play now — versus card/target choice per card
   type) from the hybrid's choices, then encode the dominant pattern as a
   Builder rule (as Aqueduct need-picks were), since the rollout hybrid itself
   costs ~12 s per seat-game.
2. **Discards / forced choices (category 5): second, low priority.** Highest
   point estimate of the rest (+2.2pp, CI includes 0) and the cheapest decider
   (8 s per seat-game). The `overnight-ck-stack` branch (discard/choices
   stack, +3.6pp) already targets this area; merging that is the sensible
   step here rather than new work.

Not recommended for now: main build/buy, bank trades, robber/knights — at
most ~+1–2pp even with 2-round rollouts overruling 22–36% of their
decisions. Caveat: a null here bounds what a myopic (2-round) Builder-rollout
decider can find, not all possible headroom; long-horizon plans (metropolis
races, barbarian defence timing) are outside its reach.
