# Cities & Knights headroom by decision category (oracle substitution)

Status: **pre-registered**, 2 December 2026. This section was committed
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

(Pending.)
