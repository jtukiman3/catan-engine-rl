# Post-game stats: a box score for every game

Status: Milestone 1 (headless runs and archives) and Milestone 2 (the web
"Game results" dialog) are built. The experiment records (metric groups 12-17
below, for docs/EXPERIMENTS.md) are built on branch `experiment-framework`. The design was approved on 2026-10-05 (user
goal: "develop post game evaluator for headless and game UI") and amended after
a Codex design review the same day.

## Why

Bot comparisons used to report win rate, mean final VP and turns
(`headless.summarize`, A-series experiment scripts). That says how often a bot
wins but not how. The box score answers questions like these:
- Did it win efficiently or on lucky dice?
- Did it throw cards away on 7s?
- Did it lean on 4:1 bank trades?
- Did the robber starve it?
- Where did its VP come from?

Behaviour problems such as "the Seafarers bot never sails" (A35) should show up in
routine reports. They should not need a one-off audit.

## Architecture

`src/catan_engine/game_stats.py` holds one analyzer. Engine and bot code are
untouched, so frozen experiment fingerprints stay valid.

- **`GameRecord.board_seed`.** A seeded random board (base, or 3-4 player New Shores / Four Islands; `SeafarersGame(board_seed=...)`)
  is part of the game: it comes from the replay record, rebuilds the board on
  replay and is in the record key only when set (older keys are unchanged).
  Such records also name their `board_algorithm`; a record made by another
  algorithm is `unsupported` rather than silently replayed on another board.
- **`analyze(record) -> box_score`.** It re-executes a recorded game in the
  Python engine on its own game instance. A causal reducer turns every card
  movement into ledger entries (see below) and derives the box score from them.
  It returns `status: "ok" | "unreproducible" | "unsupported" | "error"`. It
  never returns numbers for a game it could not reproduce. `error` means an
  analyzer bug; it never stops a batch.
- **`analyze_position(game, decisions)`.** The same reducer over a copy of any
  position (tests, edited or restored games). Nothing is verified, and ledger
  conservation starts from the position's hands.
- **`aggregate(box_scores) -> report`.** Groups seat-games by policy label. It
  reports n, mean, median, p10 and p90 per metric, a winners-vs-non-winners split,
  VP-source shares (all seat-games and wins only), and win rate split by luck
  (luck ≥ 1 vs < 1). Completed games form `policies`. Truncated games are
  censored and form a separate `truncated_policies` stratum.
- **`format_report(report) -> str`.** Terminal tables.
- **Record adapters (`load_records(path)`).** Each adapter produces a
  `GameRecord`: scenario, player count, seed, rules and options (C&K, target
  score, domestic trade, turn rule, random desert, friendly robber, random
  start), the engine that made it, the ordered decisions, seat labels, and the
  expected outcome used for verification. Supported inputs:
  - `SeafarersEnv.replay_record()` and `RustSeafarersEnv.replay_record()` JSON
    (`decisions`). Bare records carry no labels; seats are labelled `seat-N`.
  - `headless run --output` directories: `games.jsonl` rows with `replay_file`
    (from `--save-replays`). Experiment directories (`experiments run`) are read
    the same way: `games.jsonl.gz` rows with gzip `replay_file`s. The row's `seats` is already the rotated seating
    and is used as is. A row saved without its replay contributes its stored
    `stats`. A row with an `error` is excluded even if its replay prefix is valid.
  - Benchmark session dirs (`manifest.json` + `replay.json` + `summary.json`).
    Labels come from the manifest's per-seat policy entries.
  - Native experiment trace archives (gzip JSON rows with
    `trace=[[player, action], ...]`, `seed`, `winner` and `turns`). A file may
    hold one row, a list of rows (evaluation files) or a training batch with
    rows under `games`. Two runner layouts are known:
    - Scenario layout (`scripts/benchmark_*`): `scenario`, `ck`,
      `final_state_hash`, and `players` or `lineup` are all required. If one is
      missing, the row is `unsupported`.
    - Mode layout (`scripts/experiment_expansion_*`): `mode` (`seafarers`,
      `cities_knights` or `combined`) names the ruleset. As in that runner's own
      replay, a missing player count means 3 and the state hash is optional.

    Both runners built `RustGame(SeafarersGame(scenario, players, seed,
    cities_knights=ck, domestic_trade=False))` with paired turns, the scenario
    target and a 3000-decision cap. The adapter applies that convention
    explicitly; explicit keys in a row override it. Without a lineup the focal
    `arm`/`kind` is labelled and the other seats are `rival`.
  - A decision may also be an injected roll `{"player", "roll": [d1, d2], "event": ...}`.
    These come from test-mode chosen dice in the web room.

  Directories are searched recursively. A record loaded twice (the same
  canonical source path, or a benchmark's flat replay next to its labelled
  session copy) is analyzed once. Distinct archive entries that contain an identical game, such as one
  experiment task per focal seat, are all kept, because the experiment counted
  them separately. The report counts them as `repeated_games`.
- **Verification.** After re-execution the analyzer compares the replay with
  everything the record knows: decision count, winner, turn, true final scores,
  and the focal seat's island bonus (trace archives).
  - Python records: also the full `SeafarersEnv` state fingerprint.
  - Native records: the native engine replays the record first and must match its
    native fingerprint (replay records) or `sha256(native.state())` (trace
    archives). Then the Python replay's winner, turn, true scores, hands and
    buildings must equal the native end state. Headless native rows cross-check
    against the live native game instead.
  - If the native module is missing, or its build does not reproduce the
    archive's hash (an archive from another build), the native cross-check is
    skipped and the box score says why (`game.native_check`). The other checks
    still apply. Pass `--engine-root` to use the archive's own frozen build.

  Any mismatch makes the game `unreproducible`. The checks that ran are listed
  in `verified`.
- **Native games.** Native (Rust) games are analyzed by Python replay, because
  parity was verified. Archived games made with an older engine need
  `--engine-root DIR`, which points at a frozen copy such as
  `work/island-repairs-20261005/source` (a dir holding `catan_engine/` or
  `src/catan_engine/`). The CLI then analyzes in isolated subprocesses that
  import that copy's `catan_engine` and load the current `game_stats.py` into
  it; a second engine is never imported into the calling process. Treat an
  engine root as trusted code. A probe confirmed that A33 original-room
  Seafarers traces fail on the current engine ("illegal setup route"). A36
  current-engine traces replay in about 0.065 s and analyze in about 0.11 s,
  plus about 0.05 s for the native cross-check.

### The ledger: attribution must be exact

Each ledger entry is `(source, target, material, count, cause, episode, step,
turn, detail)`. `source` and `target` are a seat, `bank` or `commodity_bank`.
Materials are the five resources and the three C&K commodities. A steal is one
entry from the victim to the thief; a bank trade is one entry to the bank and
one from it.

The core invariant is **ledger conservation**, checked on every step: the
entries must explain every change of every hand and of both banks. Whatever
they cannot explain becomes an `unattributed` entry. `unattributed_cards` (seat
side) and `bank_unattributed_cards` must be zero; the tests assert that across
random games in base, Seafarers (incl. fog and gold), C&K and combined, at 3–6
players. Across the whole game, the starting hand plus all entries must equal
the final hand (`game.reconciled`).

Causes come from the engine, never from the action name alone. Action types
and `visibility.transition_facts` are not causal (`transition_facts` repeats
dice on later steps and its public-action set is a visibility policy). The
reducer wraps a few helpers on its **own replay instance** only: `_resolve_roll`,
`_produce`, `_grant_initial_resources`, `_discover_from_ship`,
`_begin_discovery_gold`, `_steal_random_material`, `_draw_progress` and
`_resolve_barbarian_attack`. Each wrapper only reads state and calls the
original. The wrappers are removed before any fingerprint check. If a target is
missing (an older engine), the game is `unsupported`. Other causes use the
pre-step state (`pending_token`, `pending_trade`, the pending progress choice,
the trade rate) and the action's parameters, and are then checked by the
conservation test.

**Episodes** group consequences with their origin:
- `roll-N` for each dice roll. It covers production, postponed C&K production,
  gold choices from the dice, Aqueduct picks, discards on a 7 and the robber
  move and theft after it.
- `card-STEP-CARD` for each development or progress card play. It covers
  Knight moves and thefts, Road Building and Diplomat routes, progress-card
  choices, and Commercial Harbor exchanges (credited to the card owner, though
  the target submits the choice).
- `step-N` for anything else, such as a build, a bank trade or a player trade
  (proposal and acceptance share the proposal's episode). Fog discoveries also
  use the episode of the ship build or move that revealed them.

Known traps, all covered by hand-built tests:
- **C&K postponed production.** A roll resolves the event die first. A colour
  event can draw several progress cards (including auto-VP Constitution and
  Printer) and then produce in the same step. A barbarian attack (city losses,
  tied Defender choices) or forced progress discards postpone production. It
  then lands on the last `choose_city_loss`, `choose_progress` or
  `discard_progress` step, still in the roll's episode. A city lost to the
  barbarians is a settlement when its roll produces.
- **Gold** arrives on `choose_gold` steps with an origin: `production_gold`
  (dice) or `discovery_gold` (Seafarers fog). Gold is not reserved; each chooser
  gets `min(entitlement, resource bank left)`, so later claimants can miss.
- **Aqueduct** is its own cause, even when it completes a roll episode.
- **Alchemist** is both a card play and a (chosen) roll.
- **Bishop** is one robber placement plus one theft entry per victim.
- **Monopolies** (base, and the capped C&K Resource/Trade Monopoly) are one
  coercive entry per victim.
- **Merchant Fleet** changes rates only; later bank trades carry the rate's reason.
- Setup grants, fog discoveries, Irrigation/Mining, Year of Plenty, Medicine,
  Crane, Saboteur, Wedding, Master Merchant and Commercial Harbor each have a cause.
- **Awards** (`_update_awards`) can change for any seat after any action, so VP
  and award ownership are compared for every seat after every step.

### Production waterfall

The waterfall is measured when the engine actually produces, after any city loss:

`expected` (ex-ante: pips/36 × yield on the board at each roll, robber ignored,
summed over every roll including 7s) → `nominal` (production-time yield for the
number rolled, robber ignored) → minus `blocked` (robber hex) → minus `shortage`
(bank could not pay) → `produced`.

Each roll is checked separately, per seat and material (resources, commodities
and `GOLD` entitlement units): `nominal = blocked + shortage + produced`. Gold is
reconciled across the whole roll episode. A failure counts in
`waterfall_mismatches`, which the tests assert is zero.

The yield rule is shared with `headless.production`
(`game_stats.building_yield`). Settlement 1; city or metropolis 2; a C&K city
or metropolis on pasture, forest or mountains 1 resource + 1 commodity; gold
hexes give 1 or 2 entitlements. Each resource and commodity is resolved on its
own against its own bank. If demand fits, all claimants are paid. If not, a sole
claimant gets the remainder and several claimants get nothing. The pirate never
blocks production. Before the first barbarian attack, a C&K 7 still causes
discards but moves no robber.

## Metric catalog

All metrics are per seat per game unless marked [game]. Field names are those
in the box score JSON.

1. **Outcome and tempo** (`outcome`)
   - `won`; `vp` (true VP, at the cutoff for truncated games); `margin_to_winner`
     and `margin_to_best_rival` (null without a winner)
   - `own_turns`: normal turns, counted by rolls (Alchemist and injected rolls
     included); `special_turns`: paired or classic special-build turns; game
     `turns` and `rolls` [game]
   - `vp_level_turn`: first game turn at each VP total; `vp_after_round`: VP
     after 5, 10, 15, 20, 25, 30 and 40 complete rounds (a round = one roll per
     seat), taken just before the next round's first roll
   - `idle_turns`: own normal turns with no build, purchase, trade (bank, player
     or harbor) or card play
2. **VP sources at the end** (`vp_sources`, mutually exclusive)
   - settlements 1, cities 2, metropolises 4 each; Longest Road, Largest Army,
     VP development cards, new-island bonus, Defender of Catan, progress VP,
     Merchant. They add up to the engine's true score (checked).
   - `vp_source_first_turn`: first-ever acquisition turn of each source
   - `awards`: gains and losses of Longest Road, Largest Army, Merchant and
     each metropolis track separately
3. **Dice and luck** (`dice`)
   - dice-sum histogram [game]; `own_roll_histogram`; `chosen_rolls`
   - `start` (at the first roll): building count, total pips, distinct resource
     types (gold counts as one), ports, `coastal` (a starting building touches sea)
   - `waterfall` as above, plus `nominal_by_material` and `produced_by_material`
   - `luck` = nominal ÷ expected
   - `zero_production_rolls`: rolls (7s included) that paid you nothing
   - `gold`: entitled, received and missed gold by origin
4. **Blocking, separate from theft** (`blocking`)
   - `blocked_rolls`: rolls where your number came up on a hex you touch while
     the robber sat on it (once per seat and roll)
   - `cards_blocked`: by material, including commodities and `GOLD`
   - `roll_opportunities_exposed`: rolls made while the robber sat on a numbered
     hex you touch
   - `robber_placed_on_you`: times another player moved the robber onto a hex
     you touch (7, Knight, knight chase or Bishop); `pirate_placed_on_you`: the
     pirate next to your ships
   - `shortage_misses` (rolls) and `cards_missed_shortage` (by material);
     `shortage_by_bank` splits resource bank, commodity bank and gold
5. **Transfers between players** (`transfers`)
   - `random_theft`: robber, pirate and Bishop thefts made and suffered;
     `random_theft_origin` (after a 7, Knight card, knight chase, Bishop);
     `random_theft_cards` by material
   - `coercive`: Monopoly, Resource and Trade Monopoly, Wedding, Master
     Merchant (cards gained and lost)
   - `card_theft_spy`: progress cards taken by Spy
   - `forced_discards`: discards on 7 and Saboteur
   - `robber_moves` and `pirate_moves`
6. **Resource flow by cause and material** (`flow`)
   - `in` and `out`: every ledger cause by material; `initial_hand`, `final_hand`
   - `totals`:
     - `bank_created`: production, gold, setup, discovery, Aqueduct, Year of
       Plenty, Irrigation/Mining
     - `produced`: production plus dice gold only
     - `transfers_received`, `exchanged_in`, `throughput` (all cards in)
     - `spent`: all purchases, i.e. routes, settlements, cities, development
       cards, knights, walls and improvements
     - `forced_loss`: discards, Saboteur, random theft and coercion
     - `voluntary_trade_out`: cards given in bank, player and harbor trades
     - `unspent_inventory`: hand at the end or cutoff
7. **Trading** (`trading`)
   - `bank_by_rate`: trades, cards given and received, and `discount_saved` vs
     4:1, by rate and reason: `4:1`, `3:1`, `2:1 port`, `2:1 merchant`,
     `2:1 merchant_fleet`, `2:1 trading_house` (C&K commodities)
   - player offers made, accepted, rejected and cancelled; responses accepted and
     rejected; player cards given and received; Commercial Harbor exchanges
8. **Building** (`building`)
   - `counts` and `first_turn` per build type: paid `road`/`ship`, Road Building
     `free_road`/`free_ship`, `diplomat_road`/`diplomat_ship` relocations,
     settlements, cities (incl. Medicine), development cards, knights,
     promotions (incl. Smith), activations (incl. Warlord), walls (incl.
     Engineer), improvements per track, `ship_move`, setup pieces
   - `paid_routes` and `free_routes`; pieces on the board at the end
   - `new_islands` and `first_island_turn` (Seafarers); `fog_revealed`
   - `longest_route` at the end
9. **Inventory** (`inventory`)
   - `mean_hand_at_turn_end`; `turns_ending_over_limit` (over the 7-card
     discard limit, C&K walls included)
10. **Cards** (`cards`)
    - development cards bought by type, played by type, unplayed at the end;
      knights played
    - C&K: progress cards drawn by colour and by card, played, discarded and
      unplayed. Also `event_die` luck: draw opportunities, expected draws
      ((level + 1)/6 per opportunity), actual draws and Defender-tie draws.
    - C&K: knights built, promoted and activated, on the board and their
      strength. Also barbarian defence contributed, Defender awards,
      `city_loss_exposure` (lost attacks while you held a plain city), cities
      lost, improvement levels, metropolises and walls.
    - C&K knight usage (`cards.knights`): `moved`, `displaced_made`,
      `displaced_suffered` (Intrigue included on both sides), `retreats`,
      `chases` with `chases_by_token` (robber, pirate), `deserter_lost` and
      `deserter_gained` (a replacement knight placed after a Deserter play).
    - C&K `progress_value`, keyed by progress card, for cards the seat played
      or was hit by. Each row has `played`, `cards_gained` (Irrigation,
      Mining), `cards_taken` (Monopolies, Wedding, Master Merchant, Bishop,
      Spy), `cards_saved` (Medicine, Crane, Engineer, Smith, Warlord and Road
      Building at the engine's costs; Merchant and Merchant Fleet the
      `discount_saved` of their 2:1 trades), `cards_lost` (what the card took
      from this seat), `vp` (Constitution and Printer, counted as played when
      drawn; Merchant when held at the end) and `benefit` = gained + taken +
      saved. Card extras: `trades` and `discount_saved` (Merchant, Merchant
      Fleet), `produced` (Alchemist: what its roll paid this seat),
      `opponent_discards` (Saboteur), `exchanges` (Commercial Harbor),
      `strength_removed` / `strength_lost` (Deserter), `opponent_routes_removed`
      / `own_routes_removed` / `own_relocations` (Diplomat; a relocation is
      only counted when the free replacement route is built), `displaced` / `displaced_suffered`
      (Intrigue) and `pip_delta` / `pip_delta_from_others` (Inventor: the change
      in number-token pips on hexes this seat's buildings touch, one count per
      hex whatever the building, from own swaps and from other seats' swaps).
      The value is realised benefit inside the game, not a counterfactual.
      Game-wide, `game.inventor_swaps` lists every swap: turn, player, both
      hexes, their numbers before the swap and the pip change per seat (null
      outside C&K, like `barbarian_attacks`).
    - Report metrics: `knight_moves`, `displacements_made`, `knight_chases`,
      `inventor_swaps` (C&K only), `progress_value_<CARD>` (the seat's
      `benefit` for a card it played, null otherwise, so the mean is per
      playing seat) and `improvement_<track>_level`.
    - C&K `improvement_value`, keyed by track: `level`, `commodities_spent`
      (Crane-discounted plays included), `level_turns` (turn each level was
      reached within the record), `draws` (progress cards drawn from that
      track), `metropolis`, and the level-3 benefit: `aqueduct_cards`
      (Science), `trading_house_trades` and `trading_house_saved` (Trade),
      `mighty_promotions` (Politics).
11. **Efficiency** (`efficiency`)
    - `vp_per_turn` (VP ÷ own turns)
    - `bank_dependence` = cards given to the bank ÷ cards spent on all
      purchases (null when nothing was spent)
    - `forced_loss_share` = forced loss ÷ (bank-created + transfers received)

Experiment records (docs/EXPERIMENTS.md), computed during the same verified
replay, so they work on any replayable archive:

12. **Board** (`game.board`) [game]
    - `board_seed` (null for shipped layouts), `layout_hash` (sha256 of every
      land hex's id, terrain and number: the research scripts' land-only
      `board_fingerprint`, unchanged by Base's sea ring),
      land `hexes` as `[id, terrain, number]`, `ports`, `robber_hex`
    - `pips_by_resource`: number-token pips on each resource's hexes (gold as
      `GOLD`): the board's resource scarcity
13. **Placements** (`game.placements` [game], per setup pick in order; per-seat
    summary in `placements`)
    - each pick: `pick` (1..2n, snake order), `seat`, `vertex`, adjacent land
      `hexes` (terrain, number, pips), `pips`, `port` (e.g. `2:1 ORE`, `3:1`),
      `grants_resources` (the second-round pick), `rank` among all legal setup
      vertices by pips at that moment (competition rank: 1 + vertices with
      strictly more pips), `candidates` (legal vertices) and `best_pips`
    - per seat: `picks`, `pips`, `pips_by_resource`, `diversity` (resources
      with pips; gold counts as one) and `ports`
14. **Round snapshots** (`rounds`): one per complete round, taken when the
    next round's first normal turn begins, before any pre-roll card play
    (`vp_after_round` keeps its older definition, at the next round's first
    roll). A record that stops right after a round completes has that
    snapshot. `final_state` has the same fields at the end of the record, with
    `round` = complete rounds then. Fields: `vp` (true),
    `public_vp`, `hand` by material, `income` (expected cards per roll by
    material: pips/36 x yield, robber ignored), `settlements`, `cities`
    (incl. metropolises), `routes`, `development_cards` held (and
    `progress_cards` in C&K)
15. **Trade detail** (`trading.detail`)
    - `partners`: per other seat, completed player trades and cards given and
      received by material (a row of the seat x seat matrix)
    - `player_trades`: each completed trade from this seat's side: `step`,
      `turn`, `partner`, `role` (proposer or responder), `given`, `received`,
      `trade_to_build` (this seat paid for a purchase later in the same game
      turn), `partner_was_leader` (the partner had strictly more public VP than
      each of this seat's other opponents at trade time) and
      `partner_tied_leader` (it shared that lead; early in a game everyone
      ties, so ties are kept apart)
    - `bank_trades`: `step`, `turn`, `rate` label, `given`, `received`,
      `trade_to_build`; plus the counts `player_trade_to_build`,
      `player_trades_with_leader`, `player_trades_with_tied_leader` and
      `bank_trade_to_build`
16. **Action mix by phase** (`behavior.phase_mix`): `early`, `mid` and `late`
    thirds of the game's rounds (rounds started = rolls / players, rounded up):
    `rounds`, `own_turns` (rolls), `actions` (this seat's decisions by type,
    responses and discards included, setup excluded) and `per_turn`. A step
    belongs to the round of the normal turn it happens in, so pre-roll plays
    count in their own round (also before the game's first roll).
17. **Dice fairness** (`game.dice.fairness`) [game]: `chi_square` of the
    game's random dice-sum histogram against 2d6 (10 degrees of freedom), its
    `p_value` (closed-form upper tail), `sevens` and `sevens_expected`.
    Alchemist and injected rolls are choices, left out and counted in
    `chosen_rolls_excluded`. With
    few rolls the approximation is rough: a screen, not a test.

Decision timing (seconds per policy decision, per seat) can only be measured
live: `headless.play_game(timing=True)` adds `timing` (decisions, total, p50,
p95, max) to the row, never to the box score.

The design review replaced the earlier "cards gained per VP", "waste" and
"net trade gain". They penalised recycled trade cards and lumped theft
together with unspent inventory. Their parts are reported separately instead.

The stats are omniscient research data: they include hidden VP cards, private
hands and theft identities. Truncated games are included and flagged, and form
their own aggregate stratum. Errored games are excluded. Seat labels come from
the record (headless seats, trace lineup or benchmark manifest).

## Milestone 1: headless and archives (built)

- Each `headless run` game row carries `stats`, its verified box score, unless
  `--no-stats` (`stats=False`) is given. Errored games get `stats: null`. A
  failed analysis is recorded as `stats: {"status": "error", "reason": ...}`
  and never turns a finished game into an error row. The analysis time is
  `row["stats_seconds"]`, so rows stay identical across worker counts.
  Native-backend rows are analyzed by Python replay and cross-checked against
  the live native end state.
- `summarize()` adds, per policy, `box_score` (completed games) and
  `box_score_truncated`. It also adds `overall.stats` (status counts, missing,
  unattributed cards, waterfall mismatches, analysis CPU seconds) and hashes
  `game_stats.py` into `source_fingerprints`. `format_summary()` prints a status
  line and a compact table with these columns:
  - own turns, VP per turn, luck, blocked rolls and cards;
  - cards lost to theft, discarded, bank cards given, bank dependence;
  - forced loss and unspent inventory;
  - VP-source shares (buildings / LR / LA / VP cards / islands / other).
- `python -m catan_engine.game_stats PATH... [--engine-root DIR] [--json OUT]
  [--limit N] [--workers N]` analyzes archives and prints status counts, check
  totals, the verification mix, and per-policy tables. These cover the compact
  table, flow and building, and the luck split with winners vs others, for
  completed and truncated games separately. `--json` also saves every box score.
- Tests (`tests/test_game_stats.py`, `tests/test_headless.py`):
  - conservation and the production identity across 11 random-game rulesets
    (base, Seafarers, fog, C&K, combined; 3–6 players), each fingerprint-verified;
  - a check that the conservation test catches a broken attribution;
  - a production matrix: robber blocking; sole and multiple shortage claimants;
    commodity shortage; C&K city yields; pirate presence; dice gold; competing
    gold claimants and an empty bank; fog discovery gold;
  - C&K chains: city loss before postponed production; colour draw then forced
    progress discard; tied Defender choices; Alchemist; dice gold then Aqueduct;
    a 7 before the first attack;
  - cards and trades: Monopoly, Year of Plenty, discards, robber and Knight
    theft origins, Bishop, Commercial Harbor, Wedding, bank trades at 4:1, 3:1
    and 2:1 with discounts, player trades and negotiation counts;
  - every record adapter: Python and native replay records, native trace
    archives (runner conventions, hash, missing configuration), headless rows
    (rotation labels, errored and stored rows), benchmark sessions and
    duplicates, injected rolls;
  - `unreproducible` on tampered records; the truncated stratum; an engine root
    in a subprocess, with a missing hook giving `unsupported`; the CLI; headless
    rows, summaries, analysis failures and native rows.
- A real run on archived A36 games, with the output checked by eye.

## Milestone 2: web "Game results" dialog (built)

Code: `src/catan_engine/seafarers_room_stats.py`, a few hooks in
`seafarers_server.py`, and `showGameSummary` in `seafarers_web/app.js`.

- **Move log.** Each room has a `RoomStats` log (`room.stats`). `Room.events`
  is capped at 160 descriptive entries, so it cannot serve. `start()` begins the
  log as soon as the game is built. The single applied-action funnel
  (`Room._action_event`) appends every decision in order. That covers human
  actions, Builder, MCTS, local and JEV bots, auto-declined trades and test-mode
  chosen dice. Chosen dice are logged as injected rolls with the dice and the
  C&K event the room resolved. The one bot move that changes no view
  ("could not move") is logged too. Recording never raises; a failure only
  withholds the box score.
- **Local bots and the RNG.** `SeafarersGame.bot_step` draws the bot's choice
  from the game's own RNG and then calls `act`. Replaying only the move would
  shift every later die and theft. The room therefore calls bots through
  `RoomStats.bot_step`, which observes `act` for that one call and records how
  many 32-bit RNG words the choice drew (`rng_words`). The replay draws the same
  number before applying the move; `random.Random` draws whole words, so the
  count is enough. Bot behaviour is unchanged. Native (`RustPlayableGame`) bots
  use their own policy RNG and need nothing.
- **When there is no box score.** Anything that changes the game outside logged
  decisions marks the log unavailable, and the reason is shown instead of
  numbers:
  - test-mode `apply`: "The position was edited in test mode.";
  - `restore`: "A saved test checkpoint was restored.";
  - `import`: "A test case was imported.";
  - a room recovered from a save without its log (`getattr(room, "recovered")`):
    "This match was recovered after a server restart without its move history.";
  - a move that could not be recorded, or a bot that failed after drawing from
    the RNG. An action over 2 KB of JSON (`MAX_ACTION_BYTES`) also counts as
    unrecordable. Real actions are a few hundred bytes, and the bound stops
    padded requests from growing the log.

  Editing a draft and cancelling, saving a checkpoint, switching test seats and
  enabling or disabling test mode leave the log valid.
- **Analysis after game over only.** Before a winner exists the endpoint
  answers `not_over`. Afterwards the log is analyzed once per room revision
  (cached), outside the room lock. If the room moved on during the replay (a
  restore, an edit, a new revision), that result is not served; the request is
  re-checked and analyzed again. Concurrent viewers share one replay per
  revision. The record carries the room's scenario,
  player count, seed, C&K, target score, domestic trade, turn rule and options
  (random desert, friendly robber, random start). Seat labels are the seat names
  plus the bot policies used, e.g. `Builder 3 (Builder/local bot)`. The replay
  is checked against the live game: decision count, winner, turn, true scores,
  every hand and every building (`live_end_state`, `live.*` in `verified`).
  Rust rooms replay in the Python engine and are cross-checked against the
  native end state the same way. A mismatch gives "The recorded moves did not
  reproduce the final position, so no numbers are shown." The analyzer's
  technical reason stays on the server (`room.stats.detail`), because it can
  quote private hands. Analysis takes about 0.1–0.7 s.
- **Redaction.** The box score is omniscient, so `public_box_score(box, viewer)`
  keeps a whitelist of fields (`PUBLIC_FIELDS`, `PRIVATE_FIELDS`, `GAME_FIELDS`).
  The ledger, raw flows, VP-level timing, start placement, per-seat roll
  histograms and the seed are never sent. The game-wide dice histogram is
  public and is sent.
  - The viewer's own seat keeps its private card identities: cards stolen and
    lost, discards, final hand, development cards bought and unplayed, and C&K
    progress cards drawn, discarded and unplayed.
  - Other seats keep everything public or revealed at game over: production and
    the waterfall, dice and luck, robber blocking, bank and player trades,
    builds, played cards, VP sources and efficiency. Each private breakdown
    collapses to a count (`redacted: true`).
  - None of the experiment records (groups 12-17) is sent: `game` fields are
    whitelisted, the `trading` group lists its fields explicitly (so
    `trading.detail` stays on the server) and `placements`, `rounds` and
    `behavior` are not whitelisted groups (tested).
  - A viewer without a seat (`viewer=None`) gets every seat redacted. The
    viewer may know a stolen card's identity when they were the other party;
    the count-only rule hides that too, which is conservative.
- **API.** `GET /api/rooms/CODE/stats` with the seat token (Bearer header or
  `?token=`) returns `{"status": "ok", "box_score": {...}}`,
  `{"status": "unavailable", "reason": ...}` or
  `{"status": "not_over", ...}`. An invalid token gets 403. The view that the
  client polls is unchanged; the client fetches the box score when the results
  dialog opens (about 10–12 KB for four players).
- **Dialog.** `showGameSummary` adds a "Box score" section below the standings.
  It shows one column per player in standings order (winner first), with the
  viewer's column tinted, and these row groups:
  - Production: expected, dice paid, robber blocked, bank short, received, luck;
  - Blocked & stolen: blocked rolls, robber (and pirate) on you, cards stolen and
    lost, discarded on 7, Saboteur (C&K), card effects such as Monopoly;
  - Resources & trades: all cards in, bank given → received per rate, discount
    saved, player trades, spent, unspent at end;
  - Building & cards: settlements and cities built after setup, roads and ships
    on the board, and new islands with the first island's turn (Seafarers), development cards (base) or progress cards,
    knights, improvements and cities lost (C&K), knight moves, progress value
    and improvement gains (C&K), longest route;
  - VP sources (only sources someone scored, non-overlapping) and total VP;
  - Efficiency: VP per turn, own turns, idle turns, bank dependence.

  Row names carry their definitions as tooltips. Per-material detail appears as
  a cell tooltip. Redacted cells are muted and dotted, with a note that other
  players' card types stay private. The note also counts chosen rolls. The
  table scrolls inside its own container with a sticky first column; four
  players fit at 390 px. Light and dark themes use the existing variables.
  Results are cached per result and room revision, so a restored history is
  fetched again, and an open summary reloads when the revision changes. A reply
  for an older revision never replaces a newer one. A failed request offers "Try again". The settlements row uses
  post-setup builds because `building.counts.setup_settlement` counts setup
  placements, and in C&K the second one is a city.
- **Tests.**
  - `tests/test_seafarers_room_stats.py`: a 4-seat room with a host, a guest
    with auto-decline, Builder, JEV (a fake client) and local bots and a
    chosen-dice roll, checked decision for decision against the funnel and
    verified. It also covers not exposed before game over; apply, restore and
    import; recovered and tampered logs and a tampered live game; failed
    records; oversized actions; a restore or revision change during the
    replay; concurrent viewers sharing one replay; the RNG word count; whitelist redaction for viewer, others and
    spectators (base and C&K); the HTTP endpoint; a Rust room with MCTS and
    native↔Python test controls; and Seafarers and C&K rooms on both backends.
  - `tests/js/seafarers_web_session.test.js`: full, redacted, unavailable and
    failed renders, column order, escaping, caching, retry, revision reloads and
    stale replies.
- A Playwright check played New Shores (4 players) and C&K (3 players) rooms to
  game over through the API. It screenshotted the dialog at 1440 px and 390 px
  in light and dark themes: no console errors and no page-level horizontal
  scroll.
