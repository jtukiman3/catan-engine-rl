# Post-game stats: a box score for every game

Status: Milestone 1 (headless runs and archives) is built. The design was
approved on 2026-10-05 (user goal: "develop post game evaluator for headless and
game UI") and amended after a Codex design review the same day. Milestone 2 is
the web "Game results" dialog.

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
    (from `--save-replays`). The row's `seats` is already the rotated seating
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
11. **Efficiency** (`efficiency`)
    - `vp_per_turn` (VP ÷ own turns)
    - `bank_dependence` = cards given to the bank ÷ cards spent on all
      purchases (null when nothing was spent)
    - `forced_loss_share` = forced loss ÷ (bank-created + transfers received)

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

## Milestone 2: web "Game results" dialog

- The room keeps a move log for stats. `Room.events` is a capped descriptive
  log and raw moves persist only with a save store, so a dedicated log is
  needed. It is appended in the single applied-action funnel
  (`Room._action_event`), which covers humans, bots, JEV, auto-declined trades
  and test-mode chosen dice (as injected rolls). Alternatively the room can run
  the reducer as a live before/after observer.
- Position edits, restores and imports mark stats unavailable, with a reason. So
  does recovering a room without its log. (`analyze_position` can analyze from
  a restored position, but its result is unverified.)
- After game over only, the server analyzes once (cached), verifies the result
  against the live game, and serves the box score. Stats are never exposed
  mid-game.
- The box score is omniscient. At game over the normal view reveals true scores
  but only the viewer's own hand and cards. A player-facing dialog must redact
  theft identities, discard contents, progress cards and opponents' final hands,
  or be limited to a host/research view.
- The existing "Game results" dialog (`seafarers_web/app.js`
  `showGameSummary`) gains a box-score section: one column per player, with
  these groups:
  - production waterfall;
  - blocked and stolen;
  - resources and trades;
  - VP sources;
  - efficiency.

  It must work at phone width and in dark theme.
