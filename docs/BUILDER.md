# Playable Builder

Builder is an optional, local bot for **3 or 4 players** in Base, Seafarers,
Cities & Knights, and combined games, on Python and Rust server backends.
Choose **Builder (3–4 players)** under **Bot opponents**, then fill open seats
and start. Local bots remain the default; 5–6 player rooms use the existing
bot options. No API key or user-run training is required. Expansion games load
bundled trained checkpoints. Since 18 October 2026 the Base room Builder is
`port_route_tuned` (see "Base Builder default" below); the original policy
described next is still selectable as **Classic Builder**.

The Base policy is the original handwritten research Builder, not Phi, online RL, MCTS,
or the experimental card-repair planner. Its objective rewards victory points,
production, resource variety, expansion, and affordability. It plans bank/port
trades toward purchases, values development purchases over the public unknown-card
prior, and handles development-card effects and card-then-build plans. It declines
player trade offers and does not initiate them. It consumes only the acting
player's observation and public development-card plays, never hidden hands or
the actual deck order.

`src/catan_engine/builder.py` preserves the `BuildPolicy` and tactical action
machinery from `work/matched-plans-20261003/tree/src/catan_engine/tactical.py`,
plus the observation-only action machinery from that snapshot's `phi.py`.
The learned Phi model and model-file loading are omitted. `builder_features.py`
preserves the snapshot's `features.py` afterstates and feature calculations.
There are no runtime imports from the research worktree and no retuned weights.

Each seat retains its own seeded tie breaking and pending trade/build plan.
Every choice is validated on a copied game before replacing the live state.
A failure pauses the bots with an error rather than silently changing policies;
the host can resume or select **Use local bots**. Test-mode apply, restore, and
import clear pending plans and public-card memory. After such a discontinuity,
the card prior is approximate because earlier non-knight plays are unavailable.

Validation: `python -m pytest tests/test_playable_builder.py` exercises both
backends, setup and later turns, unsupported rooms, lifecycle reset, information
boundaries, and failure recovery. These integration checks establish playability,
not a new playing-strength claim; the original research benchmark remains the
source for comparative results.

Integration validation on 2026-10-05: 13 Builder checks and 75 existing
JEV/server/web checks passed. Four complete room games (seed 4242, both backends,
3 and 4 players, domestic trades enabled) reached game over in 214/299 decisions
and 55/73 turns respectively. All 1,026 decisions also matched the original
research Builder with synchronized random state. These were bounded smoke games,
not an opponent-strength benchmark. The live server was not restarted or deployed.

## Trained expansion Builder — 5 October 2026

The expansion policy implements a trained Builder-style opponent for Seafarers
and Cities & Knights, including combined play. The Base implementation above is
unchanged. `src/catan_engine/expansion_builder.py` adds a separate observation-only
policy with named tunable preferences for production, settlements, cities,
route destinations, island opportunities, knight defense and city improvements.
It scores legal engine templates and directs surplus maritime trades toward
purchase deficits. It neither reads hidden engine state nor imitates hand-score
labels during training. Progress-card templates are scored by
`src/catan_engine/expansion_cards.py` (public information only: Alchemist dice
and Inventor swaps by production, Merchant Fleet and the monopolies by surplus
and need, Bishop by the production its hex blocks, targeted cards by the
target's public state); `card_policy` selects `flat` (the 2026-10-05
behaviour), `scored` (default) or `timed` (scored plus holding some cards
until they have a use, which did not help), see
docs/benchmarks/ck-card-play-2026-10-16.md. Ship repositioning and detailed
card combinations remain limitations.

Five automated checks pass, including complete three-player games at normal
victory targets for New Shores, Base+C&K, and New Shores+C&K, observation
immutability, private deck/RNG independence, and checkpoint loading. This proves
basic full-game legality, not playing strength or UI integration.

The first registered training run is `work/expansion-builder-20261005/protocol.json`.
Reproduction command:

```sh
python scripts/train_expansion_builder.py --output work/expansion-builder-repeat \
  --generations 3 --population 6 --boards 6 --eval-boards 10 --workers 4
```

Each ruleset has three generations of six candidates, evaluated on six common
training seeds with all three focal seats against frozen default expansion
Builders (972 total training games across the three rulesets). The incumbent is
retained on ties. Each final checkpoint and its untrained control are then tested
on ten untouched seeds, three seats and two rival panels (default expansion
Builders and weighted-random bots), for 360 evaluation games. Optimization uses
terminal wins; capped games are preserved without assigning a winner. There is
one training replica and scenario layouts are fixed, so this run cannot establish
broad layout or retraining robustness. The Base research Builder is not the
opponent in these expansion matches.

Training and evaluation completed: **972 training games and 360 held-out games**,
with zero failed or capped games. The final training-selected weights for each
ruleset are bundled under `src/catan_engine/models/builder-*.json`. Server dispatch
loads the matching checkpoint for Seafarers, C&K, or combined play; it loads the
original Base Builder for unexpanded Base games. No research-worktree import or
external service is required. Missing/invalid checkpoints pause the bots through
the existing failure recovery path.

| Ruleset | Untrained wins / 60 | Trained wins / 60 | Paired difference, 95% seed bootstrap |
| --- | ---: | ---: | --- |
| Seafarers | 40 | 38 | −3.33 points [−10.00, +3.33] |
| Cities & Knights | 40 | 39 | −1.67 points [−5.00, 0.00] |
| Combined | 40 | 37 | −5.00 points [−10.00, 0.00] |

Each policy's 60 games comprise 30 against default expansion Builders and 30
against weighted-random bots. All trained policies won 30/30 against the latter;
their wins against default Builders were 8/30, 9/30 and 7/30 respectively.
**Training did not establish improvement over the untrained Builder.** Bundling
these final checkpoints fulfills the trained-policy workflow; it is not a claim
that tuning made the bot stronger. Results and paired uncertainty are in
`work/expansion-builder-20261005/summary.json`; regenerate them with
`python scripts/report_expansion_builder.py work/expansion-builder-20261005`.

Playability validation: 22 untrained-policy smoke games covered every expansion
map with and without C&K, with both 3 and 4 players (Base only with C&K). All reached
victory. Separately, **12 trained-checkpoint room games** covered the three rulesets,
both player counts, Python and Rust backends, and domestic trades enabled. All
reached victory through the actual room bot dispatch. The focused Python checks
passed 75 tests in total, including the launcher checks; the JavaScript web-session
regression also passed.
Checkpoint weights match the final training selections, and training policy/runner
source hashes match the registered versions. Broader map smoke results are in
`work/expansion-builder-20261005/validation/maps.json`.

The implementation/training/playable-integration milestone is complete in this
checkout. The running service has not been restarted. Training-strength evidence
covers three-player New Shores and Base+C&K fixed layouts; other maps and four
players have smoke coverage, not strength certification. Further card-effect and
ship-repositioning planning are optional improvements. Recommended next action:
play a human game with Builder selected and record concrete weak decisions.

The October 5 tactical repair adds a shared immediate construction-win override
for expansion Builder, research PPO and construction search. It runs before
sampling, candidate pruning or search fallback, and reuses the engine's public
route rules (including blockers, road/ship transitions and award ties). Existing
weights and feature dimensions remain unchanged. The guard counts ordinary
building points, Longest Road and metropolis awards; it conservatively omits
island/discovery bonuses and card effects. It is not a complete tactical solver.
Saved four-player regression witnesses are recorded in
[the repair audit](benchmarks/expansion-immediate-wins-2026-10-05.json).

## Base Builder default: tuned weights + port-aware planning — 18 October 2026

In Base rooms (3–4 players, no expansions) **Builder** (`builder`) now plays
`builder_params.port_route_tuned`: the Tuned Builder's CMA-ES weights plus a
port term (a port-converted card counts as a produced card) applied to the
current position and to expansion sites, so it plans roads toward useful
ports. Head to head against Tuned Builder it gained +5.2 points [+2.1, +8.4]
at 4 players and +7.5 [+3.8, +11.3] at 3 players
(`docs/benchmarks/port-value-2026-10-17.md`). The previous default, plain
`BuildPolicy`, is the Base-only lobby option **Classic Builder**
(`builder-classic`); **Tuned Builder** (`builder-tuned`) is unchanged.
Expansion rooms are unchanged. The headless/experiments policy name `builder`
is still plain `BuildPolicy`. Saved rooms with Base `builder` seats restore
onto the new default (the per-seat plan and card memory carry over).
Validation: `tests/test_bot_lineup.py`.

## Tuned Builder and per-seat lineups — 14 October 2026

**Tuned Builder** is `builder_params.tuned_fixed`: the Base Builder with the
CMA-ES weights frozen on 2026-10-06 (`builder_weights/tuned-fixed-20261006.json`).
The 2026-10-08 robustness study met the registered promotion rule (paired gains
of about +8 to +11 points over the default weights against Builder, MCTS and
Catanatron AlphaBeta at 3 and 4 players; 5 players null). It is offered as its
own lobby option, `builder-tuned`, for Base games with 3–4 players and no
expansions; the default `builder` is unchanged, so both can sit at one table.

`fill-bots` takes an optional `seat_policies` map (`{"2": "builder-tuned"}`)
on top of the table-wide `policy`; every open seat card in the lobby has its own
chooser. Lineups survive autosave recovery (`seafarers_saves` rebuilds each
Builder seat from its recorded `bot_policy`). `scripts/remake_mcts_game.py
--scenario base --bots builder,builder-tuned,mcts` creates such a table.
Validation: `tests/test_bot_lineup.py` (mixed lineup plays, policy objects per
seat, recovery) plus the existing Builder/MCTS/server suites.

## Playable MCTS — 5 October 2026

Choose **MCTS (Base / New Shores, 3–6 players)** under **Bot opponents**.
The selectable policy is the benchmarked v2 own-turn search: 16 simulations,
depth 3, trade-then-build commitments, route race and global barbarian defense
evaluation. It supports Base and Heading for New Shores, with optional Cities
& Knights, using paired turns. Other maps and classic special building are
explicitly unavailable. The native engine must be installed, even when the
room uses the Python backend. Navigator remains the default.

Search sees the acting player's observation only. It does not simulate future
dice, opponents' turns or hidden hands. Cards and mandatory choices use the
existing ExpansionBuilder fallback. A failed decision pauses the bots without
changing the game. Saved plans are cleared when seats reopen or a test position
is restored. The packaged implementation is checked byte-for-byte against
`scripts/expansion_mcts_v2.py` to preserve the tested algorithm.

Local launchers may supply a private seat link as `/#ROOM/SEAT_TOKEN`; the client
saves the credential locally and immediately removes it from the address.
The ordinary share-room link contains only the room code.


The October 5 island repair corrects the shared expansion heuristic: land
components follow land-hex boundaries, so sea links no longer merge islands.
Route estimates distinguish roads and ships, require an owned building for
transfers, and respect enemy routes, buildings, knights and the current pirate.
MCTS keeps its 16-simulation, depth-3 budget. The change also affects shared
Builder setup-route and action preferences. Settlement setup still values
production and resource diversity; coastal-access valuation and planning across
future turns remain separate work. Archived benchmark sources/checkpoints retain
their original behavior.

## Match recovery and bot-decision history

The browser server and `scripts/playtest-online` autosave by default to
`work/saved-games/PORT/`; library-created `RoomApplication` instances opt in
with `save_dir=...`. Restart the same launcher/port and reopen the previous
room URL in the same browser. Seats and credentials survive, and recovered
bots stay paused until the host resumes them. Saves made before this feature
cannot be reconstructed from a rebooted in-memory room.

Each move appends a checksummed compressed JSON checkpoint containing the
exact engine position, RNG, cards, pending choices, bot RNG/commitments, and
its acting player's view before the move. Room controls, drafts and test
checkpoints are saved too. All historical positions remain available locally;
Copy bug report now includes the full public event history. Private saves
are directory mode 0700/file mode 0600 and are never served by the room API.
JEV clients are recreated after recovery; their remote request accounting and
in-flight requests do not survive. Resume may require restoring the API key.

List saved rooms or inspect an earlier decision, including your selected
seat's hand and legal actions, without starting the server:

```bash
PYTHONPATH=src python -m catan_engine.seafarers_saves --save-dir work/saved-games/8768
PYTHONPATH=src python -m catan_engine.seafarers_saves --save-dir work/saved-games/8768 --room ABC234 --revision 120 --seat 2
```

The inspector shows the last checkpoint at or before the revision. This is
position playback, rather than rerunning today's policy or dice. Saves require
compatible engine/schema code; a complete corrupt record fails startup with
an error. A torn final append is discarded and the last complete checkpoint
is recovered. One server may own a save directory at a time. Use different
ports or `--save-dir` values for independent servers. Journal size grows with
match history; keep the save directory when cleaning other `work/` artifacts.
