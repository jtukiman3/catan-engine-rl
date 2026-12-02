# Merge candidates 2026-12-02 (branch `integration-20261202`)

One decision: fast-forward `main` to `integration-20261202`, or drop single commits first. The branch starts
at main 6a9ac97. Every merge had no conflicts. The three room-default changes are separate commits labelled
`ROOM DEFAULT (droppable)`. Each one can be reverted (`git revert <id>`), or left out of a rebase, without
touching the merges. Without them the merged code adds factories, experiment code and the Look-ahead room
option, but no default bot changes.

Not included: `ck-progress-rule` and `overnight-ck-stack` (being combined on `ck-full-stack`), and
`free-road-marginal` and `seafarers-trader`. Neither of the last two is an ancestor of `lookahead-setup`;
both branch off main.

## Merges

| merge | branch | what a player in the room sees | measured result | revert |
|---|---|---|---|---|
| 6546948 | `combined-room` (ce7b083) | Nothing by itself: it only adds experiment factories. The room change is 0dfaf58 below. | — | `git revert -m 1 6546948` (revert 0dfaf58 first) |
| 7029a00 | `lookahead-setup` (7d5a26c; contains `overnight-seafarers-search` and `td-islands` up to aac239e) | Nothing by itself: it adds the Seafarers rollout search (`seafarers_search.py`), the `island_regions` Builder option and the learned-setup look-ahead factory, all off by default. | search: NS 4p +10.8 pp; capped 2 s: pooled 4p +6.5 pp [+4.1, +8.9], NS 3p +10.2 pp; learned setup on top: +15.0 pp [+11.8, +18.1] pooled over 5 maps (Fog null) | `git revert -m 1 7029a00` (revert c4b47cf, 8ab3a0d and eed724a first) |
| a0a6e65 | `td-islands` (e00c4f5) | Nothing: results note only (`docs/benchmarks/td-islands-2026-12-01.md`). | islands A: +3.9 pp excess [+2.8, +4.9] on TD; look-ahead + islands +10.3 pp vs room Builder on TD | `git revert -m 1 a0a6e65` |
| c4b47cf | `play-lookahead` (2469b81) | A new lobby bot option, **Look-ahead Builder**, for Seafarers-only rooms with 3–4 players on the native engine. It is opt-in, and autosaves work with it. | see `lookahead-setup` | `git revert -m 1 c4b47cf` (revert 8ab3a0d first) |

## Room-default commits (wiring added on this branch)

| commit | what a player in the room sees | measured result | revert |
|---|---|---|---|
| 0dfaf58 | **Combined (Seafarers + C&K) rooms:** the Builder now uses marginal routes, fog exploration, the Aqueduct need-pick and the learned setup `combined-builder-random` (`combined_all_fixes`). This applies on every combined map. Only NS, FI and Fog were measured. | +17.8 pp [+14.6, +20.8] pooled NS/FI/Fog at 4 players vs the old room bot; per map +12.8 / +15.3 / +25.3 pp | `git revert 0dfaf58` |
| eed724a | **Seafarers-only rooms:** the Builder counts islands as the printed scoring regions (`island_regions='scenario'`). It now crosses the desert to the bonus strip on Through the Desert. Play on NS, FI, Fog and Oceania is identical (trace-tested). Greater Catan and combined rooms are unchanged. | TD: +3.9 pp excess [+2.8, +4.9] (4000 games); the strip is built in 53.6% of games vs 22.0% | `git revert eed724a` |
| 8ab3a0d | **Look-ahead Builder option:** it uses the learned Seafarers setup and island regions on NS, FI, Oceania and TD. On Fog Islands it uses the look-ahead's own setup with island regions. Through the Desert is now offered, and the lobby text says so. Look-ahead saves from `play-lookahead` still restore. | +15.0 pp pooled vs the same look-ahead without the learned setup; Fog +1.4 pp [−5.0, +7.3] (null, so excluded) | `git revert 8ab3a0d` |

## Review fix

| commit | what changes | measured | revert |
|---|---|---|---|
| 2581177 | Codex P2. The look-ahead's sampled worlds no longer put already-played Monopoly, Year of Plenty or Road Building cards back into opponents' hands or the deck. Rooms see every play; headless runs see the last 64 events. | Not re-measured: it corrects the samples, the search rule is unchanged. Play differs from the measured runs only after a progress card has been played. | `git revert 2581177` |

## Caveats

- Combined: 3 players, 5–6 players, Oceania and TD with C&K were not measured. A combined game saved before
  this change restores with its old saved Builder settings.
- The Look-ahead's 2 s cap is wall-clock time, so on a loaded machine it searches less.
