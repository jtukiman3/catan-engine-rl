# Merge candidates 2026-12-02 (branch `integration-20261202`)

One decision: fast-forward `main` to `integration-20261202`, or drop single commits first. The branch starts
at main 6a9ac97. The first four merges had no conflicts; the last two had small "keep both sides" conflicts
(noted in their rows). The five room-default changes are separate commits labelled
`ROOM DEFAULT (droppable)`. Each one can be reverted (`git revert <id>`), or left out of a rebase, without
touching the merges. Without them the merged code adds factories, experiment code and the Look-ahead room
option, but no default bot changes.

`ck-progress-rule` and `overnight-ck-stack` come in through `ck-full-stack`. Not included:
`free-road-marginal` and `seafarers-trader`. Neither of the last two is an ancestor of `lookahead-setup`;
both branch off main.

## Merges

| merge | branch | what a player in the room sees | measured result | revert |
|---|---|---|---|---|
| 6546948 | `combined-room` (ce7b083) | Nothing by itself: it only adds experiment factories. The room change is 0dfaf58 below. | — | `git revert -m 1 6546948` (revert 0dfaf58 first) |
| 7029a00 | `lookahead-setup` (7d5a26c; contains `overnight-seafarers-search` and `td-islands` up to aac239e) | Nothing by itself: it adds the Seafarers rollout search (`seafarers_search.py`), the `island_regions` Builder option and the learned-setup look-ahead factory, all off by default. | search: NS 4p +10.8 pp; capped 2 s: pooled 4p +6.5 pp [+4.1, +8.9], NS 3p +10.2 pp; learned setup on top: +15.0 pp [+11.8, +18.1] pooled over 5 maps (Fog null) | `git revert -m 1 7029a00` (revert c4b47cf, 8ab3a0d and eed724a first) |
| a0a6e65 | `td-islands` (e00c4f5) | Nothing: results note only (`docs/benchmarks/td-islands-2026-12-01.md`). | islands A: +3.9 pp excess [+2.8, +4.9] on TD; look-ahead + islands +10.3 pp vs room Builder on TD | `git revert -m 1 a0a6e65` |
| ed33ba6 | `ck-full-stack` (ebfbbf9; contains `ck-progress-rule` and `overnight-ck-stack`) | Nothing by itself: it adds the C&K options (city loss, progress discard, hand risk, knight chase, Monopoly holdings), all off by default, and the `ck_room_builder_full` factory. Conflicts in `expansion_builder.py` and `builder_models.py` were resolved by keeping both sides: the constructor takes the C&K options and `island_regions`. | full stack +5.2 pp [+3.9, +6.5] at 4p, +8.5 pp at 3p vs the previous C&K room Builder | `git revert -m 1 ed33ba6` (revert c87d1b1 first) |
| f0a3f97 | `seafarers-room-setup` (49cc7f1) | Nothing by itself: it adds the `seafarers_room_control` and `seafarers_room_learned_setup` factories. The conflict was resolved by keeping both sides. `seafarers_room_control` is frozen to the Builder as measured (land islands), because eed724a changes the room Builder on TD. | learned setup +15.2 pp [+12.5, +17.9] pooled NS/FI/TD/OC/Fog at 4p; Fog +4.7 pp (200 boards) | `git revert -m 1 f0a3f97` (revert 13633f6 first) |
| c4b47cf | `play-lookahead` (2469b81) | A new lobby bot option, **Look-ahead Builder**, for Seafarers-only rooms with 3–4 players on the native engine. It is opt-in, and autosaves work with it. | see `lookahead-setup` | `git revert -m 1 c4b47cf` (revert 8ab3a0d first) |

## Room-default commits (wiring added on this branch)

| commit | what a player in the room sees | measured result | revert |
|---|---|---|---|
| 0dfaf58 | **Combined (Seafarers + C&K) rooms:** the Builder now uses marginal routes, fog exploration, the Aqueduct need-pick and the learned setup `combined-builder-random` (`combined_all_fixes`). This applies on every combined map. Only NS, FI and Fog were measured. | +17.8 pp [+14.6, +20.8] pooled NS/FI/Fog at 4 players vs the old room bot; per map +12.8 / +15.3 / +25.3 pp | `git revert 0dfaf58` |
| eed724a | **Seafarers-only rooms:** the Builder counts islands as the printed scoring regions (`island_regions='scenario'`). It now crosses the desert to the bonus strip on Through the Desert. Play on NS, FI, Fog and Oceania is identical (trace-tested). Greater Catan and combined rooms are unchanged. | TD: +3.9 pp excess [+2.8, +4.9] (4000 games); the strip is built in 53.6% of games vs 22.0% | `git revert eed724a` |
| c87d1b1 | **Base + C&K rooms (3–4 players):** the Builder is `ck_room_builder_full`, i.e. need-aware 7-discards, the lowest-production city lost to barbarians, the lowest-ranked progress card discarded, a spending credit against 7-discards, knights that chase the robber, Monopoly targets from known holdings, plus the learned setup. 5–6 player rooms have no Builder. Combined rooms keep their own C&K options; the full stack is a candidate there but unmeasured. `ck_room_builder` is frozen as the old room bot for experiments. | +5.2 pp [+3.9, +6.5] at 4p, +8.5 pp at 3p vs the previous room Builder | `git revert c87d1b1` |
| 13633f6 | **Seafarers-only rooms (NS, FI, Fog, Oceania, TD):** the Builder places its setup settlements with the learned `seafarers-builder-random` weights; everything after that is the room Builder. Greater Catan and combined rooms are unchanged. It was measured without `island_regions`, which only changes play on TD, so TD now has both changes on top of each other. | +15.2 pp [+12.5, +17.9] pooled; replication +16.5 pp; Fog +4.7 pp | `git revert 13633f6` |
| 8ab3a0d | **Look-ahead Builder option:** it uses the learned Seafarers setup and island regions on NS, FI, Oceania and TD. On Fog Islands it uses the look-ahead's own setup with island regions. Through the Desert is now offered, and the lobby text says so. Look-ahead saves from `play-lookahead` still restore. | +15.0 pp pooled vs the same look-ahead without the learned setup; Fog +1.4 pp [−5.0, +7.3] (null, so excluded) | `git revert 8ab3a0d` |

## Review fix

| commit | what changes | measured | revert |
|---|---|---|---|
| 2581177 | Codex P2. The look-ahead's sampled worlds no longer put already-played Monopoly, Year of Plenty or Road Building cards back into opponents' hands or the deck. Rooms see every play; headless runs see the last 64 events. | Not re-measured: it corrects the samples, the search rule is unchanged. Play differs from the measured runs only after a progress card has been played. | `git revert 2581177` |

Codex review of the new commits (`--base b780cf5`) found one P2, and it is not fixed here. `ck_headroom.py`,
the research oracle from `ck-full-stack`'s headroom study, keeps each opponent's hidden progress-track mix
when it samples hidden state, so its rollouts can see information the policy cannot. This can bias that
study's headroom estimates (`ck-headroom` results). No room bot or `ck_room_builder_full` uses `ck_headroom`, so room play
is unaffected. It is a follow-up for the C&K study.

## Caveats

- Combined: 3 players, 5–6 players, Oceania and TD with C&K were not measured. A combined game saved before
  this change restores with its old saved Builder settings.
- A C&K or Seafarers game saved before these changes restores the saved Builder fields over the new ones, so
  options that were already saved (e.g. C&K `choice_policy`) keep their old values. New options take the new
  defaults.
- The Look-ahead's 2 s cap is wall-clock time, so on a loaded machine it searches less.
