# State compression for decision making — design (2026-11-30)

## Question

How little of the game state does a bot need to judge a position, and does that
answer change from one position to the next? The user's hypothesis: **you do
not need to know everything to know the state of the game.** An attention-like
mechanism should pick out *what matters here*, dynamically, per position.

Two sub-claims, tested separately:

- **H-static (compressibility):** a small fixed summary (k features or d dims)
  keeps almost all the outcome-relevant information in the full state.
- **H-dynamic (attention):** at the same budget k, choosing the k state
  elements *per position* beats choosing one fixed set of k for all positions.

Lesson carried from A07/A08: prediction quality is not decision quality. A
compression that predicts wins well can still choose badly, so rung 2 measures
decisions directly.

## Data (all simulated; this is the main caveat)

Labels come from bot self-play, so "what matters" means "what matters among
these bots". Diversity comes from mixed lineups and exploring openings, never
from a single deterministic policy.

| corpus | source | games | notes |
|---|---|---|---|
| base-seqval | `work/experiments/seqval-{bbb,bbw,bww,bwr}` replays | 12,600 | the A38 split, reused as is (train bbb+bbw+bww, test bbb primary, bwr unseen panel) |
| base-ip | `work/initial-placement-20261017/runs/full/ip-base-builder` | 8,000 | exploring softmax setup; secondary base corpus |
| ck-ip | `.../ip-ck-builder` | 8,000 | C&K |
| sea-ip | `.../ip-seafarers-builder` | 4,000 | New Shores fixed board |
| combined-ip | `.../ip-combined-builder` | 4,000 | Seafarers + C&K |

Replays are re-walked through the current engine and must reproduce the stored
fingerprint/outcome; mismatched games are dropped and counted. If more than 5%
of a corpus mismatches, that corpus is regenerated with the current engine (same
spec, ≤2 workers) rather than patched.

Split by game (seed), 80/10/10, unless the corpus already defines one.

## Representation: entity tokens from the seat's own view

Built only from `SeafarersEnv.observe(seat)["view"]`, which is the same JSON in every mode, so
one encoder covers all of them. Nothing hidden from the seat enters it.
Owners are encoded *relative* to the observing seat (me, next, next+1, …).

- **hex token:** terrain one-hot (incl. sea, gold, fog/unknown, desert), number
  pips, robber, pirate, relative-owner counts of adjacent settlements/cities
  (and C&K knights/metropolis where present).
- **building token (occupied vertex):** relative owner, type, adjacent pips by
  resource, port type, (C&K: knight level/active, wall, metropolis).
- **route summary per player:** road/ship counts and longest route.
- **player token (relative order):** public VP, resource-card count,
  dev/progress card counts, played knights, awards, C&K improvement levels;
  the observing seat's token also carries its exact hand and held cards.
- **global token:** round, phase, bank, dev deck, barbarian distance (C&K),
  mode flags.

The fixed-width concatenation (tokens in canonical order, padded) is the
"flat" vector used by linear, PCA and MLP models. The token set feeds the
attention models.

Rows: one per seat at the start of every turn, using the same keys as
`sequence_rows.py`, so the Builder-56 features align row for row on base-seqval.

## Targets

- **Primary:** does this seat win (binary log loss; game-weighted, since every
  game contributes many rows).
- **Secondary:** VP gained by this seat over the next 5 rounds (MSE): a local,
  less noisy target that matters for decisions.

## Rung 1 — information curves (base-seqval first, then each expansion corpus)

| id | method | budget axis |
|---|---|---|
| M0 | constant; own VP; VP + VP margin | – |
| M1 | Builder-56 hand features (linear, MLP): the domain-knowledge compression | 56 |
| M2 | full flat vector, MLP: the "everything" reference | all |
| M3 | static selection: L1 / group lasso path over fields and token slots | k |
| M4 | PCA-d (unsupervised) and PLS-d (supervised) → logistic | d |
| M5 | bottleneck MLP (d-dim linear code, then MLP head) | d |
| M6 | set transformer, attention pooling over all tokens | all |
| M7 | **dynamic top-k:** a scorer picks k tokens per position (Gumbel/straight-through top-k), the same head sees only those k | k |
| M7s | static top-k: the k token slots with highest mean M7 score, same head, retrained | k |
| M7r | random k tokens, same head (floor) | k |

k ∈ {1, 2, 4, 8, 16, 32}; d ∈ {1, 2, 4, 8, 16, 32}. Three training seeds for
neural models; mean reported, seed spread shown.

**Pre-registered tests** (95% game-bootstrap CI on paired held-out log loss, base-seqval bbb test):

- H-static holds if some d ≤ 16 (M4/M5) recovers ≥ 95% of M2's gain over M0-VP.
- H-dynamic holds if, at k = 4 and k = 8, M7 − M7s < 0 with the CI excluding 0
  and the gap is ≥ 0.005. Supported but small if the CI excludes 0 and the gap is < 0.005.
- Also report: M1 vs M2 (do hand features lose information?), and per-mode
  attention mass by token type (what matters, by mode and game stage).

## Rung 2 — decision quality (base, then the most promising expansion)

A decision bank: Builder self-play positions on the bbb test split where the
mover has ≥ 3 distinct legal afterstates of a build/buy/trade turn plan.
Each option's oracle value is its win rate over N common-random-number Builder
continuations. Each model picks the argmax of its value over the options'
afterstates (encoded the same way). Metrics are mean regret against the oracle
best, and top-1 agreement with the oracle, with Builder's own choice as the reference. Only the
best 3–4 rung-1 methods plus M1/M2 are tested. Budget: about 300 decisions × ≤6
options × 32 continuations, scaled to fit the machine.

## Rung 3 — play (conditional)

Only if a compressed model's decision regret is no worse than Builder's: plug it into
a 1-ply afterstate bot and run a standard experiments-framework head-to-head.

## Non-goals

No RL training loop, no changes to room bots, no promotion without the user.

## Revision after Codex adversarial review (2026-11-30, same day)

Codex (`codex-run.sh ask`) found the first draft not ready for confirmatory use.
Accepted changes, which supersede the sections above where they conflict:

1. **No confirmatory claims on the A38 test split.** It was already examined in A38.
   All existing corpora are *development* data (exploration, model selection,
   power estimates). Confirmatory tests, if any, run on freshly generated boards.
   Split by board seed (bbb has three dice seeds per board), never by row.
2. **Three kinds of compression are reported separately:**
   - *access*: the model reads only k raw fields/token slots (the user's "don't need to know everything");
   - *bandwidth*: the model reads everything and squeezes it to d numbers (PCA, PLS, bottleneck);
   - *dynamic retention*: reads everything cheaply, keeps k per position.
   Builder-56 are engineered summaries over the whole board, so "56" is not comparable to 56 raw fields.
3. **Dynamic vs static is tested first in its simplest form.** Static subset chosen
   by forward selection on train/val, against *context-conditional* subsets with the same k:
   one subset per game stage (early/mid/late), and one per cluster of positions.
   Gumbel top-k (M7) only if these show the dynamic idea has signal. Any later M7 is compared
   with an independently optimised static subset at matched head capacity, not M7's own favourite slots.
4. **Metrics defined.** Loss is averaged over a game's seat-turn rows, then equally over
   games, and bootstrapped over boards. Early/mid/late curves are always shown, because
   near-decided late positions otherwise dominate. Recovery fraction is
   (L_VP − L_model)/(L_VP − L_best), where L_best is the best *validated* full-state model
   (MLP or boosted trees), stated as a reference and not a ceiling.
   k, d and hyperparameters are chosen on validation only.
5. **Builder-generated labels.** These models estimate V^Builder on Builder-shaped states.
   Primary base development uses bbb only. bbw/bww are dropped (A38: near-trivial labels).
   Expansion corpora (setup-only exploration; New Shores fixed board) are policy- and layout-specific
   replications. A replay mismatch triggers regeneration of the whole corpus, not dropping of games.
6. **Decision rung redesigned.** It no longer uses oracle-best regret. Each frozen model and
   Builder pick an action; the picked actions are evaluated by independent paired continuations,
   over determinizations of hidden state consistent with the mover's view. The primary metric is
   the paired win-value difference against Builder's pick. Oracle regret and top-1 agreement are descriptive only.
   This starts as a 50–100 position pilot. It is labelled out-of-distribution unless the value models
   are also trained on afterstate rows.
7. **CPU scope cut.** At most 2–3 workers while the overnight arms run, k ∈ {4, 8, 16}, few seeds.

### Milestone 1 (now)

- **1a:** run cheap baselines on existing bbb rows (Builder-56): static forward selection vs
  stage- and cluster-conditional subsets, PCA/PLS curves, logistic vs boosted trees.
- **1b:** a generic view→token encoder for all modes, plus re-walk extraction of bbb, base-ip, ck-ip, sea-ip and combined-ip.
- **1c:** information curves on raw tokens (access vs bandwidth), boosted-tree and MLP references, and
  attention-mass by token type per mode (descriptive, from a small set transformer).

Done when 1a–1c are written up as a benchmark note, with a recommendation on whether
the dynamic-attention idea has enough signal to justify Gumbel top-k and fresh confirmatory boards.
