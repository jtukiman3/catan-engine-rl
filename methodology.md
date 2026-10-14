# Catan bot methodology and experiment register

Updated: 4 October 2026.

## Goal and current question

Build a usable Catan opponent that improves its decisions through experience.
The measure of success is winning fresh complete games against meaningful
opponents, followed by human playtests. A smaller prediction error, more complex
network or higher handwritten score is not sufficient evidence of better play.

**Original online-learning hypothesis:** learning repeatedly from games played by the current
policy will improve decisions more reliably than fitting a fixed dataset whose
outcomes assume a different continuation policy. The first online pilot tested whether
online updates improve one frozen initialization; it does **not** directly isolate
online versus offline training, because it lacks a matched offline-training arm.
A14–A17 are complete without a demonstrated strength improvement from the
tested interventions. A16 found no benefit from broader learned-value planning;
A17 found no clear advantage of parameter search over PPO. A14 and A15 were
also inconclusive on strength. A15 tested a positional
critic with no permanent handwritten action score or hand-score menu pruning,
incorporating the user's chess discussion in the parallel session. Its critic
modestly reduced measured gradient variance but did not establish better play.
A18 now shows improvement over each menu’s own untrained control against Builder,
but wider menus did not outperform the trained small menu. A19 finds a positive
combined effect from balanced exploration plus self-play: 10.37% versus 4.81%
against Builder, +5.56 percentage points [2.78, 8.70]. Absolute strength remains
low. A21/A21b examine the new search handoff; A24 checks greedy deployment.

**End of this exploration round:** A19b additionally supports greedy deployment
of the balanced self-play package: 10.93% versus 7.22% sampled on its own fresh
Builder panel, +3.70 points [0.74, 6.67]. The older A18 actors did not show a clear
greedy-deployment benefit in A24. Two concrete representation gaps—Monopoly's
known payout and continue-versus-end commitment—were reproduced and repaired in
a separate 140-game integration pilot; improved strength from those repairs is
not yet established. A21b's tree-versus-flat search comparison remains
inconclusive. A22's exact scoring optimization improved search throughput by
about 9% without changing fixed-simulation decisions.

The five main studies A18/A19/A19b/A21b/A24 contain **35,364 complete native-engine
games** (21,504 training, 13,860 evaluation), excluding smoke/pilot games and short
planning simulations. They concern three-player Base Catan, not learned
Seafarers play. Hypotheses, controls, frozen sources, checkpoints, audits and
limitations are retained below. [Main contrast chart](docs/benchmarks/menu-session-2026-10-04.png).
The separate A23 planning campaign belongs to the parallel session and continues
on its own registered schedule.

**Recommended next experiment:** use the promising balanced self-play setup as
a fixed baseline for a larger matched test of the two verified representation
repairs, retaining multiple training replicas and fresh evaluation boards. Keep
sampled/greedy deployment explicitly specified. There is no evidence here that
engine-generated experience itself causes the remaining weakness.

The bounded milestone is a complete collect → update → freeze → evaluate loop
with a reproducible checkpoint and an honest positive, negative or inconclusive
answer. No automatic replacement of the playable bot is authorized by a training
score. This session does not alter the browser's bot selection.

## What “simulated data” means here

| Source | What it establishes | Principal limitation |
| --- | --- | --- |
| Handcrafted scores, invented example positions, rearranged feature-only layouts | A teaching objective or representation stress test | Does not establish full-game wins or reachable trajectories |
| Completed games using the implemented rules engine | Outcomes under those rules, policies and chance | Engine bugs and limited opponent/layout coverage still matter |
| Counterfactual engine continuations from saved states | Relative outcomes under a specified continuation and hidden snapshot | A fixed continuation is not an optimal-action oracle; private snapshots must not enter policy inputs |
| Fresh games played by the updating policy | Experience under that policy's own subsequent decisions | Sparse rewards, exploration, opponent overfitting and training variance remain |
| Recorded human games | Experience with human strategies | Limited coverage and slower collection; not presently a training corpus here |
| Learned world-model imagined trajectories | Predictions from an approximate learned environment | Model error can compound; unnecessary for this pilot because the engine exists |

For our digital game, the executable engine is the environment. Headless play
does not invent outcomes. “Model-free” describes the learning update: no learned
transition model supplies its returns. Both pilots retain public deterministic afterstate construction. A14 used
hand-score pruning; A15 replaces that with fixed hash sampling and purchase-type
groups. Both still impose human-designed action and feature representations.

## Rules for interpreting experiments

1. State the hypothesis, action scope, input information, target, data generator,
   comparison and stopping rule before collecting final evaluation outcomes.
2. Keep rule-authorized player observations separate from full replay state.
   Own cards are allowed; opponents' private cards, unrevealed terrain, deck
   order and RNG state are never policy inputs.
3. Split at the board/source-game level. Candidate rows, repeated continuations
   and seat rotations from one board are correlated observations.
4. Fresh seeds do not necessarily mean fresh layouts: the original base map
   fixes terrain/numbers. Layout-generalization claims need explicitly varied
   and fingerprinted boards.
5. Freeze controls, starting policy, final checkpoint rule and evaluation seeds.
   Report uncertainty for paired differences, not just separate win rates.
6. Preserve unfinished and failed games. Do not fabricate a loss or winner.
7. Distinguish prediction, one-choice ranking and repeated full-game deployment.
   A fitted win probability depends on the policies that generated its labels.
8. Record negative results and implementation defects. A diagnostic can identify
   a limitation without proving it caused the entire performance gap.
9. Report uncertainty conditional on fitted models separately from training
   variability. Three training seeds give a useful check, not a precise estimate
   of performance over every possible retraining.
10. Stop at the declared budget. A new hypothesis or test-driven change requires
    a new experiment and untouched evaluation games.

## Previous approaches

The detailed records below live in the existing research worktrees. These links
are local project references; retain those worktrees or archive their artifacts
before deleting them. Earlier results are summarized from their saved reports,
not rerun in this session. Comparisons across different arenas are not paired.

### A01 — Position-value Phi and greedy decisions

- **Hypothesis:** a compact function predicting wins from visible economic and
  board features can guide useful moves.
- **Goal:** create a reproducible fitted evaluator and beat random/weighted bots.
- **Method/data:** supervised fitting to terminal outcomes from completed engine
  games; greedy public afterstate evaluation. The potential function is an
  evaluator here, not yet potential-based reward shaping.
- **Evidence:** initial Phi won 849/900 against two weighted-random seats on the
  original fixed base layout. Later competent-opponent and economic diagnostics
  revealed weaknesses. This does not establish human strength or broad board
  generalization. A refit improved one prediction population without replacing
  the original policy successfully.
- **Status/reference:** baseline and diagnostic lesson; [Phi results](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#phi-prototype-results--2-october-2026),
  [feature/model design](work/matched-plans-20261003/tree/docs/PHI_PROTOTYPE.md).

### A02 — Tactical corrections and Builder

- **Hypothesis:** explicit resource spending, funded building sequences, robber
  and card tactics repair behaviors missed by the position evaluator.
- **Goal:** obtain a competent, inexpensive gameplay control.
- **Method/data:** handwritten policies operating on visible state; full engine
  matches assess them. Handwritten scores are preferences, not ground truth.
- **Evidence:** Builder was substantially stronger than Tactical Phi in the
  later paired gameplay panel. The tactical version sometimes reached the cap.
- **Status/reference:** Builder remains a useful fixed opponent; [economic and
  continuation diagnostics](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#resourceeconomy-diagnostics-2026-10-02),
  [tactical implementation](work/matched-plans-20261003/tree/src/catan_engine/tactical.py).

### A03 — Opening production REINFORCE and direct terminal learning

- **Hypothesis:** learning productive first settlements improves full-game
  outcomes; terminal-only returns can also teach a useful first choice.
- **Goal:** verify an understandable policy-gradient learning loop.
- **Method/data:** production-pip reward for the teaching arm; actual complete
  engine win/loss for terminal arms. Only the first settlement changes; all later
  decisions and opponents remain weighted-random. This is a contextual bandit.
- **Evidence:** 3,456 terminal-training games and 4,320 evaluation games completed.
  Direct terminal learning: 41.81% versus uniform 34.31%. Production-trained:
  66.25%, statistically indistinguishable from greedy production 65.83%.
  Synthetic rearranged layouts were feature diagnostics, not full-game tests.
- **Status/reference:** working restricted learning loop; [opening experiment](docs/OPENING_EXPERIMENT.md),
  [REINFORCE](https://doi.org/10.1007/BF00992696).

### A04 — Named, flat and graph opening representations

- **Hypothesis:** board structure and richer encodings improve opening choices
  beyond compact named features.
- **Goal:** test representation quality independently of gameplay continuation.
- **Method/data:** supervised networks predict terminal outcomes from engine
  afterstates; compare named, flat and graph variants in placement arenas.
- **Evidence:** early coverage problems motivated matched placement data. The
  graph additions did not establish a further improvement over the corrected
  named-feature model.
- **Status/reference:** graph complexity parked; [representation pilot](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#graph-representation-pilot--3-october-2026).

### A05 — Matched opening candidate continuations

- **Hypothesis:** broader coverage and comparing alternatives from the same
  opening position improve learning more than adding graph complexity.
- **Goal:** improve both opening settlements on randomized layouts.
- **Method/data:** 7,680 engine continuations over candidate afterstates from
  480 boards; named/flat/graph supervised fits; independent full-game arena.
- **Evidence:** named model won 71/120 three-player and 60/160 four-player games,
  versus pip controls 40/120 and 40/160. No further graph advantage established.
  Opponents and subsequent play used Builder; this is conditional evidence.
- **Status/reference:** useful frozen opening candidate; [matched placement](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#matched-placement-data-follow-up-3-october-2026).

### A06 — Frozen opening with two-purchase and same-turn search

- **Hypothesis:** considering affordable purchase sequences improves gameplay
  without retraining the opening.
- **Goal:** test action planning separately from feature learning.
- **Method/data:** public deterministic afterstates; handwritten evaluator;
  full engine games with frozen openings and opponents.
- **Evidence:** two-purchase search improved four-player wins over Builder in
  an exploratory comparison; the three-player interval touched zero. Later
  broader same-turn enumeration did not establish an additional advantage.
- **Status/reference:** retain the modest search baseline; [frozen-opening
  gameplay comparison](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#frozen-opening-and-gameplay-lookahead-3-october-2026).

### A07 — Supervised neural gameplay value

- **Hypothesis:** a learned win evaluator chooses better plans than the hand
  evaluator within the same search.
- **Goal:** improve repeated midgame decisions.
- **Method/data:** 75 public inputs, three small MLPs; terminal labels from
  960 completed collection games; two-purchase and same-turn deployment.
- **Evidence:** prediction log loss improved over a chance constant, but the
  learned evaluator did not improve gameplay and was substantially worse in
  the four-player panel. Prediction skill did not imply action-selection skill.
- **Status/reference:** not promoted; [gameplay value study](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#learned-gameplay-value-and-same-turn-enumeration-3-october-2026).

### A08 — Final-VP target instead of wins

- **Hypothesis:** final VP supplies a more useful fitting signal than binary wins.
- **Goal:** repair learned gameplay by changing the target while retaining search.
- **Method/data:** same public inputs and search, win-trained versus VP-trained
  MLPs; 840 fresh arena games.
- **Evidence:** no established improvement from changing the target. Both
  learned evaluators underperformed the handwritten control in that panel.
- **Status/reference:** target substitution alone did not repair this model;
  [VP comparison](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#final-vp-target-comparison--3-october-2026).

### A09 — Matched midgame plans and simpler prediction models

- **Hypothesis:** comparing actions from the same state removes irrelevant
  between-position variation; simpler models may work better with little data.
- **Goal:** learn to rank a shared six-plan menu.
- **Method/data:** saved engine positions, multiple plans, four paired complete
  continuations per plan under fixed policies; MLP, ridge, logistic and small
  tree predictors. Full private snapshots are rollout machinery, not inputs.
- **Evidence:** matched MLP did not establish an improvement over the old MLP.
  Simple models were competitive in offline ranking, but those comparisons
  alone did not establish stronger repeated gameplay.
- **Status/reference:** [matched plans](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#matched-gameplay-plans--3-october-2026),
  [simple predictors](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#simple-value-predictors--3-october-2026).

### A10 — Input and label-signal diagnosis

- **Hypothesis:** omitted distinctions, sparse coverage or noisy labels explain
  some incorrect action rankings.
- **Goal:** separate data/representation problems from optimizer speculation.
- **Method/data:** tensor inspection, feature-collision checks, source-code
  diagnostics and two independent batches of 32 matched outcomes per plan on
  12 frozen positions.
- **Evidence:** identical summaries can represent different actions; late-game
  and port-contrast coverage was sparse. The 2,304-game signal pilot supported
  two plan-pair differences at one position, including an MLP ordering error.
  Most comparisons remained uncertain; this does not prove all labels useless.
- **Status/reference:** [input diagnosis](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#gameplay-tensor-and-input-diagnosis--3-october-2026),
  [label stability](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#action-label-stability-pilot--protocol-frozen-4-october-2026).

### A11 — Centered action-difference learning

- **Hypothesis:** simpler shared terms, better outcome precision and within-menu
  targets improve repeated plan ranking.
- **Goal:** compare learned win and VP preferences with the same-menu hand control.
- **Method/data:** 144 source games, 111 retained positions, 632 candidates,
  32 engine continuations per candidate; centered ridge with 11 named terms.
- **Evidence:** all 20,224 label games and 1,400 arena games completed. Win-ranker
  difference versus hand: +2.92 percentage points, corrected interval
  [-1.56, +7.40]. The result was inconclusive. Several design changes occurred
  together, so centering alone cannot be credited with the observed closeness.
- **Status/reference:** usable simple learned baseline; [action learning](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#4-october-2026-action-learning-experiment-complete).

### A12 — Stage-dependent terms, direct weight selection and data aggregation

These are three separate bounded hypotheses, not three confirmations of one:

| Hypothesis and goal | Method | Fresh-game result |
| --- | --- | --- |
| Stage interactions improve the same ranker | Add four source-stage feature products; same labels and selection procedure | -1.22 points [-3.99, +1.60]; inconclusive |
| Selecting weights by wins improves the learned endpoint | Select among five fixed hand/learned mixtures on complete games | Selected the existing hand endpoint, then lost -3.82 points [-7.08, -0.56] on untouched games |
| Learner-visited positions improve the same model | Add 25 training positions; retain fixed continuation labels and ridge setting | +2.57 points [-0.35, +5.42]; inconclusive |

**Status/reference:** no new policy promoted; the data-aggregation checkpoint
is preserved for replication. [Small-step methodology and results](work/matched-plans-20261003/tree/docs/SMALL_STEP_LEARNING.md).

### A13 — JEV as an external opponent or teacher

- **Hypothesis:** an external decision model can provide a useful competent
  comparison or later demonstration source.
- **Goal:** measure actual quality, reliability, cost and latency before relying
  on it as a teacher.
- **Method/data:** separate live API pilot and engine sessions; simulated
  transports test integration only and must not count as real JEV play.
- **Evidence/status:** integration and a live pilot are recorded, but no broad
  strength claim is adopted here. No new paid calls are part of this RL run.
- **Reference:** [live JEV pilot](work/matched-plans-20261003/tree/docs/PHI_RESULTS.md#live-jev-pilot-2026-10-02).

## A14 — Online engine-interaction policy improvement (completed)

**Hypothesis:** repeated fresh terminal-return updates improve the frozen
stochastic starting policy's win rate on unseen boards.

**Goal:** a working online learning loop and a bounded assessment of whether its
final policies are better. Human strength, expansions and unrestricted action
learning are outside this experiment.

**Implementation:** [policy and analytic update](scripts/online_rl.py),
[runner](scripts/experiment_online_rl.py), [checks](tests/test_online_rl.py).
The research engine is snapshotted from the existing `rl-action-learning`
worktree; the normal server is untouched. Only existing NumPy is required.

The current policy repeatedly selects from the same public menu of up to six
plans. Each plan makes at most two purchases, with funding bank trades, then
ends the turn. Setup uses fixed pip/expansion heuristics for everyone. Card,
robber and discard handling stays frozen. This is online learning of repeated
gameplay choices, not merely the first settlement, but it is not full-action
neural PPO or a learned memory policy.

Starting logits equal the hand score divided by two. A 15-feature linear
residual starts at zero and is learned. These hand preferences initialize the
policy and constrain the menu; they never supply its reward. The same frozen
stochastic initialization is the primary control. A deterministic hand-menu
policy is a secondary control to detect mere recovery from exploration costs.

The update is **Monte Carlo policy-only clipped PPO**: terminal +1/-1, gamma=1,
prior-batch return baseline, four full-batch Adam steps, clipping 0.2 and an exact
old-menu KL limit 0.02. There is no learned critic, shaped reward, imagined
trajectory or fixed-continuation candidate label. Selected plans receive the
return from the actual game the learner subsequently played.

The main protocol schedules three independent training runs of 256 games each,
in eight 32-game batches. Half the games use Builder opponents, one quarter
use deterministic hand-menu opponents, and one quarter use frozen past policies.
The opponents stay fixed inside a batch. This small historical pool borrows
the self-play principle; it is not a reproduction of AlphaStar's full league.

Final scheduled checkpoints are frozen before evaluation: 80 fresh primary
boards against Builder and 40 separate transfer boards against two-purchase
search, which never appears in training. Each board uses all three focal seats.
Five arms (initial, hand, three finals) give **1,800 evaluation games**, in
addition to **768 training games** and separate integration checks. Full games
use engine-owned chance without injecting rolls or reconstructing hidden hands.

The primary comparison averages the three final policies and subtracts the
initial policy's win rate. Bootstrap whole boards, retaining all seats and
replicates together. Report each replicate too. A positive lower confidence
bound would support improvement in this arena; it would not establish superiority
to humans, the best earlier bot or a matched offline method. Never select the
best-looking replicate after examining these test games.

### Completed result and decision

All **768 training and 1,800 evaluation games completed**, without errors or
truncations. These counts exclude integration/smoke checks and the separate
single-game usability check. The result does **not establish an improved bot**.

| Frozen policy | Primary: Builder, 240 games per policy | Transfer: search, 120 games per policy |
| --- | ---: | ---: |
| Stochastic starting policy | 74 wins, 30.83% | 26 wins, 21.67% |
| Deterministic hand-menu control | 89 wins, 37.08% | 35 wins, 29.17% |
| Final, training seed 17 | 79 wins, 32.92% | 29 wins, 24.17% |
| Final, training seed 31 | 69 wins, 28.75% | 29 wins, 24.17% |
| Final, training seed 53 | 80 wins, 33.33% | 31 wins, 25.83% |
| Mean over the three final policies | 31.67% | 24.72% |

The primary comparison is **+0.83 percentage points**, with a 95% paired
whole-board interval **[-2.08, +3.75]**. The exploratory transfer comparison is
**+3.06 points [-0.83, +6.94]**. Neither establishes an improvement; neither proves
that the underlying effect is exactly zero. Against the deterministic hand
control, trained-policy differences are -5.42 points [-11.53, +0.83] and -4.44
[-11.11, +2.50], respectively. Those secondary intervals also include zero.

![Frozen online-RL comparison](docs/benchmarks/online-rl-2026-10-04.png)

The three primary training-seed effects have different signs. Do not select seed
53 as a new winner from these test results, or describe the transfer panel as a
confirmed gain. The intervals concern new boards conditional on these three
fits, not all possible training runs. Stochastic exploration also changes the
starting behavior relative to the deterministic heuristic; retaining both
controls prevents mistaking recovery from that change for a new best bot.

**Interpretation:** fresh engine interaction is now implemented and verified,
but this small restricted learner has not demonstrated a useful strength gain.
This does not confirm that earlier failures were caused by synthetic data, and
it does not disprove online RL. Fixed menu pruning, compact features, frozen card
handling, only 6,902 learned choices and a state-independent return baseline
remain limitations. We did not experimentally isolate any one as the cause.
There was no matched offline arm, so this run cannot establish online superiority
over the previous fitting approaches.

**Decision:** stop at the declared budget; preserve all checkpoints and retain
the existing gameplay controls. The preferred follow-up sequence, relayed from
the user's parallel discussion on 4 October, is:

1. A positional critic learned from visited positions and actual completed
   engine-game outcomes.
2. Current-turn trade/build planning using that evaluator.
3. Short look-ahead using the evaluator.

Keep experience grounded in actual games; no fabricated rewards or
fixed-continuation counterfactual training labels. Evaluate a bounded critic
comparison before deeper search. This is a recorded preference, not an unlimited
training budget or a claim that these follow-ups have been implemented.

The recommended first comparison adds a state-dependent value baseline to the
same online policy update, retaining the menu and a declared game budget. A
critic estimates expected terminal return from player-visible position/history;
its targets come from games played by the collecting policy. Its first role is
variance reduction, not replacing the policy with greedy maximization of its
predictions. The hypotheses are lower gradient variance and better fresh-game
improvement; measure both, assuming neither. Plan-scoring and look-ahead roles
need their own later evaluation. The user subsequently authorized A15 below.

### Verification and usable artifacts

The audit reproduced all 24 batch updates and all 6,902 recorded decision
distributions exactly from saved trajectories. Twelve actual decision states
passed hidden-information invariance checks. Nine main-run full-game replays
matched final states and winners exactly. A saved seed-17 policy completed a
separate game using `play_online_rl.py`; this is a usability check, not another
strength estimate.

Eleven new mathematical/report tests and 15 existing opening tests passed in
the main checkout. Another 26 inherited plan, tactics and legality tests passed
against the frozen research engine. A read-only independent review using the
[Claude Review skill](/home/meta_arcuz/.codex/skills/claude-review/SKILL.md) found
no actionable defects; [review dispositions](work/online-rl-20261004/review-dispositions.md)
record the scope and a correction to one explanatory claim. The full repository
suite and human playtests were not rerun for this isolated experiment.

Small, portable records: [results](docs/benchmarks/online-rl-2026-10-04.json),
[frozen protocol](docs/benchmarks/online-rl-protocol-2026-10-04.json),
[training audit](docs/benchmarks/online-rl-audit-2026-10-04.json), and policies
[17](docs/benchmarks/online-rl-policy-17-2026-10-04.json),
[31](docs/benchmarks/online-rl-policy-31-2026-10-04.json),
[53](docs/benchmarks/online-rl-policy-53-2026-10-04.json).
Engine source hashes, registered layouts, raw trajectories, full replay checks
and training curves live under [the run directory](work/online-rl-20261004/).

The protocol uses fresh ranges after a separate integration run. Its 894
registered layouts (768 training, 120 evaluation, six smoke) are distinct and
exclude the integration run's layouts. Each evaluation layout is deliberately
shared across controls, trained policies and seat rotations.

Reproduce the fixed main experiment from this checkout (existing NumPy and the
built research engine are required; output directory must be new):

```bash
python scripts/experiment_online_rl.py prepare --output work/my-online-run \
  --seed-offset 1000000 --exclude-layouts work/online-rl-pilot-20261004/layouts.json
python scripts/experiment_online_rl.py smoke --output work/my-online-run
python scripts/experiment_online_rl.py train --output work/my-online-run
python scripts/experiment_online_rl.py evaluate --output work/my-online-run
python scripts/experiment_online_rl.py replay --output work/my-online-run
python scripts/check_online_rl.py --output work/my-online-run
```

Run an individual game using a saved final checkpoint and the exact pilot setup:

```bash
python scripts/play_online_rl.py --replicate 17 --board 3400001 \
  --opponent search --output work/my-online-game
```

This produces a result and full replay, not a browser room. Replicate 17 is the
first predeclared seed, not a policy selected by test performance. All three
checkpoints are retained. The standard headless `online_rl:factory` plugin is
also available with the frozen engine on `PYTHONPATH`, but its caller controls
setup; that configuration is not automatically equivalent to this arena.

**References:** [PPO](https://arxiv.org/abs/1707.06347),
[OpenAI Five](https://arxiv.org/abs/1912.06680),
[AlphaStar league](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/).

## A15 — Positional critic with learned-only action scores

Authorized on 4 October 2026 after A14. The parallel chess discussion was read
directly, including the subsequent objection to a permanent handwritten score.
The useful analogy is a learned estimate of position strength followed later by
planning. Catan's hidden hands and random outcomes mean this is an expected
return under particular policies, not a universal material score or an oracle
about unseen information.

### Hypotheses, scope and controls frozen before main outcomes

- **Strength hypothesis:** a critic trained from actual visited positions and
  completed engine-game outcomes improves fresh-game wins over the same actor
  trained with a scalar past-return baseline.
- **Mechanism hypothesis:** a state-dependent baseline reduces policy-gradient
  variance. Measure both baselines on the same fresh game trajectories, before
  fitting that batch's outcomes; prediction accuracy alone is insufficient.
- **User constraint:** no permanent hand score in focal action preferences or
  candidate pruning; no fabricated rewards or fixed-continuation labels.
- **Milestone:** implement, verify and evaluate this bounded comparison before
  deeper search. A negative or inconclusive result is a valid completed study.

Both arms use a zero-initialized 22-feature linear actor. Every action logit is
learned; there is no `hand_score / 2` offset. The actor samples from up to six
deterministic purchase plans, plus optional card-buy and card-play choices.
First-purchase expansion and plan retention use deterministic public action
hashes and purchase-type groups, never a position score. Funding sequences still
use the existing cost/legality-based trade planner, and a proven immediate win
can override sampling. These are declared structural restrictions, not a claim
to have eliminated every human design decision.

Unknown card outcomes are not guessed. Knight and Year of Plenty candidates
encode their known immediate public changes; other card candidates retain
source-position features and card-type indicators. Parameter choices within a
card type use a fixed hash. A provable knight win overrides sampling, including
before the roll and during a queued plan. Other non-action decisions use uniform
legal choices. **Opening placements retain the
same pip/expansion heuristic for all agents** to keep the comparison bounded.
Opponents remain fixed heuristic bots. Their scoring is not part of the focal
actor or critic. No broader search or new browser bot is introduced here.

The positional critic is a linear predictor with 32 coefficients, including an
unpenalized intercept, fitted by ridge least squares with penalty 0.1 on mean
squared error. Inputs are public/own position features with fixed scaling;
predictions are clipped to [-1,1]. Targets are +1/-1 from the learner's actual
completed games. Fit only the preceding four batches from that arm. The critic
used for a batch's advantages is frozen **before** that batch is collected.
Thus a reward cannot teach the baseline used to judge that very observation.

The control uses mean terminal return from all earlier batches. Both arms fit
shadow critics for identical-trajectory diagnostics, but only the critic arm
uses critic predictions in its actor update. Actor features, optimizer, menu,
game budget, fixed opponents and initial weights are identical. The first batch
must produce identical games and actor updates in the paired arms, since both
baselines begin at -1/3. The study uses Monte Carlo returns, not TD bootstrapping
or GAE; [GAE](https://arxiv.org/abs/1506.02438) supplies related value-baseline
motivation, while the clipped actor objective follows [PPO](https://arxiv.org/abs/1707.06347).

Main budget: three seeds × two methods × 256 games = **1,536 training games**.
Each method has eight batches of 32 games, against two fixed Builder opponents.
Training worlds and focal seats are paired across methods within each seed.
There is no evolving opponent pool in this controlled comparison.

Freeze the final scheduled checkpoints, then evaluate on 80 new primary boards
against Builder and 40 separate transfer boards against two-purchase search.
All three focal seats and seven arms (initial plus six trained policies) yield
**2,520 evaluation games**. The primary comparison is mean critic minus mean
scalar win rate against Builder, with a 95% paired whole-board bootstrap interval
over 10,000 resamples. Keep seats and all trained replicates inside each board
cluster. Transfer, per-seed effects and initial-policy comparisons are secondary.

Gradient diagnostics sum gradients over each game, including zero-choice games,
then compute sample variance within each fixed-policy batch. Aggregate those
within-batch variance traces, not a covariance mixing changing policy means.
These are descriptive diagnostics. Their reduction is not independently a
claim of stronger gameplay or a precise population-wide variance estimate.

**Important comparison limit:** removing the old score also changes the menu
and tactical handling relative to A14. Both A15 arms share these changes, so the
critic-versus-scalar comparison is controlled. Differences between A14 and A15
cannot isolate the effect of removing handwritten scores or adding a critic.

### Implementation and status

[Actor, menu and critic](scripts/critic_rl.py), [paired runner](scripts/experiment_critic_rl.py),
[numerical tests](tests/test_critic_rl.py), [trajectory and no-score audit](scripts/check_critic_rl.py).
The completed A14 files and checkpoints remain unchanged.

Integration checks completed. A schema test found that checkpoint export
shared mutable feature-name lists with module constants; this was fixed before
collecting integration games. The next integration run completed six smoke,
48 training and 84 evaluation games. Nine replays matched exactly, and all
12 integration updates reproduced. All three paired first batches produced
identical final states and actor updates as required. Twenty-one focused tests
(10 new plus 11 from A14) passed.

The focal policy passed a poison test with the old hand-scoring function
replaced by an exception: 269 reproduced integration actions, then 362 actions
on the main run's separate smoke games. Both sets passed 12 hidden-information
checks. Deterministic plan afterstates matched the actual native engine (37
integration checks and 24 main-smoke checks).

An independent Claude review found a missing immediate-win rule for a third
knight claiming Largest Army. The first main run was stopped before evaluation;
its frozen source and partial training are retained in
[the aborted run](work/critic-rl-20261004/ABORTED.md). The correction recognizes
known knight/plenty changes and forces a provable knight win even before the
roll or during a queued plan. Both phase fixtures now win in the native engine
with deliberately adverse actor weights. This is a rule correction, not a
choice of parameters based on held-out results.

Corrected main protocol: [frozen registration](work/critic-rl-v2-20261004/protocol.json).
Its 894 layouts are mutually distinct and exclude A14, integration, and aborted
main layouts. All six new smoke games completed. The corrected policy audit
reproduced 332 focal actions with hand scoring disabled, passed 12 hidden-state
checks and 17 native build-afterstate comparisons, and verified two immediate
knight-win cases. All registered training and evaluation games are now complete.
Existing A14 source and checkpoints remain frozen.



### Results and decision — completed 4 October 2026

All **1,536 training games and 2,520 evaluation games** completed without an
engine error or time-limit cutoff. The independent trajectory audit reproduced
all **48 actor/critic updates and 22,173 learned decisions**, including all three
identical paired first batches. Nine selected complete games replayed to exactly
the recorded native state and winner. A standalone frozen-policy example also
completed and saved its full trajectory.

| Opponents / held-out boards | Initial win rate | Scalar-trained mean | Critic-trained mean | Critic minus scalar, paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Builder / 80 | 5.42% | 6.11% | 6.25% | +0.14 pp [−1.25, +1.53] |
| Search / 40 | 2.50% | 3.61% | 3.61% | 0.00 pp [−2.50, +2.22] |

The primary critic-versus-initial difference was +0.83 pp [−1.81, +3.47], also
inconclusive. Individual training-seed effects vary in direction. These
intervals describe fresh-board variation conditional on the three fitted
replicates, not population-wide retraining stability.

On the same pre-fit trajectories, the critic reduced summed within-batch
whole-game gradient variance by **5.84% in scalar-arm data and 4.37% in
critic-arm data**. Return-prediction MSE fell from 0.3642 to 0.3458 and from
0.2953 to 0.2863, respectively. These descriptive improvements did not produce a
demonstrated win-rate advantage within the registered budget.

**Decision:** retain a reproducible research agent; do not promote it as a
stronger playable opponent. This study supports the feasibility of learning
from actual engine interaction without hand-score action preferences. It does
not establish that the critic improves strength, that the restricted actor can
learn strong Catan at this budget, or that engine interaction outperforms a
matched offline-training alternative. A14/A15 differences cannot establish the
causal effect of removing the hand score because their menus and tactics differ.

**Recommended next bounded experiment, not yet run:** compare the same learned
actor with and without shallow public-rule lookahead using a learned leaf value,
on fresh boards with a fixed search budget. Treat that value as policy-dependent;
A15's weak-policy critic is not an optimal-play oracle. Keep the comparison
separate from any expansion of the action menu, reward shaping or opening policy.
This addresses the planning part of the chess analogy without attributing a
bundle of changes to the critic.

Saved evidence: [report](docs/benchmarks/critic-rl-2026-10-04.json),
[comparison chart](docs/benchmarks/critic-rl-2026-10-04.png),
[protocol](docs/benchmarks/critic-rl-protocol-2026-10-04.json),
[audit](docs/benchmarks/critic-rl-audit-2026-10-04.json),
[exact replay checks](docs/benchmarks/critic-rl-replays-2026-10-04.json), and
[review disposition](work/critic-rl-v2-20261004/review-disposition.md).
The six final checkpoints are `docs/benchmarks/critic-rl-{scalar,critic}-{17,31,53}-2026-10-04.json`.
Frozen engine, training trajectories and evaluation records remain under
`work/critic-rl-v2-20261004/` and must be retained for full reproduction.

### Run and inspect this implementation

After the registered run, these commands audit its frozen source, replay saved
games, and play a new game with a chosen trained policy:

```bash
python scripts/check_critic_rl.py
python scripts/experiment_critic_rl.py replay
python scripts/play_critic_rl.py --method critic --replicate 17 --board 5400001 --output /tmp/catan-critic-example
```

The last command requires a new output directory and writes the complete native
engine trajectory. It uses the study's three-player arena; it is not a browser
bot integration. `--method scalar` selects the matched baseline-trained actor.
The critic is needed during training; gameplay uses the resulting actor weights.


## Two-hour exploration — 4 October 2026 (paused and resumed)

Authorized to explore RL methods, consult Claude and research primary sources.
Prior experiments remain frozen. Started 07:46 UTC; the user paused near the end
and resumed at 10:09 UTC to finish the registered comparison. The session prioritizes actual engine outcomes,
matched controls and fresh held-out layouts over a larger collection of methods.

Claude consultations recommended testing the weak-policy floor, learned-value
lookahead, and stronger exploration. Independent checks refined that advice:
all 32 PPO proposals in every A15 model were accepted, so simply relaxing its KL
cap cannot change those completed runs. One-third is a symmetric-agent reference,
not an expected random-policy win rate against stronger opponents. All three
replicates are retained; no best-seed selection. A14-versus-A15 is a bundled
architecture contrast, not a clean attribution to one change.

### A16 — Frozen learned-value planning

**Hypothesis:** wider deterministic public-rule planning improves wins when
scored by the same learned positional value. **Goal:** measure the planning part
of the chess analogy without retraining or pretending the weak-policy critic is
an optimal-play oracle.

Four conditions for each A15 critic-trained replicate: original stochastic actor,
actor argmax, learned critic ranking the original menu, and the same critic
ranking an expanded menu of at most 64 candidates. The expanded menu retains the
original candidates, adds all first purchases and second purchases following at
most eight hash-selected first purchases, then truncates additions by public
hash. No hand-score ranking, hidden-state rollouts or imagined card draws.

Primary: expanded-value minus small-menu-value win rate against Builder, averaged
over all three frozen replicates. Secondary contrasts separate learned-value
ranking from actor scoring and greedy selection from sampling. Register 60 new
primary boards and 30 transfer boards, all three seats and 12 arms: 3,240 games.
Use 10,000 paired whole-board bootstrap draws; intervals conditional on the
fitted models. No positive-result checkpoint selection.

Sixteen integration smoke games completed. The policy audit reproduced 376 focal
actions with hand scoring disabled, checked 16 hidden-state swaps and 174 exact
native-engine build afterstates, and confirmed the wider menu contains the small
one. Twenty-four focused numerical tests passed. Claude's implementation review
found no material defect. A syntax error during initial setup was corrected
before any games ran.

Implementation: [policy](scripts/value_search_rl.py),
[runner](scripts/experiment_value_search.py),
[audit](scripts/check_value_search.py),
[protocol](work/value-search-20261004/protocol.json).
**Completed:** 3,240 held-out games, no errors/caps. Builder win rates were
5.74% actor sampling, 6.48% actor argmax, 5.56% small-menu value and 4.63%
expanded-menu value. Primary expanded minus small-menu difference: **−0.93 pp
[−2.59, +0.56]**. Transfer rates were 3.70%, 6.67%, 1.85% and 2.22%; expanded
minus small-menu: +0.37 pp [−1.11, +1.85]. No demonstrated planning benefit.
The exploratory small-menu-value versus actor-argmax transfer contrast was
−4.81 pp [−7.78, −1.48]; this is unadjusted secondary evidence, not a selected
primary result. The main policy audit reproduced 403 actions with hand scoring
disabled, 16 private-state checks and 89 native afterstates. Twelve exact full
replays matched. The 144-game integration panel was excluded from main layouts.

Decision: do not use this weak-policy value as a search oracle. The result is
specific to these critics, features and public afterstates, not a general
rejection of learned-value search. Saved [report](docs/benchmarks/value-search-2026-10-04.json),
[protocol](docs/benchmarks/value-search-protocol-2026-10-04.json),
[audit](docs/benchmarks/value-search-audit-2026-10-04.json) and
[replays](docs/benchmarks/value-search-replays-2026-10-04.json).

Reference: [AlphaZero](https://arxiv.org/abs/1712.01815) motivates learned evaluation
plus planning; this experiment is a small public-afterstate test, not AlphaZero,
MCTS, full self-play, or a perfect-information solution to Catan.


### A17 — Paired parameter exploration versus Monte Carlo PPO

**Hypothesis:** a coherent policy-parameter perturbation across a complete game
finds useful strategies more efficiently than the existing action-space policy
gradient at an equal engine-game budget. **Goal:** evaluate an alternative learning
method without changing the actor representation, menu, opponents or terminal
win/loss objective.

Both methods start at zero and use the same 22-feature stochastic actor. PPO uses
the existing clipped Monte Carlo update and a past-return scalar baseline.
Parameter search uses eight Gaussian directions, noise scale 0.5, four actual
games per sign per direction, paired positive/negative perturbations, learning
rate 0.15 and maximum update norm 1. Direction-mean reward standard deviation
normalizes the update; zero differences produce no manufactured learning. All
directions are used. This is ARS-inspired, not a reproduction of its continuous
control benchmarks or an exact ARS-V2 implementation.

Each perturbation pair shares initial board, seat, engine RNG, policy seed and
opponent seeds. Subsequent chance consumption can diverge with play. Equal games
do not mean identical information: PPO uses 64 different worlds per batch;
parameter search uses the first 32 worlds twice for paired perturbations.

Registered main budget: **three seeds × two methods × eight batches × 64 games
= 3,072 training games**, then 40 primary and 10 transfer boards × three seats
× seven arms = **1,050 evaluation games**. Main contrast: parameter-search mean
minus PPO mean against Builder, paired whole-board bootstrap, 10,000 draws.
No checkpoint or hyperparameter selection from evaluation. This is one fixed
configuration per method with three training replicates, not a general algorithm
ranking. The originally considered 12,288-game training design was not launched;
a smaller budget was registered before main outcomes to fit the remaining time.

The integration pilot completed 96 training games. Five mathematical tests cover
zero signal, update direction, affine reward scaling, step bounds and reproducible
perturbations. Claude's independent implementation review found no material
defects in pairing, return ordering, update, frozen source or statistics.

Implementation: [parameter update](scripts/parameter_rl.py),
[runner and audit](scripts/experiment_parameter_rl.py),
[tests](tests/test_parameter_rl.py),
[registered protocol](work/parameter-rl-20261004/protocol.json).
The pilot completed all 84 evaluation games; its audit reproduced 12 updates
and 730 PPO decisions, checked 24 antithetic starting-state pairs, and matched
nine native replays. Main smoke verification reproduced 198 focal actions with
hand scoring disabled, checked 12 hidden-state swaps and 37 public afterstates,
and passed both immediate-knight-win fixtures. All 29 focused tests passed.
**Completed:** all 3,072 training and 1,050 evaluation games finished without
errors or caps. Primary win rates: initial 5.83% (7/120), PPO 4.44% (16/360),
parameter search 5.00% (18/360). Primary parameter-search minus PPO difference:
**+0.56 pp [−1.11, +2.50]**. Neither trained method established an improvement over
the initial policy. The small ten-board transfer panel recorded zero initial/PPO
wins and one parameter-search win; it is too sparse for a useful strength claim.
A degenerate empirical bootstrap interval when both arms never win does not
prove equal population performance.

Decision: no demonstrated parameter-search advantage at 512 games per replicate,
and no promotion of either agent. Sparse terminal wins, restricted menus,
hand-designed feature coverage and random non-action handling remain plausible
bottlenecks, not experimentally isolated explanations. A larger-budget learning
curve was proposed but not run. The next useful bounded test is an action/menu
coverage and trajectory diagnosis before spending substantially more training
compute or introducing several architectural changes together.

The user paused the run for Dota and then explicitly resumed it. Completed
batches were loaded with hash checks; the interrupted batch was recollected.
Only the 48 completed registered updates enter the final result. The audit
reproduced all 48 updates and 21,903 PPO decisions, checked 768 antithetic
starting-state pairs, and matched nine complete native replays. A standalone
frozen-policy game completed and saved its full replay.

Saved [report](docs/benchmarks/parameter-rl-2026-10-04.json),
[protocol](docs/benchmarks/parameter-rl-protocol-2026-10-04.json),
[policy audit](docs/benchmarks/parameter-rl-policy-audit-2026-10-04.json), and
[training/replay audit](docs/benchmarks/parameter-rl-audit-2026-10-04.json).
All six final checkpoints are `docs/benchmarks/parameter-rl-{ppo,ars}-{17,31,53}-2026-10-04.json`.
Full source and trajectories are retained in `work/parameter-rl-20261004/`.

Run a new research-arena game with a fresh output directory:

```bash
python scripts/play_parameter_rl.py --method ppo --replicate 17 --output /tmp/catan-ppo-example
python scripts/experiment_parameter_rl.py audit --output work/parameter-rl-20261004
```

This is a usable headless research agent, not a browser-bot replacement.

References: [ARS](https://arxiv.org/abs/1803.07055),
[PPO](https://arxiv.org/abs/1707.06347). Potential-based shaping was considered but
not run: with undiscounted full-episode Monte Carlo returns and zero terminal
potential, its return telescopes to terminal reward minus starting-state
potential, acting as a baseline rather than automatically adding useful temporal
credit assignment. [Reward-shaping theorem](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf).

### Exploration outcome and artifacts

The two new main studies completed **7,362 engine games**: A16's 3,240 evaluation
games plus A17's 3,072 training and 1,050 evaluation games. Integration and smoke
games are separate. Both registered primary comparisons were inconclusive;
there is no stronger playable-bot claim. [Comparison chart](docs/benchmarks/rl-exploration-2026-10-04.png).
Claude was consulted twice for approach selection and once for a focused training
implementation review; [consultation synthesis](work/rl-exploration-20261004/claude-consultation.md)
and [review disposition](work/rl-exploration-20261004/parameter-review.md) are retained.
The numerical suite passed 29 tests, and all earlier frozen experiments still
passed their source/model/layout checks. Recommended next step: diagnose action
coverage and weak trajectories before another larger training run.


## Three-hour follow-up — expanded choices (authorized 4 October 2026)

The user explicitly requested expanding the action menu and trying additional
combinations, then authorized about three more hours of exploration beginning
10:30 UTC. Previous experiments remain frozen. New experiments will record menu
coverage/caps as well as wins; more candidates is not itself a strength result.

### A18 — Train with expanded menus and purchase combinations

**Hypothesis:** useful choices were excluded from the small menu; training with
broader legal plans improves fresh-game performance. **Goal:** test expansion
during both learning and deployment, unlike A16's frozen weak-value ranking.

Three zero-initialized 22-feature PPO actors share reward, update, opponents and
training worlds: original small menu; a wide menu retaining every canonical
funded single purchase and exploring two purchases; and a combination menu with
up to three purchases, alternative surplus-resource funding paths, every legal
card parameter choice in the action phase, and Year of Plenty followed by builds.
No guessed development draws, robber thefts or private-hand outcomes. Old card
handling and fixed openings remain part of the scope.

Budgets limit expanded nodes to 64, visited public states to 256 and final plans
to 128, except mandatory single-purchase/card choices are preserved if they exceed
the latter limit. Funding alternatives are capped at 4 per cost and 64 explored
funding states. This is explicitly not all possible Catan combinations. Known
winning plans get the same rules-based priority as before. Choice counts change
initial sampling probabilities, so every menu gets its own untrained control.

Native fixtures already demonstrate 95 three-purchase plans, 10 Plenty→city plans,
and two distinct ways to fund the same purchase. All 214 inspected fixture plans
executed legally and matched their predicted public afterstates. During setup,
state deduplication was strengthened to include own development cards and played
knights; the old18-game smoke run is retained separately and excluded from the
corrected integration split. It supplied no training or strength result.

Code: [menu and policy](scripts/menu_rl.py),
[runner](scripts/experiment_menu_rl.py), [native audit](scripts/check_menu_rl.py).
Status: main study completed and audited; independent Claude review completed;
the corrected integration run completed 72 training and 144 evaluation games.
All 18 updates and 1,010 decisions reproduced; nine full replays matched. Auditing
nontrivial smoke choices checked 96 native afterstates and 12 private-state swaps.
Claude found a forced-win retention edge case when mandatory choices exhaust the
menu budget; a discovered winning plan now survives that cap. Its other note was
that funding-cap diagnostics combine the solution quota and node budget; this is
explicitly documented as an incompleteness flag, not solely a timeout measure.

**Frozen main budget:** three methods × three replicates × 1,024 training games
= **9,216 training games**, then 60 primary and 30 transfer boards × 3 seats × 12 arms
= **3,240 evaluation games**. Primary: trained combo minus trained small against
Builder. Secondary: wide comparisons and each trained menu versus its own
untrained control. Entire board clusters retain all seats/replicates in 10,000
bootstrap resamples. No test-driven model selection.
[Main protocol](work/menu-rl-20261004/protocol.json). Main smoke verification passed (262 focal actions, 12 private-state swaps,
60 native afterstates, and 214 constructed legal-plan checks). Reference: [PPO](https://arxiv.org/abs/1707.06347).

**Result:** all 9,216 training and 3,240 evaluation games completed, no errors/caps.
Primary trained win rates: small **7.22%** (39/540), wide **6.67%** (36/540),
combo **4.63%** (25/540). Registered combo−small difference **−2.59pp**, 95%
paired-board interval **[−5.19,0.00]pp**: no demonstrated benefit from expansion.
Wide−small: −0.56pp [−2.78,+1.67]. On exploratory search-opponent transfer,
small3.70%, wide1.85%, combo1.48%; combo−small −2.22pp [−4.44,−0.37].

Each trained policy improved against its own zero-weight control on the primary
panel: small +5.00pp [2.41,7.59], wide +5.56pp [2.96,8.33], combo +2.96pp
[0.37,5.56]. These secondary comparisons show restricted learning in this arena,
not a competent general Catan bot; uncertainty is conditional on the three fitted
replicas and fixed initial policies. Transfer gains versus initialization are
not established. No automatic promotion.

Coverage: combo selected added choices11,476/41,829 learned decisions (**27.4%**),
reached a search/retention cap on 1,307 (**3.1%**), and offered a three-purchase
plan on 253 (**0.6%**). Mean candidate counts were4.85 small,10.71 wide,11.43
combo. Added actions are being used; their existence alone does not establish
better decisions. The representation, exploration prior and reward sparsity
remain candidate limits. This motivates A19's separately frozen control.
[Summary](docs/benchmarks/menu-rl-2026-10-04.json),
[coverage](docs/benchmarks/menu-rl-coverage-2026-10-04.json),
[replay launcher](scripts/play_menu_rl.py). All 288 updates and 126,994 recorded decisions reproduced, and nine full native
replays matched. The saved-policy launcher also completed a fresh game.
[Audit](docs/benchmarks/menu-rl-audit-2026-10-04.json).


#### A18 post-result diagnosis: available choices can still look identical

A descriptive audit of all 41,829 combination-menu training decisions found
identical actor vectors among distinct candidate plans in 20,385 menus (48.7%);
the selected plan belonged to such a group 7,989 times (19.1%). Some duplicates
may be strategically equivalent; these counts alone do not establish harm.

A concrete gap is Monopoly: 100 recorded menus exposed all five resource choices,
yet all five received identical features and probabilities. No possible fitted
weights can distinguish them in that representation. A legal native fixture
showed payouts 0/2/9 cards across resources. In Base Catan, public bank plus own
hand gives the exact aggregate held by opponents (`19-bank-own`), so the total
Monopoly gain is known even though its per-opponent distribution is private.
Existing `Position.after` already computes this known own-hand effect, but the
frozen A18 menu conservatively used source-state features for Monopoly. Native
checks confirmed that the actor's own/public afterstate fields match exactly.

This corrects the earlier blanket description of Monopoly payoff as unknown.
The frozen study remains intact; no outcomes or checkpoints were revised. It is
an actionable representation gap for a new training study, not proof that it
caused the whole win-rate deficit (only 0.24% of recorded choices exposed Monopoly).
The wider lesson is to check what distinguishes candidate features as well as
whether the action exists in the menu. A relevant future design is conditional
action heads with legal masks, as in the [Catan RL project](https://settlers-rl.github.io/):
learn action type and its parameters while sharing feedback across related choices.
This is a proposal, not an implementation or a guarantee of sample efficiency.
[Huang and Ontañón (2022)](https://arxiv.org/abs/2006.14171) justify
state-dependent invalid-action masking for policy gradients. That supports using
engine legality in a future structured policy; it does not justify pruning useful
legal moves or solve identical representations. Our existing menus already
filter for legality, so masking itself is not a new experimental intervention.
[Diagnostic](scripts/diagnose_action_features.py),
[record and native fixture](work/action-feature-diagnosis-20261004/summary.json),
[visual explanation](docs/benchmarks/action-feature-diagnosis-2026-10-04.png).

A second legal native fixture exposed 15 Year of Plenty pairs with identical
actor vectors: playing the card and continuing versus playing the same card
and immediately ending the turn. The engine confirms different next phases and
players. The actor cannot learn that commitment distinction with its current
inputs. A future matched representation study should expose the end-turn flag
or separately test removing that option. This fixture establishes the gap, not
its frequency or effect on win rate.
[Native commitment check](scripts/diagnose_plan_commitment.py),
[15 reproduced pairs](docs/benchmarks/action-commitment-diagnosis-2026-10-04.json).

A feasibility repair now preserves the exact menu and exposes these two pieces
of information through independent switches. The matched control has the old
22 columns plus a zero column; the commitment switch uses that column for a
centered end-turn flag. The Monopoly switch uses its known own/public afterstate.
Zero-weight probabilities are unchanged. Six native game replays plus the two
fixtures checked 122 menus, 570 candidate vectors, 122 private-state swaps,
15 commitment pairs and five Monopoly effects with handcrafted scoring disabled.
This is a tested feature constructor, **not a trained or stronger policy**.
The next controlled study can separate the two repairs in a 2×2 design while
holding menus, exploration, opponent, optimizer and game budgets fixed. It should
retain a whole-game primary outcome; rare card fixtures alone cannot establish
improved play.
[Repair](scripts/repaired_action_features.py),
[verification](scripts/check_repaired_action_features.py),
[audit](docs/benchmarks/action-representation-repair-audit-2026-10-04.json).

The follow-up integration pilot completed **128 native training games plus
12 post-training deployment games** across control/Monopoly/commitment/both.
Every one of its 16 updates was reproduced from 1,768 recorded decisions;
all 140 games and 12,807 focal actions replayed exactly. The zero-weight control
matched 777 A18 actions, and all four initial configurations produced identical
traces on eight common games (24 comparisons). Only one training menu per arm
exposed Monopoly: this is emphatically not a strength test of that rare repair.
The learned-policy wrapper is research-only; it does not change the playable bot.
[Policy](scripts/repaired_menu_rl.py), [pilot](scripts/pilot_repaired_menu_rl.py),
[protocol](docs/benchmarks/representation-pilot-protocol-2026-10-04.json),
[full update/action audit](docs/benchmarks/representation-pilot-summary-2026-10-04.json).

### A19 — Balance plan counts and train through self-play

**Hypothesis:** more menu entries can distort exploration before learning; equal
initial probability across first-operation families, and opponents that evolve
with the learner, may improve terminal-outcome learning. These are separate
factors in a 2×2 experiment: flat/balanced sampling × Builder/self-play training.
Every condition uses the unchanged A18 combination menu and 22-feature actor.

Balanced logits add `-log(number of candidates in the family)`. Families are the
first non-maritime operation, separating road/city/settlement, buying a card,
ending the turn, and each development-card type. At zero weights each available
family has equal total probability. This is a structural exploration prior,
not a handcrafted value score; it does not guarantee equal family mass after
learning or eliminate every kind of action redundancy.

Self-play rivals use the actor checkpoint frozen before each batch, independent
random streams, and no learning during that batch. Only focal decisions update
the actor. This changes opponent distribution and nonstationarity together; it
cannot isolate the effect of opponent strength. All final policies face common
held-out Builder and search opponents, with separate flat/balanced zero-weight
controls. Fixed pip openings and random non-action handling remain.

Status: integration pilot completed: 96 training games, 168 evaluation games,
24 reproduced updates, 1,842 recorded decisions, nine native full replays, no
errors or caps. These tiny pilot strength estimates are not confirmatory. Twelve timing
probe games completed. Independent verification reproduced 540 focal and 713
rival actions, checked 16 hidden-state swaps, and matched two full flat-mode
traces to A18. Four mathematical tests cover initial family mass and PPO gradients
with nonzero base logits. Claude's implementation review returned no findings.

**Frozen main budget:** four conditions × three replicates × 1,024 training
games = **12,288 training games**, then 60 primary and 30 transfer boards ×
3 seats × 14 arms = **3,780 evaluation games**. Main layouts exclude every
previous main study and relevant pilot. Primary: balanced self-play minus flat
Builder-trained actor against Builder (combined package). Secondary contrasts
separate each factor and compare trained models with their own initial control.
[Protocol](work/balanced-rl-20261004/protocol.json).

**Completed main result:** all 12,288 training games and 3,780 evaluation games
finished, with zero errors or caps. Trained policies retain all three scheduled
replicates; no checkpoint was selected using evaluation results.

| Training condition | Builder wins (540 games) | Search transfer wins (270 games) |
| --- | ---: | ---: |
| Flat exploration, Builder training | 4.81% | 2.96% |
| Balanced exploration, Builder training | 6.85% | 7.04% |
| Flat exploration, self-play | 5.74% | 5.93% |
| Balanced exploration, self-play | **10.37%** | **7.04%** |

The registered combined-package contrast is **+5.56 percentage points
[2.78, 8.70]** against Builder. The exploratory transfer contrast is +4.07
[1.11, 7.04]. This supports the combined intervention on these held-out panels,
conditional on the three fitted replicas. It does not establish strong play.

Secondary contrasts help interpret it: self-play under flat sampling is only
+0.93 points [-0.93, 2.96] against Builder, while balancing within self-play is
+4.63 [1.85, 7.59]. Self-play within balanced sampling is +3.52 [0.74, 6.67].
These are unadjusted secondary comparisons, not three additional confirmatory
claims. Against search opponents, balanced Builder training and balanced
self-play both average 7.04%; the self-play increment there remains uncertain.
Balanced self-play also beats its own untrained balanced control by +7.04
[3.89, 10.37] against Builder. Training self-play win rates around one third are
not comparable to wins against Builder and were not used to claim progress.

A final-policy audit reproduces 26 native games, 2,685 focal actions and 1,277
rival actions, covering all 12 final models, both initial controls and six
last-batch self-play games with their actual frozen trained rivals. Handcrafted
scoring was disabled during learned-policy replay.
[Main results](docs/benchmarks/balanced-rl-2026-10-04.json),
[final-policy audit](docs/benchmarks/balanced-rl-final-policy-audit-2026-10-04.json).

The full training audit also reproduced all **384 updates from 213,889 recorded
decisions and 12,288 game outcomes**, plus nine sampled native final-state replays.
[Training audit](docs/benchmarks/balanced-rl-audit-2026-10-04.json),
[paired contrasts](docs/benchmarks/menu-balanced-rl-2026-10-04.png).

Code: [policy](scripts/balanced_menu_rl.py),
[runner](scripts/experiment_balanced_rl.py),
[policy verification](scripts/check_balanced_menu_rl.py).
References: [action redundancy](https://proceedings.mlr.press/v161/baram21a.html)
motivates examining how action multiplicity affects exploration, but our family
count correction is a different, deliberately simple intervention;
[PPO](https://arxiv.org/abs/1707.06347) supplies the update framework;
[AlphaZero](https://arxiv.org/abs/1712.01815) motivates engine self-play, without
transferring its perfect-information search guarantees to Catan.

### A19b — Greedy deployment of the balanced self-play package

A19 identified balanced exploration plus self-play as a promising package. This
follow-up retains all three of those final actors and tests greedy versus sampled
deployment on entirely fresh layouts, excluding A18, A19, A21b, A24 and the
representation pilot. Selection of the package used A19 results; selection of a
replica, temperature or checkpoint using this follow-up is prohibited.

**Hypothesis:** choosing the highest-probability action improves deployment over
continued sampling. Greedy includes the same family-count base logits and uses
first-index tie breaking; it does not substitute a handcrafted value function.
All menus, weights, non-action behavior and winning-move rules stay fixed.

**Registered budget:** 60 Builder and 30 search-opponent boards × three seats ×
three replicas × two modes = **1,620 evaluation games**, plus 18 smoke games.
Primary: greedy minus sampled against Builder, paired whole-board bootstrap with
10,000 draws. Search transfer is exploratory; intervals condition on the three
already-fitted actors. This is evaluation of a deployment rule, not new learning.
Before main evaluation, all 18 smoke games completed. Policy replay reproduced
2,007 focal actions and 987 exact sampled-mode matches to A19. Native layout
fingerprints were additionally checked against all 27 then-existing layout
registers with no overlap. The research replay launcher supports this experiment;
a separate fresh greedy game completed successfully.

[Protocol](work/balanced-deployment-20261004/protocol.json),
[policy](scripts/balanced_deployment_rl.py),
[runner](scripts/experiment_balanced_deployment.py).
Reference: [evaluation modes](https://stable-baselines3.readthedocs.io/en/master/common/evaluation.html).

**Completed result:** all 1,620 evaluation games completed with zero errors or
caps. Against Builder, greedy wins **10.93% (59/540)** versus **7.22% (39/540)**
for sampling, a registered paired improvement of **+3.70 percentage points
[0.74, 6.67]**. Against search opponents, greedy wins **9.63% (26/270)** versus
**4.44% (12/270)**, an exploratory +5.19 points [1.48, 8.89]. All three fixed
replicas have positive observed differences in both panels; the intervals still
condition on those trained models rather than estimating arbitrary training-seed
variation.

This supports greedy deployment for this particular balanced self-play package
on the tested opponents. It does not overturn A24's inconclusive finding for the
older flat Builder-trained actors, and absolute strength remains low. A19 and
A19b use distinct boards and controls: their percentage-point improvements must
not be added or their raw win rates treated as a direct matched comparison.
[Results](docs/benchmarks/balanced-deployment-2026-10-04.json).
The final audit checked all 1,638 saved game hashes and reproduced nine native
final states: [audit](docs/benchmarks/balanced-deployment-audit-2026-10-04.json).

### A20 — Sequential purchase blocks (verified prototype, parked)

**Hypothesis/goal:** choosing again after each funded purchase removes the
whole-plan end-turn commitment and permits longer, adaptive combinations without
enumerating an entire turn in advance. The [prototype](scripts/sequential_menu_rl.py)
uses all canonical/limited alternative funded single purchases, development buys,
legal card plays and end-turn. It retains A19's family balancing and 22 features.
Unknown draws/thefts are not invented; the next choice reads the actual engine.
This changes credit-assignment granularity as well as action access.

Twelve native integration games completed without errors/caps. A constructed
legal-state verification executed four purchases in one turn, then bought a card
and exposed a fresh decision afterwards; 15 candidate plans executed natively,
known build features matched, and hidden deck/RNG changes left choices unchanged.
These constructed fixtures are correctness checks, not training data or strength
evidence. No main training budget or strength claim. Parked when the other session's
search handoff arrived, preserving the runnable prototype and
[verification](scripts/check_sequential_menu_rl.py).
Reference: [temporal abstraction/options](https://www.sciencedirect.com/science/article/pii/S0004370299000521)
explains why action duration and commitment are meaningful design choices; this
prototype does not learn option termination or claim to reproduce that algorithm.

### A21 — Observation-based search (MCTS/RHEA screen completed)

The [parallel-session handoff](work/search-feasibility-20261004/handoff.txt)
recommends a staged training-free search pilot while retaining the current
heuristic. Ordinary minimax is a poor direct fit for hidden information, dice and
three independent players. RHEA was initially deferred, then included in the
user-requested bounded screen below. No playable-bot replacement.

**Hypothesis/goal:** engine continuations can improve a root decision without a
training dataset. Compare flat Monte Carlo allocation with a small single-observer
information-set tree, using the same candidate menu, fixed Builder opponent model,
rollout policy, horizon, score and compute limits. This still simulates hypothetical
futures inside the actual rules engine; it is training-free, not simulation-free
or heuristic-free.

The input is only the rule-authorized public/own observation. The existing
`lookahead.sample_game` reconstructs approximate worlds from aggregate resources,
public hand/card counts, own cards and known public card plays. It does not infer
per-seat resources from full trade/production history; rival held cards are treated
as playable. No actual hidden snapshot or future RNG enters search. Native copies
are made only from these reconstructed worlds. Tree nodes are keyed by the focal
player's public/own view and public event history, with own decision-path hashes
in the screened version; rivals follow explicit fixed
Builder models rather than acting as a coordinated minimizer.

Initial measured gate: nine actual archived early/middle/late states, all 54
rollouts completed. Median Builder continuation took 0.026s to one own-cycle,
0.057s to two cycles, and 0.525s to terminal (terminal range0.151–1.430s), under
concurrent RL load. Random weighted rollouts were faster but would change the
continuation assumption; the proposed search retains Builder. A development
check found and corrected new simulated event IDs being lower than archived
public-history IDs before any arena registration; the initial timing file is
preserved. [Profile](work/search-rollout-20261004/profile.json).

Current prototype uses the same small A15 menu in both arms, with end-turn
retained. Terminal utility is +1/-1; a two-own-cycle cutoff uses
`tanh(Builder.value(position)/200)`, explicitly a heuristic score, not win odds.
At most240 native actions per simulation; cap outcomes are retained and excluded
from value updates, never assigned invented losses. Budget profiling covers
0.1/0.5/2s soft deadlines, completing the current bounded simulation. Any later
arena needs a frozen budget, fresh layouts, whole-board paired uncertainty and
no promotion based on a small screen.

Code: [rollout path](scripts/search_rollout.py),
[search](scripts/information_search.py), [gate](scripts/check_information_search.py).
Reference: [ISMCTS](https://eprints.whiterose.ac.uk/id/eprint/75048/1/CowlingPowleyWhitehouse2012.pdf).
**Completed screen (2026-10-04):** added [RHEA](scripts/rhea_search.py) and a
[frozen paired arena](scripts/experiment_planning.py). Four arms: same-menu greedy
heuristic, flat Monte Carlo, ISMCTS, and RHEA. Eight fresh Builder boards and four
fresh existing-search boards, all three seat rotations: **144 games**, all
completed in 456 seconds with four workers, below the predeclared 1,200-second
ceiling. Layout fingerprints exclude prior registered experiments. Each search
gets the same soft 0.5-second decision budget, menu and two-own-cycle cutoff.

RHEA is a small (1+1) evolutionary planner with four quantile genes. Each future
gene selects from a freshly computed legal menu, rather than issuing a potentially
illegal prerecorded action. Parent and child are each evaluated on the same two
fresh sampled worlds; incomplete/capped comparisons cannot replace the parent.
Execute the first macro and replan. This implementation starts from the greedy
heuristic; flat/ISMCTS explore roots without that initialization, so comparisons
include this prior difference. It learns no persistent weights and uses no warm
start. Reference: [RHEA](https://arxiv.org/abs/2003.12331).

| Focal method | Wins against two Builders | Wins against two existing search bots |
| --- | ---: | ---: |
| Same-menu heuristic | 4/24 (16.7%) | 0/12 (0.0%) |
| Flat Monte Carlo | 5/24 (20.8%) | 1/12 (8.3%) |
| ISMCTS | 5/24 (20.8%) | 4/12 (33.3%) |
| RHEA | 7/24 (29.2%) | 3/12 (25.0%) |

The declared primary contrast, ISMCTS minus flat against Builder, is **0 percentage
points**, paired whole-board 95% bootstrap interval **[-16.7, +16.7]**. RHEA minus
flat is +8.3 points [0.0, +20.8]; RHEA minus heuristic is +12.5 points [+4.2, +25.0].
Transfer ISMCTS minus flat is +25.0 points [0.0, +50.0]. These are only eight/four
board clusters and one stochastic run per seat/arm; secondary intervals have no
multiplicity correction. The favorable secondary estimates are screening signals,
not confirmation or evidence of human-level play. The same-menu heuristic is a
restricted control, not the playable bot.

Actual searched decisions averaged 0.532–0.538 seconds, with 95th percentiles
0.579–0.597 seconds. Search games averaged 9.6–12.7 seconds versus the control's
1.0–2.1 seconds. Across the arena: **17,169 simulations, zero rollout caps**.
ISMCTS revisited non-root nodes only 415 times across 5,459 simulations, leaving
little repeated tree search at this budget. RHEA changed the greedy root plan on
144/664 nontrivial decisions (21.7%); it was not merely returning the initializer.
That rate alone does not establish causation for its wins. A profiled development
position spent 1.12 of 1.61 seconds in Builder decisions; optimizing that Python
path is a concrete next performance target, not evidence of an engine-core limit.

The nine-position latency gate (early/middle/late) yielded about 2 simulations at
0.1 seconds, 10–12 at 0.5 seconds, and 36–42 at 2 seconds. All 81 timed searches
completed without rollout caps. Verification also passed 27 deterministic
searches, 81 independent-world root-plan executions, three deliberately capped
fallback checks, four RHEA unit tests, nine actual hidden-hand/deck/RNG swap
checks, **144 exact native replays and 4,838 recorded plan/menu checks**.
Wall-budget policy choices depend on machine load; native replay verifies the
recorded transitions, not identical future wall-budget decisions.

**Decision:** modest promise for RHEA and an exploratory transfer signal for
ISMCTS, but no primary evidence that the tree improves on flat Monte Carlo.
Keep the playable heuristic. Recommended next milestone is faster Builder
rollouts followed by a separately registered larger matched arena; do not promote
or expand the bot based on this small screen. Full posterior inference, terminal
search, Seafarers and human play remain untested.

[Durable results](docs/benchmarks/planning-2026-10-04.json),
[protocol](docs/benchmarks/planning-protocol-2026-10-04.json),
[raw games and frozen code](work/planning-screen-20261004),
[hidden-state audit](scripts/check_planning_visibility.py),
[plan/replay audit](scripts/audit_planning_games.py).
After the games, a concurrent addition of a Base3 guard to an unused shared
`rollout()` function correctly tripped the mutable-runner hash check. Reporting
and replay were rerun from the unchanged frozen code; that guard does not affect
any function used by the arena. Preserve that snapshot when reproducing:

```sh
python work/planning-screen-20261004/source/scripts/experiment_planning.py report --output work/planning-screen-20261004
python work/planning-screen-20261004/source/scripts/experiment_planning.py replay --output work/planning-screen-20261004
python scripts/audit_planning_games.py
python scripts/check_planning_visibility.py
python -m pytest tests/test_rhea_search.py -q
```


### A21b — Fixed-simulation search follow-up (completed)

While the parallel session completed A21's0.5-second MCTS/RHEA screen, this
session independently froze a follow-up using24 simulations per nontrivial
decision. It tests flat versus information-set tree allocation with identical
candidate access, two-own-cycle cutoff, Builder continuation and 240-action cap.
A same-menu greedy heuristic and the unchanged Builder are contextual controls.
This is a different registered arena, not additional rows pooled into A21.

Budget:20 primary Builder boards +10 transfer search boards ×3 seats ×4 arms
= **360 games**, plus12 smoke games. Scheduling ceiling60 minutes, at most four
games in flight. Fixed simulation counts match sampling budgets, not exact wall
time or native action counts; those are measured. Main parameters were frozen
before seeing the parallel screen's results. Its layouts were additionally
checked disjoint before this main evaluation. Primary: ISMCTS−flat against
Builder; other contrasts exploratory. No result-based tuning or promotion.

Integration:12 smoke +24 tiny pilot arena games,1,220 internal simulations,
no errors/caps and 12 native replay checks. The pilot's one-board intervals are
not strength evidence. Earlier source mismatch and seed-range overlap stopped
preparations before games; preserved directories document both. Non-prepare
runner commands now launch their own frozen snapshot to isolate concurrent edits.
Claude's search review found a missing reusable-rollout three-player guard;
added before main registration. No other concrete finding.

[Protocol](work/information-search-main-20261004/protocol.json),
[runner](scripts/experiment_information_search.py),
[parallel-layout check](work/information-search-main-20261004/parallel-layout-check.json).
**Result:** all 360 held-out games and 12 smoke games completed, no game or rollout
caps/errors. Builder-panel wins: menu heuristic13/60 (**21.67%**), flat17/60
(**28.33%**), ISMCTS21/60 (**35.00%**), unchanged Builder16/60 (**26.67%**).
Primary ISMCTS−flat **+6.67pp**, 95% paired-board interval **[−3.33,+18.33]**;
no established tree advantage. ISMCTS−Builder +8.33pp [0.00,+16.67], secondary.
On transfer, menu heuristic20.00%, flat13.33%, ISMCTS16.67%, Builder30.00%;
ISMCTS−Builder −13.33pp [−23.33,−3.33], exploratory. These20/10-board panels
provide a screen, not reliable human-strength or broad-generalization evidence.

Across main+smoke, flat used38,472 simulations and ISMCTS34,248; trivial/forced
choices use zero simulations. Both had zero rollout caps. ISMCTS recorded3,722
nonroot revisits. Search remains much more expensive than Builder, and the
rollout opponent model remains Builder even on transfer. This mismatch is a
plausible limitation, not an isolated causal finding. Keep the playable heuristic.
All 372 main/smoke games replayed exactly:113,195 native actions,8,775 recorded
menu/plan decisions and 72,720 simulations checked, zero caps. Root choices match
their recorded menus and maximum sampled means.
[Full audit](docs/benchmarks/information-search-full-policy-audit-2026-10-04.json).
[Results](docs/benchmarks/information-search-2026-10-04.json),
[audit](docs/benchmarks/information-search-audit-2026-10-04.json).
Same ISMCTS reference and belief/heuristic limitations as A21; RHEA is not an arm
in this follow-up.

### A22 — Faster rollouts with unchanged decisions (performance experiment)

**Hypothesis/goal:** reduce repeated public-feature work inside Builder without
changing its heuristic or search decisions, enabling more continuations per
second in a future planning study. Active frozen RL/search arenas remain unchanged.
The parallel screen's profile attributes much of search time to Builder scoring.

First intervention: memoize the complete feature row within each public Position's
existing cache lifetime, keyed by all mutable position fields and board occupancy.
27 paired fixed24-iteration searches (nine actual development positions ×three
seeds) preserved every plan and non-timing tree statistic. Mutation/clone, returned
copy and exception-restoration checks passed. Alternating wall-time trials were
noisy; a second CPU-time comparison found median **1.013×** speedup and median
wall speedup **0.991×**. No useful performance gain established; do not deploy.
[Cache code](scripts/cached_features.py), [checks](scripts/check_cached_features.py),
[paired results](work/feature-cache-20261004/summary.json).

Second intervention: compute only the fields used by the exact existing Builder
value formula, avoiding unused feature fields. All 27 paired searches preserved
exact plans and non-timing tree statistics. Twelve real smoke games plus legal
afterstates yielded **11,466 exact scalar-score matches**. Median CPU speedup
**1.086×**; geometric mean **1.091×**, case-cluster bootstrap interval
[1.079,1.104]. Median wall speedup1.084× under concurrent load. This is about8.4%
less CPU time at the geometric estimate, not a measured strength improvement.
The result is conditional on nine development positions and this implementation.

Decision: retain the specialized scorer as an opt-in research helper; no active
frozen arena or playable bot was changed. A future time-budget search study can
explicitly register its use. Full feature-row memoization is parked. This is an
implementation optimization, not a new learned evaluator.
[Specialized value](scripts/fast_builder_value.py),
[benchmark](scripts/profile_fast_builder_value.py),
[results](docs/benchmarks/fast-builder-value-summary-2026-10-04.json),
[scalar audit](docs/benchmarks/fast-builder-value-scalar-audit-2026-10-04.json).

### A23 — Three-hour systematic MCTS/RHEA campaign (completed)

**Outcome:** no reliable overall upgrade over Builder. The declared grid and all
follow-ups finished within the three-hour budget: **2,655 competitive games + 17
smoke games**, all **2,672 exact native replays** (854,123 recorded actions), zero
game errors/caps and zero arena rollout caps. Arenas performed 461,723 search
simulations; the separate fixed-budget diagnostic added 91,800 simulations and
6,144 terminal continuations. All frozen source manifests were rechecked.
[Session audit](docs/benchmarks/planning-session-2026-10-04.json).

Recommendation: retain the current playable bot. Prioritize correcting action
representation and expected card value in the cheap baseline/evaluator before
more broad planner tuning. RHEA restricted to the current move is the most
interesting research lead, but its advantage over Builder is uncertain and does
not transfer reliably. This is Base3/10VP/no-domestic-trading evidence, not human
or Seafarers validation. Timing-budget reruns can make different choices under
different machine load; the recorded action traces replay exactly.

Terminology: **Builder** is the hand-written `BuildPolicy` bot: public-state
scoring plus rules for building, funded bank trades, development cards and other
tactics. It has no learned weights. Here it serves as an arena opponent, the
default player inside simulations, and the source of the cutoff evaluator.
The small-menu greedy control is a separate, restricted policy; its neutral card
features can make it miss purchases that Builder evaluates explicitly.

**Main arena completed:** all 477 development games, 810 fresh-board final games
and 12 smoke games completed without caps/errors; all 1,299 games replayed exactly
(419,471 native actions). Development selected flat with Builder menu/own score/
two cycles/0.5s, MCTS with Builder menu/own score/four cycles/2s/lower exploration,
and RHEA with Builder menu/relative score/two cycles/0.5s/active mutation.

| Held-out arm | Against Builder (60 games) | Against BuildSearch (30 games) |
|---|---:|---:|
| Builder control | 21 | 9 |
| Original / selected flat MC, 0.5s | 14 / 15 | 6 / 3 |
| Original / selected MCTS, 2s | 19 / 16 | 8 / 4 |
| Original / selected RHEA, 0.5s | 11 / 16 | 9 / 9 |
| Small / augmented-menu greedy | 12 / 9 | 4 / 6 |

Registered primary MCTS difference: -5.0 percentage points, paired board-bootstrap
95% interval [-16.7,+6.7]. RHEA's exploratory primary difference was +8.3 points
[-5.0,+20.0]. On transfer, selected MCTS fell -13.3 points [-23.3,-3.3]; RHEA was
unchanged [−13.3,+13.3]. No selected method established improvement over Builder.
Selected planners took about 11–37× Builder's whole-game wall time on the primary
panel under concurrent machine load. Original MCTS averaged 38.9 simulations per
primary decision versus 19.5 for selected MCTS's longer horizon; only 11–13% of
deeper tree decisions were revisits. Selected RHEA averaged 7.65 simulations,
at most 1.55 complete four-simulation comparisons per primary decision.

[Main results](docs/benchmarks/planning-campaign-2026-10-04.json),
[frozen protocol](docs/benchmarks/planning-campaign-protocol-2026-10-04.json),
[audit and diagnostics](docs/benchmarks/planning-campaign-audit-2026-10-04.json),
[figure](docs/benchmarks/planning-campaign-2026-10-04.png).

User requested about three hours of exhaustive experimentation at 2026-10-04
18:54 Jakarta (11:54 UTC); target finish 21:54 Jakarta (14:54 UTC). Here
“exhaustive” means the declared 48-configuration grid, not all possible planners.
Do not interrupt the independent A21b/A22 work or replace the playable bot.

Preceding diagnosis: 108 fixed-budget searches (8/64 simulations, two seeds,
nine archived development positions) plus 576 fresh sampled-world terminal
Builder continuations. All completed without rollout caps. With 64 simulations,
each algorithm agreed across seeds on only 4/9 positions. The short-cutoff best
candidate was also terminal-sample best in 6/9 positions;59/77 non-tied pairwise
rankings agreed. Twelve terminal samples per candidate are noisy and conditional
on Builder continuation, not whole-game performance of the replanning policies.
[Diagnosis runner](scripts/diagnose_planning.py),
[results](work/planning-diagnosis-20261004/summary.json).

Original arena diagnostics: flat/MCTS averaged about2.3 samples per root option;
MCTS left an option unvisited on 57/601 searched decisions. Its median UCT bonus
was1.576 versus a0.0476 observed mean-score range; allocation was almost uniform.
RHEA averaged at most1.86 complete four-simulation comparisons per decision. A
separate48-comparison trace probe found9 mutations touched only unexecuted genes.
These identify implementation/budget limits, not proof that the algorithms fail.

Registered grid: flat / low-exploration MCTS / expressed-gene RHEA × original /
Builder-augmented menu × own / public-relative cutoff score × two / four own
cycles ×0.5 /2 seconds. Five contextual controls include unchanged Builder,
greedy menus and the original MCTS/RHEA. Three fresh development boards ×three
seats ×53 arms =477 games. Development dispatch stops by 13:20 UTC. Choose one
configuration per algorithm by wins, then final VP margin, then lower time budget,
then name. This selection rule is frozen before development results.

A separate mechanistic2×2 study tests neutral/expected card-purchase initializer
×whole-macro end-turn/replan-after-purchases in the original RHEA. Eight fresh
Builder boards and four fresh search boards, all three seats:144 games. The old
arena audit found219 RHEA end-turns where Builder would fund a card purchase;
these were alternatives, not proven mistakes. Expected priors use the public/own
remaining-card distribution, never the actual deck. Another72 cheap greedy
contextual controls were registered after this ablation began but before its win
outcomes were inspected; treat those contrasts as exploratory. Neither study can
change main-grid selection. [Ablation](scripts/planning_prior_ablation.py),
[protocol](work/planning-prior-ablation-20261004/protocol.json),
[control registration](work/planning-prior-ablation-20261004/greedy-control-protocol.json).

Completed side results: original RHEA won 6/24 against Builder and 3/12 on
transfer; expected-card initialization won 9/24 and 1/12. Replanning alone won
5/24 and 2/12; combining both won 9/24 and 2/12. Prior-only versus original was
+12.5 percentage points (board-bootstrap 95% interval -4.2 to +29.2) on primary
but -16.7 points (-33.3 to 0) on transfer. Cheap greedy with the same prior won
11/24 and 2/12 versus neutral greedy's 7/24 and 0/12, using about one tenth of
RHEA's primary game time. All 144 ablation and 72 contextual-control games
replayed exactly. This is mixed evidence for RHEA; a stronger initializer can
matter more than evolution. [Durable side results](docs/benchmarks/planning-prior-ablation-2026-10-04.json).

A separate sampling test compares original flat Monte Carlo against cycling root
alternatives through common sampled worlds and common Builder seeds. Eight fresh
primary plus four transfer boards × three seats × two arms = 72 games, queued
after the card-prior study. Both use the same 0.5-second budget and cutoff;
partial last candidate cycles remain visible in visit counts. Common initial RNG
does not force identical future dice after branches consume randomness differently.
Nine baseline-parity and sampled-seed checks passed.
[Sampling protocol](work/planning-paired-flat-20261004/protocol.json),
[runner](scripts/experiment_paired_flat.py). This does not alter grid selection.

All 72 sampling games completed and replayed exactly, without caps. Independent
versus common-world flat search won 6/24 versus 8/24 against Builder, and 2/12
versus 1/12 on transfer. Differences: +8.3 points (-12.5 to +25) and -8.3 points
(-25 to 0). No consistent gain established.
[Durable sampling results](docs/benchmarks/planning-paired-flat-2026-10-04.json).

A further fixed-simulation diagnosis separates sample budget from host timing:
five variants (flat, original/tuned MCTS, original/tuned RHEA) × 8/32/128/512
simulations × nine archived states × three seeds = 540 searches. An independent
128-world-per-candidate terminal Builder reference is computed first. Both use
the original small menu and own cutoff, isolating allocation/mutation changes.
These are conditional action-quality estimates, not arena win rates; the sampled
best candidate is itself noisy. Two workers, dispatch deadline 14:25 UTC.
[Budget diagnosis](scripts/planning_budget_diagnosis.py),
[registration](work/planning-budget-diagnosis-20261004/protocol.json).

Completed: 540 searches / 91,800 forward simulations, plus 6,144 terminal
continuations; zero caps. At 512 simulations, pairwise seed agreement was 85.2%
for flat, 44.4%/74.1% for original/tuned MCTS and 37.0%/51.9% for original/tuned
RHEA. Mean decisions took 21–23 seconds under concurrent load. Conditional
terminal-win differences versus greedy were +0.75, -1.33, +0.03, -0.20 and -1.07
percentage points respectively. This is not a whole-game strength comparison.
The cutoff-best candidate matched terminal-sample best in 6/9 positions, with
84/110 non-tied pairwise rankings agreeing. Greedy was already only 2.86 points
below the sampled best on average; choosing the cutoff argmax added just 0.09
points over greedy in this reference. These nine archived states are limited,
correlated evidence. Terminal reference cost a median 214.5 seconds per position
for 128 worlds per candidate. More samples improve some stability, but do not
repair the evaluator or guarantee better moves.
[Budget results](docs/benchmarks/planning-budget-diagnosis-2026-10-04.json),
[scaling figure](docs/benchmarks/planning-budget-diagnosis-2026-10-04.png).

A queued continuation ablation tests whether poorly sampled future own moves
hurt low-budget search. Five arms: flat, full/root-only original MCTS, and
full/root-only original RHEA. Root-only variants use Builder after the first
macro; RHEA has one gene. All retain the same small menu, own cutoff, two-cycle
horizon and 0.5-second soft budget. Twenty fresh primary plus ten transfer boards
× three seats × five arms = up to 450 games. Starts after the main arena/replay,
two workers, dispatch stops 14:40 UTC. Complete boards are reported; unfinished
work is not a loss. This is an exploratory causal check, not another selection
round. [Runner](scripts/experiment_planning_continuation.py),
[protocol](work/planning-continuation-20261004/protocol.json).

Interpretation limit: one-gene RHEA also concentrates mutations on the current
move, and either root-only variant may fit more simulations into the time budget.
This tests the practical effect of restricting optimization to the current move;
it does not separately identify continuation quality, mutation allocation and
throughput as causes. Report actual sample counts alongside outcomes.

Before any continuation-arena games ran, a second 450-game fresh-board repetition
was registered with identical configurations. It queues behind the fixed-budget
diagnosis and shares the 14:40 UTC dispatch deadline. Report waves separately and
pool complete board clusters by opponent, with no selection between waves.
[Repetition protocol](work/planning-continuation-repeat-20261004/protocol.json),
[pooled report](scripts/report_planning_continuation.py). This exhausts the
remaining planned experiment scope; any time left is for verification/reporting.

After inspecting the first continuation wave, an additional cheap **exploratory**
context check was registered: unchanged Builder on every board/seat from both
waves (180 games). This prevents interpreting win rates from different board
sets as a paired comparison. It does not change the five planner configurations
or predeclared root/full contrasts; planner-versus-Builder contrasts here are
post-outcome additions, not confirmatory tests.
[Context registration](work/planning-continuation-builder-controls-20261004/protocol.json),
[runner](scripts/planning_continuation_builder_controls.py).

**Completed continuation results:** both 450-game waves and all 180 Builder
controls completed without caps/errors and replayed exactly. All search arms use
0.5-second soft budgets. The table pools 40 primary and 20 transfer board clusters.

| Arm | Against Builder (120 games) | Against BuildSearch (60 games) |
|---|---:|---:|
| Builder context control (exploratory addition) | 39 | 18 |
| Flat MC | 27 | 13 |
| Full MCTS | 34 | 16 |
| MCTS optimizing current move only | 27 | 9 |
| Full RHEA | 33 | 16 |
| RHEA optimizing current move only | 44 | 14 |

The first RHEA wave improved 18→27/60 against Builder, but the independent second
wave improved only 15→17/60. Pooled current-minus-full RHEA: +9.2 points
[-0.8,+18.3] on primary and -3.3 [-11.7,+5.0] on transfer. Its exploratory
same-board comparison with Builder was +4.2 [-5.8,+14.2] and -6.7 [-15.0,0].
Thus the early positive screen did not establish a reliable overall improvement.
Narrowing MCTS also failed: -5.8 [-15.8,+4.2] on primary and -11.7 [-21.7,-1.7]
on transfer. This weakens the hypothesis that removing deeper tree decisions is
the practical solution for MCTS.

Behavioral diagnosis: primary development-card purchases averaged 1.70/game for
full RHEA, 2.50 for current-move RHEA and 6.45 for Builder (0.059, 0.084 and 0.212
per own turn). This is descriptive, not proof that every extra purchase helps.
Combined with the neutral-card-feature audit, it supports repairing card value
and candidate access before spending substantially more compute.

The repetition's snapshot verifier initially stopped before dispatch because
copied bytecode caches were omitted/regenerated. Exact registered cache bytes
were restored from the original snapshot; all hashes then matched, with no
change to frozen policy code or protocols. The mutable runner now excludes
generated bytecode from future manifests. The repair is recorded in the audit.

[Pooled continuation results](docs/benchmarks/planning-continuation-pooled-2026-10-04.json),
[Builder context](docs/benchmarks/planning-continuation-builder-context-2026-10-04.json),
[both waves, behavior and provenance audit](docs/benchmarks/planning-continuation-audit-2026-10-04.json),
[continuation figure](docs/benchmarks/planning-continuation-2026-10-04.png).

Final evaluation uses20 fresh Builder boards and 10 fresh existing-search boards,
three seats, selected algorithms versus original counterparts at matched decision
budgets plus Builder/greedy controls. Identical configurations are deduplicated.
Final dispatch stops by 14:40 UTC, reserving time for replay/report before 14:54.
Whole-board paired10,000-draw bootstrap intervals; primary selected MCTS versus
original MCTS against Builder, other contrasts exploratory. Missing board clusters,
errors and caps remain explicit. All source and layouts are hashed and isolated.

Exact specialized Builder scoring (A22) is enabled for every arm/opponent. The
campaign gate passed9 original/tuned and original/fast fixed-iteration parity
checks,97 independent-world candidate executions and 27 tuned searches. It changes
computation only; the scoring interventions are separate declared factors.

[Protocol](work/planning-campaign-20261004/protocol.json),
[runner](scripts/experiment_planning_campaign.py),
[policy](scripts/planning_lab.py). Current pipeline runs smoke → development →
locked selection → held-out arena → exact native replays. Progress/logs live in
`work/planning-campaign-20261004/`; frozen runner auto-launch prevents concurrent
source edits from affecting the study. Completed: no reliable planner upgrade over
Builder was established; all 2,672 session games replayed exactly.
[Session audit](docs/benchmarks/planning-session-2026-10-04.json).

### A24 — Deploy frozen RL actors greedily

**Hypothesis/goal:** sampling lower-probability moves at deployment may obscure
useful learned preferences. Compare maximum-probability choice with the exact
original sampled policy; no training or changes to menus, weights, setup,
non-action handling or forced-win rules. All nine A18 final checkpoints remain;
no best-seed selection. Ties use the first candidate in the deterministic menu.
Greedy mode rejects on-policy training collection to prevent mislabelled PPO data.

Budget: 60 Builder +30 search-opponent boards ×3 seats ×18 arms (three menus ×
three replicas ×two deployment modes) = **4,860 evaluation games**, plus 54 smoke
games. Primary: combo-menu greedy minus sampled against Builder. Whole-board
bootstrap retains every seat/replica; other menus and transfer are exploratory.
No temperature sweep or test-driven checkpoint selection. This tests a different
deployment policy, not additional learning. Layouts exclude earlier main studies
and its integration pilot.

Three focused tests passed. Native pilot verification replayed 18 policies with
1,867 focal actions;992 sampled actions exactly matched the original A18 factory
with hand scoring disabled. Pilot completed 216 held-out games and 54 smoke games;
all 270 artifact hashes and nine native replays checked. Main smoke verification
replayed 18 policies/1,236 focal actions, with 712 exact sampled-control matches.
The 4,860-game main evaluation is complete; results follow.
[Protocol](work/deployment-rl-20261004/protocol.json),
[policy](scripts/deployment_menu_rl.py), [runner](scripts/experiment_deployment_rl.py),
[parity check](scripts/check_deployment_rl.py). The frozen protocol's internal
experiment field says A23 because it was prepared concurrently with the other
session's campaign registration; A24 is its register label, with paths/hashes
providing the unambiguous identity. Frozen files are preserved.

Reference: [evaluation modes](https://stable-baselines3.readthedocs.io/en/master/common/evaluation.html)
motivates checking both behaviors, without guaranteeing that greedy is better.
A16 made a similar comparison on older actors; this uses the A18 checkpoints.

**Completed main result:** 4,860 evaluation games plus 54 smoke games, all
completed without errors or caps. The registered combo contrast is **7.78%
greedy versus 5.93% sampled**, +1.85 percentage points [-0.56, 4.26]. There is
no established primary improvement. Greedy results vary materially across the
three fixed replicas; selecting the favorable replica after seeing these games
would invalidate this comparison.

Small-menu greedy versus sampled is 5.74% versus 7.41%; wide-menu is 5.93%
versus 6.85%. Their secondary difference intervals also include zero. Against
search opponents, combo greedy is 4.07% versus 1.48%, +2.59 points [0.00, 5.56],
an exploratory result with uncertainty touching zero. Choosing the highest
probability action is therefore not a demonstrated general remedy for these
actors. A19b tests the separately selected balanced self-play package on fresh
boards rather than extrapolating this mixed result.
[Results](docs/benchmarks/deployment-rl-2026-10-04.json),
[policy audit](docs/benchmarks/deployment-rl-policy-audit-2026-10-04.json).
The artifact audit checked all 4,914 saved game hashes and reproduced nine
native final states: [audit](docs/benchmarks/deployment-rl-audit-2026-10-04.json).


### A25 — Cheap card valuation and candidate access

User-authorized follow-up to A23: test representation/scoring repairs before
adding more online search. Five fixed arms: original small-menu greedy;
expected development-card purchase value; that value plus all legal Monopoly
and Year of Plenty choices scored by their known effects; those repairs plus
Builder's suggested candidate; unchanged actual Builder. Purchase expectation
uses Builder's existing public/own exchangeability prior and includes funding
trades and purchase cost. This is handwritten scoring, not learned value or a
calibrated win probability. Non-action handling, setup and engine stay frozen.

Registered before arena outcomes: 40 fresh Builder boards and 20 fresh
BuildSearch boards, three seats, five arms = 900 games. Primary contrast is
purchase-value-only minus neutral greedy against Builder; other additions and
comparisons with actual Builder are exploratory. Use paired whole-board
10,000-draw bootstrap intervals; no outcome-based stopping or arm selection.
Source and layouts are hashed; 241 candidate executions and nine neutral-menu
parity checks passed. All games will undergo native replay. Known resource-card
checks compare features actually consumed by the scorer: Monopoly's aggregate
payoff is public, but individual opponents' remaining hands are not.

[Runner](scripts/experiment_cheap_card_repair.py),
[protocol](work/cheap-card-repair-20261004/protocol.json),
[native audit](scripts/audit_cheap_card_repair.py).

Before inspecting arena outcomes, a crafted-state check exposed a further
legacy scoring bug: Builder's Year of Plenty → city proposal retained the
pre-action features. A separately registered sixth arm repairs known card/build
sequences, adding 180 games on the same boards. This exploratory extension does
not change the original primary contrast. Thirty native resource-card choices
and a complete Plenty → city sequence matched the scored afterstates.
[Extension](scripts/cheap_card_macro_followup.py),
[crafted checks](scripts/check_cheap_card_repair.py).

**Completed: 1,080 games, all native final states replayed exactly, no errors or
caps.** The dedicated audit also checked 2,301 resource-card effects against the
actual scored features and 60 hidden deck/RNG swaps. Use that dedicated audit;
the frozen runner's original convenience replay additionally compares unknown
per-opponent Monopoly after-hand features and is overstrict. Neither those
features nor actual hidden state enter the repaired heuristic.

| Fixed policy | Wins vs Builder /120 | Wins vs BuildSearch /60 |
|---|---:|---:|
| Neutral small-menu greedy | 36 | 12 |
| Expected card value | 47 | 13 |
| Plus known resource-card choices | 49 | 13 |
| Plus legacy Builder proposal | 52 | 14 |
| Plus corrected known Builder sequences (extension) | 55 | 14 |
| Unchanged Builder control | 37 | 13 |

Registered primary: card-value-only minus neutral = **+9.17 percentage points
[+0.83,+18.33]** against Builder. Transfer = +1.67 [-10,+15]. Card buying changes
from zero to 5.75 per primary game; this explains the repaired behavior, not
proof that all extra purchases were optimal. Adding resource-card choices gives
+1.67 points [0,+4.17] over card value, and Builder proposal access adds +2.5
[-4.17,+9.17]. These incremental effects remain uncertain.

Full corrected package versus unchanged Builder: **+15 points [+6.67,+23.33]**
on primary, but just +1.67 [-10,+15] on transfer. The package is exploratory;
its improvement over the legacy proposal is only +2.5 [0,+5.83]. Neither a
zero-width observed difference interval on identical transfer outcomes nor
these secondary comparisons establish equivalence/general superiority.

Mean primary game time was 0.65 seconds for card-value greedy, 0.77 for the full
repair and 0.61 for Builder; transfer times were 0.87/0.98/0.84 seconds. These
are whole-game timings under concurrent load, not decision latencies. The
repair needs no training or Monte Carlo rollouts. Playable bot unchanged.

**Decision:** promising cheap baseline repair, especially the predeclared card
valuation contrast; no demonstrated broad replacement for Builder. Recommended
next milestone: freeze the repaired baseline and validate it against a more
diverse opponent panel before reintroducing MCTS/RHEA. No further tuning or
selection was performed on these outcomes.
[Durable protocol, results and audits](docs/benchmarks/cheap-card-repair-2026-10-04.json).


## Alternatives retained as proposals

| Approach | Hypothesis / goal | Current decision and reference |
| --- | --- | --- |
| Imitation, then online actor-critic PPO | Competent demonstrations reduce exploration cost; a learned critic reduces return variance | Plausible follow-up, not run here. [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) |
| Potential-based reward shaping | Denser feedback accelerates learning without changing the intended optimum under the theorem's conditions | Proposed in `handoff.md`, not used in this pilot. Must handle terminal potentials, discounting and changing-policy assumptions correctly; not an unconditional guarantee for arbitrary multiplayer implementations. [Ng et al.](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) |
| Offline RL on logged games | Reuse real gameplay while improving beyond imitation | Requires suitable coverage and off-policy methods; historical logs cannot be fed into ordinary on-policy PPO as fresh experience. [Offline RL review](https://arxiv.org/abs/2005.01643) |
| Learned world-model RL | Reduce engine interaction by training through predicted futures | Deferred: exact executable engine already available; introduces model error. [Dreamer](https://research.google/blog/introducing-dreamer-scalable-reinforcement-learning-using-world-models/) |
| Full-action recurrent policy | Learn trades, card decisions and long-horizon hidden-information behavior | Larger milestone after a trustworthy restricted loop. [Catan PPO project](https://settlers-rl.github.io/), [cross-dimensional Catan networks](https://arxiv.org/abs/2008.07079) |

The Catan PPO project reported roughly 450 million decisions without reaching
the author's assessment of good human play. Engine interaction is a legitimate
learning source; it does not remove sample-efficiency and representation problems.

## Next entry template

For each new experiment, append: ID/date, hypothesis, goal, inputs and visibility,
data generator, reward/target, algorithm, frozen controls, seed/layout splits,
budget/stop rule, declared primary comparison, measured result with uncertainty,
verification, limitations, decision, and code/data/paper references. Keep detailed
raw results in their existing experiment directories; use this file as the index
and continuity note rather than duplicating every log.

## Literature review before further tuning — 5 October 2026

Research-only review requested after the RL and planning comparisons. No new
training or planner campaign was launched. Recommendations below are inferences
from external work plus A18–A25, not demonstrated improvements in our engine.

### Findings and applicability

- **Catan-specific RL:** Charlesworth's four-player project uses conditional
  action heads and legality masks. It also uses shaped rewards and reports about
  450 million decisions; it is not evidence that terminal-only small-data PPO
  should reach the same behavior. Borrow the action structure as a hypothesis,
  not the compute requirement or an unverified strength claim.
  [Author's implementation report](https://settlers-rl.github.io/).
- **Action representation:** masking invalid actions has policy-gradient support;
  action redundancy can distort exploration. Our menus already enforce legality,
  and A19's family correction is not the same algorithm as transition-entropy
  optimization. Test distinguishing features/commitment first; consider conditional
  action type/resource/location choices if restricted menus remain limiting.
  [Huang/Ontañón](https://arxiv.org/abs/2006.14171),
  [Baram et al.](https://proceedings.mlr.press/v161/baram21a.html).
- **Hidden-information search:** ISMCTS pools search statistics at information
  sets and addresses weaknesses of separate perfect-information determinizations,
  including strategy fusion. POMCP combines sampled beliefs with simulator-based
  planning. Neither makes our approximate hidden-card allocation a correct belief
  posterior. POMCP would require an explicit opponent-behavior model to use this
  multiplayer game as its environment; it does not solve strategic opponents.
  [Cowling et al.](https://eprints.whiterose.ac.uk/id/eprint/75048/1/CowlingPowleyWhitehouse2012.pdf),
  [Silver/Veness](https://papers.nips.cc/paper_files/paper/2010/file/edfbe1afcf9246bb0d40eb4d8027d90f-Paper.pdf).
- **Small search budgets:** sequential halving is a fixed-budget best-arm method;
  Gumbel planning applies root allocation ideas to policy improvement. Relevant
  because our search sometimes scarcely samples each root. Test a small root-only
  allocation comparison, not a wholesale AlphaZero rewrite. Correct-value policy
  improvement guarantees do not certify our biased cutoff scores, opponent model,
  or hidden-information adaptation.
  [Karnin et al.](https://proceedings.mlr.press/v28/karnin13.html),
  [Danihelka et al.](https://openreview.net/pdf/4f2c0c813d0fbe127329c69b1ba216fbcd95d52c.pdf).
- **RHEA:** the detailed study covers 20 single-player GVGAI games, including
  stochastic environments. It examines sequence length, repeated evaluation,
  initialization and reusing shifted populations. These are useful design ideas,
  not a Catan benchmark. Our state-dependent plan indices, scarce effective
  mutations and opponent/chance changes make blind sequence reuse questionable.
  Keep RHEA lower priority until fitness and comparisons are informative.
  [Gaina et al.](https://arxiv.org/html/2003.12331).
- **Opponent robustness:** PSRO studies overfitting to co-trained opponents and
  responses to policy mixtures. Use the inexpensive lesson first: cross-play and
  varied frozen opponents. Full PSRO is a substantially larger project, and its
  results do not guarantee equilibrium play in our multiplayer implementation.
  [Lanctot et al.](https://arxiv.org/abs/1711.00832).
- **Minimax:** multiplayer search needs explicit assumptions about each player's
  utility; treating all rivals as a single minimizer imposes a coalition model.
  Dice and hidden cards add further requirements. Plain chess-style minimax is
  not recommended as the next Catan implementation.
  [Sturtevant's research overview](https://webdocs.cs.ualberta.ca/~nathanst/multiplayergames.html).

### Recommended bounded sequence

1. Freeze a common evaluation panel: Builder, repaired cheap policy, BuildSearch,
   and multiple frozen RL replicas; rotate seats on fresh boards, include mixed
   rival pairs, report per-opponent outcomes and paired board uncertainty. This
   avoids treating different sessions' raw win rates as a head-to-head ranking.
2. First new learning study: old versus repaired action features, retaining A19's
   balanced self-play and all training replicas. Measure action-family learning,
   premature endings and card decisions, but use full-game wins as the primary
   measure. Crafted fixtures verify inputs; they are not training labels.
3. Before more deep search, use held-out naturally visited positions to separate
   candidate access, evaluator ranking, belief assumptions and sample allocation.
   Longer terminal continuations are noisy opponent-conditional diagnostics,
   never optimal-action labels. Include early/mid/late positions rather than only
   mistakes or card opportunities. Keep this diagnostic out of RL training.
4. If search remains justified, compare repaired greedy, flat allocation and
   sequential halving over identical candidates/beliefs/continuation/evaluation.
   Report both fixed-simulation and time budgets; do not simultaneously change
   the evaluator and claim an allocation improvement. A small fresh-game screen
   follows only if diagnostics show a useful signal.

Preserve the preference for engine-generated experience: no fabricated examples,
hand-score imitation labels or learned world-model rollouts are required. Online
planning still simulates hypothetical futures; training-free is not simulation-free
or heuristic-free. Do not infer that handcrafted resource valuation is optimal,
that our online RL has exhausted its potential, or that MCTS/RHEA inherently fail.

### A26 — Literature-guided common arena and representation continuation (completed)

User authorized the review's next steps on 5 October. This bounded screening
uses one frozen native engine and common pip openings. Protocol:
[registration](work/research-followup-20261005/protocol.json).
The shared panel is 8 fresh boards ×3 seats ×3 opponent panels ×8 actors =576
complete-game attempts. Actors: Builder, full cheap repair, BuildSearch,
original small-menu MCTS/RHEA at0.5s, and all three A19 balanced-selfplay actors
with greedy deployment. Opponent panels: two Builders, two BuildSearch bots,
and one Builder plus one repaired bot with cyclic rival-seat assignment.
Primary contrast: repaired minus Builder, averaged over panels. Eight board
clusters make this screening evidence, not a broad strength certification.

Follow-up learning: three A19 checkpoints ×control/both feature repairs ×128
additional self-play games =768 training games; four batches of32 with frozen
pre-batch rivals, balanced action-family probabilities and unchanged terminal
PPO update. Append a zero end-turn coefficient to each22-feature initial actor.
Both repairs expose Monopoly's known own effect and end-turn commitment. This
is warm-start continuation, not training from scratch or full-action RL.
Evaluate both configurations/all replicas greedily on12 new boards ×3 seats
×3 panels =648 games; predeclared primary pools panels and replicas. Whole-board
bootstrap retains seat/panel/replica dependence. No favorable checkpoint choice.

The smoke gate completed16 native games and388 exact old/new control action
comparisons. Local multiprocessing required sandbox escalation for its IPC
socket; approval was granted. No game service or playable-bot defaults change.
A separate root-allocation diagnostic is registered before collection; it uses
naturally visited early/mid/late states and holds menu, belief sampler, rollout
policy and evaluator fixed between flat allocation and sequential halving.
Conditional terminal continuations are diagnostic references, never RL labels.

**A26 completed outcomes:**
All576 common-panel games finished and replayed exactly. Equal-weight win rates
across the three opponent panels were:

| Frozen actor | Shared-panel win rate | Mean whole-game seconds |
|---|---:|---:|
| BuildSearch | 37.50% | 0.78 |
| Full cheap card repair | 33.33% | 0.78 |
| Builder | 25.00% | 0.68 |
| Original RHEA | 19.44% | 9.16 |
| Original MCTS | 16.67% | 8.83 |
| A19 greedy RL, mean of all three replicas | 5.56% | 0.75–0.81 |

Primary repaired-minus-Builder difference: +8.33pp,95% paired-board interval
[-4.17,+25.00]. Thus this small independent panel does not establish that the
repair is broadly stronger. Secondary BuildSearch−Builder is+12.50 [0,+27.78];
RL−Builder is−19.44 [−30.09,−8.80]. Planner intervals versus Builder include zero.
Timing is whole-game wall time under four workers, not per-move latency.
This compares complete frozen bots: RL retains RandomPolicy outside its action
phase, whereas the hand/search bots use Builder tactics. It cannot attribute the
entire strength gap to the action learner or search algorithm. All three rival
panels are still related Builder-family opponents, not broad human validation.

**Representation continuation:** all768 training and648 evaluation games completed.
Greedy repaired actors won9.26% versus6.48% for equally continued controls:
+2.78pp [−0.62,+6.48], the registered pooled primary. Against Builder alone:
12.04% versus7.41%; BuildSearch6.48% versus5.56%; mixed9.26% versus6.48%.
Panel-specific contrasts are exploratory. The control collected7,053 learned
choices and the repair6,974. Monopoly was available in only13/17 menus;
commitment features were nonzero in4,218 repaired menus. This is encouraging
but inconclusive evidence for the combined intervention, not an independent
estimate of Monopoly benefit or a from-scratch learning result.

**Allocation diagnostic:** twelve naturally visited, non-forced positions across
four fresh boards (early/middle/late) used3,840 short simulations and488 terminal
reference continuations, with zero caps. All methods shared corrected candidate
access (greedy candidate plus deterministic alternatives, at most8), approximate
hidden-world sampler, Builder continuation and one-own-cycle cutoff evaluation.
Flat and sequential halving each received16/64 samples under two fixed seeds.
At64 samples, halving minus flat in the separate terminal-reference win estimates
was−1.04pp [−4.17,+1.56]. The nested bootstrap resamples complete boards and paired
reference worlds; eight worlds/candidate and four boards remain limited evidence.
These are conditional continuation estimates, not full-game policy win rates.
Measured64-sample decisions averaged about1.67–1.68s under concurrent CPU load.
The predeclared positive-evidence gate failed; no extra search arena was launched.

Decision: stop this screening round. Preserve all replicas, fixed protocols and
negative results. No playable defaults or trained model promotion. Cheap
BuildSearch/repaired policies remain practical leads; a controlled comparison of
non-action handling would help distinguish RL actor weakness from whole-bot
limitations before expanding architecture or increasing training substantially.

Final verification: **2,012 full-game native replays**, **142,603 exact RL policy
action reproductions**, and **24 reproduced PPO updates** passed. Five focused
allocation tests cover exact budget use, candidate coverage and abstention on
caps. All1,992 main training/evaluation games completed without errors or caps;
16 smoke and4 diagnostic collection games also completed and replayed. Final
source/checkpoint/trajectory hashes matched the frozen registrations.
[Durable protocol/results/audits](docs/benchmarks/research-followup-2026-10-05.json),
[runner](scripts/experiment_research_followup.py),
[balanced repaired actor](scripts/research_followup_policy.py),
[allocation diagnostic](scripts/diagnose_research_followup.py),
[final verifier](scripts/report_research_followup.py).

The shared arena and continuation commands run from the frozen source snapshot:
`python work/research-followup-20261005/source/scripts/experiment_research_followup.py COMMAND --output work/research-followup-20261005`
where COMMAND is `smoke`, `common`, `train` or `evaluate`. Existing receipts are
retained on resume; `evaluate` reproduces training updates and RL actions. The
separately registered diagnostic source is archived as
`work/research-followup-20261005/diagnostic-source.py`.

### A27 — Expansion PPO and same-turn MCTS screening (registered 5 October)

User requested adapting the earlier RL/MCTS work to Seafarers and Cities &
Knights. This screening covers three-player New Shores, Base+C&K and combined
New Shores+C&K. It preserves Builder setup/mandatory handling across methods,
addressing A26's whole-bot comparison confound. No playable policy is replaced.
Protocol: `work/expansion-methods-20261005/protocol.json`.

RL adapts the existing clipped PPO update and count-balanced frozen-batch
self-play. Unlike A19, it starts with a Builder-score prior (one of 28 actor
features), uses direct legal actions with bounded per-family candidates, and
learns residual preferences from terminal win/loss. This is an adaptation, not
an exact reproduction of Base macro-menu learning. Three seeds ×128 games ×three
rulesets =1,152 training games. Each batch freezes both rivals to the pre-batch
checkpoint; only focal-seat decisions update it. Final checkpoint only, greedy
evaluation, no selection on held-out results.

Search is deliberately **same-turn construction UCT**, not full ISMCTS. Sixteen
simulations explore at most three deterministic construction/trade actions with a
fixed public cutoff evaluator. Card draws/plays, dice, opponent turns and hidden
worlds are outside the search; it retains Builder when Builder's preferred action
is unsupported. A flat-root/greedy-continuation arm shares roots, evaluator and
budget. This compares planning packages, not isolated root allocation. The
public simulator rebuilds only authorized observations and checks supported legal
root actions against the real engine. Six focused tests cover real/public
construction equivalence, exact PPO-update reproduction, full search games and
simulation budgets. Inventor number changes and seeded ports are preserved.

Evaluation: six fresh scenario/port/chance seeds ×three seats ×seven actors
(Builder, initial PPO actor, three trained replicas, MCTS and flat search) ×three
rulesets =378 complete-game attempts, all against two untrained expansion
Builders. Primary comparisons per ruleset are equal-replica PPO minus initial
actor, and MCTS minus Builder. Whole-seed bootstrap keeps seats and replicas
paired. This is a small screen, not a broad strength certification. Training caps
stop updates; evaluation caps stay unknown and are reported with win bounds.

Frozen source includes the native binary. Commands run from
`work/expansion-methods-20261005/source/scripts/experiment_expansion_methods.py`
with `train`, `evaluate`, or `audit` and `--output work/expansion-methods-20261005`.
Receipts permit resuming without rerunning completed batches. The completed
results and verification below close this registered screening budget.

**A27 completed results:** all1,152 training and378 evaluation games reached a
winner, with zero caps. All nine final actors changed their starting weights;
36 batches supplied103,542 focal learning decisions. Evaluation win rates against
two untrained expansion Builders were:

| Ruleset | Builder | Initial PPO actor | Trained PPO, 3-replica mean | Same-turn MCTS | Flat search |
|---|---:|---:|---:|---:|---:|
| Seafarers | 33.33% | 11.11% | 14.81% | 11.11% | 22.22% |
| Cities & Knights | 33.33% | 11.11% | 22.22% | 27.78% | 38.89% |
| Combined | 33.33% | 22.22% | 31.48% | 16.67% | 33.33% |

Each individual actor has18 games (six seed clusters ×three seats); trained PPO
pools54 games across the three replicas. PPO-minus-initial differences were
+3.70pp [−5.56,+16.67], +11.11 [−9.26,+33.33] and +9.26 [0,+20.37] respectively.
The combined interval touches zero: these point gains do not establish a clear
improvement. Its three replicas won6/18,7/18 and4/18, illustrating why selecting
only the best replica would mislead. Intervals are conditional on these fitted
models and retain whole-seed pairing, not independent-game assumptions.

MCTS-minus-Builder was−22.22pp [−33.33,−11.11] for Seafarers,
−5.56 [−22.22,+11.11] for C&K, and−16.67 [−27.78,−5.56] for combined play.
The restricted search package has no positive result here. This does **not**
establish that full hidden-information MCTS fails in these expansions: this
screen searches only deterministic construction within the current turn. Its
fixed cutoff evaluator and short horizon remain substantial assumptions.
Flat-search point estimates are exploratory, not a reason to promote its C&K
variant on18 games.

Decision: stop at the registered budget and retain Builder as the benchmark.
No UI/policy promotion. If continuing, prioritize a fresh, larger combined-rules
RL evaluation before spending substantially more on training or broader search.
The current pilot places that actor close to Builder, while the uncertainty and
between-replica variation remain too large for a strength claim.

A27 final verification: all **1,530 recorded games replayed** to their saved
winners/turn counts, and all **36 PPO updates reproduced exactly**. The nine
final checkpoints match their complete batch chains and registered initialization;
reward labels and prior-batch baselines match completed game outcomes. All378
evaluation cases have complete seat/seed pairing, untouched evaluation seeds,
and the declared search simulation counts. Frozen source hashes match.
[Durable protocol, results, checkpoints and audits](docs/benchmarks/expansion-methods-2026-10-05.json).
Research implementation: `scripts/expansion_methods.py`; reproducible runner:
`scripts/experiment_expansion_methods.py`; summary:
`python scripts/report_expansion_methods.py work/expansion-methods-20261005`.


### External Catanatron benchmark — completed 5 October 2026

**Question:** does the original playable Base Builder compete outside our own
policy family? Tested the actual upstream `ValueFunctionPlayer` and
`AlphaBetaPlayer(depth=2)` at commit
`ecf931181b9a65bb4116a2153fb78c16f1438e00` from
https://github.com/bcollazo/catanatron. No training or policy tuning occurred.
This is one external family with two policies, not two independent AI projects.

**Arena and information boundary.** Builder was adapted to Catanatron's engine;
its objective, bank/build planning and tactical code remained unchanged in a
frozen local-source snapshot. Each bot chose its own opening (unlike the shared
pip opening in A26). Standard Base map, three players, 10 VP, discard limit 7,
no domestic offers, official-spiral number placement, fresh terrain/port layouts.
Catanatron's randomized color seating is retained; the focal Builder occupies
all three seats on each board. Opponents are both ValueFunction or both
AlphaBeta. AlphaBeta retains upstream defaults: depth 2, base weights, pruning
false and a soft 20-second decision deadline. This is not an equal-time trial.

External policies normally receive full engine state. Our wrapper replaces
opponent resource allocations and development identities with one sample per
decision from a public aggregate prior (bank, own cards, public hand sizes and
public development plays), removes private action history, and replaces game RNG
and seed. It does not perform historical card counting or average multiple
sampled worlds. Thus these are **upstream policies under a public-information
wrapper**, not their native full-state mode. Builder receives only its ordinary
public observation. Search never advances the real chance RNG. Discards are
translated into the host's one-card steps; robber location and victim selection
are combined by the adapter while preserving Builder's two-stage choice.

**Registered sample:** 100 boards, seeds 622000000–622000099 ×3 focal seats ×2
opponent lineups =600 games. No selection of boards or winners; all finished
within the registered 500-turn/5,000-decision/300-second game limits. Python hash
seed was fixed at zero. A short earlier launch at seeds 621000000+ was stopped
when hash-order nondeterminism was noticed, retained as preflight and excluded
entirely; the main sample used fresh seeds. The only in-run harness amendment
added an optional-dependency skip to test collection; no test assertion, adapter
or policy changed. The runner's cached pre-amendment test hash caused its final
in-memory seal assertion to stop after all 600 games; the separate report command
then verified every current registered source hash and all saved trajectory
hashes and produced the report. Details retained in `harness-notes.json`.

| Builder opponents | Builder wins | Win rate | 95% whole-board bootstrap interval |
| --- | ---: | ---: | ---: |
| Two Catanatron ValueFunction bots | 169/300 | 56.33% | 51.00–61.67% |
| Two Catanatron AlphaBeta depth-2 bots | 151/300 | 50.33% | 44.67–56.00% |

Intervals use 10,000 resamples of all 100 board clusters, retaining all three
seats together; they are marginal intervals, not a human-rating conversion.
Both are above the equal-strength three-player baseline of 33.33%. Seat win
rates were 58/54/57% against ValueFunction and 56/47/48% against AlphaBeta.
Average complete-game time was 0.82s and 8.73s respectively during concurrent
execution. Average decision time: Builder 3.79/4.03ms, ValueFunction 2.70ms,
AlphaBeta 51.28ms; these include adapters and information sampling. These timings
are descriptive on this machine, not controlled isolated performance benchmarks.

**Verification:** three focused adapter tests passed in the isolated environment:
54 vertices/72 edges/19 hexes and adjacency; hidden-allocation/deck/RNG invariance
for both external policies and Builder; deterministic afterstate equivalence for
builds, trades and production across a naturally played game. Public scores and
port rates were checked during audited games. All 600 main games passed legal
move checks and native replay of **152,633 actions**, matching final hands/scores,
buildings, roads, bank and winner. Two independent policy reruns on one main board
(one per opponent lineup) reproduced all **386 decisions and chance outcomes**.
All upstream files remain unmodified. The ordinary project environment skips the
optional external tests if NetworkX or the checkout is absent.

**Material limits:** upstream's longest-road routine skips an edge entering an
opponent-owned vertex, whereas our native routine counts the edge and stops
there. A replay audit found 84 player-position road-length disagreements in the
AlphaBeta verification game (none in the ValueFunction verification game); this
is not an estimate of altered winners. Builder's hypothetical road evaluation
therefore can differ from the host's scoring. Upstream's value function explicitly
uses only one enemy's production term. Also, upstream `execute_spectrum` supplies
specific dice values through an Action, but this commit's `apply_roll` samples
its own dice unless passed an ActionRecord; its intended expected-dice search is
therefore not faithfully realized by that path. Both behaviors were retained,
not silently repaired or represented as ideal alpha-beta. The host also checks
all players for a winning score after each action, another reason to scope these
numbers to its rules implementation. The single-sample information wrapper may
change strength relative to native upstream full-state play. These facts prevent
claiming an optimal search comparison, standard human Elo, or general dominance.

**Conclusion:** original Builder is competitive with—and clearly outperformed—
these two published policies in this frozen external arena. This supports it as
a useful baseline beyond our own experiments. Recommended next independent
benchmark: the downloadable pretrained four-player PPO policy, with a separately
verified adapter and its matching player count, before broader strength claims.
No playable defaults or external source algorithms were changed.

Artifacts: [durable results](docs/benchmarks/external-catanatron-2026-10-05.json),
[runner and adapter](scripts/benchmark_external_catan.py),
[adapter tests](tests/test_external_catan.py).
Frozen upstream/local sources, protocol, dependency versions, game records and
verification receipts: `work/external-benchmark-20261005/`.

Reproduce in an isolated environment containing NetworkX, NumPy and pytest, with
the pinned Catanatron checkout at `work/external-benchmark-20261005/upstream` and
the recorded local snapshot at `work/external-benchmark-20261005/source/src`:

```sh
PYTHONHASHSEED=0 work/external-benchmark-20261005/venv/bin/python -m pytest tests/test_external_catan.py
PYTHONHASHSEED=0 work/external-benchmark-20261005/venv/bin/python scripts/benchmark_external_catan.py --tournament
PYTHONHASHSEED=0 work/external-benchmark-20261005/venv/bin/python scripts/benchmark_external_catan.py --report
```

The tournament command resumes completed receipts; the report command verifies
source/trajectory seals. Record files are trusted local pickles, not a format for
loading arbitrary downloaded games.

### A27 diagnostic review — Builder, PPO and MCTS improvement priorities

Requested review, 5 October. This is read-only analysis of all378 saved A27
held-out trajectories plus current/frozen source inspection and a small crafted
discard witness. No new outcome games, training, or playable-policy changes.
[Diagnostic counts and concrete positions](docs/benchmarks/expansion-methods-diagnosis-2026-10-05.json);
reproduce with `python scripts/diagnose_expansion_methods.py`. All counts below
are focal decision states, often correlated within a game, not independent
mistakes or games lost. These inspected evaluation seeds are now development
evidence; future strength claims require fresh seeds.

**Shared first priority: guaranteed immediate wins and actual action effects.**
Expansion Builder omitted the original Base Builder's immediate-visible-win
check. It declined immediate construction wins in7 of24 encountered decision
states; the three PPO replicas did so in19 of40. These are deferred wins, not
19 distinct losses. A concrete C&K example is seed82010001, focal seat1,
decision348: PPO ended at11VP with target13 despite legal road e040 winning by
Longest Road. The winning action was in its menu, but Builder scored it−2.5
and its feature vector omitted the award. This game eventually still finished
with that seat winning; the observed defect is missing a guaranteed win now.
Add a public-information win override before pruning, card fallback or search,
and retain guaranteed wins in every menu. Verify construction/Longest Road,
island bonuses and metropolis cases. Never use opponents' hidden cards or the
actual future deck to detect a supposed guaranteed win.

**Builder: restore useful Base tactics before weight tuning.**
The expansion port scores isolated actions and is substantially simpler than
Base Builder's funded trade/build plans and card-effect handling. Maritime
trades minimize a deficit for whichever goal currently looks attractive; there
is no persistent target or check that the full purchase can actually be funded.
Its route BFS crosses generic graph edges without modeling legal road/ship
transitions, and its route score can penalize a valuable connection whose
endpoints are already in the player's network. It does not model Longest Road
or the material-specific future income of a route destination. Ship relocation
always receives−1 and therefore loses to ending the turn.

Recommended changes: legal route-to-settlement plans with total resource costs;
funded bank/port-trade-plus-purchase sequences with revalidation; new-island and
Longest Road consequences; useful ship repositioning. These should expose
shared action-effect features to PPO/search rather than separate inconsistent
rule implementations.

C&K defense currently compares own active strength with own city count. Actual
city loss depends on global barbarian defense and the weakest vulnerable player's
contribution. Builder visited29 states where its own deficit was zero but it was
currently exposed to city loss if an attack occurred with that defense. Model
barbarian distance, global shortfall, contribution ranking, metropolis protection
and defender rewards. Counts do not predict how many cities were actually lost.
Progress cards currently share a constant score, regardless of card or target;
prioritize Inventor production changes, Merchant/Fleet rates, Smith/Warlord
strength changes and known own effects of resource/commodity cards.

The discard implementation also ranks by the original hand throughout the loop:
in a crafted5ORE/4GRAIN hand, discarding four throws away4ORE instead of updating
scarcity after each removal. Correct dynamic counts, then preserve an explicit
purchase target. This is a confirmed implementation detail, not a strength claim.

**PPO: repair what it can see and how it is deployed before scaling training.**
The actor is a linear28-feature model, not a large neural network. Card identity,
chosen resource/commodity, trade rate, resulting affordability, ship destination,
opponent target and several concrete card effects are absent or represented only
through the coarse Builder score. Actual menus contain identical feature vectors
for trading grain for CLOTH versus PAPER, different ship moves, Inventor swaps,
and even different cards such as Smith and Warlord. Some collisions are benign
symmetries; the representation nevertheless cannot learn a context-sensitive
preference between materially different choices with identical vectors. Give
those choices explicit outcome features before adding network size.

The count-balancing offset is also used for greedy deployment. With four
same-family candidates, a Builder score2 becomes2/2−log(4)=−0.386, below end-turn's
zero. The initial actor's top set excluded all raw Builder-score maximizers in
1,551/3,558 observed action states (43.6%). It ended with a positive Builder
option in1,382/2,003 endings; trained actors did so in3,483/5,922 endings.
Those opportunities are not guaranteed good moves, so these counts identify a
behavioral difference, not a causal explanation of all lost games. The initial
actor should not be described as equivalent to Builder. Test the deployment
offset separately, or explicitly choose a family then an action within it.
Keep balanced exploration's benefits as a hypothesis rather than silently
changing the trained policy at evaluation time.

Training supplies one terminal return and an earlier-batch scalar baseline to
all focal choices; there is no learned state-value critic or intermediate credit
assignment. Each replica saw128 independent complete-game trajectories, despite
many correlated action rows. A learned state-value baseline/GAE is a reasonable
later experiment: [GAE](https://arxiv.org/abs/1506.02438) addresses gradient
variance with a bias/variance tradeoff. It is not a guaranteed Catan strength
improvement; the earlier Base critic study was inconclusive. The optimizer itself
is not obviously blocked: all144 scheduled epoch proposals were accepted,
maximum measured menu KL0.01068 below cap0.02, mean clipped fraction0.00874.
There is no evidence here that simply relaxing PPO clipping would fix behavior.
[PPO reference](https://arxiv.org/abs/1707.06347).

After representation/deployment fixes, compare the same three replicas and
terminal reward with/without a critic; then examine frozen opponent mixtures
rather than only the immediately preceding self-play actor. Keep rewards tied
to actual wins. Handcrafted shaping is optional and changes finite-training
behavior; it should not be silently introduced alongside other interventions.

**MCTS: fix evaluation and the unit of search before more simulations.**
This is deterministic same-turn UCT, not information-set MCTS. Depth counts
individual trades/builds; three funding trades followed by a purchase already
exceed depth3. Sixteen simulations over as many as nine roots give little
repeated evidence. UCT's early random follow-ups can undervalue a funding move
when they fail to complete its purchase. Flat uses greedy continuation, so the
existing comparison does not isolate root allocation.

The cutoff evaluator contains current VP, current production, improvement levels,
capped own defense, hand size and immediately connected settlement sites. It
has no distant island-route potential or improved future affordability. A route
spending two cards with no immediate change in those other quantities loses0.4
in this evaluator; passing preserves value. More simulations cannot make this
fixed horizon/evaluator see a benefit outside its scope. In actual games MCTS
ended with a positive Builder option in1,008/1,889 endings and built195 routes
across54 games, versus Builder's563 routes across54 games. These are descriptive
signals, not proof every rejected road was desirable.

Recommended controlled sequence: use complete funded purchases as search edges;
keep Builder's complete plan as a candidate; add public production, affordability,
legal expansion and C&K risk to cutoff features; compare greedy, flat and UCT
with identical candidate access and continuation. For small deterministic
same-turn trees, bounded enumeration/beam search is also a sensible control.
Only then compare16 versus64/128 simulations or different allocation schemes.
[Fixed-budget best-arm research](https://proceedings.mlr.press/v28/karnin13.html)
motivates allocation experiments, but A26 already found no clear benefit from
its tested halving variant; it is lower priority than the confirmed gaps.

Full cross-turn search would separately require sampled rule-consistent hidden
resources/cards, event-die and dice transitions, public knight cooldown history,
opponent policies and fog handling. The current public simulator intentionally
leaves unknown hands empty: it must never be extended across turns unchanged.
No claim that the current negative results rule out proper ISMCTS is justified.

**Recommended next milestone:** repair immediate-win retention and shared public
action-effect features, then run isolated ablations for (1) the Builder tactical
repairs, (2) PPO deployment/representation, and (3) search macro-actions/evaluator.
Start on combined rules where RL was closest, with three training replicas and
fresh paired seeds; include at least one distinct frozen opponent family and
report per-opponent results. Keep these changes separate so a gain is attributable.
More evaluation alone is no longer the first recommendation: this review found
concrete defects worth repairing before a larger strength certification.

### A28 — Four-player expansion-methods redo (registered 5 October)

User requested repeating the study on four-player games because three-player
results do not establish four-player strength. This study trains fresh PPO
actors on four-player Seafarers, C&K and combined rules, and evaluates all four
focal seats against three untrained expansion Builders. A27's three-player
checkpoints/results remain separate; none initializes this training.

Protocol: `work/expansion-methods-4p-20261005/protocol.json`. Algorithm settings
match A27: Builder, 28-feature balanced PPO with a Builder prior, same-turn
16-simulation/depth3 UCT and the flat-search control. Diagnostic tactical fixes
are not mixed into this redo. Four-player map construction, seat loops, search
public-state reconstruction and replay are parameterized explicitly. Initial
terminal-return baseline changes to−0.5 (25% wins with +1/−1 rewards).

Budget: three rulesets ×three PPO seeds ×four32-game batches =1,152 training
games. Within each replica, training rotates seats evenly (32 games per seat).
Evaluation: six fresh seed clusters ×four seats ×seven actors ×three rulesets
=504 games. Each trained actor has24 held-out games; pooled RL has72 per ruleset.
The reference win rate is25%. The three remaining seats are Builder controls;
training instead uses three frozen pre-batch self-play rivals. Final checkpoints
only; paired whole-seed bootstrap; no selection on evaluation outcomes. Terrain
geometry is the four-player scenario geometry with seeded ports/chance. These
results are a separate setting, not a controlled causal estimate of player count.

Fourteen focused tests passed, including four-player public/real construction
agreement, completed search games, fourth-seat PPO collection and exact final
state replay hashes. Sources/native binary are frozen. Run the archived runner
with `train`, `evaluate`, or `audit`, `--output work/expansion-methods-4p-20261005`;
`--mode seafarers|cities_knights|combined` allows independent training/evaluation
jobs. Audit always requires the complete registered study. Receipts are written
atomically; all new games retain player count and a full final native-state hash.
All four-player training/evaluation and behavioral diagnostics are complete;
results follow below. These results supersede A27 when discussing four-player play.


### Player-count robustness and greed diagnosis — registered 5 October 2026

User requested 1v1/four-player robustness and whether earlier studies covered
three versus four players, suggesting three-player games permit greedier hands
and easier expansion. Earlier Phi/opening, two-purchase BuildSearch and supervised
gameplay studies did include both 3p and 4p (the original controlled placement
study was 4p). Recent online RL/balanced self-play, MCTS/RHEA campaign, A26, A27
expansion screening and the first external benchmark are 3p. Playable 3p/4p room
checks establish functionality, not four-player strength. Per-study source
locations: `work/player-counts-20261005/prior-player-count-audit.json`.

Frozen protocol: `work/player-counts-20261005/protocol.json`. 200 fresh layouts
(seeds 630000000–630000199), generated independently of player seating so they
match exactly across 2p/3p/4p, all focal seat rotations, three external opponents:
ValueFunction, original depth-2 AlphaBeta, and AlphaBeta with **only dice branches
corrected** through ActionRecord. No card/evaluator/road-rule changes bundled
with the dice intervention. 5,400 external games plus one homogeneous Builder
game per board at 3p and 4p =5,800 total. The homogeneous control focal seat rotates
across boards; it is for behavior, not clone-vs-clone strength.

Base19-tile/10VP/discard7/bank+ports/no domestic negotiation throughout. The 2p
arm isolates player count under these rules; it is not Colonist's 15VP variant.
Policies and public-information adapter are frozen from the earlier benchmark.
The original upstream road-counting and card-chance approximations remain.
Every selected action must be legal; each completed trace is replayed and final
state/deck/bank/winner checked. Seven focused adapter/search tests passed before
registration. Search-only correction realizes every intended dice total with
its correct probability and does not consume the parent RNG. Python hash seed0.

Primary reporting: per-count win rates against parity (1/2,1/3,1/4), paired 4p–3p
change in excess over parity, and corrected-minus-original AlphaBeta contrast
per count. Also report n×win-rate to avoid relying on one normalization.
10,000 whole-board bootstrap draws keep all seats/arms/player-counts paired;
intervals are marginal and exploratory across comparisons. Incomplete games
retain win-rate bounds; no truncation is silently treated as a demonstrated loss.

Behavior: first ten own completed turns' ending hand sizes, over7 frequency,
open legal settlement sites and reachable sites; setup income/available sites;
full-game discard cards per own turn and fraction of opponent rolls exposed
with over7 cards. These are observations of fixed policies, not proof that
holding extra cards is optimal. Fixed ten-turn windows reduce game-length
confounding; early-finished games can have fewer observations. Between own
turns, chance of at least one opponent seven is 1−(5/6)^(n−1):30.56% at3p and
42.13% at4p; the next own roll adds another opportunity and is excluded from
that particular calculation.

Current milestone: finish the registered tournament, verify sources/traces and
matched layouts, then report strength and behavior contrasts without tuning.
Run `PYTHONHASHSEED=0 work/external-benchmark-20261005/venv/bin/python
scripts/benchmark_player_counts.py tournament`; use `report` to verify and
regenerate the durable summary. No playable bot or default is changed.


**A28 completed four-player results:** all1,152 training games and504 evaluation
games completed, with zero errors or caps. Nine PPO actors were trained fresh
from the fixed initial prior, each on128 four-player games, exactly32 per focal
seat. There were88,398 collected learning decisions across36 updates. All games
used four-player scenario construction; each evaluation actor faced three
untrained expansion Builders. No three-player learned checkpoint was reused.

| Four-player ruleset | Builder | Initial PPO | Trained PPO, 3-replica mean | Same-turn MCTS | Flat search |
|---|---:|---:|---:|---:|---:|
| Seafarers | 25.00% | 0.00% | 5.56% | 4.17% | 8.33% |
| Cities & Knights | 25.00% | 16.67% | 18.06% | 16.67% | 33.33% |
| Combined | 25.00% | 12.50% | 1.39% | 12.50% | 20.83% |

Each individual actor has24 evaluation games over six fresh seed clusters and
four focal seats. Trained PPO pools72 games per ruleset; replica wins were3/1/0
in Seafarers,4/4/5 in C&K, and1/0/0 in combined play (each out of24). Four-player
Builder's equal-strength reference is25%, not the three-player33.33% reference.

Registered PPO-minus-initial differences and paired whole-seed95% intervals:
Seafarers+5.56pp [+1.39,+11.11], C&K+1.39 [−9.72,+13.89], combined−11.11
[−20.83,−2.78]. Thus Seafarers PPO improved from a very weak initialization but
remained far below Builder, C&K's gain is inconclusive, and combined PPO degraded
on this panel. This reverses the practical lead suggested by the three-player
combined result; prioritizing that actor based on A27 does not transfer to four
players. The intervals are conditional on these fitted replicas and six seeds,
not a general certification of either method.

MCTS-minus-Builder was−20.83pp [−25.00,−12.50],−8.33 [−16.67,0], and−12.50
[−20.83,−4.17] respectively. The exploratory flat-minus-Builder C&K contrast is
+8.33 [0,+25.00]; its interval touches zero and24 games do not establish a clear
advantage. Search remains restricted to deterministic same-turn construction;
these results do not test full information-set MCTS.

Four-player behavioral review replayed all504 evaluation trajectories separately.
Builder deferred guaranteed construction wins in19 of35 encountered decision
states (6/11 Seafarers,12/17 C&K,1/7 combined); these are correlated states, not
19 distinct lost games. Trained PPO deferred19 of26 such states, including9 of10
in combined play. Combined PPO built170 routes across72 games (2.36/game), versus
Builder's211 across24 (8.79/game), and ended with a positive Builder option in
1,276/1,818 endings. These descriptive counts identify tactical/representation
and deployment issues; they do not establish which intervention would recover
how many wins. The original three-player counts are not used for these findings.

Decision: retain Builder as the four-player benchmark. No playable bot changes.
Fix the shared immediate-win and action-effect gaps before increasing training;
for PPO specifically test greedy deployment/count balancing and its frozen-batch
self-play opponent distribution on fresh four-player seeds. Flat C&K search is
only an exploratory lead. Do not promote the combined PPO checkpoint or carry
forward the three-player recommendation to prioritize it without new evidence.

Verification: all **1,656 games replayed to their full final native-state hashes**;
all **36 PPO updates reproduced exactly**. Nine checkpoint chains, initial−0.5
return baseline, terminal labels, four participants in every trace, equal focal
seat coverage, held-out evaluation seeds and exact search simulation budgets
were checked. Fourteen focused tests passed. Frozen source hashes match.
[Four-player protocol/results/checkpoints/audits](docs/benchmarks/expansion-methods-4p-2026-10-05.json),
[four-player diagnostic evidence](docs/benchmarks/expansion-methods-4p-diagnosis-2026-10-05.json).
To repeat from scratch: `python scripts/experiment_expansion_methods.py prepare --players 4 --output work/NEW-RUN`;
then use that run's frozen runner for training/evaluation/audit. Regenerate the
summary with `python scripts/report_expansion_methods.py work/expansion-methods-4p-20261005`.
Diagnostics select this archive with `CATAN_EXPANSION_DIAG_ARCHIVE=work/expansion-methods-4p-20261005 python scripts/diagnose_expansion_methods.py`.

## A29 — Immediate construction-win repair (2026-10-05)

User narrowed the next milestone to easy immediate-win fixes before broader
scenario/player-count evaluation or increased training. Implemented a shared
observation-only guard in `expansion_tactics.py`, used by expansion Builder,
PPO (sampled and greedy), and both UCT and flat search. It executes before
policy selection/fallback; the PPO/search menu also retains the detected winner.
The guard reuses the engine's route counter on a public-only board, accounts for
award ownership/ties and metropolis takeover levels, and uses the acting player's
score including their own private VP. No opponent hands, decks, chance state or
hidden map are reconstructed. It deliberately omits island/discovery bonuses
and card effects; this is a bounded construction-win repair, not a full solver.
Original Base Builder and existing checkpoint dimensions/weights are unchanged.

Replayed all 12 saved first missed-win witnesses from the four-player diagnosis.
Each of five policy variants selected an engine-confirmed winning action:
**60/60 checks passed**. These are regression checks on historical states, not
new outcome games or evidence of a win-rate increase. Reproduce with
`python scripts/check_expansion_immediate_wins.py`; receipts are in
[the immediate-win audit](docs/benchmarks/expansion-immediate-wins-2026-10-05.json).
Training and frozen A27/A28 archives were not changed. Next milestone: fresh
scenario coverage, reporting 2/3/4-player configurations separately where
supported, then investigate the remaining action-effect representation gaps.

Verification: **56 tests passed** across expansion tactics, expansion Builder,
research methods and playable Builder integration. Coverage includes false-win
prevention for route ties, opponent buildings/knights, road/ship transitions,
existing awards, tied metropolis levels and special-building phases, alongside
complete-game and Python/Rust room checks. No fresh strength comparison has run.

## A30 — Fresh immediate-win repair screen (2026-10-05)

User requested Claude Opus 5.5 involvement and broader scenario/player-count
coverage without increased training. The local `claude-consult` runner completed
successfully with both model and fallback set to `claude-opus-5-5` (177 seconds).
Claude inspected the code read-only and recommended seat-balanced fresh-seed
controls, separate transfer labels, trace-divergence checks, and full state-hash
replay. Codex implemented and executed the evaluation. Claude's larger proposed
study was reduced to a bounded screen: two new seeds per configuration, with no
confidence intervals or definitive strength ranking from two seed clusters.

The engine rejects two players for every expansion scenario; no alternative
engine was substituted. Covered all six maps with and without C&K at three and
four players. Existing PPO replicas 17/31/53 are matched to player count. Non-base
maps outside New Shores use the corresponding Seafarers/combined checkpoints as
explicit transfer tests. Plain Base without C&K checks ExpansionBuilder only;
it does not evaluate the separate original Base Builder. MCTS remains limited
to Base+C&K and New Shores with/without C&K, using 16 simulations and depth 3.
Other maps are excluded from MCTS rather than silently using Builder fallback.

Both old and repaired focal agents face the same frozen pre-repair untrained
ExpansionBuilder opponents, with identical board seeds and seat-specific agent
seeds. This differs deliberately from Claude's suggestion to use repaired rivals:
keeping old rivals fixed directly measures the effect of replacing only the focal
policy. Only the old Builder control is constrained to exactly 1/n; repaired
Builder can exceed it. All focal seats are covered, with 1,344 total games planned.
Frozen source and checkpoint hashes are recorded before execution in
`work/expansion-win-repair-20261005/protocol.json`. Old/new engine files match;
policy differences are the immediate-win repair. Each game is replayed to its
full final native-state hash before its receipt is saved. Caps remain unknown.
No weights were fitted, selected, or promoted. The frozen A27/A28 archives remain
unchanged. Runner: `scripts/evaluate_expansion_win_repair.py`; reporting/audit:
`scripts/report_expansion_win_repair.py`.

Completed: **1,344/1,344 games reached a winner; zero caps; all 1,344 full-state
replays and all registered source/checkpoint hashes passed.** All 630 paired
Builder/PPO games matched action-for-action until either their identical endings
or the repair's first divergent action. There were 48 divergent pairs; in each,
the new action immediately won. No previously winning Builder/PPO game became a
loss. Of those 48, 47 were already eventual wins under the old policy. Exactly one
outcome flipped: four-player Base+C&K PPO increased from 4/24 to 5/24 (16.67% to
20.83%, +4.17 percentage points, pooled across three fixed replicas). All other
configuration/method win counts were unchanged. MCTS trajectories were unchanged
on this screen. These observations validate the specific tactical repair, not a
broad strength gain; two board seeds per configuration are insufficient for a
reliable strength ranking.

Primary repaired results (PPO pools all three fixed replicas):

| Players | Ruleset | Builder | PPO | MCTS |
|---|---|---|---|---|
| 3 | Seafarers / New Shores | 2/6 | 2/18 | 1/6 |
| 3 | Base+C&K | 2/6 | 4/18 | 2/6 |
| 3 | New Shores+C&K | 2/6 | 2/18 | 2/6 |
| 4 | Seafarers / New Shores | 2/8 | 1/24 | 0/8 |
| 4 | Base+C&K | 2/8 | 5/24 | 2/8 |
| 4 | New Shores+C&K | 2/8 | 3/24 | 0/8 |

All-map per-configuration counts, old/new comparisons, cap bounds, and audit
counts are in [the fresh repair screen](docs/benchmarks/expansion-win-repair-screen-2026-10-05.json).
The broader coverage milestone is complete within engine/search support. No new
training is justified by this screen alone. Recommended next step: repair the
known action-effect representation gaps, especially route/award progress and
purchase affordability, before another training budget increase.

### Player-count Builder tuning — registered 5 October 2026

User chose to tune original Builder weights separately by player count. Research
runner: `scripts/tune_player_count_builder.py`; protocol and source archive:
`work/player-count-tuning-20261005`. Three generations, five candidates including
incumbent, eight fresh boards/all seats per screening batch. A challenger must
also beat the incumbent on a fresh sixteen-board confirmation batch. Selection
uses terminal engine wins only; ten original heuristic weights vary, VP stays20,
and tactical rules remain handwritten. This is engine-experience parameter
optimization, not training on fabricated positional labels; simulated games are
still the training data. One training replica per player count.

Untouched holdout: sixty boards/all seats, default and trained vs frozen Builder;
2/3/4 also thirty separate boards/all seats vs external ValueFunction. Swap3p/4p
weights on the sixty-board holdout to test specificity. Paired whole-board
bootstrap,10000 draws, marginal95% intervals. No automatic playable promotion.
Training waits for the frozen AlphaBeta baseline to finish to avoid CPU-load
changes affecting its wall-clock deadline.

The5/6 extension requires a recorded difference in the completed3/4 baseline:
strength excess-over-parity CI excludes0, or homogeneous Builder behavior differs
by at least.25 hand cards,1 open site, or.1 discarded cards/own turn with CI
excluding0. This exploratory gate is not multiplicity-adjusted. Expanded games
use the native30-land board,24-card resource supply,34-card development deck and
paired turns; they cannot isolate player count from rules/host differences.
Research-only supply corrections cover development priors, remaining cards and
Monopoly. Public nonknight plays are tracked explicitly. Playable defaults and
the running external baseline remain untouched.

Claude Opus reviewed the design through the read-only `claude-consult` skill.
Confirmed suggestions implemented: public card memory, confirmation batches,
cross-count comparisons, explicit extension gate, deterministic trace archives,
initial-state hashes and delayed training. Four focused tests pass. Independent
process reruns matched all317/566/573 decisions and trace hashes for2/5/6-player
smoke games; every smoke trace also replayed to the final engine state.

## A31 — Five/six-player transfer and two-player rule check (2026-10-05)

User requested 5–6-player testing and asked whether two-player rules are identical
to three/four-player rules. Verified that both game and map constructors reject
two players. Official CATAN for Two keeps the core rules but adds neutral players,
two production rolls and trade tokens; the C&K combination has additional neutral
knight and event-die handling. Sources: [official T&B rulebook](https://www.catan.com/sites/default/files/2021-06/catan-t_b_2020_rule_book_200820.pdf)
and [official two-player C&K combination](https://www.catan.com/sites/default/files/2021-07/Catan%20for%202%20-%20Cities%20and%20Knights.pdf).
An unchanged-rule two-seat experiment is a separate possible house-rule mode;
rejection by the current engine does not imply that such an experiment is
conceptually impossible. No two-player implementation changes were requested
by the clarification, and none were made.

Bounded 5/6-player screen: all five supported maps (Oceania excluded), C&K on/off,
one fresh seed per configuration, every focal seat. 407 games planned. Repaired
ExpansionBuilder is both control and all rivals. The three existing four-player
PPO checkpoints are tested unchanged as transfer policies, including transfer to
other maps; no training or checkpoint selection. Plain Base without C&K tests
ExpansionBuilder only, not original Base Builder. Search is excluded because
its public simulator supports only 3/4 players; no silent fallback or unverified
extension of paired-turn reconstruction. Default engine paired-turn rules,
domestic trading disabled, 3,000-action cap. Source is the frozen A30 repaired
snapshot; hashes checked before execution. All completed receipts replay to their
full final native-state hash. One seed per configuration tests coverage and
provides descriptive results, not a reliable method ranking.
Runner: `scripts/evaluate_expansion_large_tables.py`; registered tasks/sources:
`work/expansion-large-tables-20261005/protocol.json`.

Completed: **407/407 games reached a winner, zero caps, all 407 final-state hashes
replayed successfully.** Registered sources/checkpoints remained unchanged.
Builder controls won exactly 1/5 or 1/6, as expected from rotating an identical
all-Builder lineup. PPO did not exceed Builder's reference rate in any tested
configuration: one five-player Through the Desert (without C&K) configuration
tied it at 3/15; every other PPO configuration was below it. One seed per
configuration and four-player checkpoint transfer preclude a general ranking.

| Players | Builder reference | PPO New Shores | PPO Base+C&K | PPO New Shores+C&K |
|---|---|---|---|---|
| 5 | 20.0% | 1/15 (6.7%) | 2/15 (13.3%) | 0/15 (0%) |
| 6 | 16.7% | 1/18 (5.6%) | 2/18 (11.1%) | 1/18 (5.6%) |

[All configurations and validation counts](docs/benchmarks/expansion-large-tables-2026-10-05.json).
The bounded 5/6-player transfer screen is complete. It provides no reason to
replace Builder or increase PPO training yet. Next recommended algorithm work
remains action-effect representation; two-player unchanged-rule support would
be a separate explicitly labeled experimental mode, not official CATAN for Two.

### Player-count baseline — completed 5 October 2026

All5,800 games completed;1,630,949 actions replayed;200 unique layouts matched
across2/3/4-player seats and arms. No truncations. No measured decision reached
the20-second upstream search deadline (maximum10.08s). Five independent policy
reruns matched1,110 decisions/chance outcomes. Frozen source hashes matched.

Builder wins (whole-board bootstrap95% intervals):

| Players | Equal-strength parity | vs ValueFunction | vs original AlphaBeta | vs dice-fixed AlphaBeta |
|---|---|---|---|---|
|2|50%|60.25% [55.50,65.00]|63.50% [58.75,68.00]|63.00% [58.25,67.51]|
|3|33.33%|50.17% [46.17,54.17]|48.50% [44.67,52.34]|48.67% [44.50,52.83]|
|4|25%|45.88% [42.12,49.75]|41.12% [37.62,44.75]|39.50% [36.00,43.25]|

These are400/600/800 games per opponent at2/3/4 players. Builder exceeds parity
against every tested external opponent at every count. Raw win rates decrease
with more seats, but parity also falls. None of the paired4p-minus3p changes in
excess over parity excludes zero. The n×win-rate normalization increases clearly
against ValueFunction/original AlphaBeta, but not dice-fixed AlphaBeta; conclusions
about relative-count strength depend on normalization. No human-strength claim.

Dice correction changes Builder wins by−0.50pp [−2.50,+1.50] at2p,+0.17pp
[−2.17,+2.50] at3p, and−1.625pp [−4.00,+0.75] at4p. None establishes a clear
strength change. Only roll branches were corrected; other upstream card-chance
and road-counting limitations remain.

Homogeneous Builder controls support easier expansion/lower observed discard
losses at3p: first-ten-own-turn open legal sites31.53 vs25.74 at4p, reachable
sites10.32 vs7.62; full-game discarded cards/own completed turn.265 vs.581.
Paired4p−3p differences: open sites−5.788 [−6.041,−5.537], reachable−2.692
[−3.191,−2.169], discards+.315 [+.254,+.380]. Ending hand size4.263 vs4.329
(delta+.066 [−.104,+.240]) and over7 endings4.31% vs4.40% do not show a clear
difference. External-opponent arms show the same direction of space/discard
differences. This observes fixed-policy behavior; it does not establish that
deliberately hoarding is optimal. Full-game discard rates and early hand windows
measure different periods, and more players also mean more production rolls.

The preregistered exploratory5/6 extension gate passed on space/discard behavior;
receipt: `work/player-count-tuning-20261005/extended-gate.json`. Training begins
after this completed baseline. The historical audit now also records concurrent
A28 four-player expansion PPO/MCTS work, so recent research is no longer uniformly
three-player. [Full baseline results](docs/benchmarks/player-counts-2026-10-05.json).

## A32 — Opus-authored own-turn MCTS v2 (2026-10-05)

User requested implementation by Claude Opus 5.5 and a full comparison table.
Invoked the local Claude Code CLI directly with model/fallback both
`claude-opus-5-5`, read/edit tools and an explicit scope of only the new search
module and its tests. This honored the user's request to build rather than the
consultation skill's usual read-only workflow. Opus authored
`scripts/expansion_mcts_v2.py` and the first 24 tests. Its successful implementation
receipt is `work/expansion-mcts-v2-20261005/opus-build-receipt.json`. Codex reviewed
it, fixed the public projection to exclude opponents' unknown terminal-revealed
VP scores while preserving the observer's known score, and added two tests.
Codex also authored the benchmark runner and executed validation/evaluation.

New search retains deterministic own-turn scope and the existing SAFE action
families. It supports Base and New Shores with/without C&K at 3–6 players,
including paired special turns with their normal-player anchor and turn flags.
Root public projection and SAFE legal-action equality are checked at runtime.
Unknown opponent hands and decks remain empty; no card purchases/plays,
dice, opponent responses or end-turn transitions are simulated. Classic special
building and other/fog maps raise explicit unsupported errors. The original
MCTS module, PPO features and all checkpoints are unchanged.

Changes: route-award distance/margin, legal purchase affordability, hand overflow,
metropolis progress and global barbarian city-loss/defender evaluation; up to three
trade-then-build macro candidates, each with up to three bank exchanges; exact
legal realization of the purchase; state-digest-validated commitment to the
remaining actions; and cached deterministic successors. A near-win simulator
check also detects construction wins including known island bonuses. These
changes form a package, so the outcome comparison does not identify which
component causes any gain. Evaluation coefficients are fixed heuristic guesses,
not learned values. Macros improve depth in primitive actions while simulations
and macro-depth remain 16 and 3. Actual transition counts and runtime are recorded;
this is not an equal-primitive-compute comparison.

Validation before freezing: **52 focused tests passed** (26 new-module tests,
26 existing search/tactical tests). Independent later-game checks compared
**1,825 construction successor projections** across all 12 ruleset/player-count
configurations. Extra five/six-player combined smoke games also completed.

Registered experiment: **582 games**, three rulesets × 3/4/5/6 players, two fresh
seed clusters per configuration, every focal seat. Focal arms: repaired Builder,
three fixed PPO replicas, old MCTS at 3/4 players, and v2 MCTS at 3–6. All rivals
are repaired untrained ExpansionBuilder; all arms share configuration seeds and
seat-specific policy seeds. Three-player PPO uses A27 fits; 4/5/6-player PPO uses
A28 four-player fits, with 5/6 marked transfer. Default paired turns at 5/6,
domestic trading disabled, max 3,000 primitive actions per game. Every game must
replay to its full native final-state hash. No training, checkpoint selection,
UI promotion or expansion of scope to unsupported maps. Two seed clusters per
configuration permit screening only, not reliable uncertainty intervals or
strong rankings. Protocol and source/checkpoint hashes were frozen before runs:
`work/expansion-mcts-v2-20261005/protocol.json`.
Runner: `python scripts/benchmark_expansion_mcts_v2.py run --workers 6`;
report: `python scripts/benchmark_expansion_mcts_v2.py report`.

Completed: **582/582 games reached victory; zero caps; all 582 final-state hashes replayed.** Source/checkpoint hashes and current-versus-frozen runner/policy files match. Every old/new search records exactly 16 simulations per search. The new planner selected 796 macros and executed 986 validated committed follow-up actions.

| Players | Ruleset | Builder | PPO | Old MCTS | MCTS v2 |
|---|---|---|---|---|---|
| 3 | Seafarers | 2/6 (33.3%) | 3/18 (16.7%) | 0/6 (0.0%) | 4/6 (66.7%) |
| 3 | C&K | 2/6 (33.3%) | 3/18 (16.7%) | 1/6 (16.7%) | 3/6 (50.0%) |
| 3 | Combined | 2/6 (33.3%) | 3/18 (16.7%) | 1/6 (16.7%) | 2/6 (33.3%) |
| 4 | Seafarers | 2/8 (25.0%) | 0/24 (0.0%) | 0/8 (0.0%) | 2/8 (25.0%) |
| 4 | C&K | 2/8 (25.0%) | 5/24 (20.8%) | 2/8 (25.0%) | 4/8 (50.0%) |
| 4 | Combined | 2/8 (25.0%) | 2/24 (8.3%) | 1/8 (12.5%) | 1/8 (12.5%) |
| 5 | Seafarers | 2/10 (20.0%) | 2/30 (6.7%) | Unsupported | 6/10 (60.0%) |
| 5 | C&K | 2/10 (20.0%) | 1/30 (3.3%) | Unsupported | 3/10 (30.0%) |
| 5 | Combined | 2/10 (20.0%) | 0/30 (0.0%) | Unsupported | 2/10 (20.0%) |
| 6 | Seafarers | 2/12 (16.7%) | 0/36 (0.0%) | Unsupported | 6/12 (50.0%) |
| 6 | C&K | 2/12 (16.7%) | 2/36 (5.6%) | Unsupported | 3/12 (25.0%) |
| 6 | Combined | 2/12 (16.7%) | 0/36 (0.0%) | Unsupported | 3/12 (25.0%) |

All percentages are focal wins against repaired Builder rivals; PPO pools three fixed replicas. Builder/each MCTS have 6/8/10/12 games per configuration at 3/4/5/6 players; PPO has three times as many. V2 exceeded Builder in 8 of 12 configurations, tied in 3, and trailed in four-player combined. It improved or tied old MCTS in all six comparable configurations (aggregate 16/42 vs 5/42 on those same 3/4-player configurations). This is an exploratory two-seed screen, not evidence sufficient to promote a new default. Search coefficients were not retuned on these outcomes.

[Full outcome and runtime table](docs/benchmarks/expansion-mcts-v2-2026-10-05.json). Implementation and the bounded evaluation milestone are complete. V2 remains a research policy; no playable default or trained checkpoint was changed. Recommended next action: a larger fresh-seed validation of v2 before promoting it, keeping four-player combined as a specific weakness to investigate.

### Player-count Builder tuning — completed 5 October 2026

Completed7,328 registered training/confirmation/holdout/cross-count games; all
finished and2,708,944 actions replayed. Alongside the frozen baseline this session
ran13,128 games with4,339,893 replayed actions, excluding smoke/rerun checks.
Every training selection was independently recomputed; all screening/confirmation
seats, trace hashes, source hashes and nonoverlap with prior external benchmark
layouts were verified. Independent selected-policy reruns matched2,027 decisions
across2/3/4/5/6 players. No caps. Models and protocol remain in
`work/player-count-tuning-20261005`; no playable defaults were changed.

Held-out wins against frozen Builder (sixty fresh boards, every focal seat):

| Players | Default | Trained | Paired gain, percentage points [95% CI] |
|---|---|---|---|
|2|60/120,50.00%|60/120,50.00%|0; no challenger passed confirmation|
|3|60/180,33.33%|79/180,43.89%|+10.56 [+3.33,+17.78]|
|4|60/240,25.00%|81/240,33.75%|+8.75 [+3.33,+14.17]|
|5|60/300,20.00%|76/300,25.33%|+5.33 [+.67,+10.33]|
|6|60/360,16.67%|67/360,18.61%|+1.94 [−2.50,+6.67]|

Default parity is exact because identical deterministic policies are evaluated
in all focal seats on each board; these repetitions are not independent games
for inference. Bootstrap resamples whole boards. Gains at3/4/5 are promising
against this frozen rival distribution; intervals are marginal/exploratory,
and only one training replica was run per count.6p improvement is uncertain.

Generalization to external ValueFunction is not established. On thirty separate
boards/all seats,2p is unchanged60%;3p54.44%→57.78%, gain+3.33pp
[−8.89,+15.56];4p44.17%→45.00%, gain+.83pp [−10.00,+12.50].
Trained models were not tested against AlphaBeta in this follow-up.

Cross-count test:4p-trained weights win45.00% at3p versus43.89% for3p-trained
weights; own-count minus transferred=−1.11pp [−10.00,+7.22]. At4p,3p-trained
weights win32.92% versus33.75% for4p-trained; own minus transferred=+.83pp
[−5.00,+6.67]. Thus no demonstrated3p/4p specialization: improvements may be
general Builder tuning. Do not interpret differing learned coefficients as
proof that optimal strategies differ by count.

Post-hoc behavior replication replays300 additional existing default holdout
traces (sixty/count; all seats observed),105,586 actions; these are not new games.
It separates normal dice turns from5/6-player paired special build opportunities.

| Players | First10 normal-turn ending hand | Discard cards/normal turn | /build opportunity | /dice roll |
|---|---|---|---|---|
|2|4.232|.140|.140|.069|
|3|4.312|.321|.321|.106|
|4|4.230|.500|.500|.124|
|5|4.063|.376|.188|.075|
|6|4.150|.626|.314|.104|

4p−3p discard cards/roll=+.0177 [+.0011,+.0347];6p−5p=+.0290
[+.0129,+.0449]. Ending-hand differences include zero for both comparisons.
This supports greater observed discard burden at4p vs3p and6p vs5p, beyond
the simple count of rolls, but does not isolate production/accumulation from
policy effects or demonstrate optimal hoarding.5p vs4p changes host, board and
paired-turn rules; lower discard burden cannot be attributed to count alone.

Claude Opus reviewed both design and baseline interpretation through the
read-only `claude-consult` skill; local receipts document accepted corrections
and unsupported causal claims that were not adopted.

Recommendation: retain current playable defaults. Repeat the promising3/4-player
weight optimization with independent training seeds and stronger/mixed external
opponents before promotion; separate3p/4p deployment weights are not justified
yet.5p has an exploratory gain;6p needs more evidence.

[Training/holdout results](docs/benchmarks/player-count-tuning-2026-10-05.json),
[audit](docs/benchmarks/player-count-tuning-audit-2026-10-05.json),
[2–6-player behavior follow-up](docs/benchmarks/player-count-behavior-followup-2026-10-05.json).

Final verification: eleven focused external-adapter, player-count, dice-spectrum
and tuning/extended-supply tests passed together. No deployment was performed.

## A33 — Larger validation and Builder-specific exploitation check (2026-10-05)

User approved the proposed 20-seed validation and asked whether the apparent gain
could merely reflect a weak Builder opponent. Freeze the A32 algorithms and
separate two questions: whether the gain over Builder survives more fresh seeds,
and whether the ranking changes when Builder is absent from the rival lineup.
No tuning, training, ablation or promotion is included in this milestone.

Primary: 20 fresh seeds per ruleset × 3/4/5/6 players, every focal seat,
Builder versus MCTS focal, all rivals repaired Builder: 2,160 games. Secondary:
6 other fresh seeds per ruleset, four players, every focal seat, both focal
methods against three rival pools: all Navigator, all MCTS, and a cyclic
Navigator/PPO-31/MCTS mixture with no rival Builder: 432 games. Total 2,592.
The mixed pool rotates relative to the focal seat so each rival occupies every
absolute seat equally. All agents use seat-specific independent policy RNGs;
paired seeds give identical initial board/chance states, not identical future
dice after action paths diverge. Builder in an all-Builder table and MCTS in an
all-MCTS table have exact 1/n references under complete seat rotation.

Navigator is the existing observation-only `RandomPolicy(favor_building=True)`
used by the native playable bot; it is an independent but weak randomized sanity
baseline, not a strong-opponent certification. PPO and MCTS share Builder
setup/fallback code. Thus even success in this experiment cannot establish
absolute human-level or top-bot strength. A separate strong expansion-capable
external opponent or human matches would be needed; the Catanatron adapter in
this repo covers a different Base engine and is not silently substituted here.

Rulesets remain New Shores, Base+C&K, and New Shores+C&K; default paired turns
at 5/6, domestic trades disabled, 16 simulations/depth3, 3,000-action cap. Caps
are unknown and receive outcome bounds. Every game must replay to its full
native final-state hash; every MCTS agent's simulation counter is checked.
Paired seed-cluster percentile bootstrap uses 10,000 resamples, grouping all
seat rotations within each board seed. Intervals are unadjusted for multiple
comparisons, and six-seed crossplay intervals remain exploratory. Protocol and
runner hashes registered before games at
`work/expansion-robustness-20261005/protocol.json`; it references the unchanged
A32 policy/engine/checkpoint snapshot. Runner:
`scripts/benchmark_expansion_robustness.py`.

Completed: **2,592/2,592 games reached victory, zero caps, all full-state replays passed.** All lineups, source hashes and MCTS simulation budgets verified; 258 identical-policy seed groups reproduced identical final-state hashes across focal seat rotations with exactly one focal win per seed.

| Players | Ruleset | Builder wins | MCTS wins | Difference (pp) | Paired seed bootstrap 95% (pp) |
|---|---|---|---|---|---|
| 3 | cities_knights | 20/60 | 27/60 | +11.67 | [+1.67, +21.67] |
| 3 | combined | 20/60 | 19/60 | -1.67 | [-11.67, +8.33] |
| 3 | seafarers | 20/60 | 33/60 | +21.67 | [+11.67, +31.67] |
| 4 | cities_knights | 20/80 | 24/80 | +5.00 | [-2.50, +13.75] |
| 4 | combined | 20/80 | 20/80 | +0.00 | [-7.50, +7.50] |
| 4 | seafarers | 20/80 | 29/80 | +11.25 | [-1.25, +23.75] |
| 5 | cities_knights | 20/100 | 21/100 | +1.00 | [-6.00, +8.00] |
| 5 | combined | 20/100 | 23/100 | +3.00 | [-4.00, +10.00] |
| 5 | seafarers | 20/100 | 33/100 | +13.00 | [+5.00, +22.00] |
| 6 | cities_knights | 20/120 | 23/120 | +2.50 | [-1.67, +6.67] |
| 6 | combined | 20/120 | 25/120 | +4.17 | [-2.50, +10.83] |
| 6 | seafarers | 20/120 | 33/120 | +10.83 | [+5.83, +15.83] |

Four-player opponent-pool audit (6 seeds, 24 games per focal method/cell):

| Ruleset | Rival pool | Builder wins | MCTS wins |
|---|---|---|---|
| cities_knights | mcts | 5/24 | 6/24 |
| cities_knights | mixed | 9/24 | 9/24 |
| cities_knights | navigator | 24/24 | 24/24 |
| combined | mcts | 8/24 | 6/24 |
| combined | mixed | 10/24 | 12/24 |
| combined | navigator | 24/24 | 24/24 |
| seafarers | mcts | 5/24 | 6/24 |
| seafarers | mixed | 8/24 | 14/24 |
| seafarers | navigator | 24/24 | 24/24 |

Interpretation: the larger test supports a Seafarers advantage over Builder most clearly at 3/5/6 players; the 4-player interval includes zero. Three-player C&K also has a positive nominal interval, while other C&K and combined contrasts remain uncertain. These are unadjusted multiple contrasts. The early two-seed screen overstated several point estimates. Both methods went 72/72 against Navigator: that control is too weak and saturated to certify absolute strength. Its degenerate bootstrap intervals must not be read as certainty or equivalence. Against all-MCTS rivals Builder remains competitive (5/24 Seafarers, 5/24 C&K, 8/24 combined vs the exact MCTS self-play 6/24 reference). The mixed table favors MCTS in Seafarers (14/24 vs 8/24), ties C&K and modestly favors MCTS combined, but six-seed uncertainty is wide and touches/includes zero in all crossplay contrasts.

The user's concern about a weak/shared benchmark remains unresolved in the absolute-strength sense. Evidence supports a useful local Seafarers improvement, not broad exceptional play. Do not claim universal superiority or promote MCTS on these results. The agreed validation milestone is complete; next recommended milestone is an independent strong expansion opponent or experienced-human matches, with MCTS exposed as an optional research bot if needed. No further training or algorithm edits were made.

[Full results](docs/benchmarks/expansion-robustness-2026-10-05.json), [validation audit](docs/benchmarks/expansion-robustness-audit-2026-10-05.json).

## A34 — PPO public-effect/plan repair and playable MCTS (2026-10-05, completed)

User authorized improving RL while a parallel agent makes tested MCTS playable. Playable milestone completed: optional MCTS bot uses the byte-identical A32 research policy, supports Base/New Shores 3–6 paired players with native engine, validates configuration explicitly, and maintains/clears per-seat commitments transactionally. The agent reported 63 Builder/MCTS/JEV integration and 70 server/web/launcher tests passing, JS session regression passing, plus Chromium validation of a live four-player New Shores Seafarers game with a human seat and three MCTS opponents. Local server remains running on port 8767. No human moves were taken. Private recovery credentials are kept outside the repository; do not publish them.

RL implementation: `scripts/expansion_ppo_v2.py` provides a versioned 100-feature linear PPO selector. It describes exact supported own-turn public effects (VP, production, routes, resource changes, affordability, barbarian exposure and improvements), card/resource/commodity identity, and validated trade-then-purchase plans. Cards and unsupported movement are not assigned fabricated successors. Funded-plan commitments share MCTS-v2 validation machinery, but PPO performs no UCT search. Sampled training retains family balancing; greedy deployment removes the family-count offset. Initial actor is an explicitly hand-set Builder/value prior, not learned. Shared setup/mandatory choices and forced wins remain heuristic. Eight new representation/schema/full-game/update tests pass; the combined PPO/math/MCTS selection passed 45 tests. Three additional mixed-pool smoke games replayed exactly.

Frozen protocol: `work/expansion-ppo-v2-20261005/protocol.json`; runner `scripts/experiment_expansion_ppo_v2.py`. Fixed four-player study: 3 rulesets × 3 fits × 128 games = 1,152 training games, then 1,728 held-out games (8 seeds × all four seats × 9 arms × 2 opponent pools × 3 rulesets). Pools are three Builders or one Builder, Navigator and MCTS in cyclic relative seats. Training balances pools/seats, uses terminal win/loss with earlier-batch per-pool baselines, existing clipped Monte Carlo PPO, and final checkpoints only. Controls include the exact new untrained prior, old four-player PPO checkpoint replicas, Builder and MCTS. Primary contrast is trained vs new untrained; old-vs-new is a package comparison. Eight evaluation seeds remain exploratory. The protocol fixes the training budget and excludes automatic PPO UI promotion. Source/checkpoints were frozen before outcomes. Validation reproduced all 36 PPO updates and 60,178 recorded behavior distributions, and replayed all 2,880 games to their exact final state hashes. All 1,152 training and 1,728 evaluation games match the registered task manifest; zero caps. The runner received SIGTERM during evaluation, then resumed unchanged from completed files; the unfinished group used the identical seeds. No additional training or outcome-selected reruns.

Four-player held-out win rates (eight seeds, every focal seat; old/new trained PPO average three fixed fits, 96 games per pooled cell; other controls 32 games each):

| Ruleset | Rivals | Builder | MCTS | Old trained PPO | New untrained PPO | New trained PPO |
|---|---|---:|---:|---:|---:|---:|
| seafarers | builder | 8/32 (25.0%) | 9/32 (28.1%) | 7/96 (7.3%) | 9/32 (28.1%) | 31/96 (32.3%) |
| seafarers | mixed | 9/32 (28.1%) | 15/32 (46.9%) | 4/96 (4.2%) | 11/32 (34.4%) | 33/96 (34.4%) |
| cities_knights | builder | 8/32 (25.0%) | 5/32 (15.6%) | 10/96 (10.4%) | 13/32 (40.6%) | 19/96 (19.8%) |
| cities_knights | mixed | 11/32 (34.4%) | 11/32 (34.4%) | 12/96 (12.5%) | 8/32 (25.0%) | 25/96 (26.0%) |
| combined | builder | 8/32 (25.0%) | 6/32 (18.8%) | 8/96 (8.3%) | 10/32 (31.2%) | 18/96 (18.8%) |
| combined | mixed | 12/32 (37.5%) | 14/32 (43.8%) | 13/96 (13.5%) | 13/32 (40.6%) | 23/96 (24.0%) |

Mixed rivals are one Builder, one Navigator, and one MCTS, assigned cyclically after the focal seat. Navigator is weak, so this is not an independent strong-opponent certification. All controls share the repaired tactical guards and parts of Builder setup. Old PPO uses the previously trained four-player checkpoints; the new package also changes training opponents, priors and deployment selection, so old-vs-new does not isolate a single repair.

Learned improvement over the same new untrained policy, paired seed-cluster bootstrap (95%, percentage points):

| Ruleset | Rivals | Difference | Interval |
|---|---|---:|---|
| seafarers | builder | +4.17 | [-7.29, +16.67] |
| seafarers | mixed | +0.00 | [-9.38, +9.37] |
| cities_knights | builder | -20.83 | [-35.42, -6.25] |
| cities_knights | mixed | +1.04 | [-11.46, +14.58] |
| combined | builder | -12.50 | [-17.71, -7.29] |
| combined | mixed | -16.67 | [-31.25, -1.04] |

Interpretation: the repaired PPO package has higher win-rate point estimates than old PPO in all six cells, but the learning claim fails. No interval establishes a positive trained-minus-initial gain. Three nominal intervals are negative: C&K against Builders and combined against both pools. C&K Builder-only trained fits vary from 12/32 to 3/32 and 4/32, showing substantial fit sensitivity. Intervals are exploratory, unadjusted for multiple comparisons, and condition on these three training fits. The new initial actor is hand-set and must not be described as learned strength. Do not cherry-pick replica 17 or deploy trained PPO as a demonstrated improvement.

This bounded implementation/evaluation milestone is complete. MCTS is usable in the game; PPO v2, strict-schema final checkpoints and audited research runner are usable headlessly. Stable positive learning remains unresolved. Recommended next bounded experiment: add a state-value baseline (critic), testing whether it improves credit assignment and fit stability at the same game budget, while retaining the new untrained control and fresh evaluation seeds. Card/hex/movement planning remains approximate; this study does not certify 3/5/6-player PPO strength or other maps.

[Full results and audit](docs/benchmarks/expansion-ppo-v2-2026-10-05.json). Frozen protocol, nine final checkpoints and receipts are in `work/expansion-ppo-v2-20261005/`.

## A35 — Island-expansion diagnosis before further tuning (2026-10-05)

User asked to investigate starting placement and overseas planning before changes. Read-only audit of all 160 A33 primary four-player New Shores Seafarers traces (20 seeds, every focal seat, Builder or MCTS against Builder rivals). Frozen source hashes match and every trace reproduces its recorded final-state hash. No bot policy, training, live match state or search budget changed. Analysis script: `scripts/audit_island_expansion.py`; detailed fixtures: `work/island-expansion-audit/`.

| Focal policy | Games | Built any ship | Settled a new island | Started with coastal access | Islands reached with coastal start | Islands reached with inland start |
|---|---:|---:|---:|---:|---:|---:|
| Builder | 80 | 55 | 29 | 14 | 8/14 | 21/66 |
| MCTS | 80 | 49 | 28 | 14 | 11/14 | 17/66 |

The 80 matched initial positions are identical between algorithms; both delegate placement to the same Builder heuristic. Only 17.5% of focal starts have coastal access. Inland starts require expansion to a coastal settlement before launching ships. Coastal association is descriptive and does not establish that forcing coastal placement improves wins.

Live game FFSMWC: the early log was truncated (only the last 160 events, turns 77–115, retained). Reconstructed setup from final building/route insertion order is legal and matches all 12 original seeded bot placement/route decisions. All three bots began with two inland settlements; the human had coastal v071. All six bot settlement decisions had legal coastal alternatives, but those scored lower under the production/diversity-only setup preference. This supports the user's placement explanation; full live replay remains unavailable.

Confirmed shared heuristic defect: `_Context` groups land vertices using every board edge, including sea-only edges between distinct islands. On this four-player map eight such edges incorrectly merge the mainland and all three outlying islands. Consequently every audited initial focal position recognizes zero of 41 offshore vertices as new-island opportunity; the error persists in all 10,245 focal action positions audited. This removes the intended heuristic settlement bonus and weakens route scoring for Builder and MCTS candidate ordering. Actual engine scoring is correct: a replayed offshore settlement yields 3 VP. Its heuristic score is 10.019 before corrected island labels versus 16.019 after (the missing island preference is 6 heuristic units, not 6 VP). MCTS's exact simulated successor still counts the real bonus if it reaches that settlement.

Candidate-filter consequence: among 1,446 MCTS trace positions with a legal affordable ship geometrically approaching an unsettled island, 667 have no such ship in the shared top-two route shortlist. Correct island labels restore an outward ship to that shortlist in 107 positions. These are static shortlist diagnostics, not counts of actual search invocations or proof that each outward move is best. Concrete witness: seed 96400000, focal seat 1, turn 53; actual road e072 selected, original shortlist e072/e091 roads, corrected shortlist e104 road/ship. Correcting labels raises e104 preference from 1.13 to 2.63, above the original 1.25 road preference. Root and deeper candidate pruning share this heuristic, so more iterations alone cannot recover excluded moves.

Additional code limitations: route-distance scoring ignores road/ship transitions and treats a coastal road and ship on the same edge identically; setup has no explicit maritime-access or voyage-cost term. MCTS still searches only 16 simulations to depth 3 within the current turn, with no future resource production or opponent turns. These limitations matter, but the concrete recognition bug should be fixed and verified before increasing search budgets or attributing behavior solely to the horizon.

Diagnosis milestone complete. Recommended next step: repair public island connectivity with regression fixtures, make route estimates respect road/ship transitions, and evaluate the repair at the existing search budget. Treat coastal setup valuation and longer-term voyage planning as separate measured changes. Reuse the new-island-rate diagnostic alongside win rates on fresh matched seeds; do not optimize for sailing regardless of winning.

[Full diagnostic results](docs/benchmarks/island-expansion-audit-2026-10-05.json).

## A36 — Island connectivity and route-type repairs (2026-10-05, completed)

User authorized the A35 recommended repairs. Shared `_Context` now forms visible land components using only land-hex boundary edges, preventing sea-only links from merging distinct islands. Route estimates receive the proposed ROAD/SHIP kind explicitly, derive public terrain/pirate restrictions, and search bounded type-aware continuations. Empty edges cost one route; existing same-owner/type routes cost zero. Road/ship transfers require an existing owned building. Opponent routes, buildings and knights block continuation. Per-observation route estimates are cached. Both Builder and MCTS inherit the corrected preferences; research PPO action features now supply route kind too. No actor training, tuned weights, explicit coastal-settlement setup bonus or increased UCT budget. Archived experiments remain untouched.

Validation: 15 new regressions cover engine island regions on 3–6-player New Shores/Four Islands, the saved legal coastal road/ship distinction, forbidden transfers at empty coast, opponent route/building/knight blockers, pirate blocking and Base without ships. Together with Builder, MCTS, PPO and playable-dispatch checks, 67 focused tests passed. Packaged MCTS still matches the research module byte-for-byte.

Frozen primary protocol: `work/island-repairs-20261005/protocol.json`; runner `scripts/benchmark_island_repairs.py`. 640 fresh four-player games: 20 Seafarers seeds vs old Builder rivals, 6 each C&K/combined control seeds, 8 Seafarers mixed-pool seeds; all four focal seats, old/fixed Builder and old/fixed MCTS. Both arms use the identical A32 frozen engine matching the original human room. Only the fixed focal policy receives the new shared Builder module; rivals retain old policies. MCTS stays at 16 simulations/depth 3. No result-based tuning or checkpoint selection. Every completed game replays to its exact final native hash; all 640 task keys match the manifest, zero caps.

| Original-room engine | Old wins | Fixed wins | Old games with new-island settlement | Fixed games with new-island settlement | Total new islands old→fixed |
|---|---:|---:|---:|---:|---:|
| Seafarers Builder vs Builders | 20/80 | 20/80 | 28/80 | 29/80 | 33→41 |
| Seafarers MCTS vs Builders | 27/80 | 30/80 | 31/80 | 36/80 | 39→54 |
| Seafarers Builder vs mixed | 8/32 | 10/32 | 8/32 | 11/32 | 8→14 |
| Seafarers MCTS vs mixed | 14/32 | 15/32 | 11/32 | 14/32 | 12→19 |
| C&K Builder vs Builders | 6/24 | 6/24 | 0 | 0 | 0→0 |
| C&K MCTS vs Builders | 3/24 | 4/24 | 0 | 0 | 0→0 |
| Combined Builder vs Builders | 6/24 | 7/24 | 8/24 | 9/24 | 8→13 |
| Combined MCTS vs Builders | 5/24 | 5/24 | 5/24 | 7/24 | 5→8 |

Primary MCTS Seafarers win difference +3.75 pp, paired seed bootstrap 95% [-3.75,+11.25]; mixed +3.125 pp [-6.25,+12.5]. More overseas settlements and modest positive win point estimates, with no established positive win-rate gain. Mean MCTS decision time rises from 11.84 to 13.63 ms in the primary Seafarers comparison. Six/eight-seed secondary cells remain exploratory; intervals unadjusted for multiple comparisons.

A compatibility concern was discovered before preparing the updated human room: current workspace New Shores map vertex/edge geometry and hex adjacency differ from the original live-room engine. No map changes were made in A36. A separate fixed-budget transfer diagnostic was frozen before its outcomes: `work/island-repairs-current-20261005/protocol.json`, runner `scripts/benchmark_island_repairs_current.py`. Current workspace engine identical for all four old/fixed arms, 8 fresh Seafarers seeds × 4 seats = 32 games per arm; old Builder rivals. All 128 games replayed exactly, zero caps. Current-engine fixed MCTS wins 14/32 vs old 11/32; new-island games 15/32 vs 12/32, total new islands 22 vs 14. Win difference +9.375 pp, interval [-3.125,+21.875]. Current-engine fixed Builder wins 4/32 vs old 8/32; new-island games unchanged 11/32, total new islands 14 vs 12. Its -12.5 pp interval [-21.875,-3.125] is a nominal regression signal in this small diagnostic. Do not describe both bots as proven stronger. Keep this regression visible; voyage-versus-immediate-building allocation needs further examination before adding sea-access incentives.

Usable outcome: updated local service on port 8768, room KEPL8W, four-player New Shores Seafarers, human seat 0 against three repaired MCTS bots, domestic trades disabled, first human settlement placement available. Browser opened using a private credential link; token recovery stored mode 0600 under `/tmp/`. Previous port-8767 game preserved. No human moves taken. Live server HTTP status 200 and room API configuration/start verified. No new browser rendering claims beyond prior UI validation and unchanged UI assets.

Implementation and bounded evaluation milestone complete: 67 focused tests, 768 audited benchmark games, zero caps. Island recognition and type legality are corrected; long-term voyage valuation, coastal setup strategy and reliable Builder strength remain unresolved. Recommended next bounded work: diagnose the current-engine Builder regression and assess marginal voyage costs versus city/settlement purchases before broadening strategic incentives or search budgets.

[Original-room engine results](docs/benchmarks/island-repairs-2026-10-05.json), [current-engine diagnostic](docs/benchmarks/island-repairs-current-2026-10-05.json).

## A37 — Durable human matches and decision history (2026-10-05, completed)

Purpose: recover playable matches after server/computer restarts and retain the exact positions needed to investigate questionable bot choices. Browser server and `scripts/playtest-online` now autosave by default to `work/saved-games/PORT/`; `--save-dir` overrides it and `--no-save` disables it. Library `RoomApplication` opts in explicitly. Every move stores an independently checksummed, compressed JSON checkpoint plus the acting seat's pre-move view/action. Controls, seat credentials, Python/native engine RNG, Builder/MCTS policy state and commitments, drafts and test checkpoints survive. Historical positions are inspectable with `python -m catan_engine.seafarers_saves`; bug reports include the full public event history. Private journals stay local (0700 directory, 0600 files) and are not exposed by HTTP.

Recovery preserves the room code/tokens and exact position, increments the revision, and pauses bots until the host resumes. A torn final append recovers the last complete checkpoint; complete corruption fails startup. Exclusive directory locking prevents concurrent servers from sharing a journal. Failed saves pause bots and block further unsaved actions; failed writes are truncated before retry. JEV clients are recreated, but in-flight work and remote request accounting are not preserved; missing credentials produce a visible paused error. Journals grow with match history and require compatible engine/schema code.

Verified 100 distinct targeted checks across runs: 13 new persistence checks, 48 room/server checks, 13 playable MCTS checks, 25 playable JEV checks, and the JS session regression. Four complete four-player Seafarers/combined matches (Python and Rust) restored exact engine state/all-seat views and MCTS RNG/plans mid-game, continued to a winner, retained more than 160 moves, and restored the final position. Final code also reran one complete Python Seafarers match with all 61 server/MCTS checks (62 passed). Short recovery/JEV checks passed 33; the in-process server entrypoint restart check passed separately. Updated the CLI test expectation for autosave arguments. `git diff --check` passes.

Usable outcome: persistent matches and offline position playback are ready through the documented launchers. No live server/browser session was launched in the restricted environment; socket/launcher end-to-end checks remain unverified here. The user's pre-autosave rebooted room cannot be recovered. Next action: locally launch `./scripts/playtest-online --local --port 8768`, then create a fresh human-vs-three-MCTS room with `python scripts/remake_mcts_game.py --port 8768` in another terminal. Future restarts use the same launcher/port and previous room URL/browser, followed by Resume bots.

## A38 — Sequence value model, rungs 0–2: does game history predict wins beyond a snapshot? (2026-10-08/09, completed)

**Hypothesis:** at the start of each turn of a base 3-player no-trade game, a GRU over the per-turn history predicts "this seat wins" better than models that see only the current Builder snapshot (56 features, `builder_features` v2) plus hand-built trajectory features at the same decision points.

**Goal:** a bounded, pre-registered answer before any recurrent RL work. Nothing here changes a bot; prediction quality is not decision quality (A07). Spec: [design](docs/superpowers/specs/2026-10-08-sequence-value-design.md); plan: [tasks](docs/superpowers/plans/2026-10-08-sequence-value.md).

**Implementation:** games from the experiment framework (A-framework, `experiments/specs/seqval-*.json`): Builder×3 (`bbb`, 1,200 boards × 3 dice seeds), Builder+weighted×2 (`bww`), Builder×2+weighted (`bbw`), each 3,600 games on fresh random boards, and an unseen test panel Builder+weighted+random (`bwr`, 900 games). Rules: base, 3 players, 10 VP, no domestic trade, paired turns, 5,000-step cap. [`sequence_rows.walk_replay`](src/catan_engine/sequence_rows.py) re-walks every replay (fingerprint-checked) and emits one row per seat per turn start: the seat's own Builder features plus omniscient labels (every seat's hand, held development cards, true VP, production and losses since the previous row) stored for later rungs and never used as inputs here. Splits by board (`index % 10`: 8 val, 9 test). Six models ([`scripts/sequence_value_models.py`](scripts/sequence_value_models.py), PyTorch CPU): constant, VP-only logistic, linear (56), linear + 20 trajectory features (deltas over 1 and 5 rounds of 8 features, production and losses over 5 rounds), MLP + trajectory (2×128, the non-linearity control) and a GRU over the 56-feature sequence (hidden 128 chosen on validation from {32, 64, 128}). Every model: same game-weighted loss, Adam, early stopping on validation, 3 seeds. Pre-registered rule on held-out game-weighted log loss: *detected* = 95% game bootstrap (10,000 draws) of GRU − MLP+traj below 0; *meaningful* = point estimate ≤ −0.010; *robust* = GRU also better on `bwr`. Codex (gpt-5.6) reviewed the build; five findings fixed before any data was generated. Wall time: generation 55 min, extraction about 80 min, fit 21 min, evaluation 2 min, 8 cores.

**Results** ([report](docs/benchmarks/sequence-value-2026-10-08.json), `work/sequence-value-20261008/REPORT.md`). All 15,300 games completed; 0 dropped; 0 replay mismatches; 2,106,234 training-spec rows. Builder won every game in `bww`, `bbw` and `bwr`.

| model | test log loss (3 train specs) | AUC | `bbb` only | `bbw` only | `bww` only | `bwr` panel |
|---|---:|---:|---:|---:|---:|---:|
| constant | 0.6365 | 0.500 | 0.6365 | 0.6365 | 0.6365 | 0.6365 |
| vp_only | 0.4235 | 0.855 | 0.5599 | 0.4407 | 0.2698 | 0.2737 |
| linear | 0.2878 | 0.940 | 0.4820 | 0.3292 | 0.0523 | 0.0509 |
| linear + traj | 0.2840 | 0.942 | 0.4768 | 0.3255 | 0.0498 | 0.0482 |
| mlp + traj | 0.2680 | 0.947 | 0.4610 | 0.3219 | 0.0211 | 0.0213 |
| gru | 0.2659 | 0.948 | 0.4572 | 0.3213 | 0.0191 | 0.0206 |

Paired differences, mean [95% game bootstrap]: GRU − MLP+traj **−0.0022 [−0.0042, −0.0000]** on the pooled test split and −0.0007 [−0.0015, 0.0000] on `bwr`; by generator, −0.0038 [−0.0081, +0.0004] on `bbb`, −0.0006 [−0.0051, +0.0039] on `bbw`, −0.0020 [−0.0033, −0.0009] on `bww`. MLP+traj − linear+traj −0.0160 [−0.0196, −0.0125]; linear+traj − linear −0.0038 [−0.0047, −0.0029]; GRU − linear+traj −0.0182 [−0.0224, −0.0141]. Seeds agree within 0.002 for every model. All seeds early-stopped between epochs 5 and 8.

**Verdict (mechanical):** detected = true, meaningful = false, robust = true → "history adds little; prefer trajectory features."

**Interpretation:** the GRU's edge over a snapshot MLP is real but tiny, a fifth of the pre-registered bar, and on Builder self-play alone, the only lineup with non-trivial labels, its interval includes zero. Most of what the GRU gains over the linear snapshot model is non-linearity (the MLP captures 0.016 of the 0.018), and the hand-built trajectory features recover a further 0.004 at linear cost. The generator mix was a design mistake for the question: weighted and random seats never win, so two training specs and the whole unseen panel are near-trivially separable (log loss about 0.02), which inflates the pooled numbers and makes "robust" easy. A better panel needs an opponent that beats Builder sometimes (MCTS v2, the tuned Builder). Scope limits: Builder-shaped states, no humans, no trading, base only, win label only. The omniscient labels (hands, held cards, true VP, production) are already extracted for a rung-3 auxiliary-head test without new games.

**Decision:** do not build a recurrent policy or critic on the strength of history alone. For a learned value function, use a non-linear snapshot model plus trajectory features; this is the cheapest 0.02 of log loss available. If rung 3 is pursued, the question changes from "does history predict the win" to "does history recover hidden hands and forecast income", which is where a sequence model has a mechanism to help; run it on `bbb` plus a stronger non-Builder generator, not on weighted/random lineups.
