# Opening placement learning experiment

3 October 2026

The first learning milestone is complete. A linear policy learned to choose a
high-production first settlement, and that improved game outcomes against two
fixed weighted-random bots. A simple greedy production heuristic performed
similarly. Learning directly from win/loss also improved over uniform placement,
but this small training budget benefited much more from the production start.

The main experiment completed **7,776 games**: 3,456 terminal-reward training
games and 4,320 evaluation games. Every game finished, with zero policy or engine
errors. Results, settings, and checks are preserved in
[the measured report](benchmarks/opening-placement-2026-10-03.json).

![Opening learning curves and held-out game results](benchmarks/opening-placement-2026-10-03.png)

Only the learner's **first settlement** changes. Its road, second settlement,
and every later decision use the unchanged weighted-random continuation policy.
Opponents use that same fixed policy throughout. Games are three-player base
CATAN to 10 VP, with player-to-player trading disabled and bank/port trading
available. This isolates one decision while retaining actual full-game outcomes.
From the learner's perspective, the experiment is a contextual bandit: observe
the opening, choose once, and eventually receive the rollout's reward.

The policy scores the current legal candidates, rather than treating a changing
action index as a permanent action. Features use only the public tile layout:
production by resource, variety, three resource-pair terms, and port access.
The policy and learning math use Python's standard library.

The base scenario fixes terrain and number positions across game seeds. Seeds
change harbors, opponent sampling, decks, and subsequent chance. Consequently,
the full-game test establishes performance on fresh randomness on this starter
map; it does not establish performance on arbitrary boards or against humans.

The production check used 540 opening contexts from seeds 1–180, covering all
three seats. Each of three training replicates sampled 65,536 decisions using
REINFORCE. The reward was total production pips divided by 15. A pip is one dice
outcome out of 36, so 12 pips means potential income of 12/36 cards per roll from
that settlement. The proxy ignores robber blocking and bank shortages.

Held-out proxy evaluation enumerated the policy's expected reward on 720
contexts from seeds 50001–50240. These numbers are expectations over all legal
choices, rather than an estimate from a lucky sample of actions.

| Policy | Starter map expected pips | Rearranged resources expected pips |
| --- | ---: | ---: |
| Uniform | 6.43 | 6.44 |
| REINFORCE with 11 features | 11.91 | 11.23 |
| REINFORCE with one production feature | 11.90 | 11.90 |
| Exact production maximum | 12.00 | 12.00 |

The rearrangement check shuffled the 18 producing terrain types, preserving
their counts, the desert, number tokens, and legal first-site geometry. It ran
240 synthetic public-layout checks; **no full games were played on those
layouts**. The richer model picked up resource associations specific to the
starter map. For this known production objective, the single-feature control
is the cleaner learning exercise: equal pip totals always receive equal
probability. A negative resource coefficient in the richer model does not mean
that resource is intrinsically harmful.

Terminal training used one opening decision per trajectory and an undiscounted
return of +1 for a win or −1 for a loss. Each of three production-start models
and three zero-start models trained for 576 games, with frozen weights within
48-game batches. The baseline came from previous batches only. An unfinished
training game would abort the run rather than become a fabricated loss.

Each evaluation policy played 720 games: the same 240 fresh seeds, with the
learner in each of the three seats. Frozen training replicates were assigned
equally across seeds. Confidence intervals resample whole seed clusters, keeping
the three seats together.

| First-settlement policy | Wins / games | Win rate | 95% cluster interval |
| --- | ---: | ---: | ---: |
| Uniform | 247 / 720 | 34.31% | 30.83–37.92% |
| Greedy production | 474 / 720 | 65.83% | 62.22–69.44% |
| Greedy production plus variety | 474 / 720 | 65.83% | 62.22–69.44% |
| Production-trained REINFORCE | 477 / 720 | 66.25% | 62.64–69.72% |
| Win/loss REINFORCE from production | 475 / 720 | 65.97% | 62.36–69.44% |
| Win/loss REINFORCE from zero | 301 / 720 | 41.81% | 38.47–45.14% |

Production training improved over uniform by **31.94 percentage points**, with
a paired cluster interval of 27.50–36.11 points. Direct terminal training improved
by **7.50 points**, with an interval of 3.61–11.39 points. Fine-tuning the
production start changed the win rate by −0.28 points, with an interval of
−1.11–0.42 points. It supplied no demonstrated improvement in this experiment.

Both greedy baselines chose exactly the same first site in all 720 games. The
starter map's best production sites already supplied enough variety to keep
that additional heuristic from changing their ranking. Their identical results
are one baseline repeated, rather than independent confirmation. The learned
policy's lead over greedy production was 0.42 percentage points, with a paired
cluster interval of −3.06–4.17 points. This supplies no demonstrated advantage
over the simple heuristic.

These are exploratory comparisons. The intervals describe test-seed variation
conditional on these trained models, do not fully capture training uncertainty,
and have no correction for multiple comparisons. The evidence supports a
working learning loop and a useful opening against these bots.

The core update is `theta += alpha * (return - baseline) * grad_log_probability`.
For a linear softmax policy, the score gradient is the chosen feature vector
minus the policy's mean feature vector. We checked this against finite
differences: maximum error was **5.13e-12**. An exact enumeration also verified
that changing an action-independent baseline leaves the expected gradient
unchanged. Over 30,000 sampled estimates, subtracting the contextual baseline
reduced total gradient variance from 0.27856 to 0.03560, about **87.2%**. That
reduction is measured at one diagnostic opening and parameter setting.

A small worked example makes the update tangible. Consider two legal sites:
A produces 10 pips and B produces 3. Use scalar features `x(A)=10/15`,
`x(B)=3/15`, scores `weight * x`, and softmax probabilities. Start at weight
zero, so both probabilities are 0.5. The production rewards are also 10/15
and 3/15, and their expected baseline is 13/30. If A is sampled, its advantage
and log-probability gradient are both 7/30. With learning rate 1, the weight
becomes approximately 0.0544, and P(A) rises to 0.5064. Sampling B gives two
negative factors and the same positive update. A positive win advantage for
B instead lowers the weight and makes B more likely. The actual experiment
uses the same principle over the complete legal candidate list.

Run `python examples/reinforce_opening.py` for these three cases and a short
sampled training loop. This standalone example needs no engine or libraries;
its production reward is a teaching objective, not simulated Catan wins.

![Probabilities for one saved opening](benchmarks/opening-probabilities-2026-10-03.png)

Interactive learning checkpoints are deferred at the user's request; use the
standalone sample for the next explanation. The parallel `rl-jev-lookahead`
branch already evaluates learned choices for both settlements. At commit
`f4fb060`, its small named-feature neural network predicts wins from matched
simulation outcomes, using supervised learning rather than policy gradients.
The saved arena records confirm 71/120 three-player wins and 60/160 four-player
wins, versus pip-greedy's 40/120 and 40/160. Each player-count panel contains
40 independent boards, with repeated seat comparisons. The graph addition
does not establish a further improvement. These results use randomized layouts
and Builder continuation, so they are not directly comparable to our earlier
first-placement experiment with weighted-random continuation.

This follow-up inspection reran all 16 counterfactual/graph tests successfully
and checked the 1,680 saved arena records; it did not rerun the full experiment.
The branch's eight-candidate single-choice evaluation did not establish a gain
over pip-greedy, whereas its arena lets the model choose both settlements from
all legal sites. The next recommended milestone is to freeze that named model
and evaluate it on fresh layouts with a different competent post-setup policy.
This checks continuation dependence before adding network complexity. Detailed
protocol and results remain in that branch's `docs/PHI_RESULTS.md`.

Verification includes 865 passing tests in the isolated source snapshot and
15 passing opening tests in the current workspace, after the final seed-range
guards. Twelve saved full-game replays reproduced their fingerprints. Three
representative games matched exactly with one versus two workers, excluding
timing. The saved checkpoint also completed nine games through the existing
headless CLI. The independent Claude review found no actionable defects in the
learning math, visibility, legality, scope, or evaluation design.

The experiment deliberately leaves full-game learning, other maps, stronger
opponents, and human playing strength untested. No paid policy calls or package
installations were needed.

Use the preserved checkpoint through the existing headless interface:

```bash
CATAN_OPENING_MODEL=docs/benchmarks/opening-production-model-2026-10-03.json \
PYTHONPATH=src python -m catan_engine.headless run --scenario base \
  --policies catan_engine.opening:trained,weighted,weighted \
  --rotate --seed-range 60001:60011 --no-domestic-trade --backend rust \
  --max-steps 12000 --workers 2 --output work/my-opening-games
```

Reproduce the main experiment, then its scalar control and figures. Output
directories must be new. Rust is optional; build it first with
`python scripts/build_native.py`, or use `--backend python` for a slower run.
Only the plotting script requires matplotlib; it was already installed here.

```bash
python scripts/experiment_opening.py --output work/my-opening-experiment
python scripts/check_opening_scalar.py --run work/my-opening-experiment \
  --output work/my-opening-scalar
python scripts/plot_opening.py work/my-opening-experiment
python -m pytest tests/test_opening.py tests/test_opening_experiment.py
```

Local raw data, curves, checkpoints, and replay evidence are under
`work/opening-20261003/main-complete/`. The scalar control is under
`work/opening-20261003/scalar-control/`. The run manifest's exact source versions
are archived in `main-complete/source-code/`; subsequent CLI guards reject
overlapping seed ranges and unbalanced replicate allocations without changing
the documented default experiment.
