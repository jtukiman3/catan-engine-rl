# How automated rule verification works

The verification runner checks named situations against independently specified
expectations. A passing report describes those situations; it does not certify a
complete Cities & Knights + Seafarers implementation.

## Reference rules

We use the English [Cities & Knights 2020 rulebook](https://www.catan.com/sites/default/files/2021-06/catan_c_k_2020_rule_book_200708.pdf),
the English [Seafarers 2021 rulebook](https://www.catan.com/sites/default/files/2021-06/catan-seafarers_2021_rule_book_201201.pdf),
and the official [Cities & Knights FAQ](https://www.catan.com/faq/cities-knights)
and [Seafarers FAQ](https://www.catan.com/faq/seafarers). Page references mean the
printed page numbers. Optional variants and special scenario rules are not
implicitly enabled. Edition differences or ambiguous rulings need explicit review.

## From a rule to a check

1. Identify a rule and its exceptions in the references.
2. Construct a small, explicit board position and action sequence.
3. Write expected quantities, piece locations, or rejected actions independently
   of the engine's result and its list of legal actions.
4. Execute the real engine and compare the observed values with those expectations.
5. Expose the source, expectation, observation, and board snapshots in the report.

For example, the Cities & Knights city-production table on page 20 assigns a
producing forest city one lumber and one paper. The test specifies those amounts
in advance. A companion blocked-production position exercises the robber
exception. A separate interaction checks that a city pillaged during the roll
produces as a settlement (Cities & Knights FAQ, barbarian defeat).

The Seafarers gold-field rule on page 6 grants a city two choices from the five
resources. A script chooses known resources and checks the resulting hand.
The software's particular queue representation is an implementation check,
not itself an official rule about how players must announce simultaneous choices.

## Checking the checks

Regression tests should also inject deliberately incorrect engine behavior and
confirm that the report fails: extra production, missing rewards, or an action
that erroneously succeeds. These temporary substitutions run only in tests.
They do not modify the engine used by the sandbox.

Input validation, repeatability, and preservation of a manual session are software
checks. They should not be presented as proof of a board-game rule. In particular,
rejecting a seven documents a current unsupported feature; seven is a valid roll
in the actual game.

## What other games can contribute

A position observed in Catan Universe or Colonist can suggest a new fixture:
record the board, relevant hands, turn timing, action, and observed result, then
compare with the official rule. Disagreements require investigation rather than
automatically adopting either app's behavior. No account access or integration
with either game's engine is required for these local checks.

Scripted playback makes known situations easy to inspect. Random bots would add
stress testing, but cannot decide the correct rule by themselves. Full-match
verification additionally requires the currently missing setup, seven handling,
trade, progress cards, improvements, scoring, and victory mechanics.
