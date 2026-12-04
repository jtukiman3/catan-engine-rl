"""Setup x play factorial: route setup decisions to one policy and every later decision to another.

``SetupComposite(setup_policy, play_policy)`` sends every decision made before
the first normal turn (``is_setup_decision``) to ``setup_policy`` and every
other decision to ``play_policy``. Crossing named setup sources S with named
post-setup play sources P per mode gives the cells of the factorial; each cell
is an experiment factory ``catan_engine.setup_play_factorial:<mode>_<S>__<P>``
(for example ``base_learned__mcts``).

Cells:

- Base (``base_*``): S in {``generic`` = the ExpansionBuilder setup scorer
  SearchPolicy (MCTS) falls back to, ``tuned`` = port_route_tuned's own setup,
  ``learned`` = LearnedSetup 'base-builder' weights (setup routes by
  port_route_tuned, as ``learned_base_builder``)}; P in {``tuned`` =
  port_route_tuned, ``mcts`` = SearchPolicy}.
- New Shores / Seafarers-only (``ns_*``): S in {``generic`` = the room
  Builder's setup without the learned setup, ``learned`` = LearnedSetup
  'seafarers-builder-random' weights over the room Builder (setup routes by the
  room Builder)}; P in {``room`` = the Seafarers room Builder (marginal routes,
  fog exploration, printed island regions), ``lookahead`` = the room look-ahead
  (``seafarers_search_capped_islands``: 2 s wall-clock cap per searched
  decision), ``mcts`` = SearchPolicy}.
- Fast New Shores (``nsfast_*``): the ``ns`` setup sources crossed with P in
  {``greedy`` = the Seafarers Builder with greedy routes and no fog options,
  ``room`` = the room Builder, ``mcts`` = SearchPolicy}; no wall-clock-capped
  look-ahead, so its games are deterministic given the seeds.
- Base + Cities & Knights (``ck_*``): S in {``generic`` = the C&K checkpoint
  Builder's own setup, without LearnedSetup (identical to the default-weight
  ExpansionBuilder setup SearchPolicy plays; tested), ``learned`` = LearnedSetup
  'ck-builder' weights (setup routes by the checkpoint Builder)}; P in
  {``room`` = the checkpoint Builder with the room's Aqueduct need-pick, no
  setup wrapper (the play of the frozen ``ck_room_builder``), ``full`` = the
  play of ``ck_room_builder_full`` (the full C&K stack), ``mcts`` =
  SearchPolicy}. Every C&K cell is an existing bot: ``generic__room`` /
  ``generic__full`` = the room / full-stack Builder unwrapped,
  ``learned__room`` = ``ck_room_builder``, ``learned__full`` =
  ``ck_room_builder_full``, ``generic__mcts`` = SearchPolicy,
  ``learned__mcts`` = ``ck_room_mcts``.

Native cells. A cell whose setup and play are one existing bot is that bot,
one instance handling every decision (``tuned__tuned`` = port_route_tuned,
``generic__mcts`` = SearchPolicy, ``learned__tuned`` = learned_base_builder;
New Shores ``generic__room`` / ``learned__room`` = the room Builder without /
with its learned setup). Every other cell holds two instances built with the
same seat seed. Setup decisions of a cell depend only on S (a setup instance's
choices are a function of its seed and the observations it sees, whether or
not the same instance plays on); the play instance of a crossed cell starts its
random tie-break stream fresh after setup instead of continuing it, which
changes no expected behaviour.

The analysis lives in ``setup_play_factorial_analysis`` (kept out of this
module so that editing it never changes the cells' ``policy_hash``):
``python -m catan_engine.setup_play_factorial analyze RUN_DIR... --output DIR``.
"""
from __future__ import annotations

import sys
from typing import Any, Callable

SETUP_PHASES = ("setup_settlement", "setup_route")


def is_setup_decision(observation: dict[str, Any]) -> bool:
    """True for every decision made before the first normal turn starts.

    That is the setup settlement/route phases, plus any other decision taken
    while no die has been rolled yet and the game is not waiting for the first
    roll (for example a gold pick after a setup ship discovers a fog gold
    field: the engine's ``choose_gold`` with turn 0). The first player's first
    ``roll`` decision is the first normal turn and goes to the play policy.
    """
    view = observation["view"]
    phase = view["phase"]
    if phase in SETUP_PHASES:
        return True
    if phase == "roll":
        return False
    rolled = view.get("last_roll") is not None or (view.get("roll_stats") or {}).get("total", 0) > 0
    return view.get("turn", 0) == 0 and not rolled


class SetupComposite:
    """Setup decisions to ``setup_policy``, everything else to ``play_policy``.

    Hooks the harness calls on a policy are forwarded: ``bind_env`` goes to
    both (once when they are one object); ``game_report`` returns the play
    policy's report, or ``{"setup": ..., "play": ...}`` when both report;
    ``cost`` and any other attribute come from the play policy (the setup
    policy's are reachable as ``setup_policy``). Passing one object as both
    makes the composite play exactly as that object. ``mode`` (an
    ``initial_placement.game_mode`` name) refuses games of another mode.
    """

    def __init__(self, setup_policy: Any, play_policy: Any, *, mode: str | None = None):
        self.setup_policy, self.play_policy, self.mode = setup_policy, play_policy, mode
        self.decisions = {"setup": 0, "play": 0}

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        if self.mode is not None:
            from .initial_placement import game_mode
            actual = game_mode(observation["view"])
            if actual != self.mode:
                raise ValueError(f"policy built for {self.mode!r} games is playing a {actual!r} game")
        if is_setup_decision(observation):
            self.decisions["setup"] += 1
            return self.setup_policy.choose_action(observation)
        self.decisions["play"] += 1
        return self.play_policy.choose_action(observation)

    def _members(self) -> list[Any]:
        return [self.setup_policy] if self.setup_policy is self.play_policy else [self.setup_policy, self.play_policy]

    def __getattr__(self, name: str) -> Any:
        if name in ("setup_policy", "play_policy", "mode", "decisions"):
            raise AttributeError(name)
        if name == "bind_env":
            binders = [b for b in (getattr(p, "bind_env", None) for p in self._members()) if b is not None]
            if not binders:
                raise AttributeError(name)
            def bind_env(env: Any) -> None:
                for bind in binders:
                    bind(env)
            return bind_env
        if name == "game_report":
            members = self._members()
            reports = [getattr(p, "game_report", None) for p in members]
            if all(r is None for r in reports):
                raise AttributeError(name)
            if len(members) == 1 or reports[0] is None:
                return reports[-1]
            setup_report, play_report = reports
            return lambda: {"setup": setup_report(), "play": None if play_report is None else play_report()}
        return getattr(self.play_policy, name)


# ----- named sources -----

def _port_route_tuned(seed: int):
    from .builder_params import port_route_tuned
    return port_route_tuned(seed)


def _generic_builder(seed: int):
    """The ExpansionBuilder with default weights: exactly the setup SearchPolicy(seed) plays (it defers every
    non-action-phase decision to ``ExpansionBuilder.choose_action`` with these weights and this seed)."""
    from .expansion_builder import ExpansionBuilder
    return ExpansionBuilder(seed)


def _learned_base(seed: int):
    from .initial_placement_learned import learned_base_builder
    return learned_base_builder(seed)


def _search(seed: int):
    from .expansion_mcts import SearchPolicy
    return SearchPolicy(seed)


def _ns_room(seed: int):
    """The Seafarers-only room Builder without the learned setup (New Shores options)."""
    from .builder_models import playable_builder
    return playable_builder("new-shores", ["seafarers"], seed, learned_setup=False)


def _ns_room_learned(seed: int):
    """The Seafarers-only room Builder as rooms play it: LearnedSetup 'seafarers-builder-random' over _ns_room."""
    from .initial_placement_learned import LearnedSetup
    return LearnedSetup(_ns_room(seed), seed, "seafarers-builder-random", mode="seafarers")


def _ns_greedy(seed: int):
    """The Seafarers Builder (builder-seafarers.json) with the default greedy route scoring and no fog/explore
    options: the room Builder before the marginal-routes change (docs/benchmarks/seafarers-routes-2026-10-17.md)."""
    from pathlib import Path
    from .expansion_builder import ExpansionBuilder
    return ExpansionBuilder.load(Path(__file__).with_name("models") / "builder-seafarers.json", seed)


def _lookahead(seed: int):
    from .seafarers_search import seafarers_search_capped_islands
    return seafarers_search_capped_islands(seed)


def _ck_room_learned(seed: int):
    """The frozen Base + C&K room Builder: LearnedSetup 'ck-builder' over the Aqueduct need-pick checkpoint."""
    from .builder_models import ck_room_builder
    return ck_room_builder(seed)


def _ck_room(seed: int):
    """``_ck_room_learned`` without its setup wrapper: the checkpoint Builder with the Aqueduct need-pick."""
    return _ck_room_learned(seed).policy


def _ck_full_learned(seed: int):
    from .builder_models import ck_room_builder_full
    return ck_room_builder_full(seed)


def _ck_full(seed: int):
    """``ck_room_builder_full`` without its setup wrapper: the full C&K stack's play (own checkpoint setup)."""
    return _ck_full_learned(seed).policy


def _ck_mcts_learned(seed: int):
    from .builder_models import ck_room_mcts
    return ck_room_mcts(seed)


Factory = Callable[[int], Any]
# mode -> (game_mode name, setup sources, play sources, native cells (S, P) -> one-instance bot)
DESIGNS: dict[str, dict[str, Any]] = {
    "base": {
        "game_mode": "base",
        "setup": {"generic": _generic_builder, "tuned": _port_route_tuned, "learned": _learned_base},
        "play": {"tuned": _port_route_tuned, "mcts": _search},
        "native": {("tuned", "tuned"): _port_route_tuned, ("generic", "mcts"): _search,
                   ("learned", "tuned"): _learned_base},
    },
    "ns": {
        "game_mode": "seafarers",
        "setup": {"generic": _ns_room, "learned": _ns_room_learned},
        "play": {"room": _ns_room, "lookahead": _lookahead, "mcts": _search},
        "native": {("generic", "room"): _ns_room, ("learned", "room"): _ns_room_learned},
    },
    # The fast New Shores design (no 2 s look-ahead): P in {greedy, room, mcts}. A separate mode so the
    # pre-registered ``ns_*`` cell names and factories stay unchanged.
    "nsfast": {
        "game_mode": "seafarers",
        "setup": {"generic": _ns_room, "learned": _ns_room_learned},
        "play": {"greedy": _ns_greedy, "room": _ns_room, "mcts": _search},
        "native": {("generic", "room"): _ns_room, ("learned", "room"): _ns_room_learned},
    },
    "ck": {
        "game_mode": "ck",
        "setup": {"generic": _ck_room, "learned": _ck_room_learned},
        "play": {"room": _ck_room, "full": _ck_full, "mcts": _search},
        "native": {("generic", "room"): _ck_room, ("generic", "full"): _ck_full, ("generic", "mcts"): _search,
                   ("learned", "room"): _ck_room_learned, ("learned", "full"): _ck_full_learned,
                   ("learned", "mcts"): _ck_mcts_learned},
    },
}


def cell_name(mode: str, setup: str, play: str) -> str:
    return f"{mode}_{setup}__{play}"


def parse_cell(name: str) -> tuple[str, str, str]:
    """``[module:]<mode>_<S>__<P>`` -> (mode, S, P); raises ValueError for anything else."""
    factory = name.rpartition(":")[2]
    head, sep, play = factory.partition("__")
    mode, _, setup = head.partition("_")
    design = DESIGNS.get(mode)
    if not sep or design is None or setup not in design["setup"] or play not in design["play"]:
        raise ValueError(f"{name!r} is not a setup_play_factorial cell")
    return mode, setup, play


def build_cell(mode: str, setup: str, play: str, seed: int) -> Any:
    design = DESIGNS[mode]
    native = design["native"].get((setup, play))
    if native is not None:
        bot = native(seed)
        return SetupComposite(bot, bot, mode=design["game_mode"])
    return SetupComposite(design["setup"][setup](seed), design["play"][play](seed), mode=design["game_mode"])


def cells(mode: str) -> list[str]:
    """Every cell of a mode, S-major in the DESIGNS order (the order specs use as their lineup pool)."""
    design = DESIGNS[mode]
    return [cell_name(mode, s, p) for s in design["setup"] for p in design["play"]]


def _make_factory(mode: str, setup: str, play: str) -> Factory:
    def factory(seed: int) -> SetupComposite:
        return build_cell(mode, setup, play, seed)
    factory.__name__ = factory.__qualname__ = cell_name(mode, setup, play)
    factory.__doc__ = f"Setup x play cell: {mode} setup {setup!r}, play {play!r}."
    return factory


FACTORIES: dict[str, Factory] = {}
for _mode, _design in DESIGNS.items():
    for _s in _design["setup"]:
        for _p in _design["play"]:
            FACTORIES[cell_name(_mode, _s, _p)] = _make_factory(_mode, _s, _p)
globals().update(FACTORIES)


def main(argv: list[str] | None = None) -> int:
    from .setup_play_factorial_analysis import main as analysis_main
    return analysis_main(argv)


if __name__ == "__main__":
    sys.exit(main())
