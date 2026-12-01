"""Per-seat luck accounting: zero-mean control variates for every chance event.

Each random event in a game (dice, event die, stolen card, development or
progress card draw, fog reveal) adds, per seat, ``f(S, outcome) - E[f(S, .)]``
where ``S`` is the full state just before the event and the expectation is over
the event's true distribution given ``S``. Summed over a game this is a
martingale: its expectation is exactly zero whatever the policies do (they may
choose where to build, whom to rob and when to buy; those choices are part of
``S``). So subtracting ``beta * luck`` from an outcome never biases a
comparison, as long as ``beta`` is fitted on other games (cross-fitting). This
is the AIVAT / control-variate idea. "Income versus board average" is *not*
such a term (it depends on where a policy built) and is not used.

``f`` need not reproduce the engine exactly (bank shortages, aqueduct timing,
a barbarian attack before production): the term stays zero-mean because the
same ``f`` is used for the realised outcome and the expectation. Accuracy only
affects how much variance the term removes.

Terms (per seat; units in brackets):

- ``prod`` [cards]: cards the roll's total produces for the seat (cities 2,
  gold counts, C&K commodities, aqueduct +1), robber hex excluded.
- ``block`` [cards]: minus the cards the robber hex withholds from the seat.
- ``seven_discard`` [cards]: minus half the hand on a 7 when over the limit.
- ``seven_rob`` [cards]: +1 to the roller on a 7 when the robber is live and
  someone has cards, -1 shared among the other seats holding cards.
- ``steal`` [value]: value of the stolen card minus the mean value of the
  victim's hand (thief +, victim -), fixed material values ``STEAL_VALUE``.
- ``dev_vp`` [VP] / ``dev_knight`` [cards]: drew a Victory Point / Knight
  minus the share left in the deck.
- ``progress_draw`` [cards]: C&K progress cards from the event die minus
  their chance; ``progress_vp`` [VP]: drew Constitution/Printer minus the share
  in the still-shuffled part of the deck.
- ``fog_cards`` [cards] / ``fog_pips`` [pips]: a fog reveal's immediate card
  and number pips minus the expectation over the unrevealed bag.
- ``barbarian`` [VP]: when the next ship advance would trigger an attack,
  (ship rolled - 1/2) x the attack's VP effect on the seat from the current
  knights (defender +1, tied defenders +0.5, city loss -1).

Card-unit terms are summed per round into ``rounds`` (``cards``) and VP-unit
terms into ``rounds_vp`` so a game's luck can be split by round.
"""
from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .model import BuildingKind, Commodity, EventDie, Resource, Terrain
from .seafarers import TERRAIN_COMMODITY, TERRAIN_RESOURCE, PROGRESS_DECKS

TERMS = ("prod", "block", "seven_discard", "seven_rob", "steal", "dev_vp", "dev_knight",
         "progress_draw", "progress_vp", "fog_cards", "fog_pips", "barbarian")
CARD_TERMS = ("prod", "block", "seven_discard", "seven_rob", "steal", "dev_knight", "progress_draw", "fog_cards")
VP_TERMS = ("dev_vp", "progress_vp", "barbarian")
UNITS = {"prod": "cards", "block": "cards", "seven_discard": "cards", "seven_rob": "cards", "steal": "value",
         "dev_vp": "VP", "dev_knight": "cards", "progress_draw": "cards", "progress_vp": "VP",
         "fog_cards": "cards", "fog_pips": "pips", "barbarian": "VP"}
STEAL_VALUE = {Resource.BRICK: 1.0, Resource.LUMBER: 1.0, Resource.WOOL: 0.85, Resource.GRAIN: 1.1,
               Resource.ORE: 1.15, Commodity.CLOTH: 1.2, Commodity.PAPER: 1.2, Commodity.COIN: 1.2}
PROGRESS_VP_CARDS = frozenset({"CONSTITUTION", "PRINTER"})
TOTAL_P = {t: (6 - abs(7 - t)) / 36 for t in range(2, 13)}
EVENTS = {EventDie.BARBARIAN: 0.5, EventDie.SCIENCE: 1 / 6, EventDie.TRADE: 1 / 6, EventDie.POLITICS: 1 / 6}
HOOKS = ("_act_roll", "_resolve_roll", "_act_steal", "_steal_random_material", "_act_buy_development",
         "_draw_progress", "_discover_from_ship")
LUCK_SCHEMA = 1


def pips(number: int | None) -> int:
    return 0 if number is None or number == 7 else 6 - abs(7 - number)


def _cards(player: Any) -> list[Any]:
    return ([r for r in Resource for _ in range(player.resources[r])]
            + [c for c in Commodity for _ in range(player.commodities[c])])


class LuckTracker:
    """Installs instance-level wrappers on one private game and accumulates luck terms.

    Every wrapper reads the state *before* calling the engine, so each term is
    ``f(pre-state, outcome) - E[f(pre-state, .)]``. Create it on a fresh game (before any decision):
    it takes the progress decks' original sizes from the game it is given.
    """

    def __init__(self, game: Any):
        self.game = game
        self.n = n = len(game.players)
        self.terms = {term: [0.0] * n for term in TERMS}
        self.rounds: list[list[float]] = []      # card-unit luck per round, per seat
        self.rounds_vp: list[list[float]] = []   # VP-unit luck per round, per seat
        self.rolls = 0
        self.random_rolls = 0
        self.events = Counter()
        self._random_roll = False
        self.progress_initial = {track: len(cards) for track, cards in game.progress_decks.items()}
        self.progress_drawn = Counter()
        self.vertex_hexes: dict[str, list[str]] = {}
        for hex_ in game.board.hexes.values():
            for vertex in hex_.vertices:
                self.vertex_hexes.setdefault(vertex, []).append(hex_.id)

    # -- bookkeeping --

    def _add(self, term: str, seat: int, value: float) -> None:
        if not value:
            return
        self.terms[term][seat] += value
        index = max(self.rolls - 1, 0) // self.n  # the round of the latest roll (0 before the first)
        target = self.rounds if term in CARD_TERMS else self.rounds_vp if term in VP_TERMS else None
        if target is None:
            return
        for book in (self.rounds, self.rounds_vp):
            while len(book) <= index:
                book.append([0.0] * self.n)
        target[index][seat] += value

    def install(self) -> None:
        for name in HOOKS:
            if name in vars(self.game):
                raise RuntimeError(f"{name} is already overridden on the instance")
            original, handler = getattr(self.game, name), getattr(self, "_hook" + name)

            def wrapper(*args, _original=original, _handler=handler, **kwargs):
                return _handler(_original, *args, **kwargs)
            vars(self.game)[name] = wrapper

    def remove(self) -> None:
        for name in HOOKS:
            vars(self.game).pop(name, None)

    # -- production model f(S, total) --

    def _tables(self) -> tuple[list[dict[int, float]], list[dict[int, float]]]:
        """Per seat: cards produced and cards withheld by the robber, by dice total (2..12, 7 = 0)."""
        g, n = self.game, self.n
        prod = [Counter() for _ in range(n)]
        block = [Counter() for _ in range(n)]
        for hex_ in g.board.hexes.values():
            number = hex_.number
            if not number or number == 7 or hex_.terrain in (Terrain.SEA, Terrain.DESERT):
                continue
            if hex_.terrain is not Terrain.GOLD and hex_.terrain not in TERRAIN_RESOURCE:
                continue
            target = block if hex_.id == g.board.robber_hex else prod
            for vertex in hex_.vertices:
                building = g.board.buildings.get(vertex)
                if building is None:
                    continue
                amount = 2 if building.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS) else 1
                target[building.owner][number] += amount
        if g.cities_knights:  # aqueduct: a science-3 seat that produces nothing takes one card
            for seat, player in enumerate(g.players):
                if player.improvements.get("SCIENCE", 0) >= 3:
                    for total in range(2, 13):
                        if total != 7 and not prod[seat][total]:
                            prod[seat][total] += 1
        return prod, block

    @staticmethod
    def _mean(table: dict[int, float]) -> float:
        return sum(TOTAL_P[t] * v for t, v in table.items())

    def _robber_live(self) -> bool:
        g = self.game
        return not g.cities_knights or g.barbarians_have_attacked

    def _barbarian_payoff(self) -> list[float]:
        """VP effect of an attack resolved now (mirrors ``_resolve_barbarian_attack``)."""
        g, n = self.game, self.n
        strength = sum(k.level for k in g.board.knights.values() if k.active)
        cities = sum(b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS) for b in g.board.buildings.values())
        contributions = [sum(k.level for k in g.board.knights.values() if k.owner == p and k.active)
                         for p in range(n)]
        payoff = [0.0] * n
        if strength >= cities:
            best = max(contributions, default=0)
            leaders = [p for p, value in enumerate(contributions) if value == best and value > 0]
            for p in leaders:
                payoff[p] = 1.0 if len(leaders) == 1 else 0.5
            return payoff
        vulnerable = [p for p in range(n) if any(b.owner == p and b.kind is BuildingKind.CITY
                                                 for b in g.board.buildings.values())]
        if vulnerable:
            weakest = min(contributions[p] for p in vulnerable)
            for p in vulnerable:
                if contributions[p] == weakest:
                    payoff[p] = -1.0
        return payoff

    # -- hooks --

    def _hook_act_roll(self, original, pid, a):
        self._random_roll = True
        try:
            return original(pid, a)
        finally:
            self._random_roll = False

    def _hook_resolve_roll(self, original, pid, dice, event=None):
        g, n = self.game, self.n
        random_dice = self._random_roll
        self._random_roll = False
        self.rolls += 1
        self.random_rolls += random_dice
        total, red = sum(dice), dice[0]
        if random_dice:
            prod, block = self._tables()
            seven = (1.0 if total == 7 else 0.0) - 1 / 6
            for seat in range(n):
                self._add("prod", seat, prod[seat].get(total, 0) - self._mean(prod[seat]))
                self._add("block", seat, -(block[seat].get(total, 0) - self._mean(block[seat])))
                hand = g.players[seat].hand_count
                limit = 7 + (2 * g._wall_count(seat) if g.cities_knights else 0)
                if hand > limit:
                    self._add("seven_discard", seat, -(hand // 2) * seven)
            if self._robber_live():
                holders = [s for s in range(n) if s != pid and g.players[s].hand_count]
                if holders:
                    self._add("seven_rob", pid, seven)
                    for s in holders:
                        self._add("seven_rob", s, -seven / len(holders))
        levels: dict[str, list[int]] = {}
        payoff = None
        if g.cities_knights:
            for track in PROGRESS_DECKS:
                if g.progress_decks[track]:
                    levels[track] = [player.improvements.get(track, 0) for player in g.players]
            if g.barbarian_distance == 1:
                payoff = self._barbarian_payoff()
        result = original(pid, dice, event)
        if g.cities_knights:
            outcome = g.last_event  # the event die is random even when Alchemist chose the dice
            self.events[outcome] += 1
            for track, by_seat in levels.items():
                for seat, level in enumerate(by_seat):
                    if level < 1:
                        continue
                    if random_dice:  # P(event = track) x P(red die <= level + 1)
                        expected = EVENTS[EventDie[track]] * min(level + 1, 6) / 6
                        actual = float(outcome == track and red <= level + 1)
                    else:  # chosen dice: only the event die is random
                        drawn = float(red <= level + 1)
                        expected = EVENTS[EventDie[track]] * drawn
                        actual = float(outcome == track) * drawn
                    self._add("progress_draw", seat, actual - expected)
            if payoff is not None:
                ship = (1.0 if outcome == "BARBARIAN" else 0.0) - EVENTS[EventDie.BARBARIAN]
                for seat in range(n):
                    self._add("barbarian", seat, ship * payoff[seat])
        return result

    def _steal_term(self, original, thief, victim, call):
        g = self.game
        cards = _cards(g.players[victim])
        before = [dict(g.players[victim].resources), dict(g.players[victim].commodities)]
        result = call()
        if cards:
            mean = sum(STEAL_VALUE[c] for c in cards) / len(cards)
            after = g.players[victim]
            taken = [m for m in Resource if after.resources[m] < before[0][m]] + \
                    [m for m in Commodity if after.commodities[m] < before[1][m]]
            if len(taken) == 1:
                value = STEAL_VALUE[taken[0]] - mean
                self._add("steal", thief, value)
                self._add("steal", victim, -value)
        return result

    def _hook_act_steal(self, original, pid, a):
        victim = a.get("victim")
        if type(victim) is not int or not 0 <= victim < self.n:
            return original(pid, a)
        return self._steal_term(original, pid, victim, lambda: original(pid, a))

    def _hook_steal_random_material(self, original, thief, victim):
        return self._steal_term(original, thief, victim, lambda: original(thief, victim))

    def _hook_act_buy_development(self, original, pid, a):
        deck = list(self.game.development_deck)
        result = original(pid, a)
        if deck and len(self.game.development_deck) == len(deck) - 1:
            card = deck[-1]  # the engine pops from the end; every remaining card is equally likely
            self._add("dev_vp", pid, float(card == "VICTORY_POINT") - deck.count("VICTORY_POINT") / len(deck))
            self._add("dev_knight", pid, float(card == "KNIGHT") - deck.count("KNIGHT") / len(deck))
        return result

    def _hook_draw_progress(self, original, pid, track):
        deck = self.game.progress_decks[track]
        # Drawn from the front; returned cards go to the back. Only the still-shuffled original block is random.
        shuffled = max(0, self.progress_initial[track] - self.progress_drawn[track])
        block = deck[:shuffled]
        if deck:
            self.progress_drawn[track] += 1
            if block:
                share = sum(card in PROGRESS_VP_CARDS for card in block) / len(block)
                self._add("progress_vp", pid, float(deck[0] in PROGRESS_VP_CARDS) - share)
        return original(pid, track)

    def _hook_discover_from_ship(self, original, pid, edge_id):
        g = self.game
        edge = g.board.edges[edge_id]
        reached = {edge.a, edge.b}
        candidates = [h for h in sorted(g.fog_truth) if h not in g.discovered_fog
                      and reached.intersection(g.board.hexes[h].vertices)]
        hidden = [h for h in g.fog_truth if h not in g.discovered_fog]
        terrains = Counter(g.fog_truth[h][0] for h in hidden)
        numbers = Counter(g.fog_truth[h][1] for h in hidden if g.fog_truth[h][1] is not None)
        bank = dict(g.bank)
        for hex_id in candidates:
            terrain, number = g.fog_truth[hex_id]
            size = sum(terrains.values())
            card = lambda t: 1.0 if (t is Terrain.GOLD or (t in TERRAIN_RESOURCE and bank[TERRAIN_RESOURCE[t]] > 0)) else 0.0
            expected_card = sum(k * card(t) for t, k in terrains.items()) / size
            numbered = sum(k for t, k in terrains.items() if t not in (Terrain.SEA, Terrain.DESERT)) / size
            count = sum(numbers.values())
            mean_pips = sum(k * pips(v) for v, k in numbers.items()) / count if count else 0.0
            self._add("fog_cards", pid, card(terrain) - expected_card)
            self._add("fog_pips", pid, (pips(number) if number is not None else 0) - numbered * mean_pips)
            if terrain in TERRAIN_RESOURCE and bank[TERRAIN_RESOURCE[terrain]] > 0:
                bank[TERRAIN_RESOURCE[terrain]] -= 1
            terrains[terrain] -= 1
            if number is not None:
                numbers[number] -= 1
        return original(pid, edge_id)

    def summary(self) -> dict[str, Any]:
        n = self.n
        cards = [sum(self.terms[t][s] for t in CARD_TERMS) for s in range(n)]
        vp = [sum(self.terms[t][s] for t in VP_TERMS) for s in range(n)]
        r = lambda x: round(x, 6)
        return {"schema": LUCK_SCHEMA, "terms": {t: [r(v) for v in vals] for t, vals in self.terms.items()},
                "cards": [r(v) for v in cards], "vp": [r(v) for v in vp],
                "rounds": [[r(v) for v in row] for row in self.rounds],
                "rounds_vp": [[r(v) for v in row] for row in self.rounds_vp],
                "rolls": self.rolls, "random_rolls": self.random_rolls}


def replay_luck(replay: dict[str, Any]) -> dict[str, Any]:
    """Luck terms for one replay record (``SeafarersEnv.replay_record()``); verifies the final fingerprint."""
    from . import game_stats
    record = game_stats.record_from_replay(replay)
    game = game_stats._new_game(record)
    tracker = LuckTracker(game)
    tracker.install()
    try:
        for decision in record.decisions:
            if "action" not in decision:
                raise ValueError("injected rolls are not supported")
            game.act(decision["player"], json.loads(json.dumps(decision["action"])))
    finally:
        tracker.remove()
    out = tracker.summary()
    expected = record.expected.get("fingerprint")
    out["verified"] = (expected is not None
                       and game_stats.python_fingerprint(game, len(record.decisions)) == expected)
    out["winner"] = game.winner
    out["true_scores"] = [game._score(i, reveal_vp=True) for i in range(len(game.players))]
    return out


def replay_file_luck(path: str) -> dict[str, Any]:
    with gzip.open(path, "rt") as handle:
        return replay_luck(json.load(handle))


# ---------------------------------------------------------------------------
# Run-level luck: replay every stored game of an experiment directory
# ---------------------------------------------------------------------------

def _slim_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) for key in ("task_id", "board_index", "dice_index", "rotation", "seats", "seed",
                                          "board_seed", "outcome", "winner", "true_scores", "replay_file",
                                          "turns")}


def read_slim_rows(directory: Path) -> list[dict[str, Any]]:
    with gzip.open(directory / "games.jsonl.gz", "rt") as handle:
        return [_slim_row(json.loads(line)) for line in handle if line.strip()]


def _luck_task(args: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    task_id, path = args
    try:
        return task_id, replay_file_luck(path)
    except Exception as error:  # one bad replay must not stop a batch
        return task_id, {"error": f"{type(error).__name__}: {str(error)[:200]}"}


def _claim_cache(cache: Path, directory: Path) -> None:
    """A cache belongs to one source directory (``<cache>.source``); another directory is refused."""
    source = cache.with_name(cache.name + ".source")
    identity = str(Path(directory).resolve())
    if source.exists():
        owner = source.read_text().strip()
        if owner != identity:
            raise ValueError(f"luck cache {cache} belongs to {owner}, not {identity}: use another --cache-dir")
    else:
        if cache.exists() and cache.stat().st_size > 0:
            raise ValueError(f"luck cache {cache} has no {source.name} record of its source directory; "
                             "delete it or use another --cache-dir")
        cache.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(identity + "\n")


def run_luck(directory: Path, cache: Path, *, workers: int = 1, limit: int | None = None,
             progress: bool = False) -> dict[str, dict[str, Any]]:
    """Luck for every completed game of ``directory``; cached as JSON lines in ``cache`` (resumable)."""
    import multiprocessing
    _claim_cache(cache, directory)
    rows = read_slim_rows(directory)
    done: dict[str, dict[str, Any]] = {}
    if cache.exists():
        with gzip.open(cache, "rt") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    break
                done[item["task_id"]] = item["luck"]
    # Unverified replays are retried (e.g. after switching to the recording code tree); errors stay cached.
    done = {k: v for k, v in done.items() if "error" in v or v.get("verified")}
    todo = [(row["task_id"], str(directory / row["replay_file"])) for row in rows
            if row["outcome"] in ("completed", "truncated") and row.get("replay_file")
            and row["task_id"] not in done]
    if limit is not None:
        todo = todo[:max(0, limit - len(done))]
    cache.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache, "at") as handle:
        if workers > 1 and len(todo) > 1:
            with multiprocessing.get_context("spawn").Pool(workers) as pool:
                for k, (task_id, luck) in enumerate(pool.imap_unordered(_luck_task, todo, chunksize=8)):
                    done[task_id] = luck
                    handle.write(json.dumps({"task_id": task_id, "luck": luck}) + "\n")
                    if progress and k % 500 == 0:
                        print(f"[luck] {k}/{len(todo)}", flush=True)
        else:
            for task_id, path in todo:
                done[task_id] = _luck_task((task_id, path))[1]
                handle.write(json.dumps({"task_id": task_id, "luck": done[task_id]}) + "\n")
    return done


# ---------------------------------------------------------------------------
# Luck-adjusted strength: cross-fitted control variates
# ---------------------------------------------------------------------------

BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261006
FOLDS = 5


def _position(seat: int, rotation: int, n: int) -> int:
    """Lineup index of the policy in ``seat`` (``headless.seat_assignment``)."""
    return (seat - rotation) % n


def seat_games(runs: list[tuple[str, list[dict[str, Any]], dict[str, dict[str, Any]], list[str]]],
               arm: dict[str, Any], control: dict[str, Any]) -> list[dict[str, Any]]:
    """One record per decided seat-game in the arm or control group, with its luck features.

    ``arm`` / ``control``: ``{"policy": name}`` or ``{"positions": [lineup indices]}``.
    """
    def group(spec: dict[str, Any], policy: str, position: int) -> bool:
        if "positions" in spec:
            return position in spec["positions"]
        return policy == spec["policy"]

    out = []
    for run_name, rows, lucks, lineup in runs:
        n = len(lineup)
        for row in rows:
            if row["outcome"] != "completed" or row["winner"] is None:
                continue
            luck = lucks.get(row["task_id"])
            if not luck or "error" in luck or not luck.get("verified"):
                continue  # an unverified replay describes another game than the stored winner and VP
            for seat in range(n):
                position = _position(seat, row["rotation"], n)
                policy = row["seats"][seat]
                label = "arm" if group(arm, policy, position) else "control" if group(control, policy, position) else None
                if label is None:
                    continue
                features = {}
                for term in TERMS:
                    values = luck["terms"][term]
                    features[f"own_{term}"] = values[seat]
                    features[f"opp_{term}"] = (sum(values) - values[seat]) / (n - 1)
                cards, vp = luck["cards"], luck["vp"]
                out.append({"run": run_name, "board": f"{run_name}|{row['board_index']}", "task_id": row["task_id"],
                            "seat": seat, "group": label, "win": float(row["winner"] == seat),
                            "vp": float(row["true_scores"][seat]), "features": features,
                            "luck_cards": cards[seat] - (sum(cards) - cards[seat]) / (n - 1),
                            "luck_vp": vp[seat] - (sum(vp) - vp[seat]) / (n - 1)})
    return out


def _fold(board: str) -> int:
    import hashlib
    return int(hashlib.sha256(board.encode()).hexdigest()[:8], 16) % FOLDS


def crossfit_adjust(records: list[dict[str, Any]], outcome: str, feature_names: list[str]) -> dict[str, Any]:
    """Y - beta_(-fold) . X for every record, beta fitted by OLS on the other board folds.

    The regression also has an intercept, seat dummies and the group dummy as nuisance terms (not
    subtracted), so beta is not asked to explain seat or policy strength.
    """
    import numpy as np
    seats = sorted({r["seat"] for r in records})
    X = np.array([[r["features"][f] for f in feature_names] for r in records], dtype=float)
    N = np.array([[1.0] + [float(r["seat"] == s) for s in seats[1:]] + [float(r["group"] == "arm")]
                  for r in records])
    y = np.array([r[outcome] for r in records], dtype=float)
    folds = np.array([_fold(r["board"]) for r in records])
    adjusted = y.copy()
    betas = []
    for k in range(FOLDS):
        train, test = folds != k, folds == k
        if not test.any():
            continue
        design = np.hstack([X[train], N[train]])
        coef, *_ = np.linalg.lstsq(design, y[train], rcond=None)
        beta = coef[:X.shape[1]]
        betas.append(beta)
        adjusted[test] = y[test] - X[test] @ beta
    full, *_ = np.linalg.lstsq(np.hstack([X, N]), y, rcond=None)
    return {"adjusted": adjusted, "raw": y, "beta_full": dict(zip(feature_names, full[:X.shape[1]].tolist())),
            "beta_folds_sd": dict(zip(feature_names, np.std(np.array(betas), axis=0).tolist()))}


def board_bootstrap(records: list[dict[str, Any]], values: dict[str, Any], *, draws: int = BOOTSTRAP_DRAWS,
                    seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """Arm - control mean of each value vector, with a board-clustered percentile bootstrap (same draws)."""
    import numpy as np
    boards = sorted({r["board"] for r in records})
    index = {b: i for i, b in enumerate(boards)}
    b_of = np.array([index[r["board"]] for r in records])
    arm = np.array([r["group"] == "arm" for r in records])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(boards), size=(draws, len(boards)))
    weights = np.zeros((draws, len(boards)))
    for d in range(draws):
        weights[d] = np.bincount(picks[d], minlength=len(boards))
    counts_arm = np.bincount(b_of[arm], minlength=len(boards)).astype(float)
    counts_ctl = np.bincount(b_of[~arm], minlength=len(boards)).astype(float)
    out = {}
    diffs_by_name = {}
    for name, v in values.items():
        v = np.asarray(v, dtype=float)
        sum_arm = np.bincount(b_of[arm], weights=v[arm], minlength=len(boards))
        sum_ctl = np.bincount(b_of[~arm], weights=v[~arm], minlength=len(boards))
        point = sum_arm.sum() / counts_arm.sum() - sum_ctl.sum() / counts_ctl.sum()
        boot = (weights @ sum_arm) / (weights @ counts_arm) - (weights @ sum_ctl) / (weights @ counts_ctl)
        diffs_by_name[name] = boot
        out[name] = {"arm": float(sum_arm.sum() / counts_arm.sum()), "control": float(sum_ctl.sum() / counts_ctl.sum()),
                     "diff": float(point), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "se": float(boot.std(ddof=1))}
    out["_boot"] = diffs_by_name
    out["_meta"] = {"boards": len(boards), "seat_games_arm": int(arm.sum()), "seat_games_control": int((~arm).sum()),
                    "draws": draws, "seed": seed}
    return out


def luck_adjusted(records: list[dict[str, Any]], *, seed: int = BOOTSTRAP_SEED,
                  keep_draws: bool = False) -> dict[str, Any]:
    """Raw and luck-adjusted arm - control win rate and final VP, ESS multiplier, luck/win correlation.

    ``keep_draws`` adds ``_draws`` (the bootstrap differences per value, numpy arrays; not JSON)."""
    import numpy as np
    names = [f"{side}_{term}" for side in ("own", "opp") for term in TERMS]
    names = [f for f in names if any(r["features"][f] for r in records)]  # drop all-zero terms (mode lacks them)
    result: dict[str, Any] = {"features": names}
    values = {}
    fits = {}
    for outcome in ("win", "vp"):
        fit = crossfit_adjust(records, outcome, names)
        fits[outcome] = fit
        values[f"{outcome}_raw"], values[f"{outcome}_adj"] = fit["raw"], fit["adjusted"]
    boot = board_bootstrap(records, values, seed=seed)
    if keep_draws:
        result["_draws"] = boot["_boot"]
    for outcome in ("win", "vp"):
        raw, adj = boot[f"{outcome}_raw"], boot[f"{outcome}_adj"]
        gap = boot["_boot"][f"{outcome}_adj"] - boot["_boot"][f"{outcome}_raw"]
        y, a = fits[outcome]["raw"], fits[outcome]["adjusted"]
        result[outcome] = {
            "raw": raw, "adjusted": adj,
            "ess_multiplier": (raw["se"] / adj["se"]) ** 2 if adj["se"] else None,
            "ci_width_ratio": ((adj["ci"][1] - adj["ci"][0]) / (raw["ci"][1] - raw["ci"][0])
                               if raw["ci"][1] > raw["ci"][0] else None),  # one board: zero-width interval
            "adjusted_minus_raw": {"diff": adj["diff"] - raw["diff"],
                                   "ci": [float(np.percentile(gap, 2.5)), float(np.percentile(gap, 97.5))]},
            "variance_explained": float(1 - np.var(a) / np.var(y)),
            "beta": fits[outcome]["beta_full"],
        }
    win = np.array([r["win"] for r in records])
    cards = np.array([r["luck_cards"] for r in records])
    vpl = np.array([r["luck_vp"] for r in records])
    vp = np.array([r["vp"] for r in records])
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None
    result["correlation"] = {"luck_cards_vs_win": corr(cards, win), "luck_vp_vs_win": corr(vpl, win),
                             "luck_cards_vs_final_vp": corr(cards, vp)}
    # Exchange rates: final VP and win probability per card of net luck (own minus opponents' mean)
    design = np.column_stack([np.ones_like(cards), cards, vpl])
    vp_coef = np.linalg.lstsq(design, vp, rcond=None)[0]
    win_coef = np.linalg.lstsq(design, win, rcond=None)[0]
    result["exchange"] = {"vp_per_card": float(vp_coef[1]), "win_per_card": float(win_coef[1]),
                          "vp_per_luck_vp": float(vp_coef[2]), "win_per_luck_vp": float(win_coef[2]),
                          "luck_cards_sd": float(cards.std()), "luck_vp_sd": float(vpl.std())}
    result["term_means"] = {g: {t: float(np.mean([r["features"][f"own_{t}"] for r in records if r["group"] == g]))
                                for t in TERMS} for g in ("arm", "control")}
    result["term_se"] = {g: {t: float(np.std([r["features"][f"own_{t}"] for r in records if r["group"] == g])
                                      / np.sqrt(sum(r["group"] == g for r in records)))
                             for t in TERMS} for g in ("arm", "control")}
    result["meta"] = boot["_meta"]
    return result


def _group_spec(policy: str | None, positions: str | None) -> dict[str, Any]:
    if positions:
        return {"positions": [int(p) for p in positions.split(",")]}
    if not policy:
        raise ValueError("give a policy name or lineup positions for each group")
    return {"policy": policy}


def _resolve_policy_name(name: str, lineup: list[str]) -> str:
    """Accept the full lineup entry or its factory suffix (``ck_room_builder``)."""
    matches = [p for p in lineup if p == name or p.split(":")[-1] == name]
    if not matches:
        raise ValueError(f"{name!r} is not in the lineup {lineup}")
    return matches[0]


def luck_command(directories: list[Path], *, arm: dict[str, Any], control: dict[str, Any], cache_dir: Path,
                 workers: int = 1, limit: int | None = None) -> dict[str, Any]:
    names = [Path(d).name for d in directories]
    if len(set(names)) != len(names):
        # The run name labels bootstrap clusters and the cache file; task ids repeat across runs.
        raise ValueError(f"pooled run directories must have distinct names, got {names}")
    runs = []
    for directory in directories:
        spec = json.loads((directory / "spec.json").read_text())
        lineup = spec["lineup"]
        cache = cache_dir / f"{directory.name}.luck.jsonl.gz"
        lucks = run_luck(directory, cache, workers=workers, limit=limit, progress=True)
        rows = read_slim_rows(directory)
        runs.append((directory.name, rows, lucks, lineup))
    a = dict(arm); c = dict(control)
    for spec_ in (a, c):
        if "policy" in spec_:
            spec_["policy"] = _resolve_policy_name(spec_["policy"], runs[0][3])
    unverified = sum(1 for _, rows, lucks, _ in runs for row in rows
                     if row["task_id"] in lucks and "error" not in lucks[row["task_id"]]
                     and not lucks[row["task_id"]].get("verified"))
    if unverified:
        raise ValueError(f"{unverified} replay(s) did not reproduce their stored game under this code; "
                         "run the luck command from the code tree that recorded the games")
    errors = sum(1 for _, _, lucks, _ in runs for v in lucks.values() if "error" in v)
    records = seat_games(runs, a, c)
    result = luck_adjusted(records)
    result["integrity"] = {"games": sum(len(rows) for _, rows, _, _ in runs), "luck_errors": errors,
                           "unverified_replays": unverified}
    result["runs"] = [str(d) for d in directories]
    result["arm"], result["control"] = a, c
    return result


def format_luck(result: dict[str, Any]) -> str:
    pp = lambda v: f"{100 * v:+.2f}pp"
    ci = lambda c, s=100: f"[{s * c[0]:+.2f}, {s * c[1]:+.2f}]"
    lines = [f"luck-adjusted comparison: arm {result['arm']} vs control {result['control']}",
             f"runs: {', '.join(result['runs'])}",
             f"integrity: {result['integrity']}; boards {result['meta']['boards']}, seat-games arm "
             f"{result['meta']['seat_games_arm']} / control {result['meta']['seat_games_control']}"]
    for outcome, scale, unit in (("win", 100, "pp"), ("vp", 1, " VP")):
        block = result[outcome]
        raw, adj = block["raw"], block["adjusted"]
        fmt = (lambda v: pp(v)) if outcome == "win" else (lambda v: f"{v:+.3f} VP")
        ratio = lambda v: "n/a" if v is None else f"{v:.2f}"
        lines.append(f"{outcome}: raw {fmt(raw['diff'])} {ci(raw['ci'], scale)}  adjusted {fmt(adj['diff'])} "
                     f"{ci(adj['ci'], scale)}  ESS x{ratio(block['ess_multiplier'])}  CI width x{ratio(block['ci_width_ratio'])}"
                     f"  R2 {block['variance_explained']:.3f}  adj-raw {ci(block['adjusted_minus_raw']['ci'], scale)}")
    corr, ex = result["correlation"], result["exchange"]
    num = lambda v: "n/a" if v is None else f"{v:.3f}"
    lines.append(f"corr(net card luck, win) {num(corr['luck_cards_vs_win'])}; corr(net VP luck, win) "
                 f"{num(corr['luck_vp_vs_win'])}; 1 card of net luck = {ex['vp_per_card']:.3f} VP, "
                 f"{100 * ex['win_per_card']:.2f}pp win; sd net card luck {ex['luck_cards_sd']:.2f}")
    return "\n".join(lines) + "\n"
