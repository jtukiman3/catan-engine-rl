"""Optional native CATAN backend; Python retains policy/analysis tooling.

Seeded map/deck initialization uses the existing Python implementation once per
reset. All subsequent rules, legal actions, awards and chance draws run in Rust.
The adapter never retains a second Python game or copies it per transition.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from .engine import IllegalAction
from .rl import SCHEMA_VERSION, SeafarersEnv, check_board_algorithm, observation_from_view
from .seafarers import SeafarersGame
from .seafarers_maps import NATIVE_UNSUPPORTED_SCENARIOS, board_algorithm

ENGINE = "rust-catan-v1"


def check_native_scenario(scenario_id: str) -> None:
    """Greater Catan's number-token depletion, home-token choice and 8-city limit, and The
    Treasure Islands' treasures and road discovery, exist only in Python; refuse them rather
    than silently play the wrong rules natively."""
    if scenario_id in NATIVE_UNSUPPORTED_SCENARIOS:
        name = "The Treasure Islands" if scenario_id == "treasure-islands" else "Greater Catan"
        rules = "treasure" if scenario_id == "treasure-islands" else "number-token"
        raise ValueError(f"{name} is only available on the Python rules engine; "
                         f"the native backend does not implement its {rules} rules")


def _initial_state(game: SeafarersGame):
    check_native_scenario(game.scenario.scenario_id)
    vertices = sorted(game.board.vertices)
    index = {v: i for i, v in enumerate(vertices)}
    hexes = list(game.board.hexes.values())
    state = game.rng.getstate()[1]
    hex_index = {h.id: i for i,h in enumerate(hexes)}
    edge_index = {e: i for i,e in enumerate(game.board.edges)}
    tracks = ("SCIENCE", "TRADE", "POLITICS")
    from .model import Resource, Commodity
    materials = [*Resource, *Commodity]
    def knight(k):
        return {"owner": k.owner, "level": int(k.level), "active": k.active,
                "acted_turn": k.acted_turn, "activated_turn": k.activated_turn,
                "promoted_turn": k.promoted_turn}
    pending = game.pending_progress_choice
    choice = ({"kind": pending["kind"], "actor": pending["actor"], "queue": pending["queue"],
               "offered": materials.index(pending["offered"]) if "offered" in pending else None,
               "removed": knight(pending["removed"]) if "removed" in pending else None} if pending else None)
    retreat = game.pending_knight_retreat
    trade = game.pending_trade
    return {
        "board": {"vertices": vertices,
                  "edges": [{"id": e.id, "a": index[e.a], "b": index[e.b],
                             "road": any(k.name=="ROAD" for k in e.allows), "ship": any(k.name=="SHIP" for k in e.allows)}
                            for e in game.board.edges.values()],
                  "hexes": [{"id": h.id, "terrain": h.terrain.name, "number": h.number,
                             "vertices": [index[v] for v in h.vertices]} for h in hexes],
                  "ports": [{"id": p.id, "vertices": [index[v] for v in p.vertices],
                             "ratio": p.ratio, "resource": p.resource.value - 1 if p.resource else None}
                            for p in game.scenario.ports if all(v in index for v in p.vertices)]},
        "sea": {"islands": [game.scenario.island_by_vertex.get(v) for v in vertices],
                "start_islands": sorted(game.scenario.start_islands), "bonus": game.scenario.bonus_points,
                "allow_ships": game.scenario.allow_ships, "pirate": hex_index.get(game.board.pirate_hex),
                "fog": {str(hex_index[h]): [terrain.name, number] for h,(terrain,number) in game.fog_truth.items()},
                "discovered": sorted(hex_index[h] for h in game.discovered_fog), "gold": game.pending_gold,
                "gold_phase": game.gold_resume_phase, "gold_actors": game.gold_resume_actors},
        "ck": {"enabled": game.cities_knights, "bank": list(game.commodity_bank.values()),
               "decks": [game.progress_decks[t] for t in tracks],
               "knights": [knight(game.board.knights[v]) if v in game.board.knights else None for v in vertices],
               "knight_order": [index[v] for v in game.board.knights],
               "walls": sorted(index[v] for v in game.walls),
               "metro": {str(index[v]): tracks.index(t) for v,t in game.metropolis_tracks.items()},
               "merchant": ({"owner":game.merchant["owner"], "resource":next(i for i,m in enumerate(materials) if m.name==game.merchant["resource"]),
                             "hex":hex_index[game.merchant["hex"]]} if game.merchant else None),
               "distance": game.barbarian_distance, "start_distance": game.barbarian_start_distance,
               "attacked": game.barbarians_have_attacked, "last_event": game.last_event,
               "roll_total": game.pending_roll_total, "city_losses": game.pending_city_losses,
               "pending_progress": [(p, tracks.index(t) if t else None) for p,t in game.pending_progress],
               "progress_discards": game.pending_progress_discards, "aqueduct": sorted(game.pending_aqueduct),
               "end_turn": game.pending_end_turn, "choice": choice, "harbor": sorted(game.commercial_harbor_targets),
               "retreat": ({"owner": retreat["owner"], "origin":index[retreat["origin"]], "knight":knight(retreat["knight"]),
                            "resume_player":retreat["resume_player"]} if retreat else None)},
        "initial_view": json.dumps({**game.view(0), "legal_actions": []}, separators=(",", ":")),
        "rng": {"words": state[:624], "index": state[624]},
        "players": [{"name": p.name, "is_bot": p.is_bot, "resources": list(p.resources.values()),
                     "commodities": list(p.commodities.values()), "progress": p.progress_cards,
                     "improvements": [p.improvements[t] for t in tracks], "defender": p.defender_points,
                     "progress_vp": p.progress_vp, "fleet": materials.index(p.merchant_fleet) if p.merchant_fleet else None,
                     "development": p.development, "new_development": p.new_development,
                     "played_knights": p.played_knights, "home": bool(p.home_islands),
                     "home_islands": sorted(p.home_islands), "settled_islands": sorted(p.settled_islands), "island_points": p.island_points}
                    for p in game.players],
        "bank": list(game.bank.values()), "deck": game.development_deck,
        "buildings": [{"owner": game.board.buildings[v].owner, "city": game.board.buildings[v].kind.name != "SETTLEMENT"} if v in game.board.buildings else None for v in vertices],
        "routes": [{"owner": r.owner, "ship": r.kind.name=="SHIP", "built_turn":r.built_turn} if (r:=game.board.routes.get(e)) else None for e in game.board.edges],
        # Placement order: Python views expose dict insertion order and policies iterate it.
        "building_order": [index[v] for v in game.board.buildings],
        "route_order": [edge_index[e] for e in game.board.routes],
        "phase": game.phase, "current_player": game.current_player, "actors": game.acting_players,
        "turn": game.turn, "setup_order": game.setup_order, "setup_index": game.setup_index,
        "pending_setup": index.get(game.pending_setup_vertex), "last_roll": game.last_roll,
        "roll_counts": list(game.roll_counts.values()), "robber": hex_index.get(game.board.robber_hex),
        "winner": game.winner, "longest_owner": game.longest_route_owner, "army_owner": game.largest_army_owner,
        "played_development": game.played_development_this_turn, "moved_ship": game.moved_ship_this_turn,
        "free_kind": game.free_route_kind.name=="SHIP" if game.free_route_kind else None,
        "free_routes": game.free_routes, "resume_phase": game.resume_phase, "victims": game.pending_victims,
        "pending_token": game.pending_token,
        "trade": ({"id":trade["id"], "from":trade["from"], "to":trade["to"],
                   "give":[trade["give"][m] for m in materials], "receive":[trade["receive"][m] for m in materials]} if trade else None),
        "next_trade_id": game.next_trade_id, "target": game.target_score, "friendly": game.friendly_robber,
        "domestic": game.domestic_trade, "turn_rule": game.turn_rule, "normal_player": game.normal_turn_player,
        "special": game.special_turn, "log": game.public_log[-100:],
    }



class RustGame:
    """Read-only game metadata plus the native mutation boundary."""
    def __init__(self, game: SeafarersGame):
        try:
            from ._catan_native import NativeGame
        except ImportError as exc:
            raise ImportError("Build the Rust backend first: python scripts/build_native.py") from exc
        self.native = NativeGame(json.dumps(_initial_state(game)))
        self._status = self.native.status()

    @property
    def phase(self): return self._status[0]
    @property
    def current_player(self): return self._status[1]
    @property
    def acting_players(self): return list(self._status[2])
    @property
    def turn(self): return self._status[3]
    @property
    def winner(self): return self._status[4]

    def view(self, player):
        view = json.loads(self.native.view(player))
        # The native view keeps Python's insertion order (serde_json preserve_order);
        # these explicit reorders only guard the orders policies sample most.
        names = ("BRICK", "LUMBER", "WOOL", "GRAIN", "ORE")
        for owner, key in ((view, "bank"), (view["you"], "resources")):
            owner[key] = {name: owner[key][name] for name in names}
        for owner,key in ((view["you"],"commodities"), (view,"commodity_bank")):
            if key in owner:
                owner[key] = {name: owner[key][name] for name in ("CLOTH","PAPER","COIN")}
        if "progress_choice" in view:
            source = view["progress_choice"]["cards"]
            view["progress_choice"]["cards"] = {name:source[name] for name in (*names,"CLOTH","PAPER","COIN")}
        return view

    def agent_view(self, player):
        view=self.view(player)
        view["you"].update(json.loads(self.native.seat_context(player)))
        flags=self.native.flags()
        view["turn_flags"]={"played_development_this_turn":flags[0], "moved_ship_this_turn":flags[2],
                              "free_routes":flags[1]}  # SeafarersEnv.observe key order
        if self.phase=="progress_choice" and player in self.acting_players:
            view["progress_choice"].update(json.loads(self.native.choice_context()))
        return view

    def _legal_actions(self, player):
        return json.loads(self.native.legal_actions(player))

    def _score(self, player, reveal_vp):
        return self.native.scores(reveal_vp)[player]

    def act(self, player, action, step=0):
        try:
            event = self.native.act(player, json.dumps(action), step)
        except (ValueError, TypeError, OverflowError) as exc:
            raise IllegalAction(str(exc)) from exc
        self._status = self.native.status()
        return json.loads(event)


class RustSeafarersEnv(SeafarersEnv):
    """Same observation/step boundary for Base, Seafarers and C&K, 3–6 seats.

    Supports paired/classic turns and the existing game options. Rejections are
    transactional even when fast=True. Native replay fingerprints have an
    explicit engine tag; historical Python fingerprints are not interchangeable.
    """
    def __init__(self, scenario="base", players=3, max_steps=5000, *, cities_knights=False,
                 target_score=None, domestic_trade=True, fast=True, turn_rule="paired",
                 random_desert=False, friendly_robber=False, random_start=False, board_seed=None):

        if type(cities_knights) is not bool:
            raise ValueError("cities_knights must be boolean")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if target_score is not None and (type(target_score) is not int or not 5 <= target_score <= 30):
            raise ValueError("VP to win must be an integer from 5 to 30")
        if type(fast) is not bool:
            raise ValueError("fast must be boolean")
        check_native_scenario(scenario)
        self.scenario, self.players, self.max_steps = scenario, players, max_steps
        self.cities_knights, self.fast = cities_knights, fast
        self.target_score, self.domestic_trade, self.turn_rule = target_score, domestic_trade, turn_rule
        self.options = dict(random_desert=random_desert, friendly_robber=friendly_robber, random_start=random_start)
        self.board_seed = board_seed  # the native engine takes the layout from the initial Python game
        self.reset(seed=0)

    def reset(self, *, seed):
        if type(seed) is not int:
            raise ValueError("an integer seed is required for replay")
        initial = SeafarersGame(self.scenario, self.players, seed=seed, turn_rule=self.turn_rule,
                                domestic_trade=self.domestic_trade, cities_knights=self.cities_knights,
                                board_seed=self.board_seed, **self.options)
        for p in initial.players:
            p.is_bot = False
        if self.target_score is not None:
            initial.target_score = self.target_score
        self.game = RustGame(initial)
        self.seed, self.steps, self.failed = seed, 0, None
        self.history, self.trace = [], []
        return self.observe()

    def observe(self, player=None):
        if player is None:
            player = self.actor if self.actor is not None else self.game.current_player
        if type(player) is not int or not 0 <= player < self.players:
            raise ValueError("invalid player")
        view = self.game.agent_view(player)
        return observation_from_view(view, player=player, actor=self.actor, scheduled_actor=self.scheduled_actor,
                                     steps=self.steps, terminated=self.terminated, truncated=self.truncated,
                                     history=self.history, cities_knights=self.cities_knights, domestic_trade=self.domestic_trade)

    def step(self, player, action):
        if self.actor is None:
            raise IllegalAction("episode has ended; reset before stepping")
        if type(player) is not int or player != self.actor:
            raise IllegalAction("only the selected actor may step")
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            raise IllegalAction("action must be an object with a type")
        event = self.game.act(player, action, self.steps)
        self.history.append(event)
        self.steps += 1
        self.trace.append({"player": player, "action": deepcopy(action)})
        rewards = {i: (1.0 if self.game.winner == i else -1.0) if self.terminated else 0.0
                   for i in range(self.players)}
        return {"observation": self.observe(), "rewards": rewards,
                "terminated": self.terminated, "truncated": self.truncated}

    def research_state(self):
        return {"schema_version": 1, "engine": ENGINE, "step": self.steps,
                "fingerprint": self.fingerprint(), "game": json.loads(self.game.native.state())}

    def fingerprint(self):
        payload = {"engine": ENGINE, "game": json.loads(self.game.native.state()), "steps": self.steps}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def replay_record(self):
        record = {"schema_version": SCHEMA_VERSION, "engine": ENGINE, "scenario": self.scenario,
                  "players": self.players, "seed": self.seed, "max_steps": self.max_steps,
                  "cities_knights": self.cities_knights, "decisions": deepcopy(self.trace), "fingerprint": self.fingerprint(),
                  "options": self.options.copy()}
        if self.target_score is not None: record["target_score"] = self.target_score
        if not self.domestic_trade: record["domestic_trade"] = False
        if self.board_seed is not None: record["board_seed"], record["board_algorithm"] = self.board_seed, board_algorithm(self.scenario)
        if self.players >= 5: record["turn_rule"] = self.turn_rule
        return record

    @classmethod
    def replay(cls, record, *, fast=True, verify=True):
        if record.get("engine") != ENGINE or record.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported native replay schema or engine")
        check_board_algorithm(record)
        env = cls(record["scenario"], record["players"], record["max_steps"],
                  cities_knights=record.get("cities_knights", False), target_score=record.get("target_score"),
                  domestic_trade=record.get("domestic_trade", True), turn_rule=record.get("turn_rule", "paired"),
                  fast=fast, board_seed=record.get("board_seed"), **record.get("options", {}))
        env.reset(seed=record["seed"])
        for decision in record["decisions"]:
            env.step(decision["player"], decision["action"])
        if verify and env.fingerprint() != record["fingerprint"]:
            raise ValueError("replay diverged from recorded result")
        return env


class _RoomPlayer:
    """Small writable metadata facade; rule state stays in the native game."""
    def __init__(self, game, player):
        self.game, self.id = game, player

    @property
    def name(self): return self.game._names[self.id]
    @name.setter
    def name(self, value):
        self.game.native.set_player(self.id,value,self.is_bot)
        self.game._names[self.id]=value
    @property
    def is_bot(self): return self.game._bots[self.id]
    @is_bot.setter
    def is_bot(self, value):
        self.game.native.set_player(self.id,self.name,value)
        self.game._bots[self.id]=value


class RustPlayableGame(RustGame):
    """Room adapter: native gameplay, Python policies and test-position tooling."""
    def __init__(self, scenario_id, player_count=4, seed=None, **options):
        check_native_scenario(scenario_id)
        initial=SeafarersGame(scenario_id,player_count,seed,**options)
        self._install(initial)

    def _install(self, initial):
        super().__init__(initial)
        self._config={key:getattr(initial,key) for key in (
            "cities_knights","random_desert","friendly_robber","random_start","turn_rule","domestic_trade")}
        if "board_seed" in vars(initial):  # only seeded random boards carry it (as on the Python game)
            self._config["board_seed"]=initial.board_seed
        self._scenario=initial.scenario.scenario_id
        self._names=[p.name for p in initial.players]
        self._bots=[p.is_bot for p in initial.players]
        self._target=initial.target_score
        self.players=[_RoomPlayer(self,p) for p in range(len(initial.players))]
        from .rl import RandomPolicy
        self._policies=[RandomPolicy(p+1,favor_building=True) for p in range(len(initial.players))]

    @classmethod
    def from_python(cls, game):
        result=object.__new__(cls)
        result._install(game)
        return result

    def __deepcopy__(self, memo):
        result=object.__new__(type(self))
        result.native=self.native.duplicate()
        result._status=self._status
        result._config=self._config.copy()
        result._scenario=self._scenario
        result._names=self._names.copy()
        result._bots=self._bots.copy()
        result._target=self._target
        result._policies=deepcopy(self._policies,memo)
        result.players=[_RoomPlayer(result,p) for p in range(len(self.players))]
        memo[id(self)]=result
        return result

    @property
    def target_score(self): return self._target
    @target_score.setter
    def target_score(self,value):
        self.native.set_target(value)
        self._target=value

    def __getattr__(self,key):
        if key in self._config: return self._config[key]
        if key=="pending_trade": return self.view(0)["pending_trade"]
        raise AttributeError(key)

    def act(self, player, action, step=0):
        # Browser forms historically omit template metadata such as discard
        # count and bank ratio; derive those from the current legal template.
        if isinstance(action, dict):
            for template in self._legal_actions(player):
                if all(action.get(k)==v for k,v in template.items() if k not in {"count","ratio"}):
                    action={**template, **action}
                    break
        event = super().act(player,action,step)
        self._last_event = event
        return event

    def bot_observation(self,player):
        view=self.agent_view(player)
        return {"actor":player,"view":view,"action_templates":view.pop("legal_actions")}

    def bot_step(self,player):
        if not self.players[player].is_bot:
            raise IllegalAction("bot_step requires a bot seat")
        action=self._policies[player].choose_action(self.bot_observation(player))
        self.act(player,action)
        return action

    def to_python(self):
        """Materialize an omniscient copy only for host editing/export tools.

        This copy never drives normal gameplay or gets sent to a player.
        """
        from .model import Resource, Commodity, Building, BuildingKind, Route, RouteKind, Knight, KnightLevel, Hex, Edge, Terrain
        from .seafarers_maps import Port
        from dataclasses import replace
        s=json.loads(self.native.state())
        game=SeafarersGame(self._scenario,len(self.players),seed=0,**self._config)
        b=s["board"];vertices=b["vertices"];hexes=b["hexes"];tracks=("SCIENCE","TRADE","POLITICS")
        game.board.vertices=frozenset(vertices)
        game.board.edges={e["id"]:Edge(e["id"],vertices[e["a"]],vertices[e["b"]],frozenset(
            k for k,enabled in ((RouteKind.ROAD,e["road"]),(RouteKind.SHIP,e["ship"])) if enabled)) for e in b["edges"]}
        game.board.hexes={h["id"]:Hex(h["id"],Terrain[h["terrain"]],h["number"],tuple(vertices[v] for v in h["vertices"])) for h in hexes}
        game.board.buildings={vertices[v]:Building(piece["owner"],BuildingKind.METROPOLIS if str(v) in s["ck"]["metro"] else BuildingKind.CITY if piece["city"] else BuildingKind.SETTLEMENT)
                              for v in s["building_order"] if (piece:=s["buildings"][v])}
        game.board.routes={b["edges"][e]["id"]:Route(piece["owner"],RouteKind.SHIP if piece["ship"] else RouteKind.ROAD,piece["built_turn"])
                           for e in s["route_order"] if (piece:=s["routes"][e])}
        def knight(k):
            return Knight(k["owner"],KnightLevel(k["level"]),k["active"],k["acted_turn"],k["activated_turn"],k["promoted_turn"])
        game.board.knights={vertices[v]:knight(s["ck"]["knights"][v]) for v in s["ck"]["knight_order"] if s["ck"]["knights"][v]}
        game.board.robber_hex=hexes[s["robber"]]["id"] if s["robber"] is not None else None
        game.board.pirate_hex=hexes[s["sea"]["pirate"]]["id"] if s["sea"]["pirate"] is not None else None
        game.layout=json.loads(s["initial_view"])["layout"]
        ports=tuple(Port(p["id"],tuple(vertices[v] for v in p["vertices"]),p["ratio"],list(Resource)[p["resource"]] if p["resource"] is not None else None) for p in b["ports"])
        game.scenario=replace(game.scenario,board=game.board,layout=game.layout,ports=ports,
            island_by_vertex={vertices[v]:region for v,region in enumerate(s["sea"]["islands"]) if region is not None},
            start_islands=frozenset(s["sea"]["start_islands"]),bonus_points=s["sea"]["bonus"],allow_ships=s["sea"]["allow_ships"])
        game.fog_truth={hexes[int(h)]["id"]:(Terrain[t],n) for h,(t,n) in s["sea"]["fog"].items()}
        game.scenario=replace(game.scenario,fog_truth=game.fog_truth)
        game.discovered_fog={hexes[h]["id"] for h in s["sea"]["discovered"]}
        game.bank=dict(zip(Resource,s["bank"]))
        game.commodity_bank=dict(zip(Commodity,s["ck"]["bank"]))
        game.development_deck=s["deck"]
        game.progress_decks=dict(zip(tracks,s["ck"]["decks"]))
        materials=[*Resource,*Commodity]
        for p,row in zip(game.players,s["players"]):
            p.name,p.is_bot=row["name"],row["is_bot"]
            p.resources=dict(zip(Resource,row["resources"]));p.commodities=dict(zip(Commodity,row["commodities"]))
            p.development,p.new_development,p.progress_cards=row["development"],row["new_development"],row["progress"]
            p.played_knights,p.island_points=row["played_knights"],row["island_points"]
            p.home_islands,p.settled_islands=set(row["home_islands"]),set(row["settled_islands"])
            p.improvements=dict(zip(tracks,row["improvements"]));p.defender_points,p.progress_vp=row["defender"],row["progress_vp"]
            p.merchant_fleet=materials[row["fleet"]] if row["fleet"] is not None else None
        direct=("phase","current_player","turn","setup_order","setup_index","winner","resume_phase","free_routes","next_trade_id","turn_rule","pending_token")
        for key in direct: setattr(game,key,s[key])
        for destination,source in (("acting_players","actors"),("normal_turn_player","normal_player"),("special_turn","special"),
            ("longest_route_owner","longest_owner"),("largest_army_owner","army_owner"),("played_development_this_turn","played_development"),
            ("moved_ship_this_turn","moved_ship"),("pending_victims","victims"),("target_score","target"),("public_log","log")):
            setattr(game,destination,s[source])
        game.pending_setup_vertex=vertices[s["pending_setup"]] if s["pending_setup"] is not None else None
        game.last_roll=tuple(s["last_roll"]) if s["last_roll"] else None
        game.roll_counts=dict(zip(range(2,13),s["roll_counts"]))
        game.free_route_kind=RouteKind.SHIP if s["free_kind"] else RouteKind.ROAD if s["free_kind"] is not None else None
        game.pending_gold={int(p):n for p,n in s["sea"]["gold"].items()}
        game.gold_resume_phase,game.gold_resume_actors=s["sea"]["gold_phase"],s["sea"]["gold_actors"]
        game.pending_discards=set(s["actors"]) if s["phase"]=="discard" else set()
        ck=s["ck"]
        for destination,source in (("barbarian_distance","distance"),("barbarian_start_distance","start_distance"),
            ("barbarians_have_attacked","attacked"),("last_event","last_event"),("pending_roll_total","roll_total"),
            ("pending_city_losses","city_losses"),("pending_progress_discards","progress_discards"),("pending_end_turn","end_turn")):
            setattr(game,destination,ck[source])
        game.pending_progress=[(p,tracks[t] if t is not None else None) for p,t in ck["pending_progress"]]
        game.pending_aqueduct=set(ck["aqueduct"]);game.commercial_harbor_targets=set(ck["harbor"])
        game.walls={vertices[v] for v in ck["walls"]};game.metropolis_tracks={vertices[int(v)]:tracks[t] for v,t in ck["metro"].items()}
        m=ck["merchant"]
        game.merchant={"owner":m["owner"],"resource":materials[m["resource"]].name,"hex":hexes[m["hex"]]["id"]} if m else None
        p=ck["choice"]
        game.pending_progress_choice=({"kind":p["kind"],"actor":p["actor"],"queue":p["queue"],
            **({"offered":materials[p["offered"]]} if p["offered"] is not None else {}),
            **({"removed":knight(p["removed"])} if p["removed"] else {})} if p else None)
        r=ck["retreat"]
        game.pending_knight_retreat=({"owner":r["owner"],"origin":vertices[r["origin"]],"knight":knight(r["knight"]),"resume_player":r["resume_player"]} if r else None)
        t=s["trade"]
        game.pending_trade=({"id":t["id"],"from":t["from"],"to":t["to"],"give":dict(zip(materials,t["give"])),"receive":dict(zip(materials,t["receive"]))} if t else None)
        game.rng.setstate((3,tuple([*s["rng"]["words"],s["rng"]["index"]]),None))
        return game
