from __future__ import annotations

from copy import deepcopy

from .actions import (
    Action,
    ActivateKnight,
    BuildKnight,
    BuildRoute,
    BuildSettlement,
    ChasePirate,
    ChaseRobber,
    ChooseCityToPillage,
    ChooseGoldResource,
    EndTurn,
    MoveKnight,
    MoveShip,
    PromoteKnight,
    RollDice,
    UpgradeCity,
)
from .model import (
    Building,
    BuildingKind,
    Commodity,
    EventDie,
    GameState,
    Knight,
    KnightLevel,
    Resource,
    Route,
    RouteKind,
    Terrain,
    TurnPhase,
)


class IllegalAction(ValueError):
    pass


ROAD_COST = {Resource.BRICK: 1, Resource.LUMBER: 1}
SHIP_COST = {Resource.LUMBER: 1, Resource.WOOL: 1}
SETTLEMENT_COST = {
    Resource.BRICK: 1,
    Resource.LUMBER: 1,
    Resource.WOOL: 1,
    Resource.GRAIN: 1,
}
CITY_COST = {Resource.GRAIN: 2, Resource.ORE: 3}
KNIGHT_COST = {Resource.WOOL: 1, Resource.ORE: 1}
ACTIVATE_COST = {Resource.GRAIN: 1}
ROUTE_LIMITS = {RouteKind.ROAD: 15, RouteKind.SHIP: 15}
SETTLEMENT_LIMIT = 5
CITY_LIMIT = 4
KNIGHTS_PER_LEVEL = 2


class Engine:
    """Pure-transition combined Seafarers and Cities & Knights rules kernel."""

    def legal_actions(self, state: GameState) -> tuple[Action, ...]:
        if state.phase is TurnPhase.GAME_OVER:
            return ()
        if state.phase is TurnPhase.BEFORE_ROLL:
            return (RollDice(),)
        if state.phase is TurnPhase.BARBARIAN_LOSS:
            player_id = state.pending_city_losses[0]
            return tuple(
                ChooseCityToPillage(player_id, vertex)
                for vertex, building in state.board.buildings.items()
                if building.owner == player_id and building.kind is BuildingKind.CITY
            )
        if state.phase is TurnPhase.GOLD_CHOICE:
            player_id = state.pending_gold_choices[0]
            return tuple(ChooseGoldResource(player_id, resource) for resource in Resource)

        board = state.board
        player = state.player
        actions: list[Action] = []
        route_counts = {
            kind: sum(
                route.owner == state.current_player and route.kind is kind
                for route in board.routes.values()
            )
            for kind in RouteKind
        }

        for edge in board.edges.values():
            if edge.id in board.routes:
                continue
            for kind, cost in ((RouteKind.ROAD, ROAD_COST), (RouteKind.SHIP, SHIP_COST)):
                if (
                    kind in edge.allows
                    and route_counts[kind] < ROUTE_LIMITS[kind]
                    and player.has_resources(cost)
                    and self._route_connects(state, edge.id, kind, state.current_player)
                    and not self._pirate_blocks(state, edge.id, kind)
                ):
                    actions.append(BuildRoute(edge.id, kind))

        if state.moved_ship_turn != state.turn:
            actions.extend(self._ship_moves(state))

        if (
            player.has_resources(SETTLEMENT_COST)
            and self._building_count(state, BuildingKind.SETTLEMENT) < SETTLEMENT_LIMIT
        ):
            for vertex in sorted(board.vertices):
                if self._can_build_settlement(state, vertex):
                    actions.append(BuildSettlement(vertex))

        if (
            player.has_resources(CITY_COST)
            and self._city_piece_count(state) < CITY_LIMIT
        ):
            for vertex, building in board.buildings.items():
                if building.owner == state.current_player and building.kind is BuildingKind.SETTLEMENT:
                    actions.append(UpgradeCity(vertex))

        if (
            player.has_resources(KNIGHT_COST)
            and self._knight_piece_available(state, KnightLevel.BASIC)
        ):
            for vertex in sorted(board.vertices):
                if self._can_build_knight(state, vertex):
                    actions.append(BuildKnight(vertex))

        if player.has_resources(ACTIVATE_COST):
            for vertex, knight in board.knights.items():
                if knight.owner == state.current_player and not knight.active:
                    actions.append(ActivateKnight(vertex))

        for vertex, knight in board.knights.items():
            if knight.owner != state.current_player:
                continue
            if (
                knight.promoted_turn != state.turn
                and knight.level is KnightLevel.BASIC
                and player.has_resources(KNIGHT_COST)
                and self._knight_piece_available(state, KnightLevel.STRONG)
            ):
                actions.append(PromoteKnight(vertex))
            elif (
                knight.promoted_turn != state.turn
                and
                knight.level is KnightLevel.STRONG
                and player.politics_improvement >= 3
                and player.has_resources(KNIGHT_COST)
                and self._knight_piece_available(state, KnightLevel.MIGHTY)
            ):
                actions.append(PromoteKnight(vertex))

            if (
                not knight.active
                or knight.acted_turn == state.turn
                or knight.activated_turn == state.turn
            ):
                continue
            for destination in sorted(self._knight_destinations(state, vertex)):
                actions.append(MoveKnight(vertex, destination))
            actions.extend(self._chase_actions(state, vertex))

        actions.append(EndTurn())
        return tuple(actions)

    def step(self, state: GameState, action: Action) -> GameState:
        if isinstance(action, RollDice):
            if state.phase is not TurnPhase.BEFORE_ROLL:
                raise IllegalAction("dice can only be rolled at the start of the turn")
            if (
                type(action.red) is not int
                or not 1 <= action.red <= 6
                or type(action.yellow) is not int
                or not 1 <= action.yellow <= 6
                or not isinstance(action.event, EventDie)
            ):
                raise IllegalAction("a roll transition requires two dice and an event-die result")
            if action.red + action.yellow == 7:
                raise IllegalAction("rolling seven is reserved for the discard/robber milestone")
        elif action not in self.legal_actions(state):
            raise IllegalAction(f"illegal action: {action!r}")

        next_state = deepcopy(state)
        self._apply(next_state, action)
        return next_state

    def _apply(self, state: GameState, action: Action) -> None:
        player = state.player
        board = state.board

        if isinstance(action, RollDice):
            state.last_roll = (action.red, action.yellow)  # type: ignore[arg-type]
            if action.event is EventDie.BARBARIAN:
                state.barbarian_distance -= 1
                if state.barbarian_distance == 0:
                    self._resolve_barbarians(state)
            state.pending_production_roll = action.red + action.yellow  # type: ignore[operator]
            if state.pending_city_losses:
                state.phase = TurnPhase.BARBARIAN_LOSS
            else:
                self._finish_production(state)
        elif isinstance(action, BuildRoute):
            cost = ROAD_COST if action.kind is RouteKind.ROAD else SHIP_COST
            player.pay(cost)
            board.routes[action.edge] = Route(state.current_player, action.kind, state.turn)
        elif isinstance(action, MoveShip):
            route = board.routes.pop(action.source_edge)
            route.built_turn = state.turn
            board.routes[action.destination_edge] = route
            state.moved_ship_turn = state.turn
        elif isinstance(action, BuildSettlement):
            player.pay(SETTLEMENT_COST)
            board.buildings[action.vertex] = Building(state.current_player, BuildingKind.SETTLEMENT)
        elif isinstance(action, UpgradeCity):
            player.pay(CITY_COST)
            board.buildings[action.vertex].kind = BuildingKind.CITY
        elif isinstance(action, BuildKnight):
            player.pay(KNIGHT_COST)
            board.knights[action.vertex] = Knight(state.current_player)
        elif isinstance(action, ActivateKnight):
            player.pay(ACTIVATE_COST)
            knight = board.knights[action.vertex]
            knight.active = True
            knight.activated_turn = state.turn
        elif isinstance(action, PromoteKnight):
            player.pay(KNIGHT_COST)
            knight = board.knights[action.vertex]
            knight.level = KnightLevel(knight.level + 1)
            knight.promoted_turn = state.turn
        elif isinstance(action, MoveKnight):
            knight = board.knights.pop(action.source_vertex)
            knight.active = False
            knight.acted_turn = state.turn
            board.knights[action.destination_vertex] = knight
        elif isinstance(action, ChaseRobber):
            knight = board.knights[action.knight_vertex]
            knight.active = False
            knight.acted_turn = state.turn
            board.robber_hex = action.destination_hex
        elif isinstance(action, ChasePirate):
            knight = board.knights[action.knight_vertex]
            knight.active = False
            knight.acted_turn = state.turn
            board.pirate_hex = action.destination_hex
        elif isinstance(action, ChooseCityToPillage):
            board.buildings[action.vertex].kind = BuildingKind.SETTLEMENT
            state.pending_city_losses.pop(0)
            if not state.pending_city_losses:
                self._finish_production(state)
        elif isinstance(action, ChooseGoldResource):
            state.players[action.player].resources[action.resource] += 1
            state.pending_gold_choices.pop(0)
            if not state.pending_gold_choices:
                state.phase = TurnPhase.ACTION
        elif isinstance(action, EndTurn):
            state.current_player = (state.current_player + 1) % len(state.players)
            state.turn += 1
            state.phase = TurnPhase.BEFORE_ROLL
            state.last_roll = None
        else:  # pragma: no cover - Action is a closed union
            raise AssertionError(f"unhandled action: {action!r}")

    def _route_connects(self, state: GameState, edge_id: str, kind: RouteKind, owner: int) -> bool:
        board = state.board
        edge = board.edges[edge_id]
        for vertex in (edge.a, edge.b):
            building = board.buildings.get(vertex)
            if building is not None:
                if building.owner == owner:
                    return True
                continue
            knight = board.knights.get(vertex)
            if knight is not None and knight.owner != owner:
                continue
            for incident in board.incident_edges(vertex):
                route = board.routes.get(incident.id)
                if route is not None and route.owner == owner and route.kind is kind:
                    return True
        return False

    def _pirate_blocks(self, state: GameState, edge_id: str, kind: RouteKind) -> bool:
        return kind is RouteKind.SHIP and edge_id in state.board.pirate_blocked_edges()

    def _can_build_settlement(self, state: GameState, vertex: str) -> bool:
        board = state.board
        if vertex in board.buildings or vertex in board.knights:
            return False
        if not any(hex_.terrain is not Terrain.SEA for hex_ in board.adjacent_hexes(vertex)):
            return False
        for edge in board.incident_edges(vertex):
            if edge.other(vertex) in board.buildings:
                return False
        return any(
            board.routes.get(edge.id) is not None
            and board.routes[edge.id].owner == state.current_player
            for edge in board.incident_edges(vertex)
        )

    def _can_build_knight(self, state: GameState, vertex: str) -> bool:
        board = state.board
        if vertex in board.buildings or vertex in board.knights:
            return False
        return any(
            board.routes.get(edge.id) is not None
            and board.routes[edge.id].owner == state.current_player
            and board.routes[edge.id].kind is RouteKind.ROAD
            for edge in board.incident_edges(vertex)
        )

    def _building_count(self, state: GameState, kind: BuildingKind) -> int:
        owner = state.current_player
        return sum(
            building.owner == owner and building.kind is kind
            for building in state.board.buildings.values()
        )

    def _city_piece_count(self, state: GameState) -> int:
        owner = state.current_player
        return sum(
            building.owner == owner
            and building.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)
            for building in state.board.buildings.values()
        )

    def _knight_piece_available(self, state: GameState, level: KnightLevel) -> bool:
        owner = state.current_player
        used = sum(
            knight.owner == owner and knight.level is level
            for knight in state.board.knights.values()
        )
        return used < KNIGHTS_PER_LEVEL

    def _ship_moves(self, state: GameState) -> list[MoveShip]:
        board = state.board
        owner = state.current_player
        moves: list[MoveShip] = []
        pirate_blocked = board.pirate_blocked_edges()
        for source_id, route in list(board.routes.items()):
            if (
                route.owner != owner
                or route.kind is not RouteKind.SHIP
                or route.built_turn == state.turn
            ):
                continue
            if source_id in pirate_blocked:
                continue
            if not self._is_open_ship(state, source_id, owner):
                continue
            probe = deepcopy(state)
            del probe.board.routes[source_id]
            if not self._all_knights_connected_to_route(probe, owner):
                continue
            for destination in probe.board.edges.values():
                if (
                    destination.id != source_id
                    and
                    destination.id not in probe.board.routes
                    and RouteKind.SHIP in destination.allows
                    and self._route_connects(probe, destination.id, RouteKind.SHIP, owner)
                    and not self._pirate_blocks(probe, destination.id, RouteKind.SHIP)
                ):
                    moves.append(MoveShip(source_id, destination.id))
        return moves

    def _is_open_ship(self, state: GameState, source_id: str, owner: int) -> bool:
        board = state.board
        source = board.edges[source_id]

        # An opponent's piece does not turn the two ships it interrupts into
        # open ends. Keep the route topology intact for this check even though
        # that piece blocks extending through the intersection.
        for vertex in (source.a, source.b):
            building = board.buildings.get(vertex)
            knight = board.knights.get(vertex)
            foreign_piece = (
                building is not None and building.owner != owner
            ) or (
                knight is not None and knight.owner != owner
            )
            if (
                foreign_piece
                and self._owned_ship_degree(state, vertex, owner) >= 2
            ):
                return False

        # A shipping route between two of the player's buildings or knights is
        # closed, including when the candidate ship lies on one side of a loop.
        if self._ship_lies_on_own_anchor_path(state, source_id, owner):
            return False

        if any(
            self._is_open_ship_end(state, vertex, source_id, owner)
            for vertex in (source.a, source.b)
        ):
            return True

        return self._has_open_ship_cycle(state, source_id, owner)

    def _owned_ship_neighbors(
        self, state: GameState, vertex: str, owner: int
    ) -> list[tuple[str, str]]:
        neighbors: list[tuple[str, str]] = []
        for edge in state.board.incident_edges(vertex):
            route = state.board.routes.get(edge.id)
            if (
                route is not None
                and route.owner == owner
                and route.kind is RouteKind.SHIP
            ):
                neighbors.append((edge.id, edge.other(vertex)))
        return neighbors

    def _owned_ship_degree(self, state: GameState, vertex: str, owner: int) -> int:
        return len(self._owned_ship_neighbors(state, vertex, owner))

    def _ship_lies_on_own_anchor_path(
        self, state: GameState, source_id: str, owner: int
    ) -> bool:
        board = state.board
        anchors = {
            vertex
            for vertex, building in board.buildings.items()
            if building.owner == owner
        } | {
            vertex
            for vertex, knight in board.knights.items()
            if knight.owner == owner
        }
        if len(anchors) < 2:
            return False

        for start in anchors:
            stack = [(start, frozenset({start}), False)]
            while stack:
                vertex, visited, used_source = stack.pop()
                if vertex != start and vertex in anchors and used_source:
                    return True
                for edge_id, target in self._owned_ship_neighbors(
                    state, vertex, owner
                ):
                    if target in visited:
                        continue
                    stack.append(
                        (
                            target,
                            visited | {target},
                            used_source or edge_id == source_id,
                        )
                    )
        return False

    def _has_open_ship_cycle(
        self, state: GameState, source_id: str, owner: int
    ) -> bool:
        board = state.board
        source = board.edges[source_id]
        occupied = set(board.buildings) | set(board.knights)

        # Removing a cycle edge leaves an alternate simple path between its
        # endpoints. The FAQ permits every edge of a building-free circle, and
        # either edge bordering the sole settlement/city when a route returns
        # to that same building.
        stack = [(source.a, frozenset({source.a}))]
        while stack:
            vertex, visited = stack.pop()
            if vertex == source.b:
                cycle_occupants = visited & occupied
                if not cycle_occupants:
                    return True
                if len(cycle_occupants) == 1:
                    anchor = next(iter(cycle_occupants))
                    building = board.buildings.get(anchor)
                    if (
                        anchor in (source.a, source.b)
                        and building is not None
                        and building.owner == owner
                    ):
                        return True
                continue
            for edge_id, target in self._owned_ship_neighbors(
                state, vertex, owner
            ):
                if edge_id == source_id or target in visited:
                    continue
                stack.append((target, visited | {target}))
        return False

    def _all_knights_connected_to_route(self, state: GameState, owner: int) -> bool:
        board = state.board
        return all(
            any(
                (route := board.routes.get(edge.id)) is not None and route.owner == owner
                for edge in board.incident_edges(vertex)
            )
            for vertex, knight in board.knights.items()
            if knight.owner == owner
        )

    def _is_open_ship_end(
        self, state: GameState, vertex: str, source_id: str, owner: int
    ) -> bool:
        board = state.board
        building = board.buildings.get(vertex)
        if building is not None and building.owner == owner:
            return False
        knight = board.knights.get(vertex)
        if knight is not None and knight.owner == owner:
            return False
        return self._owned_ship_degree(state, vertex, owner) == 1

    def _knight_destinations(self, state: GameState, source: str) -> set[str]:
        board = state.board
        owner = state.current_player
        visited = {source}
        frontier = [source]
        destinations: set[str] = set()
        while frontier:
            vertex = frontier.pop()
            for edge in board.incident_edges(vertex):
                route = board.routes.get(edge.id)
                if route is None or route.owner != owner:
                    continue
                target = edge.other(vertex)
                if target in visited:
                    continue
                visited.add(target)
                building = board.buildings.get(target)
                if building is not None and building.owner != owner:
                    continue
                knight = board.knights.get(target)
                if knight is not None and knight.owner != owner:
                    continue
                if building is None and knight is None:
                    destinations.add(target)
                frontier.append(target)
        return destinations

    def _chase_actions(self, state: GameState, knight_vertex: str) -> list[Action]:
        if not state.barbarians_have_attacked:
            return []
        board = state.board
        adjacent = {hex_.id for hex_ in board.adjacent_hexes(knight_vertex)}
        actions: list[Action] = []
        if board.robber_hex in adjacent:
            actions.extend(
                ChaseRobber(knight_vertex, hex_.id)
                for hex_ in board.hexes.values()
                if hex_.terrain not in (Terrain.SEA,) and hex_.id != board.robber_hex
            )
        if board.pirate_hex in adjacent:
            actions.extend(
                ChasePirate(knight_vertex, hex_.id)
                for hex_ in board.hexes.values()
                if hex_.terrain is Terrain.SEA and hex_.id != board.pirate_hex
            )
        return actions

    def _produce(self, state: GameState, number: int) -> None:
        board = state.board
        for hex_ in board.hexes.values():
            if hex_.number != number or hex_.id == board.robber_hex:
                continue
            if hex_.terrain is Terrain.GOLD:
                for vertex in hex_.vertices:
                    building = board.buildings.get(vertex)
                    if building is None:
                        continue
                    count = 1 if building.kind is BuildingKind.SETTLEMENT else 2
                    state.pending_gold_choices.extend([building.owner] * count)
                continue
            production = {
                Terrain.HILLS: (Resource.BRICK, None),
                Terrain.FOREST: (Resource.LUMBER, Commodity.PAPER),
                Terrain.PASTURE: (Resource.WOOL, Commodity.CLOTH),
                Terrain.FIELDS: (Resource.GRAIN, None),
                Terrain.MOUNTAINS: (Resource.ORE, Commodity.COIN),
            }.get(hex_.terrain)
            if production is None:
                continue
            resource, commodity = production
            for vertex in hex_.vertices:
                building = board.buildings.get(vertex)
                if building is None:
                    continue
                player = state.players[building.owner]
                if building.kind is BuildingKind.SETTLEMENT:
                    player.resources[resource] += 1
                elif commodity is None:
                    player.resources[resource] += 2
                else:
                    player.resources[resource] += 1
                    player.commodities[commodity] += 1

    def _finish_production(self, state: GameState) -> None:
        if state.pending_production_roll is None:
            raise AssertionError("production cannot finish without a recorded roll")
        number = state.pending_production_roll
        state.pending_production_roll = None
        self._produce(state, number)
        state.phase = TurnPhase.GOLD_CHOICE if state.pending_gold_choices else TurnPhase.ACTION

    def _resolve_barbarians(self, state: GameState) -> None:
        board = state.board
        state.barbarians_have_attacked = True
        city_count = sum(
            building.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)
            for building in board.buildings.values()
        )
        strengths = [0 for _ in state.players]
        for knight in board.knights.values():
            if knight.active:
                strengths[knight.owner] += int(knight.level)

        if sum(strengths) >= city_count:
            best = max(strengths, default=0)
            defenders = [
                player_id
                for player_id, strength in enumerate(strengths)
                if strength == best and strength > 0
            ]
            if len(defenders) == 1:
                state.players[defenders[0]].defender_points += 1
            elif defenders:
                for player_id in defenders:
                    state.players[player_id].pending_progress_draws += 1
        else:
            vulnerable: dict[int, list[str]] = {}
            for vertex, building in board.buildings.items():
                if building.kind is BuildingKind.CITY:
                    vulnerable.setdefault(building.owner, []).append(vertex)
            if vulnerable:
                least = min(strengths[player_id] for player_id in vulnerable)
                for player_id in vulnerable:
                    if strengths[player_id] == least:
                        state.pending_city_losses.append(player_id)

        for knight in board.knights.values():
            knight.active = False
        state.barbarian_distance = state.barbarian_start_distance
