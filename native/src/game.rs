use crate::ck::{CkState, MATERIALS, all_counts, all_resources, material_all, ordered};
use crate::rng::PythonRandom;
use crate::seafarers::SeaState;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) const RES: [&str; 5] = ["BRICK", "LUMBER", "WOOL", "GRAIN", "ORE"];
const ROAD: [usize; 5] = [1, 1, 0, 0, 0];
const SETTLEMENT: [usize; 5] = [1, 1, 1, 1, 0];
const CITY: [usize; 5] = [0, 0, 0, 2, 3];
const DEVELOPMENT: [usize; 5] = [0, 0, 1, 1, 1];

pub(crate) fn material(name: &Value) -> Result<usize, String> {
    RES.iter()
        .position(|r| name.as_str() == Some(r))
        .ok_or("unknown resource".into())
}
pub(crate) fn resources(cards: &[usize; 5]) -> Value {
    let mut result = serde_json::Map::new();
    for (r, n) in RES.iter().zip(cards) {
        result.insert((*r).into(), json!(n));
    }
    Value::Object(result)
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Edge {
    pub id: String,
    pub a: usize,
    pub b: usize,
    pub road: bool,
    pub ship: bool,
}
impl Edge {
    pub(crate) fn other(&self, v: usize) -> usize {
        if v == self.a { self.b } else { self.a }
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Hex {
    pub id: String,
    pub terrain: String,
    pub number: Option<usize>,
    pub vertices: Vec<usize>,
}
impl Hex {
    pub(crate) fn resource(&self) -> Option<usize> {
        match self.terrain.as_str() {
            "HILLS" => Some(0),
            "FOREST" => Some(1),
            "PASTURE" => Some(2),
            "FIELDS" => Some(3),
            "MOUNTAINS" => Some(4),
            _ => None,
        }
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Port {
    pub id: String,
    pub vertices: Vec<usize>,
    pub ratio: usize,
    pub resource: Option<usize>,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Board {
    pub vertices: Vec<String>,
    pub edges: Vec<Edge>,
    pub hexes: Vec<Hex>,
    pub ports: Vec<Port>,
    #[serde(skip)]
    pub incident: Vec<Vec<usize>>,
    #[serde(skip)]
    pub vertex_index: HashMap<String, usize>,
    #[serde(skip)]
    pub edge_index: HashMap<String, usize>,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Player {
    pub name: String,
    pub is_bot: bool,
    pub resources: [usize; 5],
    pub development: Vec<String>,
    pub new_development: Vec<String>,
    pub played_knights: usize,
    pub commodities: [usize; 3],
    pub improvements: [usize; 3],
    pub progress: Vec<String>,
    pub defender: usize,
    pub progress_vp: usize,
    pub fleet: Option<usize>,
    pub home: bool,
    pub home_islands: Vec<String>,
    pub settled_islands: Vec<String>,
    pub island_points: usize,
}
impl Player {
    pub(crate) fn hand(&self) -> usize {
        self.resources.iter().sum::<usize>() + self.commodities.iter().sum::<usize>()
    }
    pub(crate) fn has(&self, cost: &[usize; 5]) -> bool {
        self.resources.iter().zip(cost).all(|(a, b)| a >= b)
    }
}
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Building {
    pub owner: usize,
    pub city: bool,
}
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Route {
    pub owner: usize,
    pub built_turn: i64,
    pub ship: bool,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Trade {
    pub id: usize,
    pub from: usize,
    pub to: Value,
    pub give: [usize; 8],
    pub receive: [usize; 8],
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Game {
    pub board: Arc<Board>,
    pub sea: SeaState,
    pub ck: CkState,
    pub initial_view: Arc<String>,
    pub rng: PythonRandom,
    pub players: Vec<Player>,
    pub bank: [usize; 5],
    pub deck: Vec<String>,
    pub buildings: Vec<Option<Building>>,
    pub routes: Vec<Option<Route>>,
    /// Vertices/edges in the order their pieces were placed: the Python engine's
    /// `board.buildings`/`board.routes` dict order, which its views expose and
    /// policies iterate. A city upgrade keeps its place; a moved ship re-enters
    /// at the end, as `dict.pop` + insert does. Missing in older snapshots,
    /// which then fall back to index order.
    #[serde(default)]
    pub building_order: Vec<usize>,
    #[serde(default)]
    pub route_order: Vec<usize>,
    pub phase: String,
    pub current_player: usize,
    pub actors: Vec<usize>,
    pub turn: usize,
    pub setup_order: Vec<usize>,
    pub setup_index: usize,
    pub pending_setup: Option<usize>,
    pub last_roll: Option<[usize; 2]>,
    pub roll_counts: [usize; 11],
    pub robber: Option<usize>,
    pub winner: Option<usize>,
    pub longest_owner: Option<usize>,
    pub army_owner: Option<usize>,
    pub played_development: bool,
    pub moved_ship: bool,
    pub free_kind: Option<bool>,
    pub free_routes: usize,
    pub resume_phase: String,
    pub victims: Vec<usize>,
    pub pending_token: Option<String>,
    pub trade: Option<Trade>,
    pub next_trade_id: usize,
    pub target: usize,
    pub friendly: bool,
    pub domestic: bool,
    pub turn_rule: String,
    pub normal_player: usize,
    pub special: bool,
    pub log: Vec<Arc<str>>,
    /// Each player's longest route, refreshed with the awards after every
    /// action. Derived and never serialized; views compute it when absent.
    #[serde(skip)]
    pub route_lengths: Option<Vec<usize>>,
}

impl Game {
    pub fn load(data: &str) -> Result<Self, String> {
        let mut game: Self = serde_json::from_str(data).map_err(|e| e.to_string())?;
        game.rng.validate()?;
        for (order, pieces) in [
            (
                &mut game.building_order,
                game.buildings
                    .iter()
                    .map(Option::is_some)
                    .collect::<Vec<_>>(),
            ),
            (
                &mut game.route_order,
                game.routes.iter().map(Option::is_some).collect::<Vec<_>>(),
            ),
        ] {
            let placed = pieces.iter().filter(|p| **p).count();
            if order.is_empty() && placed > 0 {
                *order = (0..pieces.len()).filter(|i| pieces[*i]).collect();
            }
            let mut seen = vec![false; pieces.len()];
            if order.len() != placed
                || order.iter().any(|i| {
                    *i >= pieces.len() || !pieces[*i] || std::mem::replace(&mut seen[*i], true)
                })
            {
                return Err("piece order does not match the placed pieces".into());
            }
        }
        // Internal snapshot boundary for initialized games and host edits.
        // Validate indices before any rule or observation can use them.
        let initial: Value = serde_json::from_str(&game.initial_view).map_err(|e| e.to_string())?;
        let n = game.players.len();
        if !(3..=6).contains(&n)
            || initial["players"].as_array().is_none_or(|p| p.len() != n)
            || !initial["you"].is_object()
            || !initial["scenario"].is_object()
            || game.current_player >= n
            || game.normal_player >= n
            || game.actors.iter().any(|p| *p >= n)
            || !(5..=30).contains(&game.target)
            || !["paired", "classic"].contains(&game.turn_rule.as_str())
            || (game.turn_rule == "classic" && n < 5)
            || game.winner.is_some_and(|p| p >= n)
            || game.longest_owner.is_some_and(|p| p >= n)
            || game.army_owner.is_some_and(|p| p >= n)
            || game.setup_order.len() != 2 * n
            || game.setup_order.iter().any(|p| *p >= n)
            || game.setup_index > game.setup_order.len()
            || (game.phase.starts_with("setup_") && game.setup_index == game.setup_order.len())
            || game
                .last_roll
                .is_some_and(|dice| dice.iter().any(|d| !(1..=6).contains(d)))
            || game
                .pending_token
                .as_deref()
                .is_some_and(|t| !["robber", "pirate"].contains(&t))
            || ![
                "setup_settlement",
                "setup_route",
                "roll",
                "discard",
                "move_token",
                "steal",
                "choose_gold",
                "choose_aqueduct",
                "choose_city_loss",
                "choose_progress",
                "discard_progress",
                "retreat_knight",
                "progress_choice",
                "trade_response",
                "action",
                "road_building",
                "game_over",
            ]
            .contains(&game.phase.as_str())
        {
            return Err("invalid CATAN state".into());
        }
        if game.sea.islands.len() != game.board.vertices.len()
            || game.sea.pirate.is_some_and(|h| h >= game.board.hexes.len())
            || game.sea.fog.keys().any(|h| *h >= game.board.hexes.len())
            || game
                .sea
                .discovered
                .iter()
                .any(|h| !game.sea.fog.contains_key(h))
            || game.sea.gold_actors.iter().any(|p| *p >= n)
        {
            return Err("invalid Seafarers state".into());
        }
        if (game.phase == "trade_response" && game.trade.is_none())
            || (game.phase == "choose_gold"
                && (game.sea.gold.is_empty()
                    || game.actors.iter().any(|p| !game.sea.gold.contains_key(p))))
            || (game.phase == "choose_progress" && game.ck.pending_progress.is_empty())
            || (game.phase == "choose_city_loss" && game.ck.city_losses.is_empty())
            || (game.phase == "retreat_knight" && game.ck.retreat.is_none())
            || (game.phase == "progress_choice" && game.ck.choice.is_none())
            || game.ck.choice.as_ref().is_some_and(|c| {
                (c.kind == "deserter_place" && c.removed.is_none())
                    || (c.kind == "commercial_return" && c.offered.is_none())
            })
        {
            return Err("missing pending phase state".into());
        }
        let board = Arc::make_mut(&mut game.board);
        if board.vertices.len() > 1024
            || board.edges.len() > 1536
            || board.vertices.is_empty()
            || game.buildings.len() != board.vertices.len()
            || game.routes.len() != board.edges.len()
        {
            return Err("invalid board".into());
        }
        board.incident = vec![vec![]; board.vertices.len()];
        for (i, v) in board.vertices.iter().enumerate() {
            if board.vertex_index.insert(v.clone(), i).is_some() {
                return Err("duplicate vertex".into());
            }
        }
        for (i, e) in board.edges.iter().enumerate() {
            if e.a >= board.vertices.len()
                || e.b >= board.vertices.len()
                || e.a == e.b
                || board.edge_index.insert(e.id.clone(), i).is_some()
            {
                return Err("invalid edge".into());
            }
            board.incident[e.a].push(i);
            board.incident[e.b].push(i);
        }
        for h in &board.hexes {
            if h.vertices.iter().any(|v| *v >= board.vertices.len())
                || ![
                    "HILLS",
                    "FOREST",
                    "PASTURE",
                    "FIELDS",
                    "MOUNTAINS",
                    "DESERT",
                    "SEA",
                    "GOLD",
                ]
                .contains(&h.terrain.as_str())
                || h.number.is_some_and(|v| !(2..=12).contains(&v) || v == 7)
            {
                return Err("invalid base hex".into());
            }
        }
        if game.robber.is_some_and(|h| h >= board.hexes.len())
            || board.ports.iter().any(|p| {
                p.vertices.iter().any(|v| *v >= board.vertices.len())
                    || p.resource.is_some_and(|r| r >= 5)
                    || !(2..=3).contains(&p.ratio)
            })
            || game.buildings.iter().flatten().any(|b| b.owner >= n)
            || game.routes.iter().flatten().any(|r| r.owner >= n)
            || game.players.iter().any(|p| {
                p.resources.iter().chain(&p.commodities).any(|n| *n > 144)
                    || p.improvements.iter().any(|n| *n > 5)
                    || p.fleet.is_some_and(|r| r >= 8)
            })
            || (0..n).any(|p| {
                game.routes
                    .iter()
                    .flatten()
                    .filter(|r| r.owner == p)
                    .count()
                    > 30
            })
            || game
                .pending_setup
                .is_some_and(|v| v >= board.vertices.len())
            || game.victims.iter().any(|p| *p >= n)
            || game.sea.gold.keys().any(|p| *p >= n)
            || game.ck.knights.len() != board.vertices.len()
            || game
                .ck
                .knights
                .iter()
                .flatten()
                .any(|k| k.owner >= n || k.level == 0 || k.level > 3)
            || game.ck.walls.iter().any(|v| *v >= board.vertices.len())
            || game.ck.metro.keys().any(|v| *v >= board.vertices.len())
            || game.ck.metro.values().any(|t| *t >= 3)
            || game
                .ck
                .knight_order
                .iter()
                .any(|v| *v >= board.vertices.len() || game.ck.knights[*v].is_none())
            || game
                .ck
                .knight_order
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != game.ck.knight_order.len()
            || game.ck.knight_order.len() != game.ck.knights.iter().flatten().count()
            || game
                .ck
                .merchant
                .as_ref()
                .is_some_and(|m| m.owner >= n || m.resource >= 5 || m.hex >= board.hexes.len())
            || game
                .ck
                .city_losses
                .iter()
                .chain(&game.ck.progress_discards)
                .chain(&game.ck.aqueduct)
                .chain(&game.ck.harbor)
                .any(|p| *p >= n)
            || game
                .ck
                .pending_progress
                .iter()
                .any(|(p, t)| *p >= n || t.is_some_and(|t| t >= 3))
            || game.ck.retreat.as_ref().is_some_and(|r| {
                r.owner >= n
                    || r.resume_player >= n
                    || r.origin >= board.vertices.len()
                    || r.knight.owner != r.owner
                    || !(1..=3).contains(&r.knight.level)
            })
            || game.ck.choice.as_ref().is_some_and(|c| {
                c.actor >= n
                    || c.queue.is_empty()
                    || c.queue.iter().any(|p| *p >= n)
                    || c.offered.is_some_and(|r| r >= 8)
                    || c.removed
                        .is_some_and(|k| k.owner >= n || !(1..=3).contains(&k.level))
            })
            || game.trade.as_ref().is_some_and(|t| {
                t.from >= n
                    || t.to.as_u64().is_some_and(|p| p >= n as u64)
                    || (!t.to.is_u64() && t.to.as_str() != Some("all"))
                    || t.give.iter().chain(&t.receive).any(|n| *n > 144)
            })
        {
            return Err("invalid state indices or supplies".into());
        }
        Ok(game)
    }

    pub(crate) fn vertex(&self, a: &Value) -> Result<usize, String> {
        a["vertex"]
            .as_str()
            .and_then(|v| self.board.vertex_index.get(v))
            .copied()
            .ok_or("unknown vertex".into())
    }
    pub(crate) fn edge(&self, a: &Value) -> Result<usize, String> {
        a["edge"]
            .as_str()
            .and_then(|v| self.board.edge_index.get(v))
            .copied()
            .ok_or("unknown edge".into())
    }
    pub(crate) fn route_at(&self, pid: usize, v: usize) -> bool {
        self.board.incident[v]
            .iter()
            .any(|e| self.routes[*e].is_some_and(|r| r.owner == pid))
    }
    pub(crate) fn settle(&self, pid: usize, v: usize, setup: bool) -> bool {
        self.sea.islands[v]
            .as_ref()
            .is_some_and(|region| !setup || self.sea.start_islands.contains(region))
            && self.buildings[v].is_none()
            && self.ck.knights[v].is_none()
            && self.board.incident[v]
                .iter()
                .all(|e| self.buildings[self.board.edges[*e].other(v)].is_none())
            && (setup || self.route_at(pid, v))
    }
    pub(crate) fn owned_ports(&self, pid: usize) -> impl Iterator<Item = &Port> {
        self.board.ports.iter().filter(move |p| {
            p.vertices
                .iter()
                .any(|v| self.buildings[*v].is_some_and(|b| b.owner == pid))
        })
    }
    pub(crate) fn rate(&self, pid: usize, resource: usize) -> usize {
        if self.players[pid].fleet == Some(resource)
            || (resource >= 5 && self.players[pid].improvements[1] >= 3)
            || self
                .ck
                .merchant
                .as_ref()
                .is_some_and(|m| m.owner == pid && m.resource == resource)
        {
            return 2;
        }
        if self.owned_ports(pid).any(|p| p.resource == Some(resource)) {
            2
        } else if self.owned_ports(pid).any(|p| p.resource.is_none()) {
            3
        } else {
            4
        }
    }
    pub(crate) fn dev_actions(&self, pid: usize) -> Vec<Value> {
        if self.played_development {
            return vec![];
        }
        let cards = &self.players[pid].development;
        let mut out = vec![];
        if cards.iter().any(|c| c == "KNIGHT") {
            out.push(json!({"type":"play_development","card":"KNIGHT"}));
        }
        if cards.iter().any(|c| c == "MONOPOLY") {
            for r in RES {
                out.push(json!({"type":"play_development","card":"MONOPOLY","resource":r}));
            }
        }
        if cards.iter().any(|c| c == "YEAR_OF_PLENTY") {
            if self.bank.iter().sum::<usize>() == 1 {
                for (r, n) in self.bank.iter().enumerate() {
                    if *n > 0 {
                        out.push(json!({"type":"play_development","card":"YEAR_OF_PLENTY","resources":[RES[r]]}));
                    }
                }
            } else {
                for (a, _) in RES.iter().enumerate() {
                    for (b, _) in RES.iter().enumerate() {
                        if self.bank[a] >= if a == b { 2 } else { 1 } && self.bank[b] >= 1 {
                            out.push(json!({"type":"play_development","card":"YEAR_OF_PLENTY","resources":[RES[a],RES[b]]}));
                        }
                    }
                }
            }
        }
        if cards.iter().any(|c| c == "ROAD_BUILDING") {
            out.push(json!({"type":"play_development","card":"ROAD_BUILDING"}));
        }
        out
    }
    pub(crate) fn classic(&self) -> bool {
        self.turn_rule == "classic" && self.special
    }

    pub fn legal_actions(&self, pid: usize) -> Vec<Value> {
        if self.winner.is_some() {
            return vec![];
        }
        if self.phase == "trade_response" && self.trade.as_ref().is_some_and(|t| t.from == pid) {
            return vec![json!({"type":"cancel_trade","id":self.trade.as_ref().unwrap().id})];
        }
        if !self.actors.contains(&pid) {
            return vec![];
        }
        let p = &self.players[pid];
        match self.phase.as_str() {
            "setup_settlement" => (0..self.board.vertices.len())
                .filter(|v| self.settle(pid, *v, true))
                .map(|v| json!({"type":"setup_settlement","vertex":self.board.vertices[v]}))
                .collect(),
            "setup_route" => {
                let mut result = vec![];
                if let Some(v) = self.pending_setup {
                    for e in &self.board.incident[v] {
                        for ship in [false, true] {
                            if self.place_route_kind(pid, *e, ship, true, None) {
                                result.push(json!({"type":"setup_route","edge":self.board.edges[*e].id,"kind":if ship {"SHIP"} else {"ROAD"}}));
                            }
                        }
                    }
                }
                result
            }
            "roll" => {
                let mut a = vec![json!({"type":"roll"})];
                a.extend(self.card_actions(pid, true));
                a
            }
            "discard" => vec![json!({"type":"discard","count":p.hand()/2})],
            "move_token" => self.token_actions(pid),
            "choose_gold" => vec![
                json!({"type":"choose_gold","count":self.sea.gold[&pid].min(self.bank.iter().sum())}),
            ],
            "steal" => self
                .victims
                .iter()
                .map(|v| json!({"type":"steal","victim":v}))
                .collect(),
            "trade_response" => {
                let t = self.trade.as_ref().unwrap();
                let mut a = vec![];
                if (0..8).all(|r| self.hand_material(pid, r) >= t.receive[r]) {
                    a.push(json!({"type":"accept_trade","id":t.id}));
                }
                a.push(json!({"type":"reject_trade","id":t.id}));
                a
            }
            "action" | "road_building" => {
                let mut a = vec![];
                for (ship, cost) in [(false, ROAD), (true, [0, 1, 1, 0, 0])] {
                    if (self.phase == "road_building"
                        && self.free_kind.is_none_or(|kind| kind == ship))
                        || (self.phase == "action" && p.has(&cost))
                    {
                        for e in 0..self.board.edges.len() {
                            if self.place_route_kind(pid, e, ship, false, None) {
                                a.push(json!({"type":"build_route","edge":self.board.edges[e].id,"kind":if ship {"SHIP"} else {"ROAD"}}));
                            }
                        }
                    }
                }
                if self.phase == "road_building" {
                    a.push(json!({"type":"finish_road_building"}));
                    return a;
                }
                if !self.moved_ship && !self.classic() {
                    for (source, route) in self.routes.iter().enumerate() {
                        if route.is_some_and(|r| {
                            r.owner == pid && r.ship && r.built_turn != self.turn as i64
                        }) && self.ship_open(source, pid)
                        {
                            for target in 0..self.routes.len() {
                                if self.ship_move(pid, source, target) {
                                    a.push(json!({"type":"move_ship","from_edge":self.board.edges[source].id,"to_edge":self.board.edges[target].id}));
                                }
                            }
                        }
                    }
                }
                if p.has(&SETTLEMENT)
                    && self
                        .buildings
                        .iter()
                        .flatten()
                        .filter(|b| b.owner == pid && !b.city)
                        .count()
                        < 5
                {
                    for v in 0..self.board.vertices.len() {
                        if self.settle(pid, v, false) {
                            a.push(
                                json!({"type":"build_settlement","vertex":self.board.vertices[v]}),
                            );
                        }
                    }
                }
                if p.has(&CITY)
                    && self
                        .buildings
                        .iter()
                        .flatten()
                        .filter(|b| b.owner == pid && b.city)
                        .count()
                        < 4
                {
                    for (v, b) in self.buildings.iter().enumerate() {
                        if b.is_some_and(|b| b.owner == pid && !b.city) {
                            a.push(json!({"type":"build_city","vertex":self.board.vertices[v]}));
                        }
                    }
                }
                if !self.ck.enabled && !self.deck.is_empty() && p.has(&DEVELOPMENT) {
                    a.push(json!({"type":"buy_development"}));
                }
                if !self.classic() {
                    a.extend(self.card_actions(pid, false));
                    for (give, _) in
                        MATERIALS
                            .iter()
                            .enumerate()
                            .take(if self.ck.enabled { 8 } else { 5 })
                    {
                        let ratio = self.rate(pid, give);
                        if self.hand_material(pid, give) >= ratio {
                            for (get, _) in MATERIALS.iter().enumerate().take(if self.ck.enabled {
                                8
                            } else {
                                5
                            }) {
                                if get != give && self.bank_material(get) > 0 {
                                    a.push(json!({"type":"maritime_trade","give":MATERIALS[give],"get":MATERIALS[get],"ratio":ratio}));
                                }
                            }
                        }
                    }
                }
                if !self.special && self.domestic {
                    a.push(json!({"type":"propose_trade","to":"all"}));
                    for other in 0..self.players.len() {
                        if other != pid {
                            a.push(json!({"type":"propose_trade","to":other}));
                        }
                    }
                }
                if self.ck.enabled {
                    a.extend(self.ck_actions(pid));
                }
                a.push(json!({"type":"end_turn"}));
                if self.classic() {
                    a.retain(|a| {
                        [
                            "build_route",
                            "build_settlement",
                            "build_city",
                            "buy_development",
                            "build_knight",
                            "activate_knight",
                            "promote_knight",
                            "build_wall",
                            "improve_city",
                            "end_turn",
                        ]
                        .contains(&a["type"].as_str().unwrap_or(""))
                    });
                }
                a
            }
            _ => self.ck_choices(pid),
        }
    }

    pub(crate) fn pay(&mut self, pid: usize, cost: &[usize; 5]) {
        for (r, n) in cost.iter().enumerate() {
            self.players[pid].resources[r] -= n;
            self.bank[r] += n;
        }
    }
    pub(crate) fn token_move(&mut self, pid: usize, resume: String) {
        self.resume_phase = resume;
        self.phase = "move_token".into();
        self.actors = vec![pid];
    }
    pub(crate) fn action_phase(&mut self) {
        self.phase = "action".into();
        self.actors = vec![self.current_player];
    }
    pub fn act(&mut self, pid: usize, a: &Value) -> Result<(), String> {
        if pid >= self.players.len() {
            return Err("invalid player".into());
        }
        let obj = a.as_object().ok_or("action must be an object")?;
        let kind = a["type"].as_str().ok_or("action requires a type")?;
        let variables: &[&str] = match kind {
            "discard" | "choose_gold" => &["resources"],
            "progress_choice" => &["cards"],
            "propose_trade" => &["give", "receive"],
            "maritime_trade" => &["count"],
            _ => &[],
        };
        let legal = self.legal_actions(pid);
        if !legal.iter().any(|t| {
            t.as_object()
                .unwrap()
                .iter()
                .all(|(k, v)| a.get(k) == Some(v))
                && obj
                    .keys()
                    .all(|k| t.get(k).is_some() || variables.contains(&k.as_str()))
        }) {
            return Err("action does not match an available template".into());
        }
        match kind {
            "setup_settlement" => {
                let v = self.vertex(a)?;
                self.buildings[v] = Some(Building {
                    owner: pid,
                    city: self.ck.enabled && self.setup_index >= self.players.len(),
                });
                self.building_order.push(v);
                self.players[pid].home = true;
                if let Some(region) = self.sea.islands[v].clone() {
                    let player = &mut self.players[pid];
                    for set in [&mut player.home_islands, &mut player.settled_islands] {
                        if !set.contains(&region) {
                            set.push(region.clone());
                            set.sort();
                        }
                    }
                }
                self.pending_setup = Some(v);
                if self.setup_index >= self.players.len() {
                    for h in &self.board.hexes {
                        if h.vertices.contains(&v)
                            && let Some(r) = h.resource()
                            && self.bank[r] > 0
                        {
                            self.bank[r] -= 1;
                            self.players[pid].resources[r] += 1;
                        }
                    }
                }
                self.phase = "setup_route".into();
                self.log.push(
                    format!(
                        "Player {} placed a {}.",
                        pid + 1,
                        if self.buildings[v].unwrap().city {
                            "city"
                        } else {
                            "settlement"
                        }
                    )
                    .into(),
                );
            }
            "setup_route" => {
                let e = self.edge(a)?;
                self.routes[e] = Some(Route {
                    owner: pid,
                    built_turn: -1,
                    ship: a["kind"] == "SHIP",
                });
                self.route_order.push(e);
                let gold = if a["kind"] == "SHIP" {
                    self.discover(pid, e)
                } else {
                    0
                };
                self.setup_index += 1;
                self.pending_setup = None;
                if self.setup_index == self.setup_order.len() {
                    self.current_player = self.setup_order[0];
                    self.phase = "roll".into();
                    self.log.push("Setup complete.".into());
                } else {
                    self.current_player = self.setup_order[self.setup_index];
                    self.phase = "setup_settlement".into();
                }
                self.actors = vec![self.current_player];
                if gold > 0 {
                    self.discovery_gold(pid, gold);
                }
            }
            "roll" => {
                let dice = [self.rng.below(6) + 1, self.rng.below(6) + 1];
                let event = if self.ck.enabled {
                    Some(self.rng.below(6))
                } else {
                    None
                };
                self.resolve_roll(pid, dice, event);
            }
            "discard" => {
                let c = all_counts(&a["resources"], self.ck.enabled)?;
                if c.iter().sum::<usize>() != self.players[pid].hand() / 2
                    || (0..8).any(|r| c[r] > self.hand_material(pid, r))
                {
                    return Err("must discard half owned hand".into());
                }
                for (r, n) in c.iter().enumerate() {
                    self.change_hand(pid, r, -(*n as i64));
                    self.change_bank(r, *n as i64);
                }
                self.actors.retain(|p| *p != pid);
                if self.actors.is_empty() {
                    if self.ck.enabled && !self.ck.attacked {
                        self.action_phase();
                    } else {
                        self.token_move(self.current_player, "action".into());
                    }
                }
            }
            "move_token" => {
                let h = self.hex_id(&a["hex"])?;
                let pirate = a["token"] == "pirate";
                self.pending_token = a["token"].as_str().map(String::from);
                if pirate {
                    self.sea.pirate = Some(h);
                } else {
                    self.robber = Some(h);
                }
                self.victims = self.token_victims(pid, h, pirate);
                self.log.push(
                    format!(
                        "Player {} moved the {}.",
                        pid + 1,
                        if pirate { "pirate" } else { "robber" }
                    )
                    .into(),
                );
                self.phase = if self.victims.is_empty() {
                    self.resume_phase.clone()
                } else {
                    "steal".into()
                };
                self.actors = vec![pid];
            }
            "choose_gold" => {
                self.choose_gold(pid, a)?;
            }
            "move_ship" => {
                let source = self.edge_named(&a["from_edge"])?;
                let target = self.edge_named(&a["to_edge"])?;
                self.routes[target] = self.routes[source].take();
                self.route_order.retain(|e| *e != source);
                self.route_order.push(target);
                self.moved_ship = true;
                let gold = self.discover(pid, target);
                if gold > 0 {
                    self.discovery_gold(pid, gold);
                }
            }
            "steal" => {
                let victim = a["victim"].as_u64().ok_or("invalid victim")? as usize;
                self.steal_material(pid, victim);
                self.log.push(
                    format!(
                        "Player {} stole a card from Player {}.",
                        pid + 1,
                        victim + 1
                    )
                    .into(),
                );
                self.victims.clear();
                self.phase = self.resume_phase.clone();
                self.actors = vec![pid];
            }
            "build_route" => {
                let e = self.edge(a)?;
                if self.phase == "road_building" {
                    self.free_routes -= 1;
                } else {
                    self.pay(
                        pid,
                        &if a["kind"] == "SHIP" {
                            [0, 1, 1, 0, 0]
                        } else {
                            ROAD
                        },
                    );
                }
                self.routes[e] = Some(Route {
                    owner: pid,
                    built_turn: self.turn as i64,
                    ship: a["kind"] == "SHIP",
                });
                self.route_order.push(e);
                let gold = if a["kind"] == "SHIP" {
                    self.discover(pid, e)
                } else {
                    0
                };
                if self.phase == "road_building"
                    && (self.free_routes == 0
                        || !self
                            .legal_actions(pid)
                            .iter()
                            .any(|x| x["type"] == "build_route"))
                {
                    self.phase = self.resume_phase.clone();
                    self.free_kind = None;
                }
                if gold > 0 {
                    self.discovery_gold(pid, gold);
                }
            }
            "finish_road_building" => {
                self.free_routes = 0;
                self.free_kind = None;
                self.phase = self.resume_phase.clone();
            }
            "build_settlement" => {
                let v = self.vertex(a)?;
                self.pay(pid, &SETTLEMENT);
                self.settle_island(pid, v);
                self.buildings[v] = Some(Building {
                    owner: pid,
                    city: false,
                });
                self.building_order.push(v);
            }
            "build_city" => {
                let v = self.vertex(a)?;
                self.pay(pid, &CITY);
                self.buildings[v].as_mut().unwrap().city = true;
            }
            "buy_development" => {
                self.pay(pid, &DEVELOPMENT);
                self.players[pid]
                    .new_development
                    .push(self.deck.pop().unwrap());
                self.log
                    .push(format!("Player {} bought a development card.", pid + 1).into());
            }
            "play_development" => {
                let card = a["card"].as_str().unwrap();
                let position = self.players[pid]
                    .development
                    .iter()
                    .position(|c| c == card)
                    .unwrap();
                self.players[pid].development.remove(position);
                self.played_development = true;
                let name = match card {
                    "KNIGHT" => "Knight",
                    "MONOPOLY" => "Monopoly",
                    "YEAR_OF_PLENTY" => "Year Of Plenty",
                    _ => "Road Building",
                };
                self.log
                    .push(format!("Player {} played {}.", pid + 1, name).into());
                match card {
                    "KNIGHT" => {
                        self.players[pid].played_knights += 1;
                        self.token_move(pid, self.phase.clone());
                    }
                    "MONOPOLY" => {
                        let r = material(&a["resource"])?;
                        for p in 0..self.players.len() {
                            if p != pid {
                                self.players[pid].resources[r] += self.players[p].resources[r];
                                self.players[p].resources[r] = 0;
                            }
                        }
                    }
                    "YEAR_OF_PLENTY" => {
                        for name in a["resources"].as_array().unwrap() {
                            let r = material(name)?;
                            self.bank[r] -= 1;
                            self.players[pid].resources[r] += 1;
                        }
                    }
                    "ROAD_BUILDING" => {
                        // Python also includes its unused 15 ship pieces in this
                        // count on Base maps; keep exact trace compatibility.
                        self.free_routes = 2;
                        self.resume_phase = self.phase.clone();
                        self.phase = "road_building".into();
                    }
                    _ => unreachable!(),
                }
            }
            "maritime_trade" => {
                let give = material_all(&a["give"])?;
                let get = material_all(&a["get"])?;
                let n = a
                    .get("count")
                    .unwrap_or(&json!(1))
                    .as_u64()
                    .filter(|n| *n > 0 && *n <= 24)
                    .ok_or("trade count must be positive integer")?
                    as usize;
                let cost = self.rate(pid, give) * n;
                if self.bank_material(get) < n || self.hand_material(pid, give) < cost {
                    return Err("insufficient hand or bank cards".into());
                }
                self.change_hand(pid, give, -(cost as i64));
                self.change_bank(give, cost as i64);
                self.change_bank(get, -(n as i64));
                self.change_hand(pid, get, n as i64);
            }
            "propose_trade" => {
                let give = all_counts(&a["give"], self.ck.enabled)?;
                let receive = all_counts(&a["receive"], self.ck.enabled)?;
                if give.iter().sum::<usize>() == 0
                    || receive.iter().sum::<usize>() == 0
                    || (0..8).any(|r| give[r] > 0 && receive[r] > 0)
                    || (0..8).any(|r| give[r] > self.hand_material(pid, r))
                {
                    return Err("invalid trade bundles".into());
                }
                let to = a["to"].clone();
                self.actors = if to == "all" {
                    (0..self.players.len()).filter(|p| *p != pid).collect()
                } else {
                    vec![to.as_u64().unwrap() as usize]
                };
                self.trade = Some(Trade {
                    id: self.next_trade_id,
                    from: pid,
                    to,
                    give,
                    receive,
                });
                self.next_trade_id += 1;
                self.phase = "trade_response".into();
            }
            "accept_trade" => {
                let t = self.trade.clone().unwrap();
                if (0..8).any(|r| {
                    t.give[r] > self.hand_material(t.from, r)
                        || t.receive[r] > self.hand_material(pid, r)
                }) {
                    return Err("trade cards unavailable".into());
                }
                for r in 0..8 {
                    let delta = t.receive[r] as i64 - t.give[r] as i64;
                    self.change_hand(t.from, r, delta);
                    self.change_hand(pid, r, -delta);
                }
                self.log
                    .push(format!("Players {} and {} traded.", t.from + 1, pid + 1).into());
                self.trade = None;
                self.action_phase();
            }
            "cancel_trade" => {
                self.trade = None;
                self.action_phase();
                self.log
                    .push(format!("Player {} cancelled their trade offer.", pid + 1).into());
            }
            "reject_trade" => {
                self.actors.retain(|p| *p != pid);
                if self.actors.is_empty() {
                    self.trade = None;
                    self.action_phase();
                }
            }
            "end_turn" => {
                self.free_routes = 0;
                if self.ck.enabled && self.players[pid].progress.len() > 4 {
                    self.ck.progress_discards = vec![pid];
                    self.ck.end_turn = true;
                    self.phase = "discard_progress".into();
                    self.actors = vec![pid];
                } else {
                    self.complete_turn(pid);
                }
            }
            _ => {
                self.ck_act(pid, a)?;
            }
        }
        self.update_awards();
        if !self.classic() && self.score(self.current_player, true) >= self.target {
            self.winner = Some(self.current_player);
            self.phase = "game_over".into();
            self.actors.clear();
            self.log
                .push(format!("Player {} won the game.", self.current_player + 1).into());
        }
        // Logs are a presentation history, so bound native room storage. The
        // last 100 entries match the existing browser projection exactly.
        if self.log.len() > 100 {
            self.log.drain(..self.log.len() - 100);
        }
        Ok(())
    }

    pub(crate) fn complete_turn(&mut self, pid: usize) {
        let p = &mut self.players[pid];
        p.development.append(&mut p.new_development);
        self.players[pid].fleet = None;
        self.ck.harbor.clear();
        let n = self.players.len();
        if self.turn_rule == "classic" && (!self.special || (pid + 1) % n != self.normal_player) {
            if !self.special {
                self.normal_player = pid;
            }
            self.current_player = (pid + 1) % n;
            self.special = true;
            self.phase = "action".into();
            self.log.push(
                format!(
                    "Player {} begins classic special building (Beta).",
                    self.current_player + 1
                )
                .into(),
            );
        } else if n >= 5 && self.turn_rule == "paired" && !self.special {
            self.normal_player = pid;
            self.current_player = (pid + 3) % n;
            self.special = true;
            self.phase = "action".into();
            self.log.push(
                format!(
                    "Player {} begins their paired special turn (bank trades only).",
                    self.current_player + 1
                )
                .into(),
            );
        } else {
            let anchor = if self.special {
                self.normal_player
            } else {
                pid
            };
            self.current_player = (anchor + 1) % n;
            self.normal_player = self.current_player;
            self.special = false;
            self.phase = "roll".into();
            self.last_roll = None;
        }
        self.turn += 1;
        self.resume_phase = "action".into();
        self.played_development = false;
        self.moved_ship = false;
        self.actors = vec![self.current_player];
    }

    pub fn longest(&self, pid: usize) -> usize {
        fn walk(
            g: &Game,
            pid: usize,
            v: usize,
            used: u32,
            previous: Option<bool>,
            bits: &HashMap<usize, u32>,
            cache: &mut HashMap<(usize, u32, Option<bool>), usize>,
        ) -> usize {
            if used != 0
                && (g.buildings[v].is_some_and(|b| b.owner != pid)
                    || g.ck.knights[v].is_some_and(|k| k.owner != pid))
            {
                return 0;
            }
            if let Some(best) = cache.get(&(v, used, previous)) {
                return *best;
            }
            let mut best = 0;
            for e in &g.board.incident[v] {
                if let Some(bit) = bits.get(e) {
                    let route = g.routes[*e].unwrap();
                    if used & bit != 0
                        || (previous.is_some_and(|k| k != route.ship)
                            && !g.buildings[v].is_some_and(|b| b.owner == pid))
                    {
                        continue;
                    }
                    best = best.max(
                        1 + walk(
                            g,
                            pid,
                            g.board.edges[*e].other(v),
                            used | bit,
                            Some(route.ship),
                            bits,
                            cache,
                        ),
                    );
                }
            }
            cache.insert((v, used, previous), best);
            best
        }
        let bits: HashMap<_, _> = self
            .routes
            .iter()
            .enumerate()
            .filter(|(_, r)| r.is_some_and(|r| r.owner == pid))
            .enumerate()
            .map(|(i, (e, _))| (e, 1u32 << i))
            .collect();
        let mut cache = HashMap::new();
        (0..self.board.vertices.len())
            .filter(|v| self.route_at(pid, *v))
            .map(|v| walk(self, pid, v, 0, None, &bits, &mut cache))
            .max()
            .unwrap_or(0)
    }
    pub(crate) fn update_awards(&mut self) {
        fn owner(values: &[usize], minimum: usize, current: Option<usize>) -> Option<usize> {
            let max = values.iter().copied().max().unwrap_or(0);
            let leaders: Vec<_> = values
                .iter()
                .enumerate()
                .filter(|(_, n)| **n == max && **n >= minimum)
                .map(|(p, _)| p)
                .collect();
            if current.is_some_and(|p| leaders.contains(&p)) {
                current
            } else if leaders.len() == 1 {
                Some(leaders[0])
            } else {
                None
            }
        }
        let lengths: Vec<usize> = (0..self.players.len()).map(|p| self.longest(p)).collect();
        self.longest_owner = owner(&lengths, 5, self.longest_owner);
        self.route_lengths = Some(lengths);
        self.army_owner = owner(
            &self
                .players
                .iter()
                .map(|p| p.played_knights)
                .collect::<Vec<_>>(),
            3,
            self.army_owner,
        );
    }
    pub(crate) fn breakdown(&self, pid: usize) -> Value {
        json!({"Buildings":self.buildings.iter().enumerate().filter_map(|(v,b)|b.filter(|b|b.owner==pid).map(|b|if self.ck.metro.contains_key(&v) {4} else if b.city {2} else {1})).sum::<usize>(),
               "New island bonus":self.players[pid].island_points,"Longest Road":if self.longest_owner==Some(pid) {2} else {0},"Largest Army":if self.army_owner==Some(pid) {2} else {0},
               "Defender of Catan":self.players[pid].defender,"Progress cards":self.players[pid].progress_vp,"Merchant":usize::from(self.ck.merchant.as_ref().is_some_and(|m|m.owner==pid))})
    }
    pub fn score(&self, pid: usize, reveal: bool) -> usize {
        self.breakdown(pid)
            .as_object()
            .unwrap()
            .values()
            .map(|v| v.as_u64().unwrap() as usize)
            .sum::<usize>()
            + if reveal {
                self.players[pid]
                    .development
                    .iter()
                    .chain(&self.players[pid].new_development)
                    .filter(|c| *c == "VICTORY_POINT")
                    .count()
            } else {
                0
            }
    }
    pub fn view(&self, pid: usize) -> Result<Value, String> {
        if pid >= self.players.len() {
            return Err("invalid player".into());
        }
        let mut v: Value = serde_json::from_str(&self.initial_view).map_err(|e| e.to_string())?;
        v["scenario"]["target_score"] = json!(self.target);
        v["phase"] = json!(self.phase);
        v["current_player"] = json!(self.current_player);
        v["acting_players"] = json!(self.actors);
        v["turn"] = json!(self.turn);
        v["paired_turn"] = if self.players.len() >= 5 && self.turn_rule == "paired" {
            json!({"normal_player":self.normal_player,"special_player":(self.normal_player+3)%self.players.len(),"is_special":self.special})
        } else {
            Value::Null
        };
        v["special_build"] = if self.turn_rule == "classic" {
            json!({"normal_player":self.normal_player,"is_special":self.special,"builder":self.current_player})
        } else {
            Value::Null
        };
        v["last_roll"] = json!(self.last_roll);
        v["winner"] = json!(self.winner);
        v["robber_hex"] = json!(self.robber.map(|i| &self.board.hexes[i].id));
        v["pirate_hex"] = json!(self.sea.pirate.map(|i| &self.board.hexes[i].id));
        v["bank"] = resources(&self.bank);
        v["development_deck_count"] = json!(self.deck.len());
        v["roll_stats"] = json!({"counts":ordered((2..=12).zip(self.roll_counts)),"total":self.roll_counts.iter().sum::<usize>()});
        v["buildings"] = ordered(self.building_order.iter().filter_map(|i| {
            self.buildings[*i].map(|b| {
                (
                    &self.board.vertices[*i],
                    json!({"owner":b.owner,"kind":if b.city {"CITY"} else {"SETTLEMENT"}}),
                )
            })
        }));
        v["routes"] = ordered(self.route_order.iter().filter_map(|i| {
            self.routes[*i].map(|r| {
                (
                    &self.board.edges[*i].id,
                    json!({"owner":r.owner,"kind":if r.ship {"SHIP"} else {"ROAD"}}),
                )
            })
        }));
        let route_lengths = self
            .route_lengths
            .clone()
            .unwrap_or_else(|| (0..self.players.len()).map(|p| self.longest(p)).collect());
        debug_assert!(
            route_lengths
                == (0..self.players.len())
                    .map(|p| self.longest(p))
                    .collect::<Vec<_>>()
        );
        for (i, p) in self.players.iter().enumerate() {
            let info = &mut v["players"][i];
            info["name"] = json!(p.name);
            info["is_bot"] = json!(p.is_bot);
            info["public_hand_count"] = json!(p.hand());
            info["development_count"] = json!(p.development.len() + p.new_development.len());
            info["played_knights"] = json!(p.played_knights);
            info["score"] = json!(self.score(i, i == pid || self.winner.is_some()));
            info["visible_score"] = json!(self.score(i, false));
            info["public_score_breakdown"] = self.breakdown(i);
            info["has_longest_route"] = json!(self.longest_owner == Some(i));
            info["longest_route"] = json!(route_lengths[i]);
            info["has_largest_army"] = json!(self.army_owner == Some(i));
        }
        let p = &self.players[pid];
        v["you"]["id"] = json!(pid);
        v["you"]["resources"] = resources(&p.resources);
        v["you"]["development_cards"] = json!(p.development);
        v["you"]["new_development_cards"] = json!(p.new_development);
        v["you"]["ports"] = json!(self.owned_ports(pid).map(|p|json!({"id":p.id,"vertices":p.vertices.iter().map(|v|&self.board.vertices[*v]).collect::<Vec<_>>(),"ratio":p.ratio,"resource":p.resource.map(|r|RES[r])})).collect::<Vec<_>>());
        v["legal_actions"] = json!(self.legal_actions(pid));
        v["pending_trade"] = self.trade.as_ref().map(|t|json!({"id":t.id,"from":t.from,"to":t.to,"give":all_resources(&t.give),"receive":all_resources(&t.receive)})).unwrap_or(Value::Null);
        v["log"] = json!(self.log);
        self.ck_view(&mut v, pid);
        Ok(v)
    }
}
