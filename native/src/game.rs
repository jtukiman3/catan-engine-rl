use crate::rng::PythonRandom;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

const RES: [&str; 5] = ["BRICK", "LUMBER", "WOOL", "GRAIN", "ORE"];
const ROAD: [usize; 5] = [1, 1, 0, 0, 0];
const SETTLEMENT: [usize; 5] = [1, 1, 1, 1, 0];
const CITY: [usize; 5] = [0, 0, 0, 2, 3];
const DEVELOPMENT: [usize; 5] = [0, 0, 1, 1, 1];

fn material(name: &Value) -> Result<usize, String> {
    RES.iter()
        .position(|r| name.as_str() == Some(r))
        .ok_or("unknown resource".into())
}
fn counts(value: &Value) -> Result<[usize; 5], String> {
    let obj = value.as_object().ok_or("cards must be an object")?;
    let mut result = [0; 5];
    for (key, value) in obj {
        let r = material(&json!(key))?;
        // Reject bools, negative/fractional counts and absurd values before arithmetic.
        let n = value
            .as_u64()
            .filter(|n| *n <= 144)
            .ok_or("invalid card count")?;
        result[r] = n as usize;
    }
    Ok(result)
}
fn trade_resources(cards: &[usize; 5]) -> Value {
    let mut value = resources(cards);
    for name in ["CLOTH", "PAPER", "COIN"] {
        value[name] = json!(0);
    }
    value
}
fn resources(cards: &[usize; 5]) -> Value {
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
}
impl Edge {
    fn other(&self, v: usize) -> usize {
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
    fn resource(&self) -> Option<usize> {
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
    pub home: bool,
}
impl Player {
    fn hand(&self) -> usize {
        self.resources.iter().sum()
    }
    fn has(&self, cost: &[usize; 5]) -> bool {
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
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Trade {
    pub id: usize,
    pub from: usize,
    pub to: Value,
    pub give: [usize; 5],
    pub receive: [usize; 5],
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Game {
    pub board: Arc<Board>,
    pub initial_view: Arc<Value>,
    pub rng: PythonRandom,
    pub players: Vec<Player>,
    pub bank: [usize; 5],
    pub deck: Vec<String>,
    pub buildings: Vec<Option<Building>>,
    pub routes: Vec<Option<Route>>,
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
    pub free_routes: usize,
    pub resume_phase: String,
    pub victims: Vec<usize>,
    pub trade: Option<Trade>,
    pub next_trade_id: usize,
    pub target: usize,
    pub friendly: bool,
    pub domestic: bool,
    pub turn_rule: String,
    pub normal_player: usize,
    pub special: bool,
    pub log: Vec<String>,
}

impl Game {
    pub fn load(data: &str) -> Result<Self, String> {
        let mut game: Self = serde_json::from_str(data).map_err(|e| e.to_string())?;
        game.rng.validate()?;
        // This import format is internal and intentionally only accepts fresh
        // supported Base games. Never silently run expansion state as Base.
        let n = game.players.len();
        if !(3..=6).contains(&n)
            || game.initial_view["scenario"]["id"] != "base"
            || game.initial_view["expansions"] != json!([])
            || game.phase != "setup_settlement"
            || game.setup_index != 0
            || game.turn != 0
            || game.winner.is_some()
            || game.trade.is_some()
            || game.current_player >= n
            || game.normal_player != game.current_player
            || game.actors != [game.current_player]
            || !(5..=30).contains(&game.target)
            || !["paired", "classic"].contains(&game.turn_rule.as_str())
            || (game.turn_rule == "classic" && n < 5)
        {
            return Err("only fresh Base CATAN games (3–6 players) are supported".into());
        }
        let board = Arc::make_mut(&mut game.board);
        if board.vertices.len() > 128
            || board.edges.len() > 128
            || board.vertices.is_empty()
            || game.buildings.len() != board.vertices.len()
            || game.routes.len() != board.edges.len()
            || game.buildings.iter().any(Option::is_some)
            || game.routes.iter().any(Option::is_some)
        {
            return Err("invalid fresh board".into());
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
            })
            || game.setup_order
                != (0..n)
                    .map(|i| (game.current_player + i) % n)
                    .chain((0..n).rev().map(|i| (game.current_player + i) % n))
                    .collect::<Vec<_>>()
            || game.players.iter().any(|p| {
                p.hand() != 0
                    || p.played_knights != 0
                    || p.home
                    || !p.development.is_empty()
                    || !p.new_development.is_empty()
            })
            || game.bank != [if n >= 5 { 24 } else { 19 }; 5]
        {
            return Err("invalid initial state".into());
        }
        Ok(game)
    }

    fn vertex(&self, a: &Value) -> Result<usize, String> {
        a["vertex"]
            .as_str()
            .and_then(|v| self.board.vertex_index.get(v))
            .copied()
            .ok_or("unknown vertex".into())
    }
    fn edge(&self, a: &Value) -> Result<usize, String> {
        a["edge"]
            .as_str()
            .and_then(|v| self.board.edge_index.get(v))
            .copied()
            .ok_or("unknown edge".into())
    }
    fn route_at(&self, pid: usize, v: usize) -> bool {
        self.board.incident[v]
            .iter()
            .any(|e| self.routes[*e].is_some_and(|r| r.owner == pid))
    }
    fn settle(&self, pid: usize, v: usize, setup: bool) -> bool {
        self.buildings[v].is_none()
            && self.board.incident[v]
                .iter()
                .all(|e| self.buildings[self.board.edges[*e].other(v)].is_none())
            && (setup || self.route_at(pid, v))
    }
    fn place_route(&self, pid: usize, eid: usize, setup: bool) -> bool {
        if self.routes[eid].is_some()
            || self
                .routes
                .iter()
                .flatten()
                .filter(|r| r.owner == pid)
                .count()
                >= 15
        {
            return false;
        }
        let e = &self.board.edges[eid];
        if setup {
            return self.pending_setup == Some(e.a) || self.pending_setup == Some(e.b);
        }
        [e.a, e.b].iter().any(|v| match self.buildings[*v] {
            Some(b) => b.owner == pid,
            None => self.route_at(pid, *v),
        })
    }
    fn owned_ports(&self, pid: usize) -> impl Iterator<Item = &Port> {
        self.board.ports.iter().filter(move |p| {
            p.vertices
                .iter()
                .any(|v| self.buildings[*v].is_some_and(|b| b.owner == pid))
        })
    }
    fn rate(&self, pid: usize, resource: usize) -> usize {
        if self.owned_ports(pid).any(|p| p.resource == Some(resource)) {
            2
        } else if self.owned_ports(pid).any(|p| p.resource.is_none()) {
            3
        } else {
            4
        }
    }
    fn dev_actions(&self, pid: usize) -> Vec<Value> {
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
    fn classic(&self) -> bool {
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
            "setup_settlement" => (0..self.board.vertices.len()).filter(|v| self.settle(pid,*v,true))
                .map(|v| json!({"type":"setup_settlement","vertex":self.board.vertices[v]})).collect(),
            "setup_route" => self.pending_setup.map(|v| self.board.incident[v].iter().filter(|e| self.place_route(pid,**e,true))
                .map(|e| json!({"type":"setup_route","edge":self.board.edges[*e].id,"kind":"ROAD"})).collect()).unwrap_or_default(),
            "roll" => { let mut a = vec![json!({"type":"roll"})]; a.extend(self.dev_actions(pid)); a }
            "discard" => vec![json!({"type":"discard","count":p.hand()/2})],
            "move_token" => {
                let mut a: Vec<_> = self.board.hexes.iter().enumerate().filter(|(i,h)| Some(*i) != self.robber
                    && (!self.friendly || h.vertices.iter().all(|v| self.buildings[*v].is_none_or(|b| b.owner == pid || self.score(b.owner,false) > 2))))
                    .map(|(_,h)| json!({"type":"move_token","token":"robber","hex":h.id})).collect();
                if a.is_empty() && self.friendly
                    && let Some(h) = self.board.hexes.iter().find(|h| h.terrain == "DESERT") {
                        a.push(json!({"type":"move_token","token":"robber","hex":h.id}));
                    }
                a
            }
            "steal" => self.victims.iter().map(|v| json!({"type":"steal","victim":v})).collect(),
            "trade_response" => {
                let t = self.trade.as_ref().unwrap();
                let mut a = vec![];
                if p.has(&t.receive) { a.push(json!({"type":"accept_trade","id":t.id})); }
                a.push(json!({"type":"reject_trade","id":t.id})); a
            }
            "action" | "road_building" => {
                let mut a = vec![];
                if self.phase == "road_building" || p.has(&ROAD) {
                    for e in 0..self.board.edges.len() {
                        if self.place_route(pid,e,false) { a.push(json!({"type":"build_route","edge":self.board.edges[e].id,"kind":"ROAD"})); }
                    }
                }
                if self.phase == "road_building" { a.push(json!({"type":"finish_road_building"})); return a; }
                if p.has(&SETTLEMENT) && self.buildings.iter().flatten().filter(|b| b.owner == pid && !b.city).count() < 5 {
                    for v in 0..self.board.vertices.len() {
                        if self.settle(pid,v,false) { a.push(json!({"type":"build_settlement","vertex":self.board.vertices[v]})); }
                    }
                }
                if p.has(&CITY) && self.buildings.iter().flatten().filter(|b| b.owner == pid && b.city).count() < 4 {
                    for (v,b) in self.buildings.iter().enumerate() {
                        if b.is_some_and(|b| b.owner == pid && !b.city) { a.push(json!({"type":"build_city","vertex":self.board.vertices[v]})); }
                    }
                }
                if !self.deck.is_empty() && p.has(&DEVELOPMENT) { a.push(json!({"type":"buy_development"})); }
                if !self.classic() {
                    a.extend(self.dev_actions(pid));
                    for (give, _) in RES.iter().enumerate() {
                        let ratio = self.rate(pid,give);
                        if p.resources[give] >= ratio {
                            for (get, _) in RES.iter().enumerate() {
                                if get != give && self.bank[get] > 0 {
                                    a.push(json!({"type":"maritime_trade","give":RES[give],"get":RES[get],"ratio":ratio}));
                                }
                            }
                        }
                    }
                }
                if !self.special && self.domestic {
                    a.push(json!({"type":"propose_trade","to":"all"}));
                    for other in 0..self.players.len() { if other != pid { a.push(json!({"type":"propose_trade","to":other})); } }
                }
                a.push(json!({"type":"end_turn"})); a
            }
            _ => vec![],
        }
    }

    fn pay(&mut self, pid: usize, cost: &[usize; 5]) {
        for (r, n) in cost.iter().enumerate() {
            self.players[pid].resources[r] -= n;
            self.bank[r] += n;
        }
    }
    fn token_move(&mut self, pid: usize, resume: String) {
        self.resume_phase = resume;
        self.phase = "move_token".into();
        self.actors = vec![pid];
    }
    fn action_phase(&mut self) {
        self.phase = "action".into();
        self.actors = vec![self.current_player];
    }
    fn produce(&mut self, number: usize) {
        let mut claims = vec![[0usize; 5]; self.players.len()];
        for (i, h) in self.board.hexes.iter().enumerate() {
            if Some(i) == self.robber || h.number != Some(number) {
                continue;
            }
            if let Some(r) = h.resource() {
                for v in &h.vertices {
                    if let Some(b) = self.buildings[*v] {
                        claims[b.owner][r] += if b.city { 2 } else { 1 };
                    }
                }
            }
        }
        for r in 0..5 {
            let demand: usize = claims.iter().map(|p| p[r]).sum();
            if demand <= self.bank[r] {
                for (pid, c) in claims.iter().enumerate() {
                    self.players[pid].resources[r] += c[r];
                    self.bank[r] -= c[r];
                }
            } else {
                let claimants: Vec<_> = claims
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p[r] > 0)
                    .map(|(pid, _)| pid)
                    .collect();
                if claimants.len() == 1 {
                    self.players[claimants[0]].resources[r] += self.bank[r];
                    self.bank[r] = 0;
                }
            }
        }
    }

    pub fn act(&mut self, pid: usize, a: &Value) -> Result<(), String> {
        if pid >= self.players.len() {
            return Err("invalid player".into());
        }
        let obj = a.as_object().ok_or("action must be an object")?;
        let kind = a["type"].as_str().ok_or("action requires a type")?;
        let variables: &[&str] = match kind {
            "discard" => &["resources"],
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
                    city: false,
                });
                self.players[pid].home = true;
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
                self.log
                    .push(format!("Player {} placed a settlement.", pid + 1));
            }
            "setup_route" => {
                let e = self.edge(a)?;
                self.routes[e] = Some(Route {
                    owner: pid,
                    built_turn: -1,
                });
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
            }
            "roll" => {
                let dice = [self.rng.below(6) + 1, self.rng.below(6) + 1];
                let total = dice[0] + dice[1];
                self.last_roll = Some(dice);
                self.roll_counts[total - 2] += 1;
                self.log
                    .push(format!("Player {} rolled {}.", pid + 1, total));
                if total == 7 {
                    self.actors = (0..self.players.len())
                        .filter(|p| self.players[*p].hand() > 7)
                        .collect();
                    if self.actors.is_empty() {
                        self.token_move(pid, "action".into());
                    } else {
                        self.phase = "discard".into();
                    }
                } else {
                    self.produce(total);
                    self.action_phase();
                }
            }
            "discard" => {
                let c = counts(&a["resources"])?;
                if c.iter().sum::<usize>() != self.players[pid].hand() / 2
                    || !self.players[pid].has(&c)
                {
                    return Err("must discard exactly half the owned hand".into());
                }
                self.pay(pid, &c);
                self.actors.retain(|p| *p != pid);
                if self.actors.is_empty() {
                    self.token_move(self.current_player, "action".into());
                }
            }
            "move_token" => {
                let h = self
                    .board
                    .hexes
                    .iter()
                    .position(|h| Some(h.id.as_str()) == a["hex"].as_str())
                    .ok_or("unknown hex")?;
                self.robber = Some(h);
                self.victims.clear();
                for v in &self.board.hexes[h].vertices {
                    if let Some(b) = self.buildings[*v]
                        && b.owner != pid
                        && self.players[b.owner].hand() > 0
                        && (!self.friendly || self.score(b.owner, false) > 2)
                        && !self.victims.contains(&b.owner)
                    {
                        self.victims.push(b.owner);
                    }
                }
                self.victims.sort_unstable();
                self.log
                    .push(format!("Player {} moved the robber.", pid + 1));
                self.phase = if self.victims.is_empty() {
                    self.resume_phase.clone()
                } else {
                    "steal".into()
                };
                self.actors = vec![pid];
            }
            "steal" => {
                let victim = a["victim"].as_u64().ok_or("invalid victim")? as usize;
                let mut choice = self.rng.below(self.players[victim].hand());
                for r in 0..5 {
                    if choice < self.players[victim].resources[r] {
                        self.players[victim].resources[r] -= 1;
                        self.players[pid].resources[r] += 1;
                        break;
                    }
                    choice -= self.players[victim].resources[r];
                }
                self.log.push(format!(
                    "Player {} stole a card from Player {}.",
                    pid + 1,
                    victim + 1
                ));
                self.victims.clear();
                self.phase = self.resume_phase.clone();
                self.actors = vec![pid];
            }
            "build_route" => {
                let e = self.edge(a)?;
                if self.phase == "road_building" {
                    self.free_routes -= 1;
                } else {
                    self.pay(pid, &ROAD);
                }
                self.routes[e] = Some(Route {
                    owner: pid,
                    built_turn: self.turn as i64,
                });
                if self.phase == "road_building"
                    && (self.free_routes == 0
                        || !self
                            .legal_actions(pid)
                            .iter()
                            .any(|x| x["type"] == "build_route"))
                {
                    self.phase = self.resume_phase.clone();
                }
            }
            "finish_road_building" => {
                self.free_routes = 0;
                self.phase = self.resume_phase.clone();
            }
            "build_settlement" => {
                let v = self.vertex(a)?;
                self.pay(pid, &SETTLEMENT);
                self.buildings[v] = Some(Building {
                    owner: pid,
                    city: false,
                });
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
                    .push(format!("Player {} bought a development card.", pid + 1));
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
                    .push(format!("Player {} played {}.", pid + 1, name));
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
                let give = material(&a["give"])?;
                let get = material(&a["get"])?;
                let count = a
                    .get("count")
                    .unwrap_or(&json!(1))
                    .as_u64()
                    .filter(|n| *n > 0 && *n <= 24)
                    .ok_or("trade count must be a positive integer")?
                    as usize;
                let cost = self.rate(pid, give) * count;
                if self.bank[get] < count || self.players[pid].resources[give] < cost {
                    return Err("insufficient hand or bank cards".into());
                }
                self.players[pid].resources[give] -= cost;
                self.bank[give] += cost;
                self.bank[get] -= count;
                self.players[pid].resources[get] += count;
            }
            "propose_trade" => {
                let give = counts(&a["give"])?;
                let receive = counts(&a["receive"])?;
                if give.iter().sum::<usize>() == 0
                    || receive.iter().sum::<usize>() == 0
                    || (0..5).any(|r| give[r] > 0 && receive[r] > 0)
                    || !self.players[pid].has(&give)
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
                if !self.players[t.from].has(&t.give) || !self.players[pid].has(&t.receive) {
                    return Err("trade cards are no longer available".into());
                }
                for r in 0..5 {
                    self.players[t.from].resources[r] =
                        self.players[t.from].resources[r] - t.give[r] + t.receive[r];
                    self.players[pid].resources[r] =
                        self.players[pid].resources[r] - t.receive[r] + t.give[r];
                }
                self.log
                    .push(format!("Players {} and {} traded.", t.from + 1, pid + 1));
                self.trade = None;
                self.action_phase();
            }
            "cancel_trade" => {
                self.trade = None;
                self.action_phase();
                self.log
                    .push(format!("Player {} cancelled their trade offer.", pid + 1));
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
                let p = &mut self.players[pid];
                p.development.append(&mut p.new_development);
                let n = self.players.len();
                if self.turn_rule == "classic"
                    && (!self.special || (pid + 1) % n != self.normal_player)
                {
                    if !self.special {
                        self.normal_player = pid;
                    }
                    self.current_player = (pid + 1) % n;
                    self.special = true;
                    self.phase = "action".into();
                    self.log.push(format!(
                        "Player {} begins classic special building (Beta).",
                        self.current_player + 1
                    ));
                } else if n >= 5 && self.turn_rule == "paired" && !self.special {
                    self.normal_player = pid;
                    self.current_player = (pid + 3) % n;
                    self.special = true;
                    self.phase = "action".into();
                    self.log.push(format!(
                        "Player {} begins their paired special turn (bank trades only).",
                        self.current_player + 1
                    ));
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
                self.actors = vec![self.current_player];
            }
            _ => return Err("unsupported action".into()),
        }
        self.update_awards();
        if !self.classic() && self.score(self.current_player, true) >= self.target {
            self.winner = Some(self.current_player);
            self.phase = "game_over".into();
            self.actors.clear();
            self.log
                .push(format!("Player {} won the game.", self.current_player + 1));
        }
        // Logs are a presentation history, so bound native room storage. The
        // last 100 entries match the existing browser projection exactly.
        if self.log.len() > 100 {
            self.log.drain(..self.log.len() - 100);
        }
        Ok(())
    }

    pub fn longest(&self, pid: usize) -> usize {
        fn walk(
            g: &Game,
            pid: usize,
            v: usize,
            used: u128,
            cache: &mut HashMap<(usize, u128), usize>,
        ) -> usize {
            if used != 0 && g.buildings[v].is_some_and(|b| b.owner != pid) {
                return 0;
            }
            if let Some(best) = cache.get(&(v, used)) {
                return *best;
            }
            let mut best = 0;
            for e in &g.board.incident[v] {
                if g.routes[*e].is_some_and(|r| r.owner == pid) {
                    let bit = 1u128 << e;
                    if used & bit == 0 {
                        best = best
                            .max(1 + walk(g, pid, g.board.edges[*e].other(v), used | bit, cache));
                    }
                }
            }
            cache.insert((v, used), best);
            best
        }
        let mut cache = HashMap::new();
        (0..self.board.vertices.len())
            .filter(|v| self.route_at(pid, *v))
            .map(|v| walk(self, pid, v, 0, &mut cache))
            .max()
            .unwrap_or(0)
    }
    fn update_awards(&mut self) {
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
        self.longest_owner = owner(
            &(0..self.players.len())
                .map(|p| self.longest(p))
                .collect::<Vec<_>>(),
            5,
            self.longest_owner,
        );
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
    fn breakdown(&self, pid: usize) -> Value {
        json!({"Buildings":self.buildings.iter().flatten().filter(|b|b.owner==pid).map(|b|if b.city {2} else {1}).sum::<usize>(),
            "New island bonus":0,"Longest Road":if self.longest_owner==Some(pid) {2} else {0},
            "Largest Army":if self.army_owner==Some(pid) {2} else {0},"Defender of Catan":0,"Progress cards":0,"Merchant":0})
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
        let mut v = (*self.initial_view).clone();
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
            json!({"normal_player":self.normal_player,"builder":self.current_player,"is_special":self.special})
        } else {
            Value::Null
        };
        v["last_roll"] = json!(self.last_roll);
        v["winner"] = json!(self.winner);
        v["robber_hex"] = json!(self.robber.map(|i| &self.board.hexes[i].id));
        v["bank"] = resources(&self.bank);
        v["roll_stats"] = json!({"counts":self.roll_counts.iter().enumerate().map(|(i,n)|((i+2).to_string(),*n)).collect::<BTreeMap<_,_>>(),"total":self.roll_counts.iter().sum::<usize>()});
        v["buildings"] = json!(
            self.buildings
                .iter()
                .enumerate()
                .filter_map(|(i, b)| b.map(|b| (
                    &self.board.vertices[i],
                    json!({"owner":b.owner,"kind":if b.city {"CITY"} else {"SETTLEMENT"}})
                )))
                .collect::<BTreeMap<_, _>>()
        );
        v["routes"] = json!(
            self.routes
                .iter()
                .enumerate()
                .filter_map(|(i, r)| r.map(|r| (
                    &self.board.edges[i].id,
                    json!({"owner":r.owner,"kind":"ROAD"})
                )))
                .collect::<BTreeMap<_, _>>()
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
            info["has_largest_army"] = json!(self.army_owner == Some(i));
        }
        let p = &self.players[pid];
        v["you"]["id"] = json!(pid);
        v["you"]["resources"] = resources(&p.resources);
        v["you"]["development_cards"] = json!(p.development);
        v["you"]["new_development_cards"] = json!(p.new_development);
        v["you"]["ports"] = json!(self.owned_ports(pid).map(|p|json!({"id":p.id,"vertices":p.vertices.iter().map(|v|&self.board.vertices[*v]).collect::<Vec<_>>(),"ratio":p.ratio,"resource":p.resource.map(|r|RES[r])})).collect::<Vec<_>>());
        v["legal_actions"] = json!(self.legal_actions(pid));
        v["pending_trade"] = self.trade.as_ref().map(|t|json!({"id":t.id,"from":t.from,"to":t.to,"give":trade_resources(&t.give),"receive":trade_resources(&t.receive)})).unwrap_or(Value::Null);
        v["log"] = json!(self.log);
        Ok(v)
    }

    pub fn event(&self, before: &Self, actor: usize, action: &Value, step: usize) -> Value {
        let kind = action["type"].as_str().unwrap();
        let public = [
            "setup_settlement",
            "setup_route",
            "roll",
            "build_route",
            "build_settlement",
            "build_city",
            "buy_development",
            "play_development",
            "maritime_trade",
            "accept_trade",
            "end_turn",
        ]
        .contains(&kind);
        let mut participants = vec![actor];
        if kind == "steal" {
            participants.push(action["victim"].as_u64().unwrap() as usize);
            participants.sort_unstable();
        }
        let mut materials = vec![];
        let mut cards = vec![];
        for (pid, (old, new)) in before.players.iter().zip(&self.players).enumerate() {
            let delta: BTreeMap<_, _> = (0..5)
                .filter(|r| old.resources[*r] != new.resources[*r])
                .map(|r| (RES[r], new.resources[r] as i64 - old.resources[r] as i64))
                .collect();
            let mut audience = participants.clone();
            if !audience.contains(&pid) {
                audience.push(pid);
                audience.sort_unstable();
            }
            if !delta.is_empty() {
                materials.push(json!({"player":pid,"count_delta":delta.values().sum::<i64>(),"materials":delta,"visible_to":if public {json!("public")} else {json!(audience)}}));
            }
            let old_cards: Vec<_> = old.development.iter().chain(&old.new_development).collect();
            let new_cards: Vec<_> = new.development.iter().chain(&new.new_development).collect();
            fn difference<'a>(a: &[&'a String], b: &[&String]) -> Vec<&'a String> {
                let mut counts: HashMap<&String, usize> = HashMap::new();
                for c in b {
                    *counts.entry(c).or_default() += 1;
                }
                let mut result = vec![];
                for c in a {
                    let n = counts.entry(c).or_default();
                    if *n > 0 {
                        *n -= 1;
                    } else {
                        result.push(*c);
                    }
                }
                result
            }
            let gained = difference(&new_cards, &old_cards);
            let lost = difference(&old_cards, &new_cards);
            if !gained.is_empty() || !lost.is_empty() {
                cards.push(json!({"player":pid,"family":"development","count_delta":gained.len() as i64-lost.len() as i64,"gained":gained,"lost":lost,"visible_to":[pid]}));
            }
        }
        json!({"step":step,"actor":actor,"turn":before.turn,"action":action,"private_action_fields":if kind=="discard" {vec!["resources"]} else {vec![]},
            "action_visible_to":participants,"material_changes":materials,"card_changes":cards,"dice":self.last_roll,"event_die":null})
    }
}
