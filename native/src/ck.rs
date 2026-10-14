//! Cities & Knights state, chance resolution, construction and movement.
use crate::game::{Game, RES};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const MATERIALS: [&str; 8] = [
    "BRICK", "LUMBER", "WOOL", "GRAIN", "ORE", "CLOTH", "PAPER", "COIN",
];
pub const TRACKS: [&str; 3] = ["SCIENCE", "TRADE", "POLITICS"];
pub const LEVELS: [&str; 3] = ["BASIC", "STRONG", "MIGHTY"];
pub const TRACK_COMMODITY: [usize; 3] = [1, 0, 2];
const KNIGHT_COST: [usize; 5] = [0, 0, 1, 0, 1];
pub(crate) fn material_all(value: &Value) -> Result<usize, String> {
    MATERIALS
        .iter()
        .position(|r| value.as_str() == Some(r))
        .ok_or("unknown material".into())
}
pub(crate) fn all_counts(value: &Value, ck: bool) -> Result<[usize; 8], String> {
    let mut result = [0; 8];
    for (name, n) in value.as_object().ok_or("cards must be object")? {
        let r = material_all(&json!(name))?;
        if r >= 5 && !ck {
            return Err("commodities require Cities & Knights".into());
        }
        result[r] = n
            .as_u64()
            .filter(|n| *n <= 144)
            .ok_or("invalid card count")? as usize;
    }
    Ok(result)
}
/// A JSON object in iteration order. Python views are insertion-ordered
/// dicts and policies iterate them (floating-point sums over hexes, for one),
/// so the native view must reproduce the same key order, never a sorted one.
pub(crate) fn ordered<K: ToString, V: Serialize>(items: impl IntoIterator<Item = (K, V)>) -> Value {
    let mut map = serde_json::Map::new();
    for (k, v) in items {
        map.insert(k.to_string(), json!(v));
    }
    Value::Object(map)
}
pub(crate) fn all_resources(cards: &[usize; 8]) -> Value {
    ordered(MATERIALS.iter().zip(cards))
}
pub(crate) fn track(value: &Value) -> Result<usize, String> {
    TRACKS
        .iter()
        .position(|t| value.as_str() == Some(t))
        .ok_or("unknown improvement track".into())
}
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Knight {
    pub owner: usize,
    pub level: usize,
    pub active: bool,
    pub acted_turn: i64,
    pub activated_turn: i64,
    pub promoted_turn: i64,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Merchant {
    pub owner: usize,
    pub resource: usize,
    pub hex: usize,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Retreat {
    pub owner: usize,
    pub origin: usize,
    pub knight: Knight,
    pub resume_player: usize,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Choice {
    pub kind: String,
    pub actor: usize,
    pub queue: Vec<usize>,
    pub offered: Option<usize>,
    pub removed: Option<Knight>,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct CkState {
    pub enabled: bool,
    pub bank: [usize; 3],
    pub decks: [Arc<Vec<String>>; 3],
    pub knights: Vec<Option<Knight>>,
    pub knight_order: Vec<usize>,
    pub walls: BTreeSet<usize>,
    pub metro: BTreeMap<usize, usize>,
    pub merchant: Option<Merchant>,
    pub distance: usize,
    pub start_distance: usize,
    pub attacked: bool,
    pub last_event: Option<String>,
    pub roll_total: Option<usize>,
    pub city_losses: Vec<usize>,
    pub pending_progress: Vec<(usize, Option<usize>)>,
    pub progress_discards: Vec<usize>,
    pub aqueduct: BTreeSet<usize>,
    pub end_turn: bool,
    pub retreat: Option<Retreat>,
    pub choice: Option<Choice>,
    pub harbor: BTreeSet<usize>,
}
impl Game {
    pub(crate) fn put_knight(&mut self, v: usize, k: Knight) {
        if self.ck.knights[v].is_none() {
            self.ck.knight_order.push(v);
        }
        self.ck.knights[v] = Some(k);
    }
    pub(crate) fn take_knight(&mut self, v: usize) -> Option<Knight> {
        self.ck.knight_order.retain(|old| *old != v);
        self.ck.knights[v].take()
    }
    pub(crate) fn hand_material(&self, pid: usize, r: usize) -> usize {
        if r < 5 {
            self.players[pid].resources[r]
        } else {
            self.players[pid].commodities[r - 5]
        }
    }
    pub(crate) fn bank_material(&self, r: usize) -> usize {
        if r < 5 {
            self.bank[r]
        } else {
            self.ck.bank[r - 5]
        }
    }
    pub(crate) fn change_hand(&mut self, pid: usize, r: usize, n: i64) {
        let hand = if r < 5 {
            &mut self.players[pid].resources[r]
        } else {
            &mut self.players[pid].commodities[r - 5]
        };
        *hand = (*hand as i64 + n) as usize;
    }
    pub(crate) fn change_bank(&mut self, r: usize, n: i64) {
        let bank = if r < 5 {
            &mut self.bank[r]
        } else {
            &mut self.ck.bank[r - 5]
        };
        *bank = (*bank as i64 + n) as usize;
    }
    pub(crate) fn wall_count(&self, pid: usize) -> usize {
        self.ck
            .walls
            .iter()
            .filter(|v| self.buildings[**v].is_some_and(|b| b.owner == pid))
            .count()
    }
    pub(crate) fn city_vertices(&self, pid: usize) -> Vec<usize> {
        self.buildings
            .iter()
            .enumerate()
            .filter(|(_, b)| b.is_some_and(|b| b.owner == pid && b.city))
            .map(|(v, _)| v)
            .collect()
    }
    pub(crate) fn knight_count(&self, pid: usize, level: usize) -> usize {
        self.ck
            .knights
            .iter()
            .flatten()
            .filter(|k| k.owner == pid && k.level == level)
            .count()
    }
    pub(crate) fn can_knight(&self, pid: usize, v: usize) -> bool {
        self.buildings[v].is_none()
            && self.ck.knights[v].is_none()
            && self.board.incident[v]
                .iter()
                .any(|e| self.routes[*e].is_some_and(|r| r.owner == pid && !r.ship))
    }
    pub(crate) fn knight_paths(
        &self,
        pid: usize,
        start: usize,
        strength: Option<usize>,
    ) -> BTreeSet<usize> {
        let mut visited = BTreeSet::from([start]);
        let mut todo = vec![start];
        let mut out = BTreeSet::new();
        while let Some(v) = todo.pop() {
            for e in &self.board.incident[v] {
                if !self.routes[*e].is_some_and(|r| r.owner == pid) {
                    continue;
                }
                let target = self.board.edges[*e].other(v);
                if !visited.insert(target) {
                    continue;
                }
                if self.buildings[target].is_some_and(|b| b.owner != pid) {
                    continue;
                }
                if let Some(k) = self.ck.knights[target]
                    && k.owner != pid
                {
                    if strength.is_some_and(|s| k.level < s) {
                        out.insert(target);
                    }
                    continue;
                }
                if self.ck.knights[target].is_none() && self.buildings[target].is_none() {
                    out.insert(target);
                }
                todo.push(target);
            }
        }
        out
    }
    pub(crate) fn knights_connected(
        &self,
        pid: usize,
        removed: Option<usize>,
        added: Option<usize>,
    ) -> bool {
        let anchors: BTreeSet<_> = self.city_or_settlement(pid).into_iter().collect();
        for (start, k) in self.ck.knights.iter().enumerate() {
            if k.is_some_and(|k| k.owner == pid) {
                let mut reached = BTreeSet::from([start]);
                let mut todo = vec![start];
                while let Some(v) = todo.pop() {
                    if reached.iter().any(|v| anchors.contains(v)) {
                        break;
                    }
                    for e in &self.board.incident[v] {
                        if Some(*e) == removed {
                            continue;
                        }
                        if !self.routes[*e].is_some_and(|r| r.owner == pid) && Some(*e) != added {
                            continue;
                        }
                        let to = self.board.edges[*e].other(v);
                        if !reached.insert(to) {
                            continue;
                        }
                        if self.buildings[to].is_some_and(|b| b.owner != pid)
                            || self.ck.knights[to].is_some_and(|k| k.owner != pid)
                        {
                            continue;
                        }
                        todo.push(to);
                    }
                }
                if !reached.iter().any(|v| anchors.contains(v)) {
                    return false;
                }
            }
        }
        true
    }
    fn city_or_settlement(&self, pid: usize) -> Vec<usize> {
        self.buildings
            .iter()
            .enumerate()
            .filter(|(_, b)| b.is_some_and(|b| b.owner == pid))
            .map(|(v, _)| v)
            .collect()
    }
    pub(crate) fn ck_actions(&self, pid: usize) -> Vec<Value> {
        let mut out = vec![];
        let p = &self.players[pid];
        for other in &self.ck.harbor {
            for (r, name) in RES.iter().enumerate() {
                if p.resources[r] > 0 {
                    out.push(
                        json!({"type":"commercial_harbor_offer","player":other,"resource":name}),
                    );
                }
            }
        }
        if self.knight_count(pid, 1) < 2 && p.has(&KNIGHT_COST) {
            for v in 0..self.buildings.len() {
                if self.can_knight(pid, v) {
                    out.push(json!({"type":"build_knight","vertex":self.board.vertices[v]}));
                }
            }
        }
        for (v, k) in self.ck.knights.iter().enumerate() {
            if let Some(k) = k {
                if k.owner != pid {
                    continue;
                }
                if !k.active && p.resources[3] > 0 {
                    out.push(json!({"type":"activate_knight","vertex":self.board.vertices[v]}));
                }
                if k.level < 3
                    && k.promoted_turn != self.turn as i64
                    && (k.level < 2 || p.improvements[2] >= 3)
                    && p.has(&KNIGHT_COST)
                    && self.knight_count(pid, k.level + 1) < 2
                {
                    out.push(json!({"type":"promote_knight","vertex":self.board.vertices[v]}));
                }
                if !k.active
                    || k.acted_turn == self.turn as i64
                    || k.activated_turn == self.turn as i64
                {
                    continue;
                }
                for to in self.knight_paths(pid, v, Some(k.level)) {
                    out.push(json!({"type":if self.ck.knights[to].is_some_and(|k|k.owner!=pid) {"displace_knight"} else {"move_knight"},"from_vertex":self.board.vertices[v],"to_vertex":self.board.vertices[to]}));
                }
                if self.ck.attacked {
                    for pirate in [false, true] {
                        let current = if pirate { self.sea.pirate } else { self.robber };
                        if current.is_none_or(|h| !self.board.hexes[h].vertices.contains(&v)) {
                            continue;
                        }
                        for (i, h) in self.board.hexes.iter().enumerate() {
                            if Some(i) != current
                                && (h.terrain == "SEA") == pirate
                                && (!self.sea.fog.contains_key(&i)
                                    || self.sea.discovered.contains(&i))
                                && self.friendly_hex(pid, i, pirate)
                            {
                                out.push(json!({"type":"chase_token","knight_vertex":self.board.vertices[v],"token":if pirate {"pirate"} else {"robber"},"hex":h.id}));
                            }
                        }
                    }
                }
            }
        }
        let cities = self.city_vertices(pid);
        if self.wall_count(pid) < 3 && p.resources[0] >= 2 {
            for v in &cities {
                if !self.ck.walls.contains(v) {
                    out.push(json!({"type":"build_wall","vertex":self.board.vertices[*v]}));
                }
            }
        }
        if !cities.is_empty() {
            for (t, name) in TRACKS.iter().enumerate() {
                let level = p.improvements[t];
                if level < 5 && p.commodities[TRACK_COMMODITY[t]] > level {
                    if level + 1 >= 4 && self.metro_vertex(pid, t).is_none() {
                        for v in &cities {
                            if self.ck.metro.get(v).is_none_or(|held| *held == t) {
                                out.push(json!({"type":"improve_city","track":name,"vertex":self.board.vertices[*v]}));
                            }
                        }
                    } else {
                        out.push(json!({"type":"improve_city","track":name}));
                    }
                }
            }
        }
        out
    }
    pub(crate) fn card_actions(&self, pid: usize, before_roll: bool) -> Vec<Value> {
        if self.ck.enabled {
            self.progress_actions(pid, before_roll)
        } else {
            self.dev_actions(pid)
        }
    }
    pub(crate) fn produce(&mut self, number: usize) {
        let n = self.players.len();
        let mut claims = vec![[0usize; 8]; n];
        let mut gold = BTreeMap::new();
        for (i, h) in self.board.hexes.iter().enumerate() {
            if Some(i) == self.robber || h.number != Some(number) || h.terrain == "SEA" {
                continue;
            }
            for v in &h.vertices {
                if let Some(b) = self.buildings[*v] {
                    let amount = if b.city { 2 } else { 1 };
                    if h.terrain == "GOLD" {
                        *gold.entry(b.owner).or_insert(0) += amount;
                    } else if let Some(r) = h.resource() {
                        if self.ck.enabled && b.city && [1, 2, 4].contains(&r) {
                            claims[b.owner][r] += 1;
                            claims[b.owner][match r {
                                1 => 6,
                                2 => 5,
                                _ => 7,
                            }] += 1;
                        } else {
                            claims[b.owner][r] += amount;
                        }
                    }
                }
            }
        }
        for r in 0..8 {
            let demand: usize = claims.iter().map(|p| p[r]).sum();
            let bank = self.bank_material(r);
            if demand <= bank {
                for (pid, c) in claims.iter().enumerate() {
                    self.change_hand(pid, r, c[r] as i64);
                    self.change_bank(r, -(c[r] as i64));
                }
            } else {
                let claimants: Vec<_> = claims
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p[r] > 0)
                    .map(|(pid, _)| pid)
                    .collect();
                if claimants.len() == 1 {
                    self.change_hand(claimants[0], r, bank as i64);
                    self.change_bank(r, -(bank as i64));
                }
            }
        }
        self.sea.gold = if self.bank.iter().sum::<usize>() > 0 {
            gold
        } else {
            BTreeMap::new()
        };
        if !self.sea.gold.is_empty() {
            self.sea.gold_phase = "action".into();
            self.sea.gold_actors = vec![self.current_player];
            self.phase = "choose_gold".into();
            self.actors = self.sea.gold.keys().copied().collect();
        }
    }
    pub(crate) fn resolve_roll(&mut self, pid: usize, dice: [usize; 2], event: Option<usize>) {
        let total = dice[0] + dice[1];
        self.last_roll = Some(dice);
        self.roll_counts[total - 2] += 1;
        if self.ck.enabled {
            let event = event.expect("CK event draw");
            let name = if event < 3 {
                "BARBARIAN"
            } else {
                TRACKS[event - 3]
            };
            self.ck.last_event = Some(name.into());
            self.ck.roll_total = Some(total);
            self.log.push(
                format!(
                    "Player {} rolled {} / {}.",
                    pid + 1,
                    total,
                    if event < 3 {
                        "Barbarian"
                    } else {
                        ["Science", "Trade", "Politics"][event - 3]
                    }
                )
                .into(),
            );
            if event < 3 {
                self.ck.distance -= 1;
                if self.ck.distance == 0 {
                    self.barbarian_attack();
                }
            } else {
                let track = event - 3;
                for offset in 0..self.players.len() {
                    let p = (self.current_player + offset) % self.players.len();
                    if self.players[p].improvements[track] >= 1
                        && dice[0] <= self.players[p].improvements[track] + 1
                    {
                        self.draw_progress(p, track);
                    }
                }
                self.progress_discard_if_needed();
            }
            if self.phase == "roll" {
                self.finish_ck_roll();
            }
            return;
        }
        self.log
            .push(format!("Player {} rolled {}.", pid + 1, total).into());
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
            if self.sea.gold.is_empty() {
                self.action_phase();
            }
        }
    }
    pub(crate) fn finish_ck_roll(&mut self) {
        let Some(total) = self.ck.roll_total.take() else {
            return;
        };
        let pid = self.current_player;
        if total == 7 {
            self.actors = (0..self.players.len())
                .filter(|p| self.players[*p].hand() > 7 + 2 * self.wall_count(*p))
                .collect();
            if !self.actors.is_empty() {
                self.phase = "discard".into();
            } else if self.ck.attacked {
                self.token_move(pid, "action".into());
            } else {
                self.action_phase();
            }
            return;
        }
        let before: Vec<_> = self.players.iter().map(|p| p.hand()).collect();
        self.produce(total);
        self.ck.aqueduct = (0..self.players.len())
            .filter(|p| {
                self.players[*p].improvements[0] >= 3
                    && self.players[*p].hand() == before[*p]
                    && !self.sea.gold.contains_key(p)
                    && self.bank.iter().sum::<usize>() > 0
            })
            .collect();
        if self.phase == "choose_gold" {
            return;
        }
        if self.ck.aqueduct.is_empty() {
            self.action_phase();
        } else {
            self.phase = "choose_aqueduct".into();
            self.actors = self.ck.aqueduct.iter().copied().collect();
        }
    }
    fn barbarian_attack(&mut self) {
        let contributions: Vec<usize> = (0..self.players.len())
            .map(|p| {
                self.ck
                    .knights
                    .iter()
                    .flatten()
                    .filter(|k| k.owner == p && k.active)
                    .map(|k| k.level)
                    .sum()
            })
            .collect();
        let strength: usize = contributions.iter().sum();
        let cities = self.buildings.iter().flatten().filter(|b| b.city).count();
        self.ck.attacked = true;
        self.ck.distance = self.ck.start_distance;
        for k in self.ck.knights.iter_mut().flatten() {
            k.active = false;
        }
        if strength >= cities {
            let best = contributions.iter().copied().max().unwrap_or(0);
            let leaders: Vec<_> = contributions
                .iter()
                .enumerate()
                .filter(|(_, n)| **n == best && **n > 0)
                .map(|(p, _)| p)
                .collect();
            if leaders.len() == 1 {
                self.players[leaders[0]].defender += 1;
                self.log.push(
                    format!(
                        "Player {} became Defender of Catan (+1 VP).",
                        leaders[0] + 1
                    )
                    .into(),
                );
            } else if !leaders.is_empty() {
                self.ck.pending_progress = leaders.iter().map(|p| (*p, None)).collect();
                self.phase = "choose_progress".into();
                self.actors = vec![leaders[0]];
            }
            self.log.push("Catan defeated the barbarians.".into());
        } else {
            let vulnerable: Vec<_> = (0..self.players.len())
                .filter(|p| {
                    self.buildings.iter().enumerate().any(|(v, b)| {
                        b.is_some_and(|b| b.owner == *p && b.city)
                            && !self.ck.metro.contains_key(&v)
                    })
                })
                .collect();
            if let Some(weakest) = vulnerable.iter().map(|p| contributions[*p]).min() {
                self.ck.city_losses = vulnerable
                    .into_iter()
                    .filter(|p| contributions[*p] == weakest)
                    .collect();
            }
            if !self.ck.city_losses.is_empty() {
                self.phase = "choose_city_loss".into();
                self.actors = vec![self.ck.city_losses[0]];
            }
            self.log.push("The barbarians attacked Catan.".into());
        }
    }
    pub(crate) fn metro_vertex(&self, pid: usize, t: usize) -> Option<usize> {
        self.ck
            .metro
            .iter()
            .find(|(v, held)| **held == t && self.buildings[**v].is_some_and(|b| b.owner == pid))
            .map(|(v, _)| *v)
    }
    pub(crate) fn improve(
        &mut self,
        pid: usize,
        t: usize,
        chosen: Option<usize>,
        discount: bool,
    ) -> Result<(), String> {
        let p = &mut self.players[pid];
        let c = TRACK_COMMODITY[t];
        let cost = p.improvements[t] + usize::from(!discount);
        if p.commodities[c] < cost {
            return Err("improvement commodity unavailable".into());
        }
        p.commodities[c] -= cost;
        self.ck.bank[c] += cost;
        p.improvements[t] += 1;
        if p.improvements[t] < 4 {
            return Ok(());
        }
        let level = p.improvements[t];
        let old = self
            .ck
            .metro
            .iter()
            .find(|(_, held)| **held == t)
            .map(|(v, _)| *v);
        if let Some(v) = old {
            let owner = self.buildings[v].unwrap().owner;
            if owner == pid || self.players[owner].improvements[t] >= level {
                return Ok(());
            }
        }
        let v = chosen.ok_or("choose a city for the metropolis")?;
        if self.buildings[v].is_none_or(|b| b.owner != pid || !b.city)
            || self.ck.metro.get(&v).is_some_and(|held| *held != t)
        {
            return Err("invalid metropolis city".into());
        }
        if let Some(old) = old {
            self.ck.metro.remove(&old);
        }
        self.ck.metro.insert(v, t);
        Ok(())
    }
    pub(crate) fn steal_material(&mut self, thief: usize, victim: usize) {
        if self.players[victim].hand() == 0 {
            return;
        }
        let mut choice = self.rng.below(self.players[victim].hand());
        for r in 0..8 {
            let count = self.hand_material(victim, r);
            if choice < count {
                self.change_hand(victim, r, -1);
                self.change_hand(thief, r, 1);
                break;
            }
            choice -= count;
        }
    }
}
