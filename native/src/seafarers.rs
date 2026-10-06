//! Seafarers rules: ships, pirates, gold, fog and island scoring.
use crate::game::{Game, material};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(Clone, Serialize, Deserialize)]
pub struct SeaState {
    pub islands: Vec<Option<String>>,
    pub start_islands: BTreeSet<String>,
    pub bonus: usize,
    pub allow_ships: bool,
    pub pirate: Option<usize>,
    pub fog: BTreeMap<usize, (String, Option<usize>)>,
    pub discovered: BTreeSet<usize>,
    pub gold: BTreeMap<usize, usize>,
    pub gold_phase: String,
    pub gold_actors: Vec<usize>,
}

impl Game {
    pub(crate) fn hex_id(&self, name: &Value) -> Result<usize, String> {
        self.board
            .hexes
            .iter()
            .position(|h| Some(h.id.as_str()) == name.as_str())
            .ok_or("unknown hex".into())
    }
    pub(crate) fn edge_named(&self, name: &Value) -> Result<usize, String> {
        name.as_str()
            .and_then(|n| self.board.edge_index.get(n))
            .copied()
            .ok_or("unknown edge".into())
    }
    pub(crate) fn pirate_blocked(&self, e: usize) -> bool {
        self.sea.pirate.is_some_and(|h| {
            let tile = &self.board.hexes[h];
            let edge = &self.board.edges[e];
            tile.vertices.contains(&edge.a) && tile.vertices.contains(&edge.b)
        })
    }
    pub(crate) fn place_route_kind(
        &self,
        pid: usize,
        eid: usize,
        ship: bool,
        setup: bool,
        removed: Option<usize>,
    ) -> bool {
        let e = &self.board.edges[eid];
        if (self.routes[eid].is_some() && Some(eid) != removed)
            || (ship && !e.ship)
            || (!ship && !e.road)
            || (ship && self.pirate_blocked(eid))
        {
            return false;
        }
        if self
            .routes
            .iter()
            .enumerate()
            .filter(|(i, r)| {
                Some(*i) != removed && r.is_some_and(|r| r.owner == pid && r.ship == ship)
            })
            .count()
            >= 15
        {
            return false;
        }
        if setup {
            return self.pending_setup == Some(e.a) || self.pending_setup == Some(e.b);
        }
        [e.a, e.b].iter().any(|v| {
            if let Some(b) = self.buildings[*v] {
                return b.owner == pid;
            }
            if self.ck.knights[*v].is_some_and(|k| k.owner != pid) {
                return false;
            }
            self.board.incident[*v].iter().any(|i| {
                Some(*i) != removed
                    && self.routes[*i].is_some_and(|r| r.owner == pid && r.ship == ship)
            })
        })
    }
    fn ship_neighbors(&self, v: usize, pid: usize) -> Vec<(usize, usize)> {
        self.board.incident[v]
            .iter()
            .filter(|e| self.routes[**e].is_some_and(|r| r.owner == pid && r.ship))
            .map(|e| (*e, self.board.edges[*e].other(v)))
            .collect()
    }
    pub(crate) fn ship_open(&self, source: usize, pid: usize) -> bool {
        let edge = &self.board.edges[source];
        for v in [edge.a, edge.b] {
            if (self.buildings[v].is_some_and(|b| b.owner != pid)
                || self.ck.knights[v].is_some_and(|k| k.owner != pid))
                && self.ship_neighbors(v, pid).len() >= 2
            {
                return false;
            }
        }
        let anchors: BTreeSet<_> = self
            .buildings
            .iter()
            .enumerate()
            .filter(|(_, b)| b.is_some_and(|b| b.owner == pid))
            .map(|(v, _)| v)
            .collect();
        let mut anchors = anchors;
        anchors.extend(
            self.ck
                .knights
                .iter()
                .enumerate()
                .filter(|(_, k)| k.is_some_and(|k| k.owner == pid))
                .map(|(v, _)| v),
        );
        if anchors.len() >= 2 {
            for start in &anchors {
                let mut todo = vec![(*start, BTreeSet::from([*start]), false)];
                while let Some((v, visited, used)) = todo.pop() {
                    if v != *start && anchors.contains(&v) && used {
                        return false;
                    }
                    for (eid, to) in self.ship_neighbors(v, pid) {
                        if !visited.contains(&to) {
                            let mut next = visited.clone();
                            next.insert(to);
                            todo.push((to, next, used || eid == source));
                        }
                    }
                }
            }
        }
        for v in [edge.a, edge.b] {
            if !self.buildings[v].is_some_and(|b| b.owner == pid)
                && !self.ck.knights[v].is_some_and(|k| k.owner == pid)
                && self.ship_neighbors(v, pid).len() == 1
            {
                return true;
            }
        }
        let mut todo = vec![(edge.a, BTreeSet::from([edge.a]))];
        while let Some((v, visited)) = todo.pop() {
            if v == edge.b {
                let occupants: Vec<_> = visited
                    .iter()
                    .filter(|v| self.buildings[**v].is_some() || self.ck.knights[**v].is_some())
                    .copied()
                    .collect();
                if occupants.is_empty()
                    || (occupants.len() == 1
                        && [edge.a, edge.b].contains(&occupants[0])
                        && self.buildings[occupants[0]].is_some_and(|b| b.owner == pid))
                {
                    return true;
                }
                continue;
            }
            for (eid, to) in self.ship_neighbors(v, pid) {
                if eid != source && !visited.contains(&to) {
                    let mut next = visited.clone();
                    next.insert(to);
                    todo.push((to, next));
                }
            }
        }
        false
    }
    pub(crate) fn ship_move(&self, pid: usize, source: usize, target: usize) -> bool {
        source != target
            && !self.pirate_blocked(source)
            && !self.pirate_blocked(target)
            && self.place_route_kind(pid, target, true, false, Some(source))
            && (!self.ck.enabled || self.knights_connected(pid, Some(source), Some(target)))
    }
    pub(crate) fn friendly_hex(&self, pid: usize, h: usize, pirate: bool) -> bool {
        if !self.friendly {
            return true;
        }
        let tile = &self.board.hexes[h];
        let mut owners: BTreeSet<_> = tile
            .vertices
            .iter()
            .filter_map(|v| self.buildings[*v].map(|b| b.owner))
            .collect();
        if pirate {
            for (e, r) in self.routes.iter().enumerate() {
                if let Some(r) = r {
                    let edge = &self.board.edges[e];
                    if r.ship && tile.vertices.contains(&edge.a) && tile.vertices.contains(&edge.b)
                    {
                        owners.insert(r.owner);
                    }
                }
            }
        }
        owners
            .iter()
            .all(|p| *p == pid || self.score(*p, false) > 2)
    }
    pub(crate) fn token_actions(&self, pid: usize) -> Vec<Value> {
        let mut out = vec![];
        for pirate in [false, true] {
            // Base boards have an outer sea ring but no pirate.
            if pirate && !self.sea.allow_ships {
                continue;
            }
            for (i, h) in self.board.hexes.iter().enumerate() {
                let current = if pirate { self.sea.pirate } else { self.robber };
                if (h.terrain == "SEA") == pirate
                    && Some(i) != current
                    && (!self.sea.fog.contains_key(&i) || self.sea.discovered.contains(&i))
                    && self.friendly_hex(pid, i, pirate)
                {
                    out.push(json!({"type":"move_token","token":if pirate {"pirate"} else {"robber"},"hex":h.id}));
                }
            }
        }
        if out.is_empty()
            && self.friendly
            && let Some(h) = self
                .board
                .hexes
                .iter()
                .find(|h| h.terrain == "DESERT")
                .or_else(|| self.robber.map(|i| &self.board.hexes[i]))
        {
            out.push(json!({"type":"move_token","token":"robber","hex":h.id}));
        }
        out
    }
    pub(crate) fn token_victims(&self, pid: usize, h: usize, pirate: bool) -> Vec<usize> {
        let mut owners = BTreeSet::new();
        let tile = &self.board.hexes[h];
        if pirate {
            for (e, r) in self.routes.iter().enumerate() {
                if let Some(r) = r {
                    let edge = &self.board.edges[e];
                    if r.ship && tile.vertices.contains(&edge.a) && tile.vertices.contains(&edge.b)
                    {
                        owners.insert(r.owner);
                    }
                }
            }
        } else {
            for v in &tile.vertices {
                if let Some(b) = self.buildings[*v] {
                    owners.insert(b.owner);
                }
            }
        }
        owners
            .into_iter()
            .filter(|p| {
                *p != pid
                    && self.players[*p].hand() > 0
                    && (!self.friendly || self.score(*p, false) > 2)
            })
            .collect()
    }
    pub(crate) fn discovery_gold(&mut self, pid: usize, n: usize) {
        if self.bank.iter().sum::<usize>() == 0 {
            return;
        }
        self.sea.gold_phase = self.phase.clone();
        self.sea.gold_actors = self.actors.clone();
        *self.sea.gold.entry(pid).or_default() += n;
        self.phase = "choose_gold".into();
        self.actors = vec![pid];
    }
    pub(crate) fn choose_gold(&mut self, pid: usize, a: &Value) -> Result<(), String> {
        let n = self.sea.gold[&pid].min(self.bank.iter().sum());
        let names = a["resources"]
            .as_array()
            .filter(|x| x.len() == n)
            .ok_or("choose exact gold resource count")?;
        let mut counts = [0; 5];
        for name in names {
            counts[material(name)?] += 1;
        }
        if (0..5).any(|r| counts[r] > self.bank[r]) {
            return Err("gold resource unavailable".into());
        }
        for (r, count) in counts.iter().enumerate() {
            self.bank[r] -= count;
            self.players[pid].resources[r] += count;
        }
        self.sea.gold.remove(&pid);
        if self.bank.iter().sum::<usize>() == 0 {
            self.sea.gold.clear();
        }
        if !self.sea.gold.is_empty() {
            self.actors = self.sea.gold.keys().copied().collect();
        } else if self.ck.enabled && !self.ck.aqueduct.is_empty() {
            self.phase = "choose_aqueduct".into();
            self.actors = self.ck.aqueduct.iter().copied().collect();
        } else {
            self.phase = self.sea.gold_phase.clone();
            self.actors = self.sea.gold_actors.clone();
        }
        Ok(())
    }
    pub(crate) fn settle_island(&mut self, pid: usize, v: usize) {
        if let Some(region) = self.sea.islands[v].clone()
            && !self.players[pid].settled_islands.contains(&region)
        {
            self.players[pid].settled_islands.push(region.clone());
            self.players[pid].settled_islands.sort();
            if !self.players[pid].home_islands.contains(&region) {
                self.players[pid].island_points += self.sea.bonus;
                self.log.push(
                    format!(
                        "Player {} settled a new island (+{} VP).",
                        pid + 1,
                        self.sea.bonus
                    )
                    .into(),
                );
            }
        }
    }
    fn map_discovery(&mut self, h: usize) {
        let tile = &self.board.hexes[h];
        let mut regions = BTreeSet::new();
        for (i, other) in self.board.hexes.iter().enumerate() {
            if i == h || other.terrain == "SEA" {
                continue;
            }
            let shared: Vec<_> = tile
                .vertices
                .iter()
                .filter(|v| other.vertices.contains(v))
                .collect();
            if shared.len() == 2 {
                for v in shared {
                    if let Some(region) = &self.sea.islands[*v] {
                        regions.insert(region.clone());
                    }
                }
            }
        }
        let region = regions
            .iter()
            .next()
            .cloned()
            .unwrap_or_else(|| format!("fog-{}", tile.id));
        if regions.len() > 1 {
            for r in self.sea.islands.iter_mut().flatten() {
                if regions.contains(r) {
                    *r = region.clone();
                }
            }
            for p in &mut self.players {
                for set in [&mut p.home_islands, &mut p.settled_islands] {
                    if set.iter().any(|r| regions.contains(r)) {
                        set.retain(|r| !regions.contains(r));
                        set.push(region.clone());
                        set.sort();
                    }
                }
            }
        }
        for v in &tile.vertices {
            self.sea.islands[*v].get_or_insert(region.clone());
        }
    }
    pub(crate) fn discover(&mut self, pid: usize, edge: usize) -> usize {
        let e = &self.board.edges[edge];
        let mut candidates: Vec<_> = self
            .sea
            .fog
            .keys()
            .filter(|h| {
                !self.sea.discovered.contains(h)
                    && self.board.hexes[**h]
                        .vertices
                        .iter()
                        .any(|v| *v == e.a || *v == e.b)
            })
            .copied()
            .collect();
        candidates.sort_by_key(|h| self.board.hexes[*h].id.clone());
        let mut gold = 0;
        for h in candidates {
            let (terrain, number) = self.sea.fog[&h].clone();
            let vertices = self.board.hexes[h].vertices.clone();
            let tile = &mut Arc::make_mut(&mut self.board).hexes[h];
            tile.terrain = terrain.clone();
            tile.number = number;
            self.sea.discovered.insert(h);
            let mut initial: Value =
                serde_json::from_str(&self.initial_view).expect("validated template");
            let public = &mut initial["layout"]["hexes"][&self.board.hexes[h].id];
            public["terrain"] = json!(terrain.to_lowercase());
            public["number"] = json!(number);
            public["fog"] = json!(false);
            self.initial_view = Arc::new(serde_json::to_string(&initial).expect("JSON template"));
            if terrain != "SEA" {
                self.map_discovery(h);
            }
            for i in 0..self.board.edges.len() {
                let edge = &self.board.edges[i];
                if !vertices.contains(&edge.a) || !vertices.contains(&edge.b) {
                    continue;
                }
                let adjacent: Vec<_> = self
                    .board
                    .hexes
                    .iter()
                    .filter(|h| h.vertices.contains(&edge.a) && h.vertices.contains(&edge.b))
                    .collect();
                let road = adjacent.iter().any(|h| h.terrain != "SEA");
                let ship = self.sea.allow_ships
                    && (adjacent.len() == 1 || adjacent.iter().any(|h| h.terrain == "SEA"));
                let edge = &mut Arc::make_mut(&mut self.board).edges[i];
                edge.road = road;
                edge.ship = ship;
            }
            if let Some(r) = self.board.hexes[h].resource() {
                if self.bank[r] > 0 {
                    self.bank[r] -= 1;
                    self.players[pid].resources[r] += 1;
                }
            } else if terrain == "GOLD" {
                gold += 1;
            }
            self.log
                .push(format!("Player {} discovered {}.", pid + 1, terrain.to_lowercase()).into());
        }
        gold
    }
}
