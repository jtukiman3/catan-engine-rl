//! Progress card legality, parameter choices and effects.
use crate::ck::{
    Choice, Knight, LEVELS, MATERIALS, Merchant, Retreat, TRACK_COMMODITY, TRACKS, all_counts,
    all_resources, material_all, track,
};
use crate::game::{Game, RES, material};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub(crate) fn progress_track(card: &str) -> usize {
    match card {
        "ALCHEMIST" | "CRANE" | "ENGINEER" | "INVENTOR" | "IRRIGATION" | "MEDICINE" | "MINING"
        | "PRINTER" | "ROAD_BUILDING" | "SMITH" => 0,
        "COMMERCIAL_HARBOR" | "MASTER_MERCHANT" | "MERCHANT" | "MERCHANT_FLEET"
        | "RESOURCE_MONOPOLY" | "TRADE_MONOPOLY" => 1,
        _ => 2,
    }
}
impl Game {
    pub(crate) fn progress_actions(&self, pid: usize, before: bool) -> Vec<Value> {
        let cards: BTreeSet<_> = self.players[pid].progress.iter().collect();
        let p = &self.players[pid];
        let mut out = vec![];
        for card in cards {
            let mut base = json!({"type":"play_progress","card":card});
            if before {
                if card == "ALCHEMIST" {
                    for a in 1..=6 {
                        for b in 1..=6 {
                            base["dice"] = json!([a, b]);
                            out.push(base.clone());
                        }
                    }
                }
                continue;
            }
            match card.as_str() {
                "CRANE" => {
                    let cities = self.city_vertices(pid);
                    for (t, name) in TRACKS.iter().enumerate() {
                        let level = p.improvements[t];
                        if !cities.is_empty()
                            && level < 5
                            && p.commodities[TRACK_COMMODITY[t]] >= level
                        {
                            let mut a = base.clone();
                            a["track"] = json!(name);
                            if level + 1 >= 4 {
                                for v in &cities {
                                    if self.ck.metro.get(v).is_none_or(|held| *held == t) {
                                        a["vertex"] = json!(self.board.vertices[*v]);
                                        out.push(a.clone());
                                    }
                                }
                            } else {
                                out.push(a);
                            }
                        }
                    }
                }
                "ENGINEER" => {
                    if self.wall_count(pid) < 3 {
                        for v in self.city_vertices(pid) {
                            if !self.ck.walls.contains(&v) {
                                base["vertex"] = json!(self.board.vertices[v]);
                                out.push(base.clone());
                            }
                        }
                    }
                }
                "INVENTOR" => {
                    let tiles: Vec<_> = self
                        .board
                        .hexes
                        .iter()
                        .filter(|h| h.number.is_some_and(|n| ![2, 6, 8, 12].contains(&n)))
                        .collect();
                    for (i, a) in tiles.iter().enumerate() {
                        for b in &tiles[i + 1..] {
                            base["hex_a"] = json!(a.id);
                            base["hex_b"] = json!(b.id);
                            out.push(base.clone());
                        }
                    }
                }
                "MEDICINE" => {
                    if p.has(&[0, 0, 0, 1, 2]) && self.city_vertices(pid).len() < 4 {
                        for (v, b) in self.buildings.iter().enumerate() {
                            if b.is_some_and(|b| b.owner == pid && !b.city) {
                                base["vertex"] = json!(self.board.vertices[v]);
                                out.push(base.clone());
                            }
                        }
                    }
                }
                "MERCHANT" => {
                    for h in &self.board.hexes {
                        if h.resource().is_some()
                            && h.vertices
                                .iter()
                                .any(|v| self.buildings[*v].is_some_and(|b| b.owner == pid))
                        {
                            base["hex"] = json!(h.id);
                            out.push(base.clone());
                        }
                    }
                }
                "MERCHANT_FLEET" => {
                    for name in MATERIALS {
                        base["material"] = json!(name);
                        out.push(base.clone());
                    }
                }
                "RESOURCE_MONOPOLY" => {
                    for name in RES {
                        base["resource"] = json!(name);
                        out.push(base.clone());
                    }
                }
                "TRADE_MONOPOLY" => {
                    for name in &MATERIALS[5..] {
                        base["commodity"] = json!(name);
                        out.push(base.clone());
                    }
                }
                "MASTER_MERCHANT" | "SPY" | "DESERTER" => {
                    for other in 0..self.players.len() {
                        if other == pid {
                            continue;
                        }
                        let legal = match card.as_str() {
                            "MASTER_MERCHANT" => {
                                self.score(other, true) > self.score(pid, true)
                                    && self.players[other].hand() > 0
                            }
                            "SPY" => !self.players[other].progress.is_empty(),
                            _ => self.ck.knights.iter().flatten().any(|k| k.owner == other),
                        };
                        if legal {
                            base["player"] = json!(other);
                            out.push(base.clone());
                        }
                    }
                }
                "BISHOP" => {
                    if self.ck.attacked {
                        for (i, h) in self.board.hexes.iter().enumerate() {
                            if h.terrain != "SEA"
                                && Some(i) != self.robber
                                && self.friendly_hex(pid, i, false)
                            {
                                base["hex"] = json!(h.id);
                                out.push(base.clone());
                            }
                        }
                    }
                }
                "DIPLOMAT" => {
                    for (e, r) in self.routes.iter().enumerate() {
                        if let Some(r) = r {
                            let edge = &self.board.edges[e];
                            let open = [edge.a, edge.b].iter().any(|v| {
                                self.board.incident[*v]
                                    .iter()
                                    .filter(|e| {
                                        self.routes[**e].is_some_and(|s| s.owner == r.owner)
                                    })
                                    .count()
                                    == 1
                                    && !self.buildings[*v].is_some_and(|b| b.owner == r.owner)
                                    && !self.ck.knights[*v].is_some_and(|k| k.owner == r.owner)
                            });
                            if open && self.knights_connected(r.owner, Some(e), None) {
                                base["edge"] = json!(edge.id);
                                out.push(base.clone());
                            }
                        }
                    }
                }
                "INTRIGUE" => {
                    for (v, k) in self.ck.knights.iter().enumerate() {
                        if k.is_some_and(|k| k.owner != pid) && self.route_at(pid, v) {
                            base["vertex"] = json!(self.board.vertices[v]);
                            out.push(base.clone());
                        }
                    }
                }
                "SMITH" => {
                    let mut eligible: Vec<_> = self
                        .ck
                        .knights
                        .iter()
                        .enumerate()
                        .filter(|(_, k)| {
                            k.is_some_and(|k| {
                                k.owner == pid
                                    && k.level < 3
                                    && k.promoted_turn != self.turn as i64
                                    && (k.level == 1 || p.improvements[2] >= 3)
                            })
                        })
                        .map(|(v, _)| v)
                        .collect();
                    eligible.sort_by_key(|v| {
                        self.ck
                            .knight_order
                            .iter()
                            .position(|old| old == v)
                            .unwrap_or(usize::MAX)
                    });
                    let mut choices: Vec<Vec<usize>> = eligible.iter().map(|v| vec![*v]).collect();
                    for (i, a) in eligible.iter().enumerate() {
                        for b in &eligible[i + 1..] {
                            choices.push(vec![*a, *b]);
                        }
                    }
                    for choice in choices {
                        let mut remaining = [0isize; 3];
                        for k in self.ck.knights.iter().flatten().filter(|k| k.owner == pid) {
                            remaining[k.level - 1] += 1;
                        }
                        for v in &choice {
                            let k = self.ck.knights[*v].unwrap();
                            remaining[k.level - 1] -= 1;
                            remaining[k.level] += 1;
                        }
                        if remaining.iter().all(|n| *n <= 2) {
                            base["vertices"] = json!(
                                choice
                                    .iter()
                                    .map(|v| &self.board.vertices[*v])
                                    .collect::<Vec<_>>()
                            );
                            out.push(base.clone());
                        }
                    }
                }
                "IRRIGATION" | "MINING" => {
                    let r = if card == "IRRIGATION" { 3 } else { 4 };
                    if self.bank[r] > 0
                        && self.board.hexes.iter().any(|h| {
                            h.resource() == Some(r)
                                && h.vertices
                                    .iter()
                                    .any(|v| self.buildings[*v].is_some_and(|b| b.owner == pid))
                        })
                    {
                        out.push(base);
                    }
                }
                "ROAD_BUILDING" => {
                    if (0..self.routes.len()).any(|e| {
                        [false, true]
                            .iter()
                            .any(|ship| self.place_route_kind(pid, e, *ship, false, None))
                    }) {
                        out.push(base);
                    }
                }
                "SABOTEUR" | "WEDDING" => {
                    if (0..self.players.len()).any(|other| {
                        other != pid
                            && self.players[other].hand() > 0
                            && if card == "SABOTEUR" {
                                self.score(other, true) >= self.score(pid, true)
                            } else {
                                self.score(other, true) > self.score(pid, true)
                            }
                    }) {
                        out.push(base);
                    }
                }
                "WARLORD" => {
                    if self
                        .ck
                        .knights
                        .iter()
                        .flatten()
                        .any(|k| k.owner == pid && !k.active)
                    {
                        out.push(base);
                    }
                }
                "COMMERCIAL_HARBOR" if p.resources.iter().sum::<usize>() > 0 => {
                    out.push(base);
                }
                _ => {}
            }
        }
        out
    }
    pub(crate) fn draw_progress(&mut self, pid: usize, t: usize) {
        if self.ck.decks[t].is_empty() {
            return;
        }
        let card = Arc::make_mut(&mut self.ck.decks[t]).remove(0);
        if ["CONSTITUTION", "PRINTER"].contains(&card.as_str()) {
            self.players[pid].progress_vp += 1;
            self.log.push(
                format!(
                    "Player {} revealed {} (+1 VP).",
                    pid + 1,
                    if card == "PRINTER" {
                        "Printer"
                    } else {
                        "Constitution"
                    }
                )
                .into(),
            );
        } else {
            self.players[pid].progress.push(card);
        }
    }
    pub(crate) fn return_progress(&mut self, card: String) {
        Arc::make_mut(&mut self.ck.decks[progress_track(&card)]).push(card);
    }
    pub(crate) fn progress_discard_if_needed(&mut self) {
        self.ck.progress_discards = (0..self.players.len())
            .filter(|p| *p != self.current_player && self.players[*p].progress.len() > 4)
            .collect();
        if !self.ck.progress_discards.is_empty() {
            self.phase = "discard_progress".into();
            self.actors = vec![self.ck.progress_discards[0]];
        }
    }
    fn choice(&mut self, kind: &str, pid: usize, queue: Vec<usize>, acting: usize) {
        self.ck.choice = Some(Choice {
            kind: kind.into(),
            actor: pid,
            queue,
            offered: None,
            removed: None,
        });
        self.phase = "progress_choice".into();
        self.actors = vec![acting];
    }
    fn finish_choice(&mut self) {
        let actor = self
            .ck
            .choice
            .take()
            .map(|p| p.actor)
            .unwrap_or(self.current_player);
        self.phase = "action".into();
        self.actors = vec![actor];
    }
    fn next_choice(&mut self) {
        let pending = self.ck.choice.as_mut().unwrap();
        pending.queue.remove(0);
        if pending.queue.is_empty() {
            self.finish_choice();
        } else {
            self.actors = vec![pending.queue[0]];
        }
    }
    fn deserter_positions(&self, pid: usize, requested: usize) -> Vec<(usize, usize)> {
        let level = if self.knight_count(pid, requested) >= 2 {
            1
        } else {
            requested
        };
        if self.knight_count(pid, level) >= 2 {
            return vec![];
        }
        (0..self.buildings.len())
            .filter(|v| self.can_knight(pid, *v))
            .map(|v| (v, level))
            .collect()
    }
    pub(crate) fn ck_choices(&self, pid: usize) -> Vec<Value> {
        if !self.ck.enabled {
            return vec![];
        }
        match self.phase.as_str() {
            "choose_aqueduct" => RES
                .iter()
                .enumerate()
                .filter(|(r, _)| self.bank[*r] > 0)
                .map(|(_, name)| json!({"type":"choose_aqueduct","resource":name}))
                .collect(),
            "choose_city_loss" => self
                .buildings
                .iter()
                .enumerate()
                .filter(|(v, b)| {
                    b.is_some_and(|b| b.owner == pid && b.city) && !self.ck.metro.contains_key(v)
                })
                .map(|(v, _)| json!({"type":"choose_city_loss","vertex":self.board.vertices[v]}))
                .collect(),
            "choose_progress" => {
                let required = self.ck.pending_progress[0].1;
                TRACKS
                    .iter()
                    .enumerate()
                    .filter(|(t, _)| required.is_none_or(|r| r == *t))
                    .map(|(_, name)| json!({"type":"choose_progress","track":name}))
                    .collect()
            }
            "discard_progress" => self.players[pid]
                .progress
                .iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|card| json!({"type":"discard_progress","card":card}))
                .collect(),
            "retreat_knight" => {
                let pending = self.ck.retreat.as_ref().unwrap();
                self.knight_paths(pid, pending.origin, None)
                    .into_iter()
                    .map(|v| json!({"type":"retreat_knight","vertex":self.board.vertices[v]}))
                    .collect()
            }
            "progress_choice" => {
                let pending = self.ck.choice.as_ref().unwrap();
                let target = pending.queue[0];
                match pending.kind.as_str() {
                    "deserter_remove"=>self.ck.knights.iter().enumerate().filter(|(_,k)|k.is_some_and(|k|k.owner==target)).map(|(v,_)|json!({"type":"progress_choice","vertex":self.board.vertices[v]})).collect(),
                    "deserter_place"=>{let mut a:Vec<_>=self.deserter_positions(pending.actor,pending.removed.unwrap().level).iter().map(|(v,l)|json!({"type":"progress_choice","vertex":self.board.vertices[*v],"level":LEVELS[l-1]})).collect();a.push(json!({"type":"progress_choice","vertex":null}));a},
                    "saboteur"|"wedding"=>vec![json!({"type":"progress_choice","choice":if pending.kind=="saboteur" {"discard"} else {"give"},"count":if pending.kind=="saboteur" {self.players[target].hand()/2} else {self.players[target].hand().min(2)}})],
                    "master_merchant"=>vec![json!({"type":"progress_choice","choice":"take","count":self.players[target].hand().min(2)})],
                    "commercial_return"=>{let mut a:Vec<_>=self.players[target].commodities.iter().enumerate().filter(|(_,n)|**n>0).map(|(c,_)|json!({"type":"progress_choice","commodity":MATERIALS[c+5]})).collect();if a.is_empty() {a.push(json!({"type":"progress_choice","commodity":null}));}a},
                    "spy"=>self.players[target].progress.iter().collect::<BTreeSet<_>>().into_iter().map(|card|json!({"type":"progress_choice","card":card})).collect(),
                    _=>vec![],
                }
            }
            _ => vec![],
        }
    }
    fn vertex_named(&self, name: &Value) -> Result<usize, String> {
        name.as_str()
            .and_then(|n| self.board.vertex_index.get(n))
            .copied()
            .ok_or("unknown vertex".into())
    }
    pub(crate) fn ck_act(&mut self, pid: usize, a: &Value) -> Result<(), String> {
        match a["type"].as_str().unwrap() {
            "build_knight" => {
                let v = self.vertex(a)?;
                self.pay(pid, &[0, 0, 1, 0, 1]);
                self.put_knight(
                    v,
                    Knight {
                        owner: pid,
                        level: 1,
                        active: false,
                        activated_turn: self.turn as i64,
                        acted_turn: -1,
                        promoted_turn: -1,
                    },
                );
            }
            "activate_knight" => {
                let v = self.vertex(a)?;
                self.pay(pid, &[0, 0, 0, 1, 0]);
                let k = self.ck.knights[v].as_mut().unwrap();
                k.active = true;
                k.activated_turn = self.turn as i64;
            }
            "promote_knight" => {
                let v = self.vertex(a)?;
                self.pay(pid, &[0, 0, 1, 0, 1]);
                let k = self.ck.knights[v].as_mut().unwrap();
                k.level += 1;
                k.promoted_turn = self.turn as i64;
            }
            "move_knight" | "displace_knight" => {
                let from = self.vertex_named(&a["from_vertex"])?;
                let to = self.vertex_named(&a["to_vertex"])?;
                let displaced = self.take_knight(to);
                let mut moved = self.take_knight(from).unwrap();
                moved.active = false;
                moved.acted_turn = self.turn as i64;
                self.put_knight(to, moved);
                if let Some(old) = displaced {
                    self.displace(pid, to, old);
                }
            }
            "retreat_knight" => {
                let v = self.vertex(a)?;
                let p = self.ck.retreat.take().unwrap();
                self.put_knight(v, p.knight);
                self.phase = "action".into();
                self.actors = vec![p.resume_player];
            }
            "chase_token" => {
                let v = self.vertex_named(&a["knight_vertex"])?;
                let h = self.hex_id(&a["hex"])?;
                let pirate = a["token"] == "pirate";
                self.pending_token = a["token"].as_str().map(String::from);
                let k = self.ck.knights[v].as_mut().unwrap();
                k.active = false;
                k.acted_turn = self.turn as i64;
                if pirate {
                    self.sea.pirate = Some(h);
                } else {
                    self.robber = Some(h);
                }
                self.victims = self.token_victims(pid, h, pirate);
                if !self.victims.is_empty() {
                    self.resume_phase = "action".into();
                    self.phase = "steal".into();
                    self.actors = vec![pid];
                }
            }
            "build_wall" => {
                let v = self.vertex(a)?;
                self.pay(pid, &[2, 0, 0, 0, 0]);
                self.ck.walls.insert(v);
            }
            "improve_city" => {
                let t = track(&a["track"])?;
                let v = if a.get("vertex").is_some() {
                    Some(self.vertex(a)?)
                } else {
                    None
                };
                self.improve(pid, t, v, false)?;
            }
            "choose_aqueduct" => {
                let r = material(&a["resource"])?;
                self.bank[r] -= 1;
                self.players[pid].resources[r] += 1;
                self.ck.aqueduct.remove(&pid);
                if self.ck.aqueduct.is_empty() {
                    self.action_phase();
                } else {
                    self.actors = self.ck.aqueduct.iter().copied().collect();
                }
            }
            "choose_city_loss" => {
                let v = self.vertex(a)?;
                self.buildings[v].as_mut().unwrap().city = false;
                self.ck.walls.remove(&v);
                self.ck.city_losses.remove(0);
                if self.ck.city_losses.is_empty() {
                    self.phase = "roll".into();
                    self.actors = vec![self.current_player];
                    self.finish_ck_roll();
                } else {
                    self.actors = vec![self.ck.city_losses[0]];
                }
            }
            "choose_progress" => {
                let t = track(&a["track"])?;
                self.draw_progress(pid, t);
                self.ck.pending_progress.remove(0);
                if self.ck.pending_progress.is_empty() {
                    self.phase = "roll".into();
                    self.actors = vec![self.current_player];
                    self.progress_discard_if_needed();
                    if self.phase == "roll" {
                        self.finish_ck_roll();
                    }
                } else {
                    self.actors = vec![self.ck.pending_progress[0].0];
                }
            }
            "discard_progress" => {
                let card = a["card"].as_str().unwrap();
                let i = self.players[pid]
                    .progress
                    .iter()
                    .position(|c| c == card)
                    .unwrap();
                let card = self.players[pid].progress.remove(i);
                self.return_progress(card);
                if self.players[pid].progress.len() <= 4 {
                    self.ck.progress_discards.remove(0);
                }
                if !self.ck.progress_discards.is_empty() {
                    self.actors = vec![self.ck.progress_discards[0]];
                } else if self.ck.end_turn {
                    self.ck.end_turn = false;
                    self.phase = "action".into();
                    self.complete_turn(pid);
                } else {
                    self.phase = "roll".into();
                    self.actors = vec![self.current_player];
                    self.finish_ck_roll();
                }
            }
            "progress_choice" => self.apply_choice(pid, a)?,
            "commercial_harbor_offer" => {
                let target = a["player"].as_u64().unwrap() as usize;
                let r = material(&a["resource"])?;
                self.choice("commercial_return", pid, vec![target], target);
                self.ck.choice.as_mut().unwrap().offered = Some(r);
            }
            "play_progress" => self.play_progress(pid, a)?,
            _ => return Err("unsupported action".into()),
        }
        Ok(())
    }
    fn displace(&mut self, actor: usize, origin: usize, knight: Knight) {
        if !self.knight_paths(knight.owner, origin, None).is_empty() {
            self.ck.retreat = Some(Retreat {
                owner: knight.owner,
                origin,
                knight,
                resume_player: actor,
            });
            self.phase = "retreat_knight".into();
            self.actors = vec![knight.owner];
        }
    }
    fn apply_choice(&mut self, _pid: usize, a: &Value) -> Result<(), String> {
        let p = self.ck.choice.clone().unwrap();
        let actor = p.actor;
        let target = p.queue[0];
        match p.kind.as_str() {
            "deserter_remove" => {
                let v = self.vertex(a)?;
                let k = self.take_knight(v).unwrap();
                let pending = self.ck.choice.as_mut().unwrap();
                pending.kind = "deserter_place".into();
                pending.removed = Some(k);
                pending.queue = vec![actor];
                self.actors = vec![actor];
                if self.deserter_positions(actor, k.level).is_empty() {
                    self.finish_choice();
                }
            }
            "deserter_place" => {
                if a["vertex"].is_null() {
                    self.finish_choice();
                } else {
                    let v = self.vertex(a)?;
                    let level = LEVELS
                        .iter()
                        .position(|name| a["level"].as_str() == Some(name))
                        .unwrap()
                        + 1;
                    let mut k = p.removed.unwrap();
                    k.owner = actor;
                    k.level = level;
                    self.put_knight(v, k);
                    self.finish_choice();
                }
            }
            "saboteur" | "wedding" | "master_merchant" => {
                let c = all_counts(&a["cards"], true)?;
                let expected = if p.kind == "saboteur" {
                    self.players[target].hand() / 2
                } else {
                    self.players[target].hand().min(2)
                };
                if c.iter().sum::<usize>() != expected
                    || (0..8).any(|r| c[r] > self.hand_material(target, r))
                {
                    return Err("choose exact owned material count".into());
                }
                for (r, n) in c.iter().enumerate() {
                    self.change_hand(target, r, -(*n as i64));
                    if p.kind == "saboteur" {
                        self.change_bank(r, *n as i64);
                    } else {
                        self.change_hand(actor, r, *n as i64);
                    }
                }
                if p.kind == "master_merchant" {
                    self.finish_choice();
                } else {
                    self.next_choice();
                }
            }
            "commercial_return" => {
                if !a["commodity"].is_null() {
                    let c = material_all(&a["commodity"])?;
                    let r = p.offered.unwrap();
                    self.change_hand(actor, r, -1);
                    self.change_hand(target, r, 1);
                    self.change_hand(target, c, -1);
                    self.change_hand(actor, c, 1);
                }
                self.ck.harbor.remove(&target);
                self.finish_choice();
            }
            "spy" => {
                let card = a["card"].as_str().unwrap();
                let i = self.players[target]
                    .progress
                    .iter()
                    .position(|c| c == card)
                    .unwrap();
                let card = self.players[target].progress.remove(i);
                self.players[actor].progress.push(card);
                self.finish_choice();
            }
            _ => return Err("unknown progress choice".into()),
        }
        Ok(())
    }
    fn play_progress(&mut self, pid: usize, a: &Value) -> Result<(), String> {
        let card = a["card"].as_str().unwrap();
        let i = self.players[pid]
            .progress
            .iter()
            .position(|c| c == card)
            .unwrap();
        let removed = self.players[pid].progress.remove(i);
        self.return_progress(removed);
        match card {
            "ALCHEMIST" => {
                let dice = [
                    a["dice"][0].as_u64().unwrap() as usize,
                    a["dice"][1].as_u64().unwrap() as usize,
                ];
                let event = self.rng.below(6);
                self.resolve_roll(pid, dice, Some(event));
            }
            "CRANE" => {
                let t = track(&a["track"])?;
                let v = if a.get("vertex").is_some() {
                    Some(self.vertex(a)?)
                } else {
                    None
                };
                self.improve(pid, t, v, true)?;
            }
            "ENGINEER" => {
                let v = self.vertex(a)?;
                self.ck.walls.insert(v);
            }
            "INVENTOR" => {
                let x = self.hex_id(&a["hex_a"])?;
                let y = self.hex_id(&a["hex_b"])?;
                let left = self.board.hexes[x].number;
                let right = self.board.hexes[y].number;
                let board = Arc::make_mut(&mut self.board);
                board.hexes[x].number = right;
                board.hexes[y].number = left;
                let mut initial: Value =
                    serde_json::from_str(&self.initial_view).expect("validated template");
                for h in [x, y] {
                    let tile = &self.board.hexes[h];
                    if initial["layout"]["hexes"].get(&tile.id).is_some() {
                        initial["layout"]["hexes"][&tile.id]["number"] = json!(tile.number);
                    }
                }
                self.initial_view =
                    Arc::new(serde_json::to_string(&initial).expect("JSON template"));
            }
            "IRRIGATION" | "MINING" => {
                let r = if card == "IRRIGATION" { 3 } else { 4 };
                let count = 2 * self
                    .board
                    .hexes
                    .iter()
                    .filter(|h| {
                        h.resource() == Some(r)
                            && h.vertices
                                .iter()
                                .any(|v| self.buildings[*v].is_some_and(|b| b.owner == pid))
                    })
                    .count();
                let n = count.min(self.bank[r]);
                self.bank[r] -= n;
                self.players[pid].resources[r] += n;
            }
            "MEDICINE" => {
                let v = self.vertex(a)?;
                self.pay(pid, &[0, 0, 0, 1, 2]);
                self.buildings[v].as_mut().unwrap().city = true;
            }
            "MERCHANT" => {
                let h = self.hex_id(&a["hex"])?;
                self.ck.merchant = Some(Merchant {
                    owner: pid,
                    resource: self.board.hexes[h].resource().unwrap(),
                    hex: h,
                });
            }
            "MERCHANT_FLEET" => self.players[pid].fleet = Some(material_all(&a["material"])?),
            "RESOURCE_MONOPOLY" | "TRADE_MONOPOLY" => {
                let r = material_all(
                    &a[if card == "RESOURCE_MONOPOLY" {
                        "resource"
                    } else {
                        "commodity"
                    }],
                )?;
                for other in 0..self.players.len() {
                    if other != pid {
                        let n = self.hand_material(other, r).min(if r < 5 { 2 } else { 1 });
                        self.change_hand(other, r, -(n as i64));
                        self.change_hand(pid, r, n as i64);
                    }
                }
            }
            "BISHOP" => {
                let h = self.hex_id(&a["hex"])?;
                self.robber = Some(h);
                for victim in self.token_victims(pid, h, false) {
                    self.steal_material(pid, victim);
                }
            }
            "ROAD_BUILDING" => {
                let roads = 15
                    - self
                        .routes
                        .iter()
                        .flatten()
                        .filter(|r| r.owner == pid && !r.ship)
                        .count();
                let ships = if self.sea.allow_ships {
                    15 - self
                        .routes
                        .iter()
                        .flatten()
                        .filter(|r| r.owner == pid && r.ship)
                        .count()
                } else {
                    0
                };
                self.free_routes = (roads + ships).min(2);
                self.resume_phase = "action".into();
                self.phase = "road_building".into();
            }
            "SMITH" => {
                let mut vertices: Vec<_> = a["vertices"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| self.vertex_named(v).unwrap())
                    .collect();
                vertices.sort_by_key(|v| std::cmp::Reverse(self.ck.knights[*v].unwrap().level));
                for v in vertices {
                    let k = self.ck.knights[v].as_mut().unwrap();
                    k.level += 1;
                    k.promoted_turn = self.turn as i64;
                }
            }
            "WARLORD" => {
                for k in self
                    .ck
                    .knights
                    .iter_mut()
                    .flatten()
                    .filter(|k| k.owner == pid && !k.active)
                {
                    k.active = true;
                    k.activated_turn = self.turn as i64;
                }
            }
            "DIPLOMAT" => {
                let e = self.edge(a)?;
                let r = self.routes[e].take().unwrap();
                if r.owner == pid {
                    self.free_routes = 1;
                    self.free_kind = Some(r.ship);
                    self.resume_phase = "action".into();
                    self.phase = "road_building".into();
                }
            }
            "INTRIGUE" => {
                let v = self.vertex(a)?;
                let k = self.take_knight(v).unwrap();
                self.displace(pid, v, k);
            }
            "DESERTER" | "MASTER_MERCHANT" | "SPY" => {
                let target = a["player"].as_u64().unwrap() as usize;
                let kind = match card {
                    "DESERTER" => "deserter_remove",
                    "MASTER_MERCHANT" => "master_merchant",
                    _ => "spy",
                };
                self.choice(
                    kind,
                    pid,
                    vec![target],
                    if card == "DESERTER" { target } else { pid },
                );
            }
            "SABOTEUR" | "WEDDING" => {
                let targets: Vec<_> = (0..self.players.len())
                    .filter(|p| {
                        *p != pid
                            && if card == "SABOTEUR" {
                                self.score(*p, true) >= self.score(pid, true)
                            } else {
                                self.score(*p, true) > self.score(pid, true)
                                    && self.players[*p].hand() > 0
                            }
                    })
                    .collect();
                if !targets.is_empty() {
                    let acting = targets[0];
                    self.choice(
                        if card == "SABOTEUR" {
                            "saboteur"
                        } else {
                            "wedding"
                        },
                        pid,
                        targets,
                        acting,
                    );
                }
            }
            "COMMERCIAL_HARBOR" => {
                self.ck.harbor = (0..self.players.len()).filter(|p| *p != pid).collect()
            }
            _ => return Err("unknown progress card".into()),
        }
        Ok(())
    }
    pub(crate) fn ck_view(&self, v: &mut Value, pid: usize) {
        for (i, p) in self.players.iter().enumerate() {
            let info = &mut v["players"][i];
            info["progress_count"] = json!(p.progress.len());
            info["progress_vp"] = json!(p.progress_vp);
            info["defender_points"] = json!(p.defender);
            info["walls"] = json!(self.wall_count(i));
            info["has_merchant"] = json!(self.ck.merchant.as_ref().is_some_and(|m| m.owner == i));
            info["improvements"] = json!(
                TRACKS
                    .iter()
                    .zip(p.improvements)
                    .collect::<BTreeMap<_, _>>()
            );
        }
        let p = &self.players[pid];
        v["you"]["commodities"] = json!(
            MATERIALS[5..]
                .iter()
                .zip(p.commodities)
                .collect::<BTreeMap<_, _>>()
        );
        v["you"]["progress_cards"] = json!(p.progress);
        v["you"]["improvements"] = json!(
            TRACKS
                .iter()
                .zip(p.improvements)
                .collect::<BTreeMap<_, _>>()
        );
        if !self.ck.enabled {
            return;
        }
        v["event_die"] = json!(self.ck.last_event);
        v["barbarian"] = json!({"distance":self.ck.distance,"start_distance":self.ck.start_distance,"attacked":self.ck.attacked,"strength":self.buildings.iter().flatten().filter(|b|b.city).count(),"defense":self.ck.knights.iter().flatten().filter(|k|k.active).map(|k|k.level).sum::<usize>(),"resolving":!self.ck.city_losses.is_empty()});
        v["knights"] = json!(
            self.ck
                .knights
                .iter()
                .enumerate()
                .filter_map(|(v, k)| k.map(|k| (
                    &self.board.vertices[v],
                    json!({"owner":k.owner,"level":LEVELS[k.level-1],"active":k.active})
                )))
                .collect::<BTreeMap<_, _>>()
        );
        v["walls"] = json!(
            self.ck
                .walls
                .iter()
                .map(|v| &self.board.vertices[*v])
                .collect::<Vec<_>>()
        );
        v["metropolis_tracks"] = json!(
            self.ck
                .metro
                .iter()
                .map(|(v, t)| (&self.board.vertices[*v], TRACKS[*t]))
                .collect::<BTreeMap<_, _>>()
        );
        v["merchant"]=self.ck.merchant.as_ref().map(|m|json!({"owner":m.owner,"resource":MATERIALS[m.resource],"hex":self.board.hexes[m.hex].id})).unwrap_or(Value::Null);
        v["progress_decks"] = json!(
            TRACKS
                .iter()
                .zip(self.ck.decks.iter().map(|d| d.len()))
                .collect::<BTreeMap<_, _>>()
        );
        v["commodity_bank"] = json!(
            MATERIALS[5..]
                .iter()
                .zip(self.ck.bank)
                .collect::<BTreeMap<_, _>>()
        );
        for (vertex, t) in &self.ck.metro {
            let _ = t;
            v["buildings"][&self.board.vertices[*vertex]]["kind"] = json!("METROPOLIS");
        }
        if self.phase == "progress_choice" && self.actors.contains(&pid) {
            let pending = self.ck.choice.as_ref().unwrap();
            let source = if pending.kind == "master_merchant" {
                pending.queue[0]
            } else {
                pid
            };
            let cards = std::array::from_fn(|r| self.hand_material(source, r));
            v["progress_choice"] = json!({"cards":all_resources(&cards)});
        }
    }
}
