//! Omniscient transition facts, projected into each seat by Python visibility.py.
use crate::cards::progress_track;
use crate::ck::TRACKS;
use crate::ck::{MATERIALS, ordered};
use crate::game::Game;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};

fn difference<'a>(a: &[&'a String], b: &[&String]) -> Vec<&'a String> {
    let mut counts: HashMap<&String, usize> = HashMap::new();
    for c in b {
        *counts.entry(c).or_default() += 1;
    }
    let mut remainder: HashMap<&String, usize> = HashMap::new();
    let mut order = vec![];
    for c in a {
        let n = counts.entry(c).or_default();
        if *n > 0 {
            *n -= 1;
        } else {
            if !remainder.contains_key(c) {
                order.push(*c);
            }
            *remainder.entry(c).or_default() += 1;
        }
    }
    order
        .into_iter()
        .flat_map(|c| std::iter::repeat_n(c, remainder[c]))
        .collect()
}
impl Game {
    pub fn event(&self, before: &Self, actor: usize, action: &Value, step: usize) -> Value {
        let kind = action["type"].as_str().unwrap();
        let pending = before.ck.choice.as_ref();
        let mut participants = BTreeSet::from([actor]);
        match kind {
            "steal" => {
                participants.insert(action["victim"].as_u64().unwrap() as usize);
            }
            "commercial_harbor_offer" => {
                participants.insert(action["player"].as_u64().unwrap() as usize);
            }
            "progress_choice" => {
                if let Some(p) = pending {
                    participants.insert(p.actor);
                    if let Some(target) = p.queue.first() {
                        participants.insert(*target);
                    }
                }
            }
            _ => {}
        }
        if pending.is_some_and(|p| p.kind == "saboteur") {
            participants = BTreeSet::from([actor]);
        }
        let public = [
            "setup_settlement",
            "setup_route",
            "roll",
            "choose_gold",
            "choose_aqueduct",
            "build_route",
            "build_settlement",
            "build_city",
            "buy_development",
            "play_development",
            "maritime_trade",
            "accept_trade",
            "move_ship",
            "build_knight",
            "activate_knight",
            "promote_knight",
            "build_wall",
            "improve_city",
            "choose_city_loss",
            "choose_progress",
            "discard_progress",
            "end_turn",
        ]
        .contains(&kind)
            || (kind == "play_progress" && action["card"] != "BISHOP");
        let fields = match kind {
            "discard" => vec!["resources"],
            "discard_progress" => vec!["card"],
            "commercial_harbor_offer" => vec!["resource"],
            "progress_choice"
                if pending.is_some_and(|p| {
                    [
                        "saboteur",
                        "wedding",
                        "master_merchant",
                        "spy",
                        "commercial_return",
                    ]
                    .contains(&p.kind.as_str())
                }) =>
            {
                vec!["card", "cards", "commodity"]
            }
            _ => vec![],
        };
        let mut materials = vec![];
        let mut cards = vec![];
        for pid in 0..self.players.len() {
            // Same material order and key order as visibility.transition_facts.
            let delta: Vec<(&str, i64)> = (0..8)
                .filter(|r| before.hand_material(pid, *r) != self.hand_material(pid, *r))
                .map(|r| {
                    (
                        MATERIALS[r],
                        self.hand_material(pid, r) as i64 - before.hand_material(pid, r) as i64,
                    )
                })
                .collect();
            if !delta.is_empty() {
                let mut audience = participants.clone();
                audience.insert(pid);
                if kind == "play_progress" && action["card"] == "BISHOP" {
                    audience = BTreeSet::from([actor, pid]);
                }
                let count_delta: i64 = delta.iter().map(|(_, n)| n).sum();
                materials.push(json!({"player":pid,"materials":ordered(delta),"count_delta":count_delta,"visible_to":if public {json!("public")} else {json!(audience)}}));
            }
            let old = &before.players[pid];
            let new = &self.players[pid];
            for (family, old_cards, new_cards) in [
                (
                    "development",
                    old.development
                        .iter()
                        .chain(&old.new_development)
                        .collect::<Vec<_>>(),
                    new.development
                        .iter()
                        .chain(&new.new_development)
                        .collect::<Vec<_>>(),
                ),
                (
                    "progress",
                    old.progress.iter().collect(),
                    new.progress.iter().collect(),
                ),
            ] {
                let gained = difference(&new_cards, &old_cards);
                let lost = difference(&old_cards, &new_cards);
                if gained.is_empty() && lost.is_empty() {
                    continue;
                }
                let mut audience = BTreeSet::from([pid]);
                if pending.is_some_and(|p| p.kind == "spy") {
                    audience.extend(&participants);
                }
                let mut change = json!({"player":pid,"family":family,"gained":gained,"lost":lost,"count_delta":gained.len() as i64-lost.len() as i64,"visible_to":audience});
                if family == "progress" {
                    for (key, list) in [("tracks_gained", gained), ("tracks_lost", lost)] {
                        // First-appearance order, as Python's Counter keeps it.
                        let mut counts: Vec<(&str, i64)> = vec![];
                        for card in list {
                            let track = TRACKS[progress_track(card)];
                            match counts.iter_mut().find(|(t, _)| *t == track) {
                                Some((_, n)) => *n += 1,
                                None => counts.push((track, 1)),
                            }
                        }
                        change[key] = ordered(counts);
                    }
                }
                cards.push(change);
            }
        }
        json!({"step":step,"actor":actor,"turn":before.turn,"action":action,"private_action_fields":fields,"action_visible_to":participants,"material_changes":materials,"card_changes":cards,"dice":self.last_roll,"event_die":self.ck.last_event})
    }
}
