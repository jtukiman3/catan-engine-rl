mod cards;
mod ck;
mod events;
mod game;
mod rng;
mod seafarers;

use game::Game;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn error(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

/// Native CATAN state. Python generates the seeded board/decks once;
/// every subsequent rule decision and chance draw belongs to Rust.
#[pyclass(module = "catan_engine._catan_native")]
struct NativeGame {
    game: Game,
}

#[pymethods]
impl NativeGame {
    #[new]
    fn new(initial_json: &str) -> PyResult<Self> {
        Ok(Self {
            game: Game::load(initial_json).map_err(error)?,
        })
    }

    fn duplicate(&self) -> Self {
        Self {
            game: self.game.clone(),
        }
    }

    fn set_player(&mut self, player: usize, name: &str, is_bot: bool) -> PyResult<()> {
        let p = self
            .game
            .players
            .get_mut(player)
            .ok_or_else(|| error("invalid player"))?;
        p.name = name.into();
        p.is_bot = is_bot;
        Ok(())
    }

    fn set_target(&mut self, target: usize) -> PyResult<()> {
        if !(5..=30).contains(&target) {
            return Err(error("VP target must be 5–30"));
        }
        self.game.target = target;
        Ok(())
    }

    fn view(&self, player: usize) -> PyResult<String> {
        serde_json::to_string(&self.game.view(player).map_err(error)?).map_err(error)
    }

    fn legal_actions(&self, player: usize) -> PyResult<String> {
        if player >= self.game.players.len() {
            return Err(error("invalid player"));
        }
        serde_json::to_string(&self.game.legal_actions(player)).map_err(error)
    }

    fn act(&mut self, player: usize, action_json: &str, step: usize) -> PyResult<String> {
        let action = serde_json::from_str(action_json).map_err(error)?;
        // A cheap native clone gives every rejected action full rollback,
        // including the random stream. Immutable board/layout use Arc.
        let mut candidate = self.game.clone();
        candidate.act(player, &action).map_err(error)?;
        let event = serde_json::to_string(&candidate.event(&self.game, player, &action, step))
            .map_err(error)?;
        self.game = candidate;
        Ok(event)
    }

    /// Rules-only boundary for headless replay benchmarks; no event projection.
    fn apply(&mut self, player: usize, action_json: &str) -> PyResult<()> {
        let action = serde_json::from_str(action_json).map_err(error)?;
        let mut candidate = self.game.clone();
        candidate.act(player, &action).map_err(error)?;
        self.game = candidate;
        Ok(())
    }

    fn state(&self) -> PyResult<String> {
        serde_json::to_string(&self.game).map_err(error)
    }

    fn status(&self) -> (String, usize, Vec<usize>, usize, Option<usize>) {
        (
            self.game.phase.clone(),
            self.game.current_player,
            self.game.actors.clone(),
            self.game.turn,
            self.game.winner,
        )
    }

    fn flags(&self) -> (bool, usize, bool) {
        (
            self.game.played_development,
            self.game.free_routes,
            self.game.moved_ship,
        )
    }

    fn seat_context(&self, player: usize) -> PyResult<String> {
        let p = self
            .game
            .players
            .get(player)
            .ok_or_else(|| error("invalid player"))?;
        serde_json::to_string(&serde_json::json!({"home_islands":p.home_islands,"settled_islands":p.settled_islands,"island_points":p.island_points,"merchant_fleet":p.fleet.map(|r|crate::ck::MATERIALS[r])})).map_err(error)
    }

    fn choice_context(&self) -> PyResult<String> {
        let p = self
            .game
            .ck
            .choice
            .as_ref()
            .ok_or_else(|| error("no pending choice"))?;
        let mut result = serde_json::json!({"kind":p.kind,"actor":p.actor,"target":p.queue[0]});
        if p.kind == "commercial_return" {
            result["offered"] = serde_json::json!(p.offered.map(|r| crate::ck::MATERIALS[r]));
        }
        if p.kind == "spy" {
            result["revealed_progress_cards"] =
                serde_json::json!(self.game.players[p.queue[0]].progress);
        }
        serde_json::to_string(&result).map_err(error)
    }

    fn scores(&self, reveal: bool) -> Vec<usize> {
        (0..self.game.players.len())
            .map(|p| self.game.score(p, reveal))
            .collect()
    }
}

#[pymodule]
fn _catan_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeGame>()?;
    m.add("ENGINE_VERSION", 1)?;
    Ok(())
}
