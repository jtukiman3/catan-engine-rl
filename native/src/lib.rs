mod game;
mod rng;

use game::Game;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn error(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

/// Native Base CATAN state. Python generates the seeded board/decks once;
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

    fn flags(&self) -> (bool, usize) {
        (self.game.played_development, self.game.free_routes)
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
