"""catan_engine.measure: treatment points and leakage refusal, the adjusted estimator, power, board
features, fixed-round extraction, reports, maps and the spec hook."""
import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from catan_engine import experiments as ex
from catan_engine.compression import extract as cx
from catan_engine.measure import estimate, maps, power
from catan_engine.measure import adjust as E
from catan_engine.measure import points as P
from catan_engine.measure.__main__ import main as cli
from catan_engine.measure.board import features_of_game
from catan_engine.seafarers import SeafarersGame


@pytest.fixture(scope="module", autouse=True)
def experiments_home(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        home = tmp_path_factory.mktemp("home")
        patch.setenv(ex.HOME_ENV, str(home))
        patch.delenv(ex.INDEX_ENV, raising=False)
        yield home


def spec(**overrides):
    base = {"name": "tiny", "question": "Does the measurement module run?", "primary_metric": "win_rate_excess",
            "rules": {"scenario": "base", "players": 3, "max_steps": 5000, "domestic_trade": False},
            "boards": {"mode": "random", "count": 4, "seed": 11},
            "lineup": ["weighted", "weighted", "random"], "record": {"replays": True, "decision_timing": False}}
    return {**base, **overrides}


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    directory = tmp_path_factory.mktemp("runs") / "tiny"
    ex.run(spec(), directory, workers=2)
    return directory


# ---------- treatment points and the leakage refusal

def test_points_parse_and_legal_covariates():
    assert str(P.parse_point("turn:0")) == "play" and str(P.parse_point("TURN:7")) == "turn:7"
    assert P.legal(P.parse_point("board")) == ["seat"]
    assert P.legal(P.parse_point("setup")) == ["seat", "board"]
    assert P.legal(P.parse_point("play")) == ["seat", "board", "post_setup"]
    assert P.legal(P.parse_point("turn:5")) == ["seat", "board", "post_setup", "round:5"]
    assert P.resolve(P.parse_point("turn:5"), "seat,round:3") == ["seat", "round:3"]
    assert P.resolve(P.parse_point("setup"), "none") == []
    with pytest.raises(ValueError, match="unknown treatment point"):
        P.parse_point("midgame")


@pytest.mark.parametrize("point, covariate, words", [
    ("setup", "post_setup", "after the treatment point setup"),
    ("board", "board", "part of the treatment"),
    ("play", "round:5", "after the treatment point play"),
    ("turn:5", "round:6", "after the treatment point turn:5"),
    ("setup", "dice", "not exogenous"),
])
def test_post_treatment_covariates_are_refused_with_a_reason(point, covariate, words):
    with pytest.raises(P.LeakageError, match="refused covariate") as error:
        P.resolve(P.parse_point(point), ["seat", covariate])
    assert words in str(error.value) and "Allowed at" in str(error.value)


# ---------- the estimator on synthetic data

def synthetic(games=600, players=3, effect=0.1, seed=0, leak=False):
    """Seat-rotated games on boards; Y = 1 for the seat with the highest strength + noise; P's seat gets
    ``effect`` extra strength. X is the pre-treatment strength (or, with leak, it includes the effect)."""
    rng = np.random.default_rng(seed)
    G = games
    strength = rng.normal(size=(G, players))
    p_seat = np.arange(G) % players            # rotation
    bonus = np.zeros((G, players))
    bonus[np.arange(G), p_seat] = effect
    noise = rng.gumbel(size=(G, players))
    winner = np.argmax(2.0 * strength + bonus * 5 + noise, axis=1)
    game = np.repeat(np.arange(G), players)
    seat = np.tile(np.arange(players), G)
    won = (winner[game] == seat).astype(float)
    x = strength.ravel() + (bonus.ravel() * 5 if leak else 0)
    policy = np.where(seat == p_seat[game], "P", "Q").astype(object)
    board = np.arange(G) // players
    return won, x[:, None], policy, game, board


def test_adjusted_estimator_is_unbiased_and_reduces_variance_on_synthetic_games():
    naive, adjusted, factors, balanced = [], [], [], []
    for s in range(12):
        won, X, policy, game, board = synthetic(seed=s)
        m, notes = E.crossfit(X, ["x"], won, game, board, metric="win", seed=s)
        assert not np.isnan(m).any() and notes["folds"] == 5
        n, a, b = E.per_game(won, m, policy == "P", game, game.max() + 1)
        r = E.compare_values(n - 1 / 3, a - 1 / 3, b, board, draws=200, seed=s)
        naive.append(r["naive"]["mean"])
        adjusted.append(r["adjusted"]["mean"])
        factors.append(r["variance_reduction"])
        balanced.append(r["balance"]["ok"])
    # same expectation, smaller spread across replications, factor > 1.3
    assert abs(np.mean(adjusted) - np.mean(naive)) < 0.02
    assert np.std(adjusted) < np.std(naive)
    assert min(factors) > 1.3
    assert sum(balanced) >= 9   # a 95% balance interval: about 1 in 20 misses by chance


def test_a_leaky_covariate_absorbs_the_effect_and_fails_the_balance_check():
    won, X, policy, game, board = synthetic(effect=0.4, seed=3, leak=True)
    m, _ = E.crossfit(X, ["x"], won, game, board, metric="win")
    n, a, b = E.per_game(won, m, policy == "P", game, game.max() + 1)
    r = E.compare_values(n - 1 / 3, a - 1 / 3, b, board, draws=300)
    assert not r["balance"]["ok"] and r["adjusted"]["mean"] < r["naive"]["mean"] / 2


def test_cluster_variance_and_games_needed():
    values = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    board = np.array([0, 0, 1, 1, 2, 2])
    # board sums of deviations: 0, +1, -1 -> 2 / 36 * 3 / 2
    assert E.cluster_var(values, board) == pytest.approx(2 / 36 * 1.5)
    n1 = E.games_needed(1e-4, 1000, 0.02)
    assert n1 == pytest.approx(1e-4 * 1000 * (2.8016 / 0.02) ** 2, rel=1e-3)
    assert E.games_needed(1e-4, 1000, 0.02, arms=2) == pytest.approx(2 * n1, abs=1)
    assert E.games_needed(1e-4, 1000, 0.04) < n1 and E.games_needed(0.0, 1000, 0.02) is None


# ---------- board features and extraction at fixed rounds

def test_board_features_of_a_base_board_and_a_seafarers_board():
    base = features_of_game(SeafarersGame("base", 4, seed=5))
    assert sum(base[f"pips_{r}"] for r in ("brick", "lumber", "wool", "grain", "ore")) == 58
    assert base["spot_best"] >= base["spot_top5"] > 0 and not any(k.startswith("sea_") for k in base)
    ns = features_of_game(SeafarersGame("new-shores", 4, seed=5))
    assert ns["sea_islands"] >= 2 and ns["sea_gold_pips"] > 0 and set(base) < set(ns)


def test_fixed_round_extraction_takes_every_seat_at_round_starts(tiny_run):
    corpus = cx.extract(tiny_run, rounds=(0, 2), cache=False, workers=2)
    rows = {r["task_id"]: r for r in ex._read_rows(tiny_run)}
    assert corpus.meta["dropped"] == [] and corpus.meta["rounds"] == (0, 2)
    for g, game in enumerate(corpus.games):
        turns = sorted(set(corpus.turn[corpus.game == g].tolist()))
        assert turns[0] == 0 and turns[-1] >= min(6, rows[game["task_id"]]["turns"]) - 0
        assert len(corpus.turn[corpus.game == g]) == 3 * len(turns)
    assert cx.round_turns(4, 3, (0, 2, 9)) == [0, 4]


# ---------- end to end

def test_estimate_writes_reports_and_rotation_makes_board_covariates_exact(tiny_run, tmp_path):
    result = estimate(tiny_run, treatment_point="turn:2", metrics=("win", "vp"), out=tmp_path / "m",
                      effects=(0.05,), cache=tmp_path / "cache", workers=2, draws=200)
    text = (tmp_path / "m" / "MEASURE.md").read_text()
    assert "## In plain language" in text and "Variance reduction by treatment point" in text and "## Power" in text
    loaded = json.loads((tmp_path / "m" / "measure.json").read_text(), parse_constant=lambda c: pytest.fail(c))
    assert loaded["covariates"] == ["seat", "board", "post_setup", "round:2"]
    assert {e["policy"] for e in loaded["metrics"]["win"]["estimates"]} == {"weighted", "random"}
    by_point = {p["point"]: p for p in result["by_point"]}
    assert list(by_point) == ["board", "setup", "play", "turn:2"]
    # every board is played in every rotation: seat and board covariates cannot change the estimate
    for p in ("board", "setup"):
        for e in by_point[p]["estimates"]:
            assert e["adjusted"]["mean"] == pytest.approx(e["naive"]["mean"], abs=1e-9)
    assert result["power"]["policies"]["weighted"][0]["naive"] > 0


def test_paired_estimates_and_cli_refusal(tiny_run, tmp_path, capsys):
    result = estimate(tiny_run, treatment_point="setup", policy="weighted", versus="random", paired=tiny_run,
                      policy_b="random", out=tmp_path / "p", by_point=False, cache=False, draws=100)
    est = result["metrics"]["win"]["estimates"]
    assert [e["policy"] for e in est] == ["weighted", "weighted - random", "weighted (run 1) - random (run 2)"]
    assert est[1]["naive"]["mean"] == pytest.approx(est[2]["naive"]["mean"])
    code = cli(["estimate", str(tiny_run), "--treatment-point", "setup", "--covariates", "seat,post_setup",
                "--out", str(tmp_path / "x"), "--no-cache"])
    assert code == 3 and "refused covariate(s) post_setup" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


def test_power_and_maps_write_reports(tiny_run, tmp_path):
    r = power(tiny_run, treatment_point="setup", effects=(0.05, 0.1), out=tmp_path / "w", cache=False, draws=100)
    rows = r["power"]["policies"]["random"]
    assert rows[0]["naive"] > rows[1]["naive"] and (tmp_path / "w" / "POWER.md").exists()
    m = maps([tiny_run], out=tmp_path / "maps", axes=3, boots=20, cache=False)
    assert len(m["axes"]) == 3 and all(a["name"] for a in m["axes"]) and (tmp_path / "maps" / "MAPS.md").exists()
    effects = m["runs"][0]["effects"]
    assert {"excess of weighted", "excess of random", "first seat's advantage"} == set(effects)
    assert len(effects["first seat's advantage"]["axes"]) == 3
    # review fix: more axes than the 4 boards support are capped at boards - 1
    assert len(maps([tiny_run], out=tmp_path / "maps5", axes=5, boots=5, cache=False)["axes"]) == 3


# ---------- the experiments spec hook

def test_measure_hook_is_validated_refuses_leakage_and_leaves_identity_and_hashes_unchanged():
    assert ex.validate(spec(analysis={"measure": {"treatment_point": "play", "metrics": ["win", "vp"]}})) == []
    errors = ex.validate(spec(analysis={"measure": {"covariates": "auto", "colour": 1}}))
    assert any("treatment_point is required" in e for e in errors) and any("'colour'" in e for e in errors)
    errors = ex.validate(spec(analysis={"measure": {"treatment_point": "setup", "covariates": ["post_setup"]}}))
    assert any("refused covariate(s) post_setup" in e for e in errors)
    for bad in (1, [1], {"seat": True}):   # review fix: malformed covariates are errors, not crashes
        errors = ex.validate(spec(analysis={"measure": {"treatment_point": "setup", "covariates": bad}}))
        assert any("analysis.measure.covariates must be" in e for e in errors)
    errors = ex.validate(spec(analysis={"measure": {"treatment_point": "setup"}}, record={"replays": False}))
    assert any("analysis.measure needs record.replays" in e for e in errors)
    plain = ex.resolve(spec())
    hooked = ex.resolve(spec(analysis={"measure": {"treatment_point": "setup"}, "compression": {"boots": 2}}))
    assert hooked["identity"] == plain["identity"] and "analysis" not in hooked
    assert {n: p["policy_hash"] for n, p in hooked["code"]["policies"].items()} == {
        n: p["policy_hash"] for n, p in plain["code"]["policies"].items()}


def test_measure_hook_runs_after_the_report(tmp_path):
    hooked = spec(name="hooked", boards={"mode": "random", "count": 3, "seed": 5},
                  analysis={"measure": {"treatment_point": "setup", "draws": 50}})
    result = ex.run(hooked, tmp_path / "hooked", workers=2)
    assert (tmp_path / "hooked" / "report.md").exists() and (tmp_path / "hooked" / "MEASURE.md").exists()
    assert result["analyses"]["measure"]["treatment_point"] == "setup"
