from pathlib import Path
import subprocess


def test_seafarers_web_session_regressions() -> None:
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        ["node", "tests/js/seafarers_web_session.test.js"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_normal_artwork_layout_regressions() -> None:
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        ["node", "tests/js/seafarers_art_layout.test.js"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_hd_artwork_atlas() -> None:
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        ["node", "tests/js/seafarers_hd_art.test.js"],
        cwd=root, check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_longest_route_path_rules() -> None:
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        ["node", "tests/js/seafarers_longest_route.test.js"],
        cwd=root, check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_longest_route_highlight_agrees_with_engine_positions(tmp_path) -> None:
    """Random mid-game positions: the client trail search equals _longest_route."""
    import json
    from catan_engine.rl import RandomPolicy, SeafarersEnv

    root = Path(__file__).resolve().parents[1]
    cases = []
    for scenario, ck, seed in (("base", False, 3), ("new-shores", False, 5), ("four-islands", False, 8),
                               ("base", True, 4), ("fog-islands", True, 6), ("new-shores", True, 9)):
        env = SeafarersEnv(scenario, 4, 700, cities_knights=ck, fast=True)
        observation = env.reset(seed=seed)
        policies = [RandomPolicy(seed * 31 + p, favor_building=True) for p in range(4)]
        while env.actor is not None:
            observation = env.step(env.actor, policies[env.actor].choose_action(observation))["observation"]
            if env.steps % 70 == 0 and not env.game.phase.startswith("setup_"):
                view = env.game.view(0)
                pieces = {"routes": view["routes"], "edges": view["layout"]["edges"],
                          "buildings": view["buildings"], "knights": view.get("knights", {})}
                for player in view["players"]:
                    expected = env.game._longest_route(player["id"])
                    assert player["longest_route"] == expected
                    cases.append({"label": f"{scenario}{'+ck' if ck else ''} step {env.steps}",
                                  "pieces": pieces, "player": player["id"], "expected": expected})
    assert len(cases) >= 100 and any(c["expected"] >= 5 for c in cases)
    assert any(r["kind"] == "SHIP" for c in cases for r in c["pieces"]["routes"].values())
    assert any(c["pieces"]["knights"] for c in cases)
    path = tmp_path / "longest-route-cases.json"
    path.write_text(json.dumps(cases))
    completed = subprocess.run(
        ["node", "tests/js/seafarers_longest_route.test.js", str(path)],
        cwd=root, check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"{len(cases)} player positions match" in completed.stdout
