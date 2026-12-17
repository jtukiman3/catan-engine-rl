"""state_graph: one seat's view -> board/player graph (edges as nodes), compact store, and the G1 GNN smoke."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from catan_engine import state_graph as sg
from catan_engine.headless import make_env
from catan_engine.rl import RandomPolicy

MODES = {"base": ("base", 3, False), "ck": ("base", 4, True),
         "seafarers": ("new-shores", 4, False), "combined": ("new-shores", 4, True)}


def _midgame(scenario, players, ck, *, seed=3, steps=300):
    env = make_env(scenario, players, cities_knights=ck, domestic_trade=False, max_steps=20000)
    env.reset(seed=seed)
    policies = [RandomPolicy(seed * 10 + i, favor_building=True) for i in range(players)]
    count = 0
    while env.actor is not None and (count < steps or env.game.phase != "roll"):
        actor = env.actor
        env.step(actor, policies[actor].choose_action(env.observe(actor)))
        count += 1
    assert env.actor is not None
    return env


@pytest.fixture(scope="module")
def base_env():
    return _midgame(*MODES["base"])


def test_base_topology_sizes(base_env):
    top = sg.Topology.from_view(base_env.observe(0)["view"])
    assert top.counts == {"hex": 19, "vertex": 54, "edge": 72, "player": 3, "global": 1}
    rel = top.rel
    assert (rel == sg.REL["hex>vertex"]).sum() == 19 * 6
    assert (rel == sg.REL["vertex>edge"]).sum() == 72 * 2
    assert (rel == sg.REL["self"]).sum() == top.nodes
    # every vertex has 2 or 3 edges in base
    deg = np.bincount(top.dst[rel == sg.REL["edge>vertex"]] - top.offsets["vertex"], minlength=54)
    assert set(deg.tolist()) <= {2, 3}
    assert sg.Topology.from_dict(top.to_dict()).signature() == top.signature()
    assert np.array_equal(sg.Topology.from_dict(top.to_dict()).src, top.src)


def test_relative_owner_and_occupancy(base_env):
    views = [base_env.observe(s)["view"] for s in range(3)]
    graphs = [sg.encode_graph(v) for v in views]
    order = views[0]["turn_order"]
    for seat, (view, g) in enumerate(zip(views, graphs)):
        assert len(g.vertex_occ) == len(view["buildings"])
        assert len(g.edge_occ) == len(view["routes"])
        top = g.topology
        for idx, kind, owner in g.edge_occ:
            edge = top.edge_ids[idx]
            true_owner = view["routes"][edge]["owner"]
            assert owner == (order.index(true_owner) - order.index(seat)) % 3
        # player node r0 carries the observer's own hand; others have zero hand fields
        hand = [i for i, f in enumerate(sg.PLAYER_FIELDS) if f.startswith("hand.res_")]
        assert g.player[0, hand].sum() == sum(view["you"]["resources"].values())
        assert g.player[1:, hand].sum() == 0
    # same board, different observer: statics equal, dynamics re-labelled
    assert all(np.array_equal(graphs[0].static[t], graphs[1].static[t]) for t in graphs[0].static)
    assert not np.array_equal(graphs[0].edge_occ, graphs[1].edge_occ)


def test_different_roads_give_different_graphs(base_env):
    view = base_env.observe(0)["view"]
    top = sg.Topology.from_view(view)
    free = [e for e in top.edge_ids if e not in view["routes"]]
    a, b = copy.deepcopy(view), copy.deepcopy(view)
    a["routes"][free[0]] = {"owner": 0, "kind": "ROAD"}
    b["routes"][free[1]] = {"owner": 0, "kind": "ROAD"}
    ga, gb = sg.encode_graph(a, top), sg.encode_graph(b, top)
    assert not np.array_equal(ga.edge_occ, gb.edge_occ)
    da = sg.GraphTable.from_graphs([ga, gb]).assemble(np.array([0, 1]))
    assert not np.array_equal(da["edge"][0], da["edge"][1])
    assert np.array_equal(da["vertex"][0], da["vertex"][1])


def test_table_roundtrip_matches_single_assembly(base_env):
    views = [base_env.observe(s)["view"] for s in range(3)]
    graphs = [sg.encode_graph(v) for v in views]
    t1 = sg.GraphTable.from_graphs(graphs, np.zeros(3))  # one game
    t2 = sg.GraphTable.concat([sg.GraphTable.from_graphs([g]) for g in graphs])
    for s in range(3):
        d1, d2 = t1.assemble(np.array([s])), t2.assemble(np.array([s]))
        assert all(np.array_equal(d1[k], d2[k]) for k in d1)
    d = t1.assemble(np.array([2, 0]))
    vf = sg.DENSE_FIELDS["vertex"]
    assert (d["vertex"][1, :, vf.index("owner")] > 0).sum() == len(views[0]["buildings"])


@pytest.mark.parametrize("mode", ["ck", "seafarers", "combined"])
def test_other_modes_build(mode):
    env = _midgame(*MODES[mode])
    if MODES[mode][2]:
        from catan_engine.model import Knight, KnightLevel
        board = env.game.board
        land = sorted({v for h in board.hexes.values() if h.terrain.name != "SEA" for v in h.vertices}
                      - set(board.buildings) - set(board.knights))
        board.knights[land[0]] = Knight(1, KnightLevel.STRONG, True)
    view = env.observe(2)["view"]
    g = sg.encode_graph(view)
    top = g.topology
    assert top.players == 4 and top.counts["player"] == 4
    assert len(g.edge_occ) == len(view["routes"])
    assert len(g.vertex_occ) == len(view["buildings"]) + len(view.get("knights") or {})
    if MODES[mode][2]:
        kinds = g.vertex_occ[:, sg.VERTEX_DYN.index("kind")]
        assert (kinds == sg.VERTEX_KIND["KNIGHT"]).sum() == len(view["knights"])
    if "seafarers" in mode or mode == "combined":
        assert top.counts["hex"] > 19
    d = sg.GraphTable.from_graphs([g]).assemble(np.array([0]))
    assert {k: v.shape[1] for k, v in d.items()} == top.counts


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "compression" / "compression_graph.py"
    spec = importlib.util.spec_from_file_location("compression_graph", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_training_smoke_and_score_views(tmp_path):
    pytest.importorskip("torch")
    cg = _load_script()
    import compression_baselines as cb
    torch = cg._torch(2)
    torch.manual_seed(0)
    env = _midgame(*MODES["base"], steps=150)
    views, labels, game = [], [], []
    policies = [RandomPolicy(i, favor_building=True) for i in range(3)]
    for step in range(120):  # collect 3 seats' views at several points of one game
        if env.actor is None:
            break
        if step % 10 == 0:
            for s in range(3):
                views.append(env.observe(s)["view"])
                labels.append(float(s == 0))
                game.append(step // 40)
        env.step(env.actor, policies[env.actor].choose_action(env.observe(env.actor)))
    top = sg.Topology.from_view(views[0])
    table = sg.GraphTable.from_graphs([sg.encode_graph(v, top) for v in views])
    y = np.asarray(labels)
    rows = np.arange(len(y))
    g = np.asarray(game)
    split = cb.Split(np.zeros((len(y), 0)), y, g - g.min(), np.zeros(len(y), int), np.arange(g.max() - g.min() + 1))
    model = cg.make_model(torch, top, cg.norm_stats(table, rows), dim=16, layers=2, heads=2, queries=2, ff=32)
    fit = cg.train_model(torch, model, table, y, rows, np.ones(len(y)), rows, split, steps=12, lr=3e-3, batch=8,
                         seed=0, eval_every=6, log=lambda m: None)
    assert np.isfinite(fit["val_loss"])
    p, att = cg.predict(torch, model, table, rows, want_att=True)
    assert p.shape == (len(y),) and np.all((p > 0) & (p < 1))
    assert att.shape == (len(y), top.nodes) and np.allclose(att.sum(1), 1, atol=1e-4)
    path = tmp_path / "graph-s0.pt"
    cg.save_model(path, model, top, {"dim": 16, "layers": 2, "heads": 2, "queries": 2, "ff": 32}, {})
    seat0 = [v for v in views if v["you"]["id"] == 0]
    scored = cg.score_views(seat0, 0, [path])
    assert np.allclose(scored, p[[i for i, v in enumerate(views) if v["you"]["id"] == 0]], atol=1e-6)
    with pytest.raises(ValueError):
        cg.score_views(seat0, 1, [path])
