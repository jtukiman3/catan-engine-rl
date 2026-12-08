from catan_engine.seafarers_card_lab import CARD_LAB_CARDS
from catan_engine.seafarers_lab_states import lab_bundle


def test_lab_states_are_real_positions_with_something_to_do():
    bundle = lab_bundle()
    states = bundle["states"]
    labels = {(s["group"], s["label"]) for s in states}
    assert len(labels) == len(states)
    for state in states:
        view = state["view"]
        assert state["layout"] in bundle["layouts"] and "layout" not in view["game"]
        assert view["game"]["legal_actions"], state["label"]
        assert view["game"]["you"]["id"] == view["seat"]
    phases = {s["view"]["game"]["phase"] for s in states}
    assert {"choose_city_loss", "choose_progress", "discard_progress", "choose_aqueduct", "discard",
            "move_token", "steal", "road_building", "progress_choice"} <= phases
    opened = {s["open"]["progress"] for s in states if s["open"] and "progress" in s["open"]}
    assert opened == set(CARD_LAB_CARDS)
    # Every card the lab opens is playable in that position.
    for s in states:
        card = (s["open"] or {}).get("progress") or (s["open"] or {}).get("development")
        if card:
            assert any(a.get("card") == card for a in s["view"]["game"]["legal_actions"]), card


def test_board_targeting_states_have_their_targets():
    states = lab_bundle()["states"]
    by_label = {s["label"]: s for s in states}
    # Every card the lab pre-selects for board targeting has hex choices.
    for label, card in (("Merchant · choose the tile", "MERCHANT"), ("Bishop · choose the tile", "BISHOP")):
        s = by_label[label]
        assert s["open"] == {"select": card}
        assert any(a.get("card") == card and a.get("hex") for a in s["view"]["game"]["legal_actions"])
    # The chase state starts with the knight chosen; that knight can chase the robber.
    chase = by_label["Chase · choose where to send the robber"]
    source = chase["open"]["target"]["source"]
    chases = [a for a in chase["view"]["game"]["legal_actions"] if a["type"] == "chase_token"]
    assert chases and all(a["knight_vertex"] == source and a["token"] == "robber" for a in chases)
