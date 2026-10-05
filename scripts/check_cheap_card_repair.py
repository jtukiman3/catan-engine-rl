#!/usr/bin/env python3
"""Native crafted-card checks for the cheap repair, independent of arena wins."""
from copy import deepcopy
import json
from types import SimpleNamespace

import experiment_cheap_card_repair as study


def main():
    root = study.DEFAULT
    study.verify(root)
    study.setup(root)
    import planning_lab as lab
    import search_rollout
    import critic_rl
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply, observe
    from catan_engine.features import Position
    from catan_engine.placement_experiment import setup
    from catan_engine.phi import PhiModel
    from catan_engine.model import Resource
    from catan_engine.rust_backend import RustGame
    from catan_engine.tactical import BuildPolicy

    model = PhiModel.load(root/'source/src/catan_engine/phi_model.json')
    count = 0
    macro_checks = 0
    details = {}
    for card in ('MONOPOLY', 'YEAR_OF_PLENTY'):
        env, _ = setup(dict(board=61001, players=3, seat=-1, repeat=0, max_steps=5000), model)
        g = env.game
        g.phase, g.current_player, g.acting_players = 'action', 0, [0]
        for player in g.players:
            for resource in Resource:
                g.bank[resource] += player.resources[resource]
                player.resources[resource] = 0
        holdings = [(0, 'GRAIN', 1), (1, 'ORE', 5), (2, 'ORE', 4), (1, 'BRICK', 2)] if card == 'MONOPOLY' else [(0, 'ORE', 3), (0, 'GRAIN', 1)]
        for seat, name, n in holdings:
            resource = Resource[name]
            g.players[seat].resources[resource] = n
            g.bank[resource] -= n
        g.development_deck.remove(card)
        g.players[0].development.append(card)
        game = RustGame(g)
        obs = search_rollout.observe(game, 0, 0, [])
        state = json.loads(game.native.state())
        with study.repair(dict(card_value=True, known_cards=True)):
            candidates = lab.menu(obs, 'small')
            cards = [c for c in candidates if c['kind'] == card]
            legal = [a for a in obs['action_templates'] if a.get('card') == card]
            assert len(cards) == len(legal)
            for c in cards:
                native = from_state(state)
                apply(native, 0, c['actions'][0])
                after = Position.from_observation(observe(native, 0, 1))
                assert critic_rl.raw_features(after.feature_values()) == critic_rl.raw_features(c['features'])
                assert BuildPolicy(0).value(after) == lab.candidate_value(c, 10, 'own')
                count += 1
            best = max(cards, key=lambda c:lab.candidate_value(c, 10, 'own'))
            if card == 'MONOPOLY':
                assert best['actions'][0]['resource'] == 'ORE'
            details[card] = dict(legal_choices=len(cards), highest_scored_action=best['actions'][0])
        if card == 'YEAR_OF_PLENTY':
            import cheap_card_macro_followup as followup
            followup.verify()
            with study.repair(dict(card_value=True, known_cards=True)), followup.exact_macro():
                full = lab.menu(obs, 'builder')
                proposals = [c for c in full if c['kind'] == 'builder']
                assert proposals and any(len(c['actions']) > 1 for c in proposals)
                for c in proposals:
                    native = from_state(state)
                    for a in c['actions']:
                        if a['type'] != 'end_turn':
                            apply(native, 0, a)
                    actual = Position.from_observation(observe(native, 0, 2))
                    assert lab.candidate_value(c, 10, 'own') == BuildPolicy(0).value(actual)
                    macro_checks += 1
                    details['known_builder_macro'] = c['actions']
    result = dict(native_resource_card_choices=count, native_known_macros=macro_checks, crafted_cases=details,
                  audit_sha256=study.digest(__import__('pathlib').Path(__file__)))
    study.write(root/'crafted-card-gate.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
