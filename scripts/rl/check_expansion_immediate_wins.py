"""Replay archived four-player missed-win witnesses against current policies."""
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts' / 'rl')]
from expansion_methods import ExpansionBuilder, PPOPolicy, SearchPolicy, SeafarersGame, RustGame, observe, clone, menu


def main():
    archive = ROOT / 'work/expansion-methods-4p-20261005'
    diagnosis = json.loads((archive / 'diagnosis.json').read_text())
    receipts = []
    for key, result in diagnosis['results'].items():
        witness = result['examples'].get('missed_win')
        if witness is None:
            continue
        mode, kind = key.split('/')
        with gzip.open(archive / f'eval-{mode}-{kind}.json.gz', 'rt') as stream:
            row = next(r for r in json.load(stream) if r['seed'] == witness['seed'] and r['seat'] == witness['seat'])
        scenario, ck = {'seafarers': ('new-shores', False), 'cities_knights': ('base', True), 'combined': ('new-shores', True)}[mode]
        game = RustGame(SeafarersGame(scenario, 4, seed=row['seed'], cities_knights=ck, domestic_trade=False))
        for seat, action in row['trace'][:witness['step']]:
            game.act(seat, action)
        obs = observe(game, row['seat'])
        policies = [ExpansionBuilder(0), PPOPolicy(0), PPOPolicy(0, greedy=True), SearchPolicy(0), SearchPolicy(0, method='flat')]
        actions = []
        for policy in policies:
            action = policy.choose_action(obs)
            branch = clone(game)
            branch.act(row['seat'], action)
            assert branch.winner == row['seat'], (key, type(policy).__name__, action)
            assert action in menu(obs)[0], (key, 'winner pruned')
            actions.append(action)
        receipts.append(dict(source=key, seed=row['seed'], seat=row['seat'], step=witness['step'], verified_actions=actions))
    report = dict(scope='Saved first missed-win witness per four-player evaluation arm; regression replay, not fresh win rates.', witnesses=len(receipts), policy_checks=sum(len(r['verified_actions']) for r in receipts), receipts=receipts)
    path = ROOT / 'docs/benchmarks/expansion-immediate-wins-2026-10-05.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'receipts'}))


if __name__ == '__main__':
    main()
