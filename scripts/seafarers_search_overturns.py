"""When does the Seafarers rollout search matter? (docs/benchmarks/seafarers-search-overturns-2026-11-30.md)

Subcommands (all output under --out, default work/ss-overturns):

  log      play search x2 vs room Builder x2 games (rust backend, every rotation) and log every searched decision:
           position, hand, the Builder's and the search's choice, every candidate's search value, the seat's actions
           in the rest of the turn and the next 2 own turns (real line), and for overturns the same under the Builder's
           choice (a short continuation from a copy, real RNG state, same policies). Saves a branch snapshot (native
           state + pickled policies) per searched decision. Logging is a subclass hook that only records; it does not
           change any decision (``identity`` checks it).
  identity replay the given games without the hook and compare final fingerprints with the logged games.
  sample   stratified sample of overturns (by Builder type -> search type) plus agreements.
  cf       counterfactual: from each sampled snapshot play line A (search choice) and line B (Builder choice; for an
           agreement, B = the search's best rejected candidate), then the rest of the game with the same policies,
           K times with fresh dice and a reshuffled development deck (common random numbers: replicate k uses the same
           seeds in both lines). Tasks run k-major, so a stopped run has a uniform K; resumable.
  report   tables for the doc.

    PYTHONHASHSEED=0 PYTHONPATH=src python scripts/seafarers_search_overturns.py log --scenario new-shores --boards 15
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import statistics
import sys
import time

from catan_engine.expansion_builder import seafarers_explore
from catan_engine.headless import make_env, seat_assignment
from catan_engine.seafarers_search import SearchBuilder, _signature, seafarers_search

LINEUP = ['search', 'search', 'builder', 'builder']
COSTS = {'road': dict(BRICK=1, LUMBER=1), 'ship': dict(LUMBER=1, WOOL=1),
         'settlement': dict(BRICK=1, LUMBER=1, WOOL=1, GRAIN=1), 'city': dict(GRAIN=2, ORE=3),
         'dev': dict(WOOL=1, GRAIN=1, ORE=1)}
SHORT = dict(BRICK='brick', LUMBER='lumber', WOOL='wool', GRAIN='grain', ORE='ore')


# ---------- the logging hook (records only) ----------

class LoggedSearch(SearchBuilder):
    """SearchBuilder that records the candidates and every rollout value of each searched decision."""
    def _candidates(self, obs, baseline):
        out = super()._candidates(obs, baseline)
        self._log_candidates = out
        self._log_values = []
        return out

    def _rollout(self, game, seat, action, policy_seed):
        value = super()._rollout(game, seat, action, policy_seed)
        self._log_values.append((_signature(action), value))
        return value


def plain(bot):
    """A copy of a (possibly logged) policy as the unlogged class, for continuations and snapshots."""
    bot = copy.deepcopy(bot)
    if isinstance(bot, LoggedSearch):
        bot.__class__ = SearchBuilder
        for name in ('_log_candidates', '_log_values'):
            bot.__dict__.pop(name, None)
    return bot


def make_bots(kinds, seed, logged):
    bots = []
    for seat, kind in enumerate(kinds):
        s = seed * 1009 + seat
        if kind == 'search':
            bots.append(LoggedSearch(s, once_per_turn=True, search_end_turn=False, search_vp_builds=False)
                        if logged else seafarers_search(s))
        else:
            bots.append(seafarers_explore(s))
    return bots


# ---------- descriptions ----------

def kind_of(action):
    t = action['type']
    if t == 'maritime_trade':
        return 'trade'
    if t == 'build_route':
        return 'ship' if action['kind'] == 'SHIP' else 'road'
    return dict(buy_development='dev', end_turn='end', build_settlement='settlement', build_city='city',
                play_development='play', move_ship='move_ship').get(t, t)


def describe(action):
    t = action['type']
    if t == 'maritime_trade':
        return f"maritime trade {action['ratio']} {SHORT[action['give']]}->{SHORT[action['get']]}"
    if t == 'build_route':
        return f"{'ship' if action['kind'] == 'SHIP' else 'road'} at {action['edge']}"
    if t == 'buy_development':
        return 'buy dev card'
    if t == 'end_turn':
        return 'end turn'
    if t in ('build_settlement', 'build_city'):
        return f"{t.split('_')[1]} at {action['vertex']}"
    if t == 'play_development':
        return f"play {action['card'].lower()}"
    return t


def affordable(hand):
    return [k for k, cost in COSTS.items() if all(hand.get(r, 0) >= n for r, n in cost.items())]


def hand_text(hand):
    return ' '.join(f"{n}{SHORT[r][:2]}" for r, n in hand.items() if n) or 'empty'


def seat_turns(trace_actions, seat, turns=3):
    """The seat's own actions (excluding rolls) from the branch on, split into its next ``turns`` turns."""
    out, cur = [], []
    for player, action in trace_actions:
        if player != seat or action['type'] == 'roll':
            continue
        if action['type'] == 'end_turn':
            out.append(cur); cur = []
            if len(out) >= turns:
                break
        else:
            cur.append(describe(action))
    if cur and len(out) < turns:
        out.append(cur)
    return out


def built(turns):
    """Counter of build kinds over a seat_turns list."""
    c = Counter()
    for turn in turns:
        for d in turn:
            for k in ('city', 'settlement', 'ship', 'road', 'dev card', 'maritime trade', 'play'):
                if d.startswith(k) or (k == 'dev card' and d == 'buy dev card'):
                    c[k] += 1
    return dict(c)


# ---------- env cloning / snapshots ----------

def clone_env(env):
    from catan_engine.rust_backend import RustGame
    new = copy.copy(env)
    game = object.__new__(RustGame)
    game.native = env.game.native.duplicate(); game._status = game.native.status()
    new.game = game
    new.history, new.trace = list(env.history), list(env.trace)
    return new


def snapshot(env, bots):
    return gzip.compress(pickle.dumps(dict(state=env.game.native.state(), history=env.history, steps=env.steps,
                                           trace_len=len(env.trace), bots=[plain(b) for b in bots])))


def restore(spec, snap, reseed=None):
    """Env + policies at the branch point. ``reseed``: new dice/steal stream and a reshuffled development deck."""
    from catan_engine._catan_native import NativeGame
    data = pickle.loads(gzip.decompress(snap))
    env = make_env(spec['scenario'], 4, backend='rust', board_seed=spec['board_seed'])
    env.reset(seed=spec['seed'])
    state = data['state']
    if reseed is not None:
        s = json.loads(state)
        rng = random.Random(reseed)
        rng.shuffle(s['deck'])
        words = random.Random(reseed + 1).getstate()[1]
        s['rng'] = dict(words=list(words[:624]), index=words[624])
        state = json.dumps(s)
    env.game.native = NativeGame(state); env.game._status = env.game.native.status()
    env.history, env.steps, env.trace = list(data['history']), data['steps'], [None] * data['trace_len']
    bots = data['bots']
    if reseed is not None:
        for seat, bot in enumerate(bots):
            bot.rng.seed(reseed * 10 + seat)
    return env, bots


def cities(env, seat):
    return sum(1 for b in env.game.view(seat)['buildings'].values() if b['owner'] == seat and b['kind'] == 'CITY')


def play_on(env, bots, seat, action, t0, rounds=3, until_end=True, own_turns=3):
    """Apply ``action`` for ``seat``, then let ``bots`` play (to the end, or until the seat has ended ``own_turns``
    turns when ``until_end`` is False). Returns the seat's next turns, VP/cities at +``rounds`` rounds, winner."""
    start_trace = len(env.trace)
    c0 = cities(env, seat)
    ends = int(action['type'] == 'end_turn')
    env.step(seat, action)
    at = None
    while env.actor is not None:
        if at is None and env.game.turn >= t0 + rounds * 4 and env.game.phase == 'roll':
            at = dict(vp=env.game.native.scores(True)[seat], cities=cities(env, seat) - c0)
        if not until_end and ends >= own_turns:
            break
        actor = env.actor
        a = bots[actor].choose_action(env.observe(actor))
        ends += actor == seat and a['type'] == 'end_turn'
        env.step(actor, a)
    if at is None:  # the game ended first
        at = dict(vp=env.game.native.scores(True)[seat], cities=cities(env, seat) - c0)
    turns = seat_turns([(t['player'], t['action']) for t in env.trace[start_trace:] if t], seat, own_turns)
    return dict(turns=turns, plus3=at, winner=env.game.winner, final=list(env.game.native.scores(True)),
                end_turn=env.game.turn, truncated=env.truncated)


# ---------- log ----------

def game_specs(scenario, boards, base):
    out = []
    for i in range(boards):
        seed = base + i
        for r in range(4):
            out.append(dict(scenario=scenario, board_seed=seed if scenario in ('new-shores', 'four-islands') else None,
                            seed=seed, rotation=r, game=f'{scenario}-{seed}-r{r}'))
    return out


def run_game(spec, out, logged=True):
    kinds = seat_assignment(LINEUP, spec['rotation'])
    env = make_env(spec['scenario'], 4, backend='rust', board_seed=spec['board_seed'])
    env.reset(seed=spec['seed'])
    bots = make_bots(kinds, spec['seed'], logged)
    decisions, snaps, first_turn = [], {}, None
    started = time.perf_counter()
    while env.actor is not None:
        actor = env.actor
        if first_turn is None and env.game.phase == 'roll':
            first_turn = env.game.turn
        obs = env.observe(actor)
        bot = bots[actor]
        before = bot.stats['decisions'] if isinstance(bot, SearchBuilder) else None
        action = bot.choose_action(obs)
        if logged and before is not None and bot.stats['decisions'] > before and bot._log_values:  # not Unsupported
            decisions.append(record(spec, env, obs, bot, action, first_turn, kinds))
            snaps[env.steps] = snapshot(env, bots)
            d = decisions[-1]
            if d['overturn']:  # the Builder's line, briefly (real RNG state: same dice until chance use differs)
                alt = play_on(clone_env(env), [plain(b) for b in bots], actor, d['builder_action'],
                              env.game.turn, rounds=0, until_end=False)
                d['builder_line_next'] = alt['turns']
        env.step(actor, action)
    fingerprint = env.fingerprint()
    trace = [(t['player'], t['action']) for t in env.trace]
    for d in decisions:
        d['search_line_next'] = seat_turns(trace[d['step']:], d['seat'])
        if not d['overturn']:
            d['builder_line_next'] = d['search_line_next']
    row = dict(spec, kinds=kinds, winner=env.game.winner, final=list(env.game.native.scores(True)),
               turns=env.game.turn, steps=env.steps, fingerprint=fingerprint, logged=logged,
               seconds=round(time.perf_counter() - started, 1), n_decisions=len(decisions))
    if logged:
        Path(out, 'log').mkdir(parents=True, exist_ok=True)
        Path(out, 'snap').mkdir(parents=True, exist_ok=True)
        # Snapshot first: the log JSON is the completion marker that cmd_log resumes on.
        Path(out, 'snap', spec['game'] + '.pkl.gz').write_bytes(pickle.dumps(snaps))
        Path(out, 'log', spec['game'] + '.json').write_text(json.dumps(dict(game=row, decisions=decisions)))
    return row


def record(spec, env, obs, bot, action, first_turn, kinds):
    v = obs['view']; seat = v['you']['id']
    cands = bot._log_candidates
    values = defaultdict(list)
    for sig, value in bot._log_values:
        values[sig].append(value)
    baseline = cands[0]
    means = [statistics.mean(values[_signature(a)]) for a in cands]
    best_alt = max(range(1, len(cands)), key=lambda i: (means[i], -i))
    hand = dict(v['you']['resources'])
    legal = Counter(kind_of(a) for a in obs['action_templates'])
    return dict(game=spec['game'], scenario=spec['scenario'], seat=seat, kinds=kinds, step=env.steps,
                turn=v['turn'], round=(v['turn'] - (first_turn or 0)) // 4 + 1,
                vps=list(env.game.native.scores(True)), hand=hand, hand_size=sum(hand.values()),
                affordable=affordable(hand), legal={k: legal[k] for k in sorted(legal)},
                dev_cards=len(v['you']['development_cards']) + len(v['you']['new_development_cards']),
                builder_action=baseline, builder_kind=kind_of(baseline), builder_desc=describe(baseline),
                search_action=action, search_kind=kind_of(action), search_desc=describe(action),
                overturn=_signature(action) != _signature(baseline),
                candidates=[dict(desc=describe(a), kind=kind_of(a), action=a, value=round(m, 4),
                                 per_det=[round(x, 4) for x in values[_signature(a)]]) for a, m in zip(cands, means)],
                margin=round(max(means) - means[0], 4), best_alt=cands[best_alt], best_alt_margin=round(means[best_alt] - means[0], 4),
                determinizations=len(values[_signature(baseline)]))


def _log_task(args):
    spec, out = args
    return run_game(spec, out, logged=True)


def _identity_task(args):
    spec, out = args
    return run_game(spec, out, logged=False)


def pool_map(fn, tasks, workers, done=None):
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(fn, t) for t in tasks]
        for f in as_completed(futures):
            row = f.result()
            if done:
                done(row)


def cmd_log(a):
    specs = game_specs(a.scenario, a.boards, a.seed)
    specs = [s for s in specs if not Path(a.out, 'log', s['game'] + '.json').exists()]
    def done(row):
        print(json.dumps({k: row[k] for k in ('game', 'winner', 'turns', 'n_decisions', 'seconds')}), flush=True)
    pool_map(_log_task, [(s, a.out) for s in specs], a.workers, done)


def cmd_identity(a):
    for game in a.games:
        logged = json.loads(Path(a.out, 'log', game + '.json').read_text())['game']
        spec = {k: logged[k] for k in ('scenario', 'board_seed', 'seed', 'rotation', 'game')}
        row = run_game(spec, a.out, logged=False)
        print(game, 'identical' if row['fingerprint'] == logged['fingerprint'] and row['steps'] == logged['steps']
              else 'DIFFERENT', row['steps'], logged['steps'], flush=True)


def cmd_check(a):
    """Restore snapshots without reseeding, play the logged search choice and the rest of the game with the
    restored policies: the final fingerprint must equal the logged game's (state + policies restored exactly)."""
    for game in a.games:
        data = json.loads(Path(a.out, 'log', game + '.json').read_text())
        g = data['game']
        snaps = pickle.loads(Path(a.out, 'snap', game + '.pkl.gz').read_bytes())
        spec = {k: g[k] for k in ('scenario', 'board_seed', 'seed', 'rotation', 'game')}
        picks = data['decisions'][::max(1, len(data['decisions']) // a.per_game)][:a.per_game]
        for d in picks:
            env, bots = restore(spec, snaps[d['step']])
            play_on(env, bots, d['seat'], d['search_action'], d['turn'])
            ok = env.fingerprint() == g['fingerprint'] and env.steps == g['steps']
            print(game, d['step'], 'reproduces the logged game' if ok else 'MISMATCH', flush=True)


# ---------- sample ----------

def load_decisions(out):
    rows = []
    for path in sorted(Path(out, 'log').glob('*.json')):
        data = json.loads(path.read_text())
        for d in data['decisions']:
            d['spec'] = {k: data['game'][k] for k in ('scenario', 'board_seed', 'seed', 'rotation', 'game')}
            d['game_winner'] = data['game']['winner']
            rows.append(d)
    return rows


def cmd_sample(a):
    rows = load_decisions(a.out)
    rng = random.Random(a.seed)
    over = [r for r in rows if r['overturn']]
    strata = defaultdict(list)
    for r in over:
        strata[(r['builder_kind'], r['search_kind'])].append(r)
    # Proportional allocation with a floor of min(len, 6) per stratum.
    alloc = {k: min(len(v), 6) for k, v in strata.items()}
    left = min(a.overturns, len(over)) - sum(alloc.values())
    total = sum(len(v) for v in strata.values())
    extra = {k: (len(v) - alloc[k], len(v) / total) for k, v in strata.items()}
    while left > 0 and any(e[0] > 0 for e in extra.values()):
        k = max((k for k in extra if extra[k][0] > 0), key=lambda k: extra[k][1] * a.overturns - alloc[k])
        alloc[k] += 1; extra[k] = (extra[k][0] - 1, extra[k][1]); left -= 1
    picked = []
    for k, v in sorted(strata.items()):
        for r in rng.sample(v, alloc[k]):
            picked.append(dict(kind='overturn', stratum=f'{k[0]}->{k[1]}', weight=len(v) / alloc[k], **slim(r)))
    agree = [r for r in rows if not r['overturn'] and r['best_alt'] is not None]
    for r in rng.sample(agree, min(a.agreements, len(agree))):
        picked.append(dict(kind='agreement', stratum=f"{r['builder_kind']} kept (alt {kind_of(r['best_alt'])})",
                           weight=len(agree) / a.agreements, **slim(r)))
    for i, p in enumerate(picked):
        p['id'] = i
    Path(a.out, 'sample.json').write_text(json.dumps(picked, indent=0))
    print(json.dumps(Counter(p['stratum'] for p in picked), indent=1))


def slim(r):
    keys = ('game', 'spec', 'seat', 'step', 'turn', 'round', 'vps', 'hand', 'affordable', 'builder_action',
            'builder_desc', 'search_action', 'search_desc', 'best_alt', 'margin', 'best_alt_margin', 'candidates',
            'search_line_next', 'builder_line_next', 'builder_kind', 'search_kind', 'scenario')
    return {k: r[k] for k in keys}


# ---------- counterfactual ----------

_SNAPS = {}


def _snap(out, game, step):
    if game not in _SNAPS:
        _SNAPS.clear()
        _SNAPS[game] = pickle.loads(Path(out, 'snap', game + '.pkl.gz').read_bytes())
    return _SNAPS[game][step]


def cf_task(args):
    inst, k, out = args
    snap = _snap(out, inst['game'], inst['step'])
    reseed = int.from_bytes(hashlib.sha256(f"cf|{inst['game']}|{inst['step']}|{k}".encode()).digest()[:6], 'big')
    line_a = inst['search_action'] if inst['kind'] == 'overturn' else inst['builder_action']
    line_b = inst['builder_action'] if inst['kind'] == 'overturn' else inst['best_alt']
    res = dict(id=inst['id'], game=inst['game'], step=inst['step'], k=k)
    for name, action in (('a', line_a), ('b', line_b)):
        env, bots = restore(inst['spec'], snap, reseed)
        assert env.actor == inst['seat'] and env.game.turn == inst['turn']
        r = play_on(env, bots, inst['seat'], action, inst['turn'])
        res[name] = dict(win=int(r['winner'] == inst['seat']), winner=r['winner'], vp3=r['plus3']['vp'],
                         cities3=r['plus3']['cities'], final=r['final'], truncated=r['truncated'],
                         turns=r['turns'] if k < 2 else None, end_turn=r['end_turn'])
    return res


def cmd_cf(a):
    sample = json.loads(Path(a.out, 'sample.json').read_text())
    path = Path(a.out, a.results)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line); done.add((r['game'], r['step'], r['k']))
    ids = set(a.ids) if a.ids else None
    tasks = [(inst, k, a.out) for k in range(a.k0, a.k) for inst in sorted(sample, key=lambda s: (s['game'], s['step']))
             if (inst['game'], inst['step'], k) not in done and (ids is None or inst['id'] in ids)]
    # Group by game within each k so a worker reuses its loaded snapshots.
    print(f'{len(tasks)} tasks', flush=True)
    deadline = None if a.hours is None else time.time() + a.hours * 3600
    with path.open('a') as fh, ProcessPoolExecutor(a.workers) as pool:
        pending = set()
        it = iter(tasks)
        def submit():
            if deadline is not None and time.time() > deadline:
                return False
            t = next(it, None)
            if t is None:
                return False
            pending.add(pool.submit(cf_task, t)); return True
        for _ in range(a.workers * 2):
            submit()
        n = 0
        while pending:
            f = next(as_completed(pending)); pending.discard(f)
            fh.write(json.dumps(f.result()) + '\n'); fh.flush(); n += 1
            if n % 50 == 0:
                print(n, time.strftime('%H:%M:%S'), flush=True)
            submit()


# ---------- report ----------

def boot_ci(values, clusters, draws=4000, seed=1):
    groups = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[c].append(v)
    keys = list(groups); rng = random.Random(seed); stats = []
    for _ in range(draws):
        sample = [x for c in (rng.choice(keys) for _ in keys) for x in groups[c]]
        stats.append(sum(sample) / len(sample))
    stats.sort()
    return stats[int(0.025 * draws)], stats[int(0.975 * draws)]


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float('nan')


def cmd_report(a):
    out = a.out
    rows = load_decisions(out)
    lines = []
    P = lines.append
    # Overview
    by_map = defaultdict(list)
    for r in rows:
        by_map[r['scenario']].append(r)
    P('### Searched decisions\n')
    P('| map | games | searched decisions | overturns | overturn share | searched per search seat-game |')
    P('|---|---|---|---|---|---|')
    for m, rs in sorted(by_map.items()):
        games = len({r['game'] for r in rs})
        ov = sum(r['overturn'] for r in rs)
        P(f'| {m} | {games} | {len(rs)} | {ov} | {ov / len(rs):.0%} | {len(rs) / (2 * games):.1f} |')
    P('')
    P('Builder choice at searched decisions (all): ' + ', '.join(
        f'{k} {v}' for k, v in Counter(r['builder_kind'] for r in rows).most_common()) + '\n')
    # Taxonomy
    over = [r for r in rows if r['overturn']]
    tax = defaultdict(list)
    for r in over:
        tax[(r['builder_kind'], r['search_kind'])].append(r)
    P('### Overturn taxonomy (Builder action -> search action)\n')
    P('| Builder -> search | count | share of overturns | NS / FI | median round (IQR) | median margin (VP) | '
      'same-turn build after search choice | same-turn build after Builder choice |')
    P('|---|---|---|---|---|---|---|---|')
    for (b, s), rs in sorted(tax.items(), key=lambda kv: -len(kv[1])):
        rounds = sorted(r['round'] for r in rs)
        q = statistics.quantiles(rounds, n=4) if len(rounds) > 1 else [rounds[0]] * 3
        ns = sum(r['scenario'] == 'new-shores' for r in rs)
        P(f"| {b} -> {s} | {len(rs)} | {len(rs) / len(over):.0%} | {ns} / {len(rs) - ns} | "
          f"{statistics.median(rounds):.0f} ({q[0]:.0f}-{q[2]:.0f}) | {statistics.median(r['margin'] for r in rs):.2f} | "
          f"{turn_build_summary(rs, 'search_line_next')} | {turn_build_summary(rs, 'builder_line_next')} |")
    P('')
    # what the search line achieved this turn vs the Builder line
    P('Same-turn outcome of overturns (what the seat built in the rest of the turn):\n')
    pair = Counter((first_build(r['builder_line_next']), first_build(r['search_line_next'])) for r in over)
    P('| Builder line built | search line built | count | share |')
    P('|---|---|---|---|')
    for (bb, sb), n in pair.most_common(14):
        P(f'| {bb} | {sb} | {n} | {n / len(over):.0%} |')
    P('')
    # Counterfactual
    path = Path(out, a.results)
    if path.exists():
        report_cf(out, path, P, a)
    Path(out, 'report.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


def first_build(turns):
    """What the seat built in the rest of the current turn: the bigger builds, joined."""
    if not turns:
        return 'game over'
    c = built([turns[0]])
    keys = [k for k in ('city', 'settlement', 'dev card', 'ship', 'road') if c.get(k)]
    return '+'.join(keys) or 'nothing'


def turn_build_summary(rs, key):
    c = Counter()
    for r in rs:
        fb = first_build(r[key])
        if 'city' in fb:
            c['city'] += 1
        if 'settlement' in fb:
            c['sett.'] += 1
    return ', '.join(f'{k} {v / len(rs):.0%}' for k, v in c.items()) or '-'


def report_cf(out, path, P, a):
    sample = {s['id']: s for s in json.loads(Path(out, 'sample.json').read_text())}
    key = {(s['game'], s['step']): i for i, s in sample.items()}
    res = defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if (r['game'], r['step']) in key:
            res[key[(r['game'], r['step'])]].append(r)
    if a.extra and Path(out, a.extra).exists():
        extra = defaultdict(list)
        for line in Path(out, a.extra).read_text().splitlines():
            r = json.loads(line)
            if (r['game'], r['step']) in key:
                extra[key[(r['game'], r['step'])]].append(r)
    else:
        extra = {}
    ks = Counter(len(v) for v in res.values())
    kmin = min(ks) if ks else 0
    inst = []
    for i, rs in res.items():
        rs = sorted(rs, key=lambda r: r['k'])[:kmin]
        s = sample[i]
        dw = [r['a']['win'] - r['b']['win'] for r in rs]
        dv = [r['a']['vp3'] - r['b']['vp3'] for r in rs]
        dc = [r['a']['cities3'] - r['b']['cities3'] for r in rs]
        m = statistics.mean(dw); se = statistics.stdev(dw) / math.sqrt(len(dw)) if len(dw) > 1 else 0
        inst.append(dict(s=s, rs=rs, dw=m, se=se, dv=statistics.mean(dv), dc=statistics.mean(dc),
                         wa=statistics.mean(r['a']['win'] for r in rs), wb=statistics.mean(r['b']['win'] for r in rs),
                         same=all(r['a']['final'] == r['b']['final'] and r['a']['winner'] == r['b']['winner'] for r in rs)))
    P(f'### Counterfactual (K = {kmin} paired replicates per instance; {len(inst)} instances)\n')
    P('Line A = the search\'s choice, line B = the Builder\'s choice (for agreements: A = the kept choice, '
      'B = the search\'s best rejected candidate). Differences are A - B; CIs are game-clustered bootstraps over '
      'instances.\n')
    P('| stratum | n | win A | win B | win diff (95% CI) | VP at +3 rounds diff | cities in 3 rounds diff | '
      'clear + / clear - / ~0 | median margin |')
    P('|---|---|---|---|---|---|---|---|---|')
    groups = defaultdict(list)
    for x in inst:
        groups[x['s']['stratum']].append(x)
        groups['ALL overturns' if x['s']['kind'] == 'overturn' else 'ALL agreements'].append(x)
        if x['s']['kind'] == 'overturn':
            groups[f"ALL overturns, {x['s']['scenario']}"].append(x)
    def row(name, xs):
        cl = [x['s']['game'] for x in xs]
        lo, hi = boot_ci([x['dw'] for x in xs], cl)
        vlo, vhi = boot_ci([x['dv'] for x in xs], cl)
        clo, chi = boot_ci([x['dc'] for x in xs], cl)
        pos = sum(1 for x in xs if x['se'] > 0 and x['dw'] > 1.96 * x['se'])
        neg = sum(1 for x in xs if x['se'] > 0 and x['dw'] < -1.96 * x['se'])
        zero = sum(1 for x in xs if abs(x['dw']) <= 0.05)
        P(f"| {name} | {len(xs)} | {statistics.mean(x['wa'] for x in xs):.1%} | {statistics.mean(x['wb'] for x in xs):.1%} | "
          f"{statistics.mean(x['dw'] for x in xs):+.1%} [{lo:+.1%}, {hi:+.1%}] | "
          f"{statistics.mean(x['dv'] for x in xs):+.2f} [{vlo:+.2f}, {vhi:+.2f}] | "
          f"{statistics.mean(x['dc'] for x in xs):+.2f} [{clo:+.2f}, {chi:+.2f}] | {pos} / {neg} / {zero} | "
          f"{statistics.median(x['s']['margin'] if x['s']['kind'] == 'overturn' else x['s']['best_alt_margin'] for x in xs):.2f} |")
    for name in sorted(groups, key=lambda g: (not g.startswith('ALL'), -len(groups[g]))):
        if name.startswith('ALL'):
            row(f'**{name}**', groups[name])
    for name in sorted(groups, key=lambda g: -len(groups[g])):
        if not name.startswith('ALL') and len(groups[name]) >= 1:
            row(name, groups[name])
    P('')
    ov = [x for x in inst if x['s']['kind'] == 'overturn']
    # Weighted (population) estimate
    wsum = sum(x['s']['weight'] for x in ov)
    P(f"Population-weighted mean win diff over overturns (weights = stratum size / sampled): "
      f"{sum(x['s']['weight'] * x['dw'] for x in ov) / wsum:+.1%}; VP at +3 rounds "
      f"{sum(x['s']['weight'] * x['dv'] for x in ov) / wsum:+.2f}.\n")
    # Noise vs effect
    dist = Counter()
    for x in ov:
        d = x['dw']
        dist['|diff| <= 5pp'] += abs(d) <= 0.05
        dist['5-15pp'] += 0.05 < abs(d) <= 0.15
        dist['15-30pp'] += 0.15 < abs(d) <= 0.30
        dist['> 30pp'] += abs(d) > 0.30
    P('Size of the per-instance win swing |A - B| over overturns: ' +
      ', '.join(f'{k}: {v} ({v / len(ov):.0%})' for k, v in dist.items()) + '.')
    ident = sum(x['same'] for x in ov)
    P(f"Overturns where both lines ended identically in every replicate (same final scores and winner): {ident}.\n")
    # Null: sign-flip per-instance under H0 the expected |mean| from K paired diffs
    P('Does the search margin predict the effect? Spearman rank correlation over overturns: '
      f"margin vs win diff {spearman([x['s']['margin'] for x in ov], [x['dw'] for x in ov]):+.2f}, "
      f"margin vs VP(+3) diff {spearman([x['s']['margin'] for x in ov], [x['dv'] for x in ov]):+.2f}.")
    terc = sorted(ov, key=lambda x: x['s']['margin'])
    t = len(terc) // 3
    for name, xs in (('lowest third', terc[:t]), ('middle third', terc[t:2 * t]), ('highest third', terc[2 * t:])):
        P(f"- margin {name} ({xs[0]['s']['margin']:.2f}-{xs[-1]['s']['margin']:.2f} VP): win diff "
          f"{statistics.mean(x['dw'] for x in xs):+.1%}, VP(+3) diff {statistics.mean(x['dv'] for x in xs):+.2f}, n={len(xs)}")
    P('')
    # Top 10 by |swing|
    top = sorted(inst, key=lambda x: -abs(x['dw']))[:a.top]
    P(f'### Top {a.top} instances by win swing\n')
    for rank, x in enumerate(top, 1):
        s = x['s']
        conf = ''
        if extra.get(s['id']):
            e = extra[s['id']]
            de = statistics.mean(r['a']['win'] - r['b']['win'] for r in e)
            conf = f" Fresh confirmation with {len(e)} new replicates: {de:+.0%}."
        vps = '/'.join(str(v) for v in s['vps'])
        lab = 'search' if s['kind'] == 'overturn' else 'kept'
        other = s['builder_desc'] if s['kind'] == 'overturn' else describe(s['best_alt'])
        P(f"**{rank}. {s['game']} seat {s['seat']}, round {s['round']}** ({s['kind']}, {s['stratum']}). "
          f"VP {vps} (seat {s['seat']} has {s['vps'][s['seat']]}). Hand {hand_text(s['hand'])}; can afford "
          f"{', '.join(s['affordable']) or 'nothing'}.")
        P(f"- Builder wanted: {s['builder_desc']}; search played: {s['search_desc']}"
          + (f" (search margin {s['margin']:+.2f} VP)" if s['kind'] == 'overturn' else
             f"; compared against the rejected {other} ({s['best_alt_margin']:+.2f})") + '.')
        P(f"- Win rate: line A ({lab}) {x['wa']:.0%} vs line B ({other}) {x['wb']:.0%}, swing {x['dw']:+.0%} "
          f"(+-{1.96 * x['se']:.0%}); VP at +3 rounds {x['dv']:+.2f}; cities in 3 rounds {x['dc']:+.2f}.{conf}")
        r0 = x['rs'][0]
        P(f"- Replicate 0, A: {turns_text(r0['a']['turns'])}; B: {turns_text(r0['b']['turns'])}.")
        P(f"- Real game, next turns after the search's choice: {turns_text(s['search_line_next'])}.\n")


def turns_text(turns):
    if not turns:
        return 'game over'
    return ' | '.join('; '.join(t) or 'nothing' for t in turns)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='work/ss-overturns')
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('log'); s.add_argument('--scenario', required=True); s.add_argument('--boards', type=int, required=True)
    s.add_argument('--seed', type=int, default=2026113060); s.add_argument('--workers', type=int, default=3)
    s = sub.add_parser('identity'); s.add_argument('games', nargs='+')
    s = sub.add_parser('check'); s.add_argument('games', nargs='+'); s.add_argument('--per-game', type=int, default=2)
    s = sub.add_parser('sample'); s.add_argument('--overturns', type=int, default=150)
    s.add_argument('--agreements', type=int, default=50); s.add_argument('--seed', type=int, default=20261130)
    s = sub.add_parser('cf'); s.add_argument('--k', type=int, default=20); s.add_argument('--k0', type=int, default=0)
    s.add_argument('--workers', type=int, default=3); s.add_argument('--hours', type=float, default=None)
    s.add_argument('--results', default='cf.jsonl'); s.add_argument('--ids', type=int, nargs='*')
    s = sub.add_parser('report'); s.add_argument('--results', default='cf.jsonl'); s.add_argument('--top', type=int, default=10)
    s.add_argument('--extra', default='cf-confirm.jsonl')
    a = p.parse_args()
    dict(log=cmd_log, identity=cmd_identity, check=cmd_check, sample=cmd_sample, cf=cmd_cf, report=cmd_report)[a.cmd](a)


if __name__ == '__main__':
    main()
