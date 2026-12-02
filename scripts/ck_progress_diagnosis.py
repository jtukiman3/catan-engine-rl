#!/usr/bin/env python3
"""Break the progress hybrid's overrules down by card and pattern (ck-progress-rule, 2026-12-02).

    python scripts/ck_progress_diagnosis.py RUN_DIR [REFERENCE_RUN_DIR]
RUN_DIR: a run of ck_headroom.hybrid_progress_logged. Each searched decision's Builder choice ("baseline") and
hybrid choice are classified:
  hold      Builder plays card X, hybrid plays a non-card action instead (X held for later);
  swap      Builder plays card X, hybrid plays a different card Y;
  target    same card, different template (hex, player, resource, dice...);
  play      Builder plays no card, hybrid plays card X instead of the Builder's action;
  other     Commercial Harbor offers, Road Building routes.
Value proxy: the rollout mean gain of the hybrid's choice over the Builder's (leaf units, 10 = 1 VP; per
decision, and summed per seat-game). REFERENCE_RUN_DIR (optional): check the games replay the official arm.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys


def kind(baseline, chosen):
    b_card = baseline.get('card') if baseline['type'] == 'play_progress' else None
    c_card = chosen.get('card') if chosen['type'] == 'play_progress' else None
    if b_card and c_card:
        return ('target', b_card) if b_card == c_card else ('swap', f'{b_card}->{c_card}')
    if b_card:
        return ('hold', b_card)
    if c_card:
        return ('play', c_card)
    return ('other', f"{baseline['type']}->{chosen['type']}")


def main():
    run = Path(sys.argv[1])
    rows = [json.loads(line) for line in gzip.open(run / 'games.jsonl.gz', 'rt')]
    if len(sys.argv) > 2:
        ref = {r['task_id']: r['winner'] for r in
               (json.loads(line) for line in gzip.open(Path(sys.argv[2]) / 'games.jsonl.gz', 'rt'))}
        same = sum(ref.get(r['task_id']) == r['winner'] for r in rows)
        print(f'replay check: {same}/{len(rows)} games have the official arm\'s winner')
    seat_games = 0
    searched = Counter()
    changed = Counter(); gain = defaultdict(float); by_card = Counter(); card_gain = defaultdict(float)
    detail = Counter(); detail_gain = defaultdict(float); hold_for = Counter()
    played_when = Counter()
    for r in rows:
        for seat, report in enumerate(r.get('policy_reports') or []):
            if not report:
                continue
            seat_games += 1
            for d in report['decision_log']:
                b, c = d['baseline'], d['chosen']
                card = b.get('card') if b['type'] == 'play_progress' else None
                searched['card decisions' if card else 'non-card decisions'] += 1
                if card:
                    searched[('builder plays', card)] += 1
                if b == c:
                    continue
                means = d['means']
                g = means[next(i for i, a in enumerate(d['candidates']) if a == c)] - means[0]
                pattern, key = kind(b, c)
                changed[pattern] += 1; gain[pattern] += g
                detail[(pattern, key)] += 1; detail_gain[(pattern, key)] += g
                if pattern == 'hold':
                    hold_for[(key, c['type'])] += 1
                if pattern == 'play':
                    played_when[(key, b['type'])] += 1
    total = sum(changed.values())
    print(f'hybrid seat-games {seat_games}; searched {sum(v for k, v in searched.items() if isinstance(k, str))}; '
          f'overruled {total} ({total / seat_games:.2f} per seat-game)')
    print('\npattern   n   per-sg  share  mean gain (VP)  gain per sg (VP)')
    for p, n in changed.most_common():
        print(f'{p:8s} {n:5d}  {n / seat_games:5.2f}  {n / total:5.1%}  {gain[p] / n / 10:6.2f}  '
              f'{gain[p] / seat_games / 10:6.3f}')
    print('\ntop (pattern, card): n, Builder plays of the card searched, overrule share, gain per sg (VP)')
    for (p, key), n in sorted(detail.items(), key=lambda kv: -detail_gain[kv[0]])[:25]:
        base = searched.get(('builder plays', key.split('->')[0]), 0)
        share = f'{n / base:5.1%}' if p in ('hold', 'swap', 'target') and base else '   - '
        print(f'{p:7s} {key:36s} {n:5d} {base:5d} {share}  {detail_gain[(p, key)] / seat_games / 10:6.3f}')
    print('\nhold: card -> what the hybrid did instead (top 15)')
    for (card, t), n in hold_for.most_common(15):
        print(f'  {card:18s} {t:18s} {n}')
    print('\nplay: card -> what the Builder would have done (top 15)')
    for (card, t), n in played_when.most_common(15):
        print(f'  {card:18s} {t:18s} {n}')


if __name__ == '__main__':
    main()
