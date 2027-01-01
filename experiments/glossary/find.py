"""Find actual occurrences of the September dictionary without sorting on outcomes."""
import argparse
from datetime import datetime, timezone
import json
from observe import OUT, load_obs, load, vocab
from words import STAGES, detail, calibration
import numpy as np


def candidates(code, dist, assets, t, word, market=None, r=None, order='center', count=3):
    selected = code[:, :, 0] == word
    if market:
        selected &= assets[:, None] == market
    if r is not None:
        selected &= code[:, :, 1] == r
    i, j = np.where(selected)
    primary = dist[i, j] if order == 'center' else t[j]
    # Exclude adjacent observations of the same episode within a market.
    chosen = []
    for k in np.lexsort((i, t[j], primary)):
        if any(i[k] == a and abs(t[j[k]]-t[b]) < 3900 for a, b in chosen):
            continue
        chosen.append((int(i[k]), int(j[k])))
        if len(chosen) == count:
            break
    return len(i), chosen


def search(word, stage='dec', market=None, r=None, order='center', count=3):
    with np.load(OUT/f'blind-{STAGES[stage]}.npz') as z:
        t, assets = z['t'], z['assets']
        n, chosen = candidates(z['codes'], z['dist'], assets, t, word, market, r, order, count)
    records = []
    if chosen:
        lex, spec = vocab('blind'), load('blind')
        cal = calibration(load_obs('blind','cal')) if stage == 'dec' else None
        for i, j in chosen:
            record = detail(lex, spec, stage, str(assets[i]), int(t[j]), cal)
            assert record['w'] == word
            records.append(record)
    return dict(word=word, stage=stage, n=n, selected=records)


def render(payload):
    print(f"### W{payload['word']:02} · {payload['stage']} · 符合条件 {payload['n']} 条")
    if not payload['selected']:
        return
    print("\n|起报 UTC|标的|R|过去波动 / 线|R+W 预测|校准条数|未来波动 / 线|")
    print("|---|---|---:|---:|---:|---:|---:|")
    for item in payload['selected']:
        when = datetime.fromtimestamp(item['t'], timezone.utc).strftime('%Y-%m-%d %H:%M')
        p = f"{item['wordRisk']:.2%}" if 'wordRisk' in item else '—'
        print(f"|{when}|{item['asset']}|{item['r']}|{item['pastLevel']:.3f}|"
              f"{p}|{item.get('calibrationN','—')}|{item['futureLevel']:.3f}|")


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('word', type=int, choices=range(32))
    cli.add_argument('--stage', choices=STAGES, default='dec')
    cli.add_argument('--market', type=str.upper)
    cli.add_argument('--r', type=int, choices=range(32))
    cli.add_argument('--order', choices=('center','time'), default='center')
    cli.add_argument('--count', type=int, default=3)
    cli.add_argument('--json', action='store_true')
    args = cli.parse_args()
    if args.count < 1:
        cli.error('count must be positive')
    result = search(args.word, args.stage, args.market, args.r, args.order, args.count)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    else:
        render(result)
