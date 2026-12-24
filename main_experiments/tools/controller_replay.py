#!/usr/bin/env python3
"""PRISM as a controller, replayed on saved runs (no GPU): keep the fast answer when the model is sure, and take the
answer of a strong memory method (OASIS or StreamScout) only when it is not.

For each question the fast answer and its semantic entropy come from a PRISM-VoI run and the strong answer from the
strong method's own run, so the combined system is exact: it returns one of two answers that were really given.
  Recent-6 -> strong   the entropy of the six newest frames decides, before any retrieval
  PRISM -> strong      the entropy after PRISM's retrieval decides
Controls: the same share of questions sent to the strong method at random, and the best possible choice (right whenever
either answer is right). The share is never picked on the questions it is scored on: the entropy threshold with the best
score on one half of the videos is applied to the other half, then swapped. 0% and 100% are among the choices.

Scores use the strict reading; OVO-Bench is the mean of the category averages present (OASIS answers only Real-Time and
Backward). Time is question to answer. The strong method also spends time while the stream plays (upkeep), which it
needs even for questions it is not asked, so upkeep is NOT saved by calling it less often.

  python main_experiments/tools/controller_replay.py --benchmark ovo --prism <dir> --recent6 <dir> --strong OASIS=<dir>
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import headline, pairs, paired_test, table  # noqa: E402
from main_experiments.tools.selective_answering import halves, load, usable  # noqa: E402

SHARES = tuple(i / 20 for i in range(21))


def sent(se, share, reference=None):
    """Which questions go to the strong method: those above the entropy that `share` of the reference exceeds."""
    reference = se if reference is None else reference
    if share <= 0:
        return np.zeros(len(se), bool)
    if share >= 1:
        return np.ones(len(se), bool)
    return se > np.quantile(reference, 1 - share)


def best_share(se, fast, strong, tasks, benchmark):
    """Share with the best score; ties go to the smaller share (fewer strong calls)."""
    scores = [score(np.where(sent(se, s), strong, fast), tasks, benchmark) for s in SHARES]
    return SHARES[int(np.argmax(np.round(scores, 6)))]


def score(ok, tasks, benchmark):
    return headline([(t, bool(x)) for t, x in zip(tasks, ok)], benchmark)


def cross_fitted(se, fast, strong, tasks, half, benchmark):
    """Per-question choice, each half using the threshold learned on the other half."""
    out = np.zeros(len(se), bool)
    for h in (0, 1):
        learn, use = half != h, half == h
        share = best_share(se[learn], fast[learn], strong[learn], tasks[learn], benchmark)
        out[use] = sent(se[use], share, se[learn])
    return out


def seconds(rows, keys, field='ms'):
    v = [rows[k][field] for k in keys]
    return np.array([x / 1000 if usable(x) else np.nan for x in v], float)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench'])
    p.add_argument('--prism', required=True)
    p.add_argument('--recent6', required=True)
    p.add_argument('--strong', action='append', required=True, help='Name=run folder')
    p.add_argument('--title', default='')
    args = p.parse_args()
    b = args.benchmark
    prism, recent = load(args.prism, b), load(args.recent6, b)
    for name, path in pairs(args.strong):
        strong = load(path, b)
        keys = [k for k in sorted(set(prism) & set(recent) & set(strong))
                if usable(prism[k]['se']) and usable(prism[k]['se0']) and not recent[k]['error']]
        if not keys:
            print(f'\n# {args.title}: no shared questions with {name}')
            continue
        tasks = np.array([prism[k]['task'] for k in keys])
        half = halves([prism[k]['video'] for k in keys])
        ok = {n: np.array([d[k]['ok'] for k in keys]) for n, d in (('r', recent), ('p', prism), ('s', strong))}
        se0, se = (np.array([prism[k][f] for k in keys], float) for f in ('se0', 'se'))
        t = {n: seconds(d, keys) for n, d in (('r', recent), ('p', prism), ('s', strong))}
        upkeep = np.nanmean(seconds(strong, keys, 'upkeep')) if any(usable(strong[k]['upkeep']) for k in keys) else 0.0
        print(f'\n# {args.title or b}: call {name} only when unsure ({len(keys)} questions; {name} gave no answer or an '
              f"error on {sum(strong[k]['error'] for k in keys)})\n")

        as_dict = lambda v: {k: (x, bool(y)) for k, x, y in zip(keys, tasks, v)}
        mean = lambda v: '—' if np.isnan(v).all() else f'{np.nanmean(v):.1f} s'
        rows, lines = [], []

        def add(label, correct, share, time, compare=True):
            row = [label, f'{100 * share:.0f}%', f'{score(correct, tasks, b):.2f}']
            for base in ('r', 'p', 's'):
                d = score(correct, tasks, b) - score(ok[base], tasks, b)
                row.append(f'{d:+.2f}')
            rows.append(row + [mean(time)])
            if compare:
                for base, bn in (('r', 'Recent-6'), ('p', 'PRISM'), ('s', f'{name} alone')):
                    r = paired_test(as_dict(ok[base]), as_dict(correct), b, resamples=1000)
                    lines.append(f"{label} vs {bn}: {r['delta']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}], "
                                 f"fixed {r['gained']} / broken {r['lost']}, p = {r['p']:.3f}")

        add('Recent-6 alone', ok['r'], 0, t['r'], False)
        add('PRISM alone', ok['p'], 0, t['p'], False)
        add(f'{name} alone', ok['s'], 1, t['s'], False)
        rng = np.random.default_rng(0)
        for label, signal, f in ((f'Recent-6 -> {name}', se0, 'r'), (f'PRISM -> {name}', se, 'p')):
            go = cross_fitted(signal, ok[f], ok['s'], tasks, half, b)
            # The uncertainty check on six frames is part of PRISM's time, so PRISM's time is used for both.
            add(f'{label}, threshold from the other half', np.where(go, ok['s'], ok[f]), go.mean(),
                t['p'] + np.where(go, t['s'], 0))
            for share in (0.1, 0.2, 0.3):
                go = sent(signal, share)
                add(f'{label}, least sure {100 * share:.0f}%', np.where(go, ok['s'], ok[f]), go.mean(),
                    t['p'] + np.where(go, t['s'], 0), False)
                chance = np.mean([score(np.where(rng.random(len(keys)) < go.mean(), ok['s'], ok[f]), tasks, b)
                                  for _ in range(100)])
                rows.append([f'  random {100 * share:.0f}% instead', f'{100 * go.mean():.0f}%', f'{chance:.2f}'] +
                            [f'{chance - score(ok[x], tasks, b):+.2f}' for x in ('r', 'p', 's')] + [''])
        best = ok['p'] | ok['s']
        rows.append([f'Best possible choice, PRISM or {name}', '', f'{score(best, tasks, b):.2f}'] +
                    [f'{score(best, tasks, b) - score(ok[x], tasks, b):+.2f}' for x in ('r', 'p', 's')] + [''])
        print(table(['System', f'Sent to {name}', 'Score', 'vs Recent-6', 'vs PRISM', f'vs {name}', 'Time per question'], rows))
        print(f'\n{name} upkeep while the stream plays: {upkeep:.1f} s per question, not saved by calling it less.\n')
        print('Paired tests (95% interval):\n- ' + '\n- '.join(lines))


if __name__ == '__main__':
    main()
