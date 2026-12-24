#!/usr/bin/env python3
"""Uncertainty-aware output: PRISM-VoI says "not confident" when it is still unsure after retrieval. Saved runs, no GPU.

Every PRISM-VoI run stores the semantic entropy of its final answer (se_final) and of the answer from the six newest
frames (se_reference). A question is answered when the entropy is at most a threshold, otherwise the output is "not
confident". The questions, the answers and the method do not change. Accuracy here is over questions (not OVO's mean of
category means), under the strict reading of rescore_verbose_replies.py.

  1. Does the entropy tell right from wrong? AUROC: chance that a wrong answer has a higher entropy than a right one
     (50 = useless). For OVO also inside each category, since a mix of easy and hard categories alone can raise it.
  2. Accuracy on the answered questions when the least sure 10-50% are withheld. Withholding at random leaves the
     accuracy at its value for 100%, whatever the share. Recent-6 is ranked by its own entropy.
  3. The same with a threshold that never saw the questions it is used on: it is set on one half of the videos and
     applied to the other half, then swapped.
  4. What retrieval does to uncertainty: sure from the start / sure only after retrieval / still not confident.

  python main_experiments/tools/selective_answering.py --benchmark ovo --prism <dir> --recent6 <dir> [--wrws <dir>]
WRWS stores a retrieval entropy (how spread its relevance scores are); it is tested as a confidence signal the same way.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import OVO_GROUPS, table  # noqa: E402
from main_experiments.tools.rescore_verbose_replies import key, strict, task  # noqa: E402
from main_experiments.tools.summarize_progressive_arbitration import profile, records  # noqa: E402

COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)


def auroc(se, ok):
    """P(entropy of a wrong answer > entropy of a right one), ties count half; None without both kinds."""
    se, ok = np.asarray(se, float), np.asarray(ok, bool)
    right, wrong = np.sort(se[ok]), se[~ok]
    if not len(right) or not len(wrong):
        return None
    below = np.searchsorted(right, wrong, 'left')
    ties = np.searchsorted(right, wrong, 'right') - below
    return float((below + ties / 2).sum() / (len(right) * len(wrong)))


def accuracy_at(se, ok, coverage):
    """Accuracy of the surest `coverage` share. Questions tied at the cut are kept in expectation, not by file order."""
    se, ok = np.asarray(se, float), np.asarray(ok, float)
    k = max(1, int(round(coverage * len(se))))
    cut = np.sort(se)[k - 1]
    sure, tied = se < cut, se == cut
    return float((ok[sure].sum() + (k - sure.sum()) * ok[tied].mean()) / k)


def halves(videos):
    """Fixed half of each video, from a hash of its name, so every method and rerun gets the same split."""
    return np.array([int(hashlib.md5(v.encode()).hexdigest(), 16) % 2 for v in videos])


def held_out(se, ok, half, coverage):
    """(share answered, accuracy when answered, accuracy when withheld), threshold set on the other half."""
    se, ok = np.asarray(se, float), np.asarray(ok, bool)
    answered = np.zeros(len(se), bool)
    for h in (0, 1):
        answered[half == h] = se[half == h] <= np.quantile(se[half != h], coverage)
    return answered.mean(), ok[answered].mean(), ok[~answered].mean() if (~answered).any() else float('nan')


def interval(videos, statistic, resamples=1000, seed=0):
    """95% bootstrap interval, resampling whole videos: questions of one video are not independent."""
    groups = {}
    for i, v in enumerate(videos):
        groups.setdefault(v, []).append(i)
    groups = [np.array(g) for g in groups.values()]
    rng = np.random.default_rng(seed)
    values = [statistic(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]))
              for _ in range(resamples)]
    values = [v for v in values if v is not None]
    return np.percentile(values, 2.5), np.percentile(values, 97.5)


def load(path, benchmark):
    out = {}
    for r in records(Path(path), dedupe=True):
        _p, meta, timing = profile(r)
        video = next((str(r[f]) for f in ('video', 'video_path', 'video_name') if r.get(f)), key(r, benchmark))
        out[key(r, benchmark)] = dict(ok=bool(strict(r, benchmark)[0]), task=task(r, benchmark), video=video,
                                      error=bool(r.get('error')), se=meta.get('se_final'), se0=meta.get('se_reference'),
                                      wrws=meta.get('retrieval_entropy'),
                                      ms=(timing or {}).get('PRISM_end_to_end_latency_ms'),
                                      upkeep=(timing or {}).get('memory_maintenance_total_ms'))
    return out


def usable(v):
    return v is not None and np.isfinite(v)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench'])
    p.add_argument('--prism', required=True)
    p.add_argument('--recent6', required=True)
    p.add_argument('--wrws')
    p.add_argument('--title', default='')
    p.add_argument('--withhold', type=float, default=0.2, help='share withheld in part 4')
    args = p.parse_args()
    prism, recent = load(args.prism, args.benchmark), load(args.recent6, args.benchmark)
    shared = sorted(set(prism) & set(recent))
    keys = [k for k in shared if usable(prism[k]['se']) and usable(prism[k]['se0']) and not recent[k]['error']]
    print(f'\n# {args.title or args.benchmark}: {len(keys)} questions '
          f'({len(shared) - len(keys)} shared questions left out: error or no stored entropy)')
    if not keys:
        raise SystemExit('No question has a stored entropy: is --prism a PRISM-VoI run?')
    video = [prism[k]['video'] for k in keys]
    half = halves(video)
    tasks = np.array([prism[k]['task'] for k in keys])
    methods = {'Recent-6': (np.array([prism[k]['se0'] for k in keys]), np.array([recent[k]['ok'] for k in keys])),
               'PRISM': (np.array([prism[k]['se'] for k in keys]), np.array([prism[k]['ok'] for k in keys]))}
    wrws = load(args.wrws, args.benchmark) if args.wrws else {}
    if all(k in wrws and usable(wrws[k]['wrws']) for k in keys):
        methods['WRWS (its retrieval entropy)'] = (np.array([wrws[k]['wrws'] for k in keys]),
                                                   np.array([wrws[k]['ok'] for k in keys]))
    elif wrws:
        n = sum(k in wrws and usable(wrws[k]['wrws']) for k in keys)
        print(f'WRWS left out: it has a stored retrieval entropy for only {n} of these questions.')

    groups = OVO_GROUPS if args.benchmark == 'ovo' else ()
    print('\n## 1. Does the entropy tell right from wrong? (AUROC, 50 = useless)\n')
    rows = []
    for name, (se, ok) in methods.items():
        low, high = interval(video, lambda i: auroc(se[i], ok[i]))
        row = [name, f'{100 * auroc(se, ok):.1f}', f'[{100 * low:.1f}, {100 * high:.1f}]']
        for _g, members in groups:
            m = np.isin(tasks, members)
            a = auroc(se[m], ok[m]) if m.any() else None
            row.append('—' if a is None else f'{100 * a:.1f}')
        rows.append(row)
    print(table(['Method', 'AUROC', '95% CI'] + [f'inside {g}' for g, _m in groups], rows))

    print('\n## 2. Accuracy on the answered questions, by share answered (least sure withheld)\n')
    rows = [[name] + [f'{100 * accuracy_at(se, ok, c):.1f}' for c in COVERAGES] for name, (se, ok) in methods.items()]
    print(table(['Method'] + [f'{100 * c:.0f}% answered' for c in COVERAGES], rows))
    (s0, k0), (s1, k1) = methods['Recent-6'], methods['PRISM']
    print()
    for c in (0.8, 0.5):
        d = lambda i: accuracy_at(s1[i], k1[i], c) - accuracy_at(s0[i], k0[i], c)
        low, high = interval(video, d)
        print(f'PRISM - Recent-6 with {100 * c:.0f}% answered: {100 * d(np.arange(len(keys))):+.2f} points, '
              f'95% CI [{100 * low:+.2f}, {100 * high:+.2f}]')

    print('\n## 3. Threshold set on one half of the videos, used on the other half\n')
    rows = []
    for name, (se, ok) in methods.items():
        for c in (0.9, 0.8, 0.7):
            share, yes, no = held_out(se, ok, half, c)
            rows.append([name, f'{100 * c:.0f}%', f'{100 * share:.1f}%', f'{100 * yes:.1f}', f'{100 * no:.1f}',
                         f'{100 * (yes - ok.mean()):+.1f}'])
    print(table(['Method', 'Aim: answered', 'Really answered', 'Accuracy, answered', 'Accuracy, "not confident"',
                 'Gain over answering all'], rows))

    cut = np.quantile(s1, 1 - args.withhold)
    print(f'\n## 4. What retrieval does to uncertainty (sure = entropy at most {cut:.3f})\n')
    rows = []
    for name, m in (('Sure from the start', (s0 <= cut) & (s1 <= cut)), ('Sure only after retrieval', (s0 > cut) & (s1 <= cut)),
                    ('Still not confident -> say so', s1 > cut)):
        rows.append([name, str(m.sum()), f'{100 * m.mean():.1f}%'] +
                    ([f'{100 * k0[m].mean():.1f}', f'{100 * k1[m].mean():.1f}'] if m.any() else ['—', '—']))
    print(table(['Questions', 'Number', 'Share', 'Recent-6 accuracy', 'PRISM accuracy'], rows))


if __name__ == '__main__':
    main()
