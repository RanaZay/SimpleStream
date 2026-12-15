#!/usr/bin/env python3
"""OVO Forward (REC, SSR, CRR): each question is asked again at several probe times along the stream, and every probe
is answered on its own. Over time the true answers move one way only when the world does (a count never decreases;
a cue, once seen, stays seen), so per-probe answers can be made consistent across time without any model call.

  python main_experiments/tools/simulate_probe_consistency.py --run reports/progressive_arbitration/ovo/recent6_X

Prints, per Forward subtask:
  - how often the ground truth itself is monotone over the probes (if it is not, the rule cannot apply);
  - accuracy as answered, and after each temporal rule:
      latch-k   (SSR/CRR) once 'yes' was answered at k consecutive probes, later probes answer 'yes';
      cummax    (REC)     the count answered at a probe is at least the largest count answered before;
      runmax-k  (REC)     the count is the largest count seen in k consecutive probes (a count must persist);
and the OVO Forward / Total change, other groups unchanged. 'always yes' / 'always no' are the label-prior baselines a
latch must beat to count as more than a prior.
"""
import argparse
import collections
import re
import statistics
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import OVO_GROUPS
from main_experiments.tools.summarize_progressive_arbitration import correctness, records


def yes(response):
    text = str(response or '').strip().upper()
    return text == 'Y' or 'YES' in text


def count(response):
    nums = re.findall(r'\d+', str(response or ''))
    return int(''.join(nums)) if nums else None


def monotone(values):
    return all(a <= b for a, b in zip(values, values[1:]))


def latch(answers, k):
    out, streak, on = [], 0, False
    for a in answers:
        streak = streak + 1 if a else 0
        on = on or streak >= k
        out.append(True if on else a)
    return out


def runmax(counts, k):
    """Largest count that was answered at k consecutive probes so far (a one-off spike does not count), never lower
    than that; probes keep their own answer when it is higher."""
    out, best = [], None
    for i, c in enumerate(counts):
        window = [x for x in counts[max(0, i - k + 1):i + 1]]
        if len(window) == k and all(x is not None for x in window):
            stable = min(window)
            best = stable if best is None else max(best, stable)
        out.append(c if best is None or (c is not None and c >= best) else best)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, help='OVO result dir')
    a = p.parse_args()
    rows = records(Path(a.run), dedupe=True)
    scores = collections.defaultdict(list)  # task -> [correct] (all tasks, as answered)
    probes = collections.defaultdict(list)  # (task, id) -> [(j, row)]
    for r in rows:
        scores[r['task']].append(bool(correctness(r, 'ovo')))
        if r['task'] in ('REC', 'SSR', 'CRR'):
            j = int(str(r['pair_key']).rsplit(':', 1)[1])
            probes[(r['task'], str(r['pair_key']).rsplit(':', 1)[0])].append((j, r))
    rules = collections.defaultdict(lambda: collections.defaultdict(list))  # task -> rule -> [correct]
    mono = collections.Counter()
    total = collections.Counter()
    for (task, _q), items in probes.items():
        items = [r for _j, r in sorted(items, key=lambda x: x[0])]
        total[task] += 1
        if task == 'REC':
            gt = [int(r.get('count', r.get('gt'))) for r in items]
            pred = [count(r.get('response')) for r in items]
            mono[task] += monotone(gt)
            variants = {'as answered': pred, 'cummax': runmax(pred, 1)}
            variants.update({f'runmax-{k}': runmax(pred, k) for k in (2, 3)})
            for name, values in variants.items():
                rules[task][name] += [v is not None and v == g for v, g in zip(values, gt)]
        else:
            gt = [int(r.get('type', r.get('gt'))) for r in items]
            pred = [yes(r.get('response')) for r in items]
            mono[task] += monotone(gt)
            variants = {'as answered': pred}
            variants.update({f'latch-{k}': latch(pred, k) for k in (1, 2, 3)})
            variants.update({'always yes': [True] * len(pred), 'always no': [False] * len(pred)})  # label-prior baselines
            for name, values in variants.items():
                rules[task][name] += [bool(v) == bool(g) for v, g in zip(values, gt)]
    print('Ground truth monotone over probes: ' + ', '.join(f'{t} {mono[t]}/{total[t]}' for t in sorted(total)))
    acc = {t: 100 * statistics.mean(v) for t, v in scores.items()}
    groups = {name: statistics.mean(acc[t] for t in members if t in acc) for name, members in OVO_GROUPS}
    base_total = statistics.mean(groups.values())
    print(f'\nAs answered: Forward {groups["Forward"]:.2f}, Total {base_total:.2f}\n')
    print(f'{"subtask":<8}{"rule":<14}{"accuracy":>9}{"Δ subtask":>11}{"Δ Total":>9}')
    for task in ('REC', 'SSR', 'CRR'):
        for name, values in rules[task].items():
            value = 100 * statistics.mean(values)
            forward = statistics.mean(value if t == task else acc[t] for t in ('REC', 'SSR', 'CRR'))
            new_total = statistics.mean([groups['Real-Time'], groups['Backward'], forward])
            print(f'{task:<8}{name:<14}{value:>9.2f}{value - acc[task]:>+11.2f}{new_total - base_total:>+9.2f}')


if __name__ == '__main__':
    main()
