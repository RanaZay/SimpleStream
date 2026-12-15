#!/usr/bin/env python3
"""Offline test of answer arbitration: answer from the recent frames AND from memory, keep the memory answer only when
the uncertainty evidence favours it. Uses finished runs only (no GPU).

  python main_experiments/tools/simulate_arbitration.py --benchmark ovo \
      --base "Recent-6=reports/.../recent6_X" --base-se reports/.../prism_voi_Y \
      --run "Tricks=reports/.../prism_voi_Z" --run "Capgate=..."

SE of the recent-frames answer comes from --base-se (a PRISM run's se_reference: the same 6 recent frames); SE of a
memory answer is that run's se_final. Rules (thresholds fitted on one half of the questions, scored on the other half,
and the two halves averaged, so the gain is not fitted to the questions it is scored on):
  switch(t, m): use the memory answer when SE(recent) > t and SE(memory) <= SE(recent) - m.
  min-SE:       the answer with the lowest SE among recent and every run.
  fuse (MCQ):   combine the option distributions of the recent frames and of memory (mean, or product of experts) and
                take the top option. Scored where the fused option equals one of the two runs' answers (their
                correctness is known); a third option counts as wrong, and how often that happens is printed.
Also prints the oracle (either right) for scale.
"""
import argparse
import hashlib
import itertools
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import headline, pairs, per_question
from main_experiments.tools.summarize_progressive_arbitration import profile, records

THRESHOLDS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
MARGINS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)


def load(path, benchmark):
    rows = records(Path(path), dedupe=True)
    correct = per_question(rows, benchmark)
    se = {}
    for key, r in zip(correct, rows):  # per_question keeps row order
        meta = profile(r)[1]
        trace = meta.get('trace') or []
        first = (trace[0].get('probabilities') if trace else None) or None
        final = None
        for row in trace:  # The final context is the last tried context whose SE is the run's final SE.
            if row.get('probabilities') and meta.get('se_final') is not None and abs(row['se'] - meta['se_final']) < 1e-9:
                final = row['probabilities']
        se[key] = (meta.get('se_reference'), meta.get('se_final'), first, final)
    return correct, se


def score(keys, base, picks, benchmark):
    return headline([(base[k][0], picks[k]) for k in keys], benchmark)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench'])
    p.add_argument('--base', required=True, help='Label=recent-frames run (accuracy)')
    p.add_argument('--base-se', required=True, help='PRISM run whose se_reference is the recent-frames SE')
    p.add_argument('--run', action='append', required=True, help='Label=memory run (accuracy and se_final)')
    a = p.parse_args()
    (base_label, base_path), = pairs([a.base])
    base, _ = load(base_path, a.benchmark)
    _c, ref = load(a.base_se, a.benchmark)
    runs = [(label, *load(path, a.benchmark)) for label, path in pairs(a.run)]
    keys = sorted(k for k in base if k in ref and ref[k][0] is not None
                  and all(k in c and s.get(k, (None, None))[1] is not None for _l, c, s in runs))
    print(f'{len(keys)} questions with SE in every run')
    halves = [[k for k in keys if int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 == h] for h in (0, 1)]
    se0 = {k: ref[k][0] for k in keys}
    right0 = {k: base[k][1] for k in keys}
    out = [(base_label, score(keys, base, right0, a.benchmark))]

    def switch(label, c, s, t, m):
        return {k: c[k][1] if (se0[k] > t and s[k][1] <= se0[k] - m) else right0[k] for k in keys}

    for label, c, s in runs:
        out.append((label, score(keys, base, {k: c[k][1] for k in keys}, a.benchmark)))
        out.append((f'oracle {base_label}|{label}', score(keys, base, {k: right0[k] or c[k][1] for k in keys}, a.benchmark)))
        grid = {(t, m): switch(label, c, s, t, m) for t, m in itertools.product(THRESHOLDS, MARGINS)}
        held = []
        for fit, test in ((halves[0], halves[1]), (halves[1], halves[0])):
            best = max(grid, key=lambda tm: score(fit, base, grid[tm], a.benchmark))
            held.append((score(test, base, grid[best], a.benchmark) - score(test, base, right0, a.benchmark), best))
        gain = statistics.mean(g for g, _b in held)
        out.append((f'switch {label} (held-out, t/m {held[0][1]} & {held[1][1]})',
                    out[0][1] + gain))
    picks = {}
    for k in keys:
        options = [(se0[k], 0, right0[k])] + [(s[k][1], i + 1, c[k][1]) for i, (_l, c, s) in enumerate(runs)]
        picks[k] = min(options)[2]
    out.append(('min-SE over all', score(keys, base, picks, a.benchmark)))
    for label, c, s in runs:
        for how in ('mean', 'product'):
            picks, third, n = {}, 0, 0
            for k in keys:
                p0, p1 = ref[k][2], s[k][3]
                # Only option-letter distributions fuse; open-ended rows store cluster probabilities as a list.
                if not isinstance(p0, dict) or not isinstance(p1, dict) or not p0 or set(p0) != set(p1):
                    picks[k] = right0[k]
                    continue
                n += 1
                fused = {o: (p0[o] + p1[o]) / 2 if how == 'mean' else p0[o] * p1[o] for o in p0}
                top, a0, a1 = max(fused, key=fused.get), max(p0, key=p0.get), max(p1, key=p1.get)
                if top == a1:
                    picks[k] = c[k][1]
                elif top == a0:
                    picks[k] = right0[k]
                else:
                    picks[k], third = False, third + 1
            out.append((f'fuse-{how} {label} ({n} MCQ, {third} third-option)', score(keys, base, picks, a.benchmark)))
    width = max(len(n) for n, _v in out) + 2
    for name, value in out:
        print(f'{name:<{width}}{value:7.2f}  ({value - out[0][1]:+.2f})')


if __name__ == '__main__':
    main()
