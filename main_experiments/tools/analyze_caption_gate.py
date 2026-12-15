#!/usr/bin/env python3
"""Where the caption gate gains and loses, and whether semantic entropy (SE) tracks correctness.

  python main_experiments/tools/analyze_caption_gate.py --benchmark ovo \
      --gate reports/progressive_arbitration/ovo/prism_voi_643596 --ref reports/progressive_arbitration/ovo/prism_voi_349368

Prints, on the questions both runs answered:
  1. how often the gate was tried (SE of the recent frames > lambda) and how often captions were kept;
  2. when captions were kept: questions fixed / broken against the reference run, per subtask, and the SE before/after;
  3. calibration: AUROC of -SE for "the answer is right", and how many answers are confidently wrong (SE < 0.1).
If captions are kept mostly where they *break* answers while lowering SE, the gate's criterion (SE drop) is the issue,
not the way SE is measured; if SE has low AUROC overall, the multiple-choice SE estimate itself is the issue.
"""
import argparse
import collections
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.summarize_progressive_arbitration import correctness, profile, records


def auroc(scores, labels):
    """P(score of a right answer > score of a wrong one), ties count half."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    ranked = sorted((s, y) for s, y in zip(scores, labels))
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        mid = (i + j + 1) / 2  # Average 1-based rank of the tie block.
        rank_sum += mid * sum(1 for k in range(i, j) if ranked[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def load(directory, benchmark):
    out = {}
    for r in records(Path(directory), dedupe=True):
        meta = profile(r)[1]
        out[r['pair_key']] = dict(task=r.get('task') or r.get('task_type') or '?', right=bool(correctness(r, benchmark)),
                                  se=meta.get('se_final'), se0=meta.get('se_reference'),
                                  gate=meta.get('caption_gate') or {}, lam=(meta.get('config') or {}).get('lam', 0.0))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench'])
    p.add_argument('--gate', required=True, help='caption-gate run dir')
    p.add_argument('--ref', required=True, help='reference run dir (e.g. Old PRISM)')
    a = p.parse_args()
    g, r = load(a.gate, a.benchmark), load(a.ref, a.benchmark)
    keys = sorted(set(g) & set(r))
    print(f'{len(keys)} shared questions')

    tried = [k for k in keys if g[k]['gate'].get('se_with') is not None]
    used = [k for k in tried if g[k]['gate'].get('used')]
    print(f'\n1. Gate tried on {len(tried)} ({100 * len(tried) / len(keys):.1f}%), captions kept on {len(used)} '
          f'({100 * len(used) / len(keys):.1f}%)')

    print('\n2. Captions kept: gate run vs reference, per subtask')
    print(f'{"subtask":<26}{"kept":>6}{"fixed":>7}{"broken":>8}{"net":>6}{"SE before":>11}{"SE after":>10}')
    by = collections.defaultdict(list)
    for k in used:
        by[g[k]['task']].append(k)
    for task in sorted(by, key=lambda t: -len(by[t])) + ['ALL']:
        ks = used if task == 'ALL' else by[task]
        fixed = sum(g[k]['right'] and not r[k]['right'] for k in ks)
        broken = sum(r[k]['right'] and not g[k]['right'] for k in ks)
        before = sum(g[k]['gate']['se_without'] for k in ks) / max(1, len(ks))
        after = sum(g[k]['gate']['se_with'] for k in ks) / max(1, len(ks))
        print(f'{task:<26}{len(ks):>6}{fixed:>7}{broken:>8}{fixed - broken:>+6}{before:>11.3f}{after:>10.3f}')
    not_used = [k for k in tried if not g[k]['gate'].get('used')]
    fixed = sum(g[k]['right'] and not r[k]['right'] for k in not_used)
    broken = sum(r[k]['right'] and not g[k]['right'] for k in not_used)
    print(f'Tried but not kept: {len(not_used)} questions, fixed {fixed}, broken {broken} '
          f'(differences here come from the other tricks: ranking, high-res tiles, whole-stream reach)')

    print('\n3. Calibration of SE (AUROC of -SE for a right answer; 0.5 = no signal)')
    print(f'{"run":<10}{"subtask":<26}{"AUROC":>7}{"conf. wrong":>13}{"of":>6}')
    for name, run in (('gate', g), ('ref', r)):
        tasks = collections.defaultdict(list)
        for k in keys:
            if run[k]['se'] is not None:
                tasks[run[k]['task']].append(k)
                tasks['ALL'].append(k)
        for task in ['ALL'] + sorted(t for t in tasks if t != 'ALL'):
            ks = tasks[task]
            score = auroc([-run[k]['se'] for k in ks], [run[k]['right'] for k in ks])
            wrong = sum(run[k]['se'] < 0.1 and not run[k]['right'] for k in ks)
            print(f'{name:<10}{task:<26}{"n/a" if score is None else f"{score:.3f}":>7}{wrong:>13}{len(ks):>6}')


if __name__ == '__main__':
    main()
