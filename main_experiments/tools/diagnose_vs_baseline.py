#!/usr/bin/env python3
"""Why a PRISM-VoI run differs from its Recent-6 baseline: the memory it added, or the answering step itself?

  python main_experiments/tools/diagnose_vs_baseline.py --benchmark streamingbench --base <recent6 dir> --run <prism dir>

On the shared questions, split by whether PRISM added memory. With no memory added both runs answer the same question
from the same 6 frames with greedy decoding, so any accuracy gap there is a bug, not the method. Also prints how often
each run replies with something other than a bare option letter, the accuracy of the option-probability prediction
PRISM computed for the context it answered from, and raw examples of broken answers.
"""
import argparse
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.summarize_progressive_arbitration import correctness, profile, records

BARE = re.compile(r'^\W*[A-Ea-e]\W*$')


def reply(row):
    for key in ('response', 'model_response', 'prediction', 'answer', 'pred'):
        if isinstance(row.get(key), str):
            return row[key]
    return ''


def option_prediction(meta):
    """Option-probability argmax for the context PRISM answered from (None when it was not scored)."""
    depth = meta.get('selected_memory_depth')
    for row in meta.get('trace') or []:
        if row.get('depth') == depth:
            return row.get('prediction')
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench'])
    p.add_argument('--base', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--examples', type=int, default=4)
    a = p.parse_args()
    base, run = ({r['pair_key']: r for r in records(Path(d), dedupe=True)} for d in (a.base, a.run))
    keys = sorted(set(base) & set(run), key=str)
    print(f'{len(keys)} shared questions')
    groups = {'no memory added': [], 'memory added': []}
    for k in keys:
        meta = profile(run[k])[1]
        groups['memory added' if meta.get('selected_memory_depth') else 'no memory added'].append(k)
    for name, members in groups.items():
        if not members:
            continue
        b = [bool(correctness(base[k], a.benchmark)) for k in members]
        r = [bool(correctness(run[k], a.benchmark)) for k in members]
        same = sum(reply(base[k]) == reply(run[k]) for k in members)
        print(f'\n{name}: {len(members)} questions | baseline {100 * statistics.mean(b):.2f} | run {100 * statistics.mean(r):.2f}'
              f' | fixed {sum(y and not x for x, y in zip(b, r))} broken {sum(x and not y for x, y in zip(b, r))}'
              f' | identical replies {same}')
        for label, rows in (('baseline', base), ('run', run)):
            texts = [reply(rows[k]) for k in members]
            print(f'  {label}: not a bare letter {sum(not BARE.match(t) for t in texts)}, empty {sum(not t.strip() for t in texts)},'
                  f' mean length {statistics.mean(map(len, texts)):.0f} characters')
        shown = 0
        for k, x, y in zip(members, b, r):
            if x and not y and shown < a.examples:
                shown += 1
                meta = profile(run[k])[1]
                print(f'  broken {k}: option probabilities say {option_prediction(meta)!r} | SE {meta.get("se_final")}\n'
                      f'    baseline {reply(base[k])[:120]!r}\n    run      {reply(run[k])[:300]!r}')
    print('\nfields of one run row:', sorted(run[keys[0]]) if keys else None)


if __name__ == '__main__':
    main()
