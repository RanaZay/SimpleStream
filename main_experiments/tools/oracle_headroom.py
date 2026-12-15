#!/usr/bin/env python3
"""How much a perfect switch between finished runs could gain: the ceiling for any gate built on these runs.

  python main_experiments/tools/oracle_headroom.py --benchmark ovo \
      --run "Recent-6=reports/.../recent6_X" --run "Old PRISM=reports/.../prism_voi_Y" --run "Capgate=..."

The first run is the baseline. For each other run, "oracle vs baseline" counts a question right when either the
baseline or that run is right (a gate that always knew when to use memory); "oracle all" uses every run. Per subtask,
so the subtasks where memory can still pay are visible. Scored like benchmark_tables (OVO: mean of category averages).
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import pairs, per_question, scores_from_items
from main_experiments.tools.summarize_progressive_arbitration import records


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench'])
    p.add_argument('--run', action='append', required=True, help='Label=result dir; the first one is the baseline')
    a = p.parse_args()
    runs = [(label, per_question(records(path, dedupe=True), a.benchmark)) for label, path in pairs(a.run)]
    keys = sorted(set.intersection(*(set(q) for _l, q in runs)))
    print(f'{len(keys)} questions answered by every run\n')
    base_label, base = runs[0]
    columns = [(label, [q[k] for k in keys]) for label, q in runs]
    for label, q in runs[1:]:
        columns.append((f'oracle {base_label}|{label}', [(base[k][0], base[k][1] or q[k][1]) for k in keys]))
    columns.append(('oracle all', [(base[k][0], any(q[k][1] for _l, q in runs)) for k in keys]))
    table = [(label, scores_from_items(items, a.benchmark)) for label, items in columns]
    head = 'Total' if a.benchmark == 'ovo' else 'Overall'
    names = [n for n in table[0][1] if n != head] + [head]
    width = max(len(label) for label, _s in table) + 2
    print('subtask'.ljust(14) + ''.join(label.rjust(width) for label, _s in table))
    for n in names:
        print(n[:14].ljust(14) + ''.join(f'{s.get(n, float("nan")):{width}.2f}' for _l, s in table))


if __name__ == '__main__':
    main()
