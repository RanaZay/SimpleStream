#!/usr/bin/env python3
"""Replay 'captions only when unsure' offline from two finished runs (CPU, no model).

PRISM's rule is to consult memory only when the answer from the recent frames is uncertain. Caption memory is memory,
but the EfficientStream-tricks runs put the captions into every prompt. This replays the gated design: for each
question, if the semantic entropy of the recent-frames answer in the run WITHOUT captions is at most tau, take that
run's answer; otherwise take the answer of the run WITH captions. Sweeping tau shows the accuracy of the gated system
on every benchmark, how often captions would be used, and the oracle (best of both per question).

Approximation: the no-caption run is used for the confident path, so any difference between the two runs other than
captions (e.g. the high-resolution frame) is credited to whichever path answers.

Usage:
  python main_experiments/tools/caption_gate_replay.py --benchmark ovo \
      --plain reports/progressive_arbitration/ovo/prism_voi_564059 --captions reports/progressive_arbitration/ovo/prism_voi_563823
  python main_experiments/tools/caption_gate_replay.py --benchmark streambench \
      --plain reports/progressive_arbitration/streambench_v03/prism_voi_564055 \
      --captions reports/progressive_arbitration/streambench_v03/prism_voi_563827 \
      --plain-judged reports/streambench_judging/prism_voi_564055 \
      --captions-judged reports/streambench_judging/full_prism_voi_563827
"""
import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import headline, per_question, per_question_judged, table, OVO_GROUPS
from main_experiments.tools.summarize_progressive_arbitration import profile, records

TAUS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)


def entropies(rows, benchmark):
    """{question key: semantic entropy of the recent-frames answer} (None when the run did not record it)."""
    out = {}
    for r in rows:
        if benchmark == 'streambench':
            key = f"{r.get('video_index')}:{r.get('breakpoint_index')}"
        else:
            key = next(iter(per_question([r], benchmark)))
        se = profile(r)[1].get('se_reference')
        out[key] = None if se is None or (isinstance(se, float) and math.isnan(se)) else float(se)
    return out


def answers(directory, judged, benchmark):
    rows = records(Path(directory), dedupe=True)
    correct = per_question_judged(Path(judged)) if benchmark == 'streambench' else per_question(rows, benchmark)
    return rows, correct


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench', 'streambench'])
    p.add_argument('--plain', required=True, help='Run without captions (gives the uncertainty and the confident path)')
    p.add_argument('--captions', required=True, help='Run with captions (the unsure path)')
    p.add_argument('--plain-judged', help='StreamBench: judging dir of --plain')
    p.add_argument('--captions-judged', help='StreamBench: judging dir of --captions')
    args = p.parse_args()
    if args.benchmark == 'streambench' and not (args.plain_judged and args.captions_judged):
        p.error('StreamBench needs --plain-judged and --captions-judged')
    plain_rows, plain = answers(args.plain, args.plain_judged, args.benchmark)
    _rows, capt = answers(args.captions, args.captions_judged, args.benchmark)
    se = entropies(plain_rows, args.benchmark)
    keys = sorted(set(plain) & set(capt) & set(se))
    known = [k for k in keys if se[k] is not None]
    print(f'# Caption gate replay, {args.benchmark}: {len(keys)} shared questions '
          f'({len(keys) - len(known)} without a recorded uncertainty count as unsure)\n')
    groups = OVO_GROUPS if args.benchmark == 'ovo' else ()

    def score(pick):
        items = [pick(k) for k in keys]
        row = [f'{headline(items, args.benchmark):.2f}']
        for name, members in groups:
            sub = [i for i in items if i[0] in members]
            row.append(f'{100 * sum(c for _t, c in sub) / len(sub):.2f}' if sub else '—')
        return row

    head = ['System', 'Captions used'] + ['Score'] + [g for g, _m in groups]
    rows = [['Without captions (plain run)', '0%'] + score(lambda k: plain[k]),
            ['Captions always (captions run)', '100%'] + score(lambda k: capt[k])]
    for tau in TAUS:
        unsure = {k for k in keys if se[k] is None or se[k] > tau}
        rows.append([f'Gate: captions only if SE > {tau:g}', f'{100 * len(unsure) / len(keys):.0f}%'] +
                    score(lambda k: capt[k] if k in unsure else plain[k]))
    rows.append(['Oracle (better of the two per question)', '—'] +
                score(lambda k: capt[k] if capt[k][1] and not plain[k][1] else plain[k]))
    print(table(head, rows))
    print('\nScore = the benchmark headline (OVO-Bench: mean of the Real-Time, Backward and Forward averages). '
          'Choose tau on one benchmark and check it on the others.')


if __name__ == '__main__':
    main()
