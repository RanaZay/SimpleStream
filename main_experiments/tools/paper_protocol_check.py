#!/usr/bin/env python3
"""Score a saved run the way the StreamScout / OASIS papers do, to see whether our setup reproduces their baseline.

Action item 1. The papers report Qwen3-VL-8B with frames spread uniformly over the stream (0.5 fps, at most 64):
  OVO-Bench "Overall" on the 1,468 Real-Time + Backward questions: 60.08 (StreamScout Table 1);
  OVO-Bench Real-Time (Perception) / Backward: 66.79 / 51.19 (OASIS Table 1);
  StreamingBench Real-Time (2,500 questions): 72.8 (StreamScout Table 2), 72.83 (OASIS Table 2).
Our tables score OVO-Bench on all 3,035 questions (mean of the three category means) and StreamingBench as accuracy
over questions, so the numbers are not comparable as they stand. This prints every plausible way of averaging, under
the stored scorer and under the strict reading (rescore_verbose_replies.py), next to the paper's number. Changes nothing.

  python main_experiments/tools/paper_protocol_check.py --ovo 684448 --streamingbench 684449
"""
import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import OVO_GROUPS, profile  # noqa: E402
from main_experiments.tools.rescore_verbose_replies import stored, strict  # noqa: E402
from main_experiments.tools.summarize_progressive_arbitration import records  # noqa: E402

RUNS = ROOT / 'reports/progressive_arbitration'
PAPER_OVO = {'Overall, Real-Time + Backward (StreamScout)': 60.08, 'Real-Time (OASIS)': 66.79, 'Backward (OASIS)': 51.19}
PAPER_SB = 72.8


def find(benchmark, run):
    path = Path(run)
    if path.is_dir():
        return path
    hits = sorted((RUNS / benchmark).glob(f'*_{run}'))
    if not hits:
        raise SystemExit(f'No {benchmark} run ending in _{run} under {RUNS / benchmark}')
    return hits[0]


def pct(values):
    return 100 * statistics.mean(values) if values else float('nan')


def frames(rows):
    out = []
    for r in rows:
        p, _meta, t = profile(r)
        n = (t or {}).get('final_frame_count')
        n = n if n is not None else r.get('num_frames', p.get('num_frames'))
        if n is not None:
            out.append(n)
    return f'{statistics.mean(out):.1f}' if out else 'not recorded'


def ovo(rows):
    groups = dict(OVO_GROUPS)
    rt, bw = set(groups['Real-Time']), set(groups['Backward'])
    for name, judge in (('stored scorer', lambda r: stored(r, 'ovo')), ('strict reading', lambda r: strict(r, 'ovo')[0])):
        by_task = {}
        for r in rows:
            by_task.setdefault(r.get('task'), []).append(bool(judge(r)))
        task = {t: pct(v) for t, v in by_task.items() if t}
        group = {g: statistics.mean(task[t] for t in members if t in task) for g, members in OVO_GROUPS
                 if any(t in task for t in members)}
        sub = [c for t, v in by_task.items() if t in rt | bw for c in v]
        lines = [
            ('All 3,035 questions, mean of 3 category means (our tables)',
             statistics.mean(group.values()) if len(group) == 3 else float('nan'), None),
            (f'Real-Time + Backward ({len(sub)} q): accuracy over questions', pct(sub),
             PAPER_OVO['Overall, Real-Time + Backward (StreamScout)']),
            ('Real-Time + Backward: mean of the 9 task accuracies',
             statistics.mean(task[t] for t in rt | bw if t in task), PAPER_OVO['Overall, Real-Time + Backward (StreamScout)']),
            ('Real-Time + Backward: mean of the 2 category means',
             statistics.mean([group['Real-Time'], group['Backward']]), PAPER_OVO['Overall, Real-Time + Backward (StreamScout)']),
            ('Real-Time: mean of its 6 task accuracies', group['Real-Time'], PAPER_OVO['Real-Time (OASIS)']),
            ('Real-Time: accuracy over questions', pct([c for t, v in by_task.items() if t in rt for c in v]),
             PAPER_OVO['Real-Time (OASIS)']),
            ('Backward: mean of its 3 task accuracies', group['Backward'], PAPER_OVO['Backward (OASIS)']),
            ('Backward: accuracy over questions', pct([c for t, v in by_task.items() if t in bw for c in v]),
             PAPER_OVO['Backward (OASIS)']),
        ]
        table(f'OVO-Bench, {name}', lines)
        print('Per task: ' + ', '.join(f'{t} {task[t]:.1f}' for t in sorted(task)))


def streamingbench(rows):
    for name, judge in (('stored scorer', lambda r: stored(r, 'streamingbench')),
                        ('strict reading', lambda r: strict(r, 'streamingbench')[0])):
        by_task = {}
        for r in rows:
            by_task.setdefault(r.get('task_type') or 'unknown', []).append(bool(judge(r)))
        task = {t: pct(v) for t, v in by_task.items()}
        lines = [(f'All {sum(map(len, by_task.values()))} questions: accuracy over questions (our tables)',
                  pct([c for v in by_task.values() for c in v]), PAPER_SB),
                 (f'Mean of the {len(task)} task accuracies', statistics.mean(task.values()), PAPER_SB)]
        table(f'StreamingBench Real-Time, {name}', lines)
        print('Per task: ' + ', '.join(f'{t} {task[t]:.1f}' for t in sorted(task)))


def table(title, lines):
    print(f'\n### {title}\n\n| Averaging | Ours | Paper | Ours − paper |\n|---|---:|---:|---:|')
    for label, ours, paper in lines:
        gap = f'{ours - paper:+.2f}' if paper is not None else ''
        print(f"| {label} | {ours:.2f} | {'' if paper is None else f'{paper:.2f}'} | {gap} |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ovo', help='OVO-Bench run: result dir or job id')
    p.add_argument('--streamingbench', help='StreamingBench run: result dir or job id')
    args = p.parse_args()
    for benchmark, run, score in (('ovo', args.ovo, ovo), ('streamingbench', args.streamingbench, streamingbench)):
        if not run:
            continue
        path = find(benchmark, run)
        rows = records(path, dedupe=True)
        errors = sum(bool(r.get('error')) for r in rows)
        print(f'\n## {benchmark}: {path.name}, {len(rows)} answers ({errors} errors), frames per answer {frames(rows)}')
        score(rows)


if __name__ == '__main__':
    main()
