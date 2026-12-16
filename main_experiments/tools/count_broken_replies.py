#!/usr/bin/env python3
"""Find replies produced from invalid (NaN) logits: one character repeated, e.g. '!!!!!!' (token id 0).

  python main_experiments/tools/count_broken_replies.py --benchmark ovo \
      --run "Recent-6=<dir>" --run "StreamScout=<dir>" --run "PRISM=<dir>"

For every run: how many replies are broken, by number of frames in the context, and the accuracy as stored. The first
run is the reference: "fallback" scores a run with each broken reply replaced by the reference reply, an estimate of
what the run would score if the numerical failure had not been accepted as an answer (shared questions only).
"""
import argparse
import collections
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import pairs, per_question, scores_from_items
from main_experiments.tools.summarize_progressive_arbitration import profile, records

REPEATED = re.compile(r'(\S)\1{15,}')


def broken(text):
    """A reply that is one character repeated (the decoder emitted token 0 forever)."""
    return bool(REPEATED.fullmatch((text or '').strip()))


def frames(row):
    timing = profile(row)[2] or {}
    return timing.get('final_frame_count') or row.get('num_frames') or 0


def show_lengths(rows, directory):
    """Broken / answers per exact image-patch count (context length) and per GPU worker."""
    lengths = collections.defaultdict(list)
    for r in rows:
        lengths[(profile(r)[2] or {}).get('num_vision_tokens') or r.get('num_vision_tokens') or 0].append(broken(r.get('response')))
    common = sorted(sorted(lengths, key=lambda n: -len(lengths[n]))[:40])
    print('  by image patches (40 most common): ' + ', '.join(f'{n}: {sum(lengths[n])}/{len(lengths[n])}' for n in common))
    workers = []
    for file in sorted(directory.glob('rank_*/results_incremental.jsonl')):
        lines = [line for line in file.read_text().splitlines() if line.strip()]
        workers.append(f'{file.parent.name} {sum(bool(REPEATED.search(line)) for line in lines)}/{len(lines)}')
    print('  by GPU worker: ' + ', '.join(workers))


def headline(values, benchmark):
    scores = scores_from_items(values, benchmark)
    for key in ('Overall', 'Total', 'Real-Time + Backward'):
        if scores.get(key) is not None:
            return f'{scores[key]:.2f} ({key})'
    return 'n/a'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench'])
    p.add_argument('--run', action='append', required=True)
    p.add_argument('--lengths', action='store_true', help='also split by context length and by GPU worker')
    a = p.parse_args()
    reference = None
    for label, directory in pairs(a.run):
        if not directory.exists():
            print(f'{label}: no such run {directory}')
            continue
        rows = records(directory, dedupe=True)
        by_frames = collections.defaultdict(list)
        for r in rows:
            by_frames[frames(r)].append(broken(r.get('response')))
        total = sum(sum(v) for v in by_frames.values())
        print(f'\n{label}: {len(rows)} answers, {total} broken ({100 * total / max(1, len(rows)):.1f}%)')
        print('  broken / answers by frames: ' + ', '.join(
            f'{n}f {sum(v)}/{len(v)}' for n, v in sorted(by_frames.items())))
        if a.lengths and total:
            show_lengths(rows, directory)
        items = per_question(rows, a.benchmark)
        bad = set(per_question([r for r in rows if broken(r.get('response'))], a.benchmark))  # same keys as `items`
        if reference is None:
            reference = items
            continue
        shared = [k for k in items if k in reference]
        print(f'  on {len(shared)} shared questions: reference {headline([reference[k] for k in shared], a.benchmark)}, '
              f'as stored {headline([items[k] for k in shared], a.benchmark)}, '
              f'fallback {headline([reference[k] if k in bad else items[k] for k in shared], a.benchmark)}')


if __name__ == '__main__':
    main()
