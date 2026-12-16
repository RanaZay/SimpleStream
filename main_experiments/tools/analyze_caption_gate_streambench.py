#!/usr/bin/env python3
"""StreamBench: what the caption gate did with each question, and what it cost (CPU, finished or partial runs).

  python main_experiments/tools/analyze_caption_gate_streambench.py \
      --answers reports/streambench_judging/answers/partial_now_prism_voi_643598.json \
      --judged reports/streambench_judging/partial_now_prism_voi_643598 \
      --ref-judged "PRISM_pasted=reports/streambench_judging/full_prism_voi_563827"

Splits the shared questions into three groups and prints the accuracy of both runs on each:
  not tried   the recent frames alone looked certain (SE <= lambda), so captions were never read;
  rejected    captions were read but did not lower SE by more than lambda;
  kept        captions were added to the prompt.
A loss in "not tried" means the recent-frames answer is confidently wrong; a loss in "rejected" means the SE-drop
test turns away captions that would have given the right answer.
"""
import argparse
import collections
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import per_question_judged
from main_experiments.tools.summarize_progressive_arbitration import profile

STATES = ('not tried', 'rejected', 'kept')


def gates(answers):
    """{question id: caption-gate record} from a StreamBench answers/results file."""
    out = {}
    for row in json.loads(Path(answers).read_text())['results']:
        for method in row.get('methods', []):
            gate = profile(method)[1].get('caption_gate')
            if gate:
                out[f"{row['video_index']}:{row['breakpoint_index']}"] = gate
    return out


def state(gate):
    return 'kept' if gate.get('used') else 'not tried' if gate.get('se_with') is None else 'rejected'


def mean(values):
    values = [v for v in values if v is not None]
    return f'{sum(values) / len(values):.3f}' if values else '-'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--answers', required=True)
    p.add_argument('--judged', required=True)
    p.add_argument('--ref-judged', required=True, help='Label=judging dir of the run to compare with')
    a = p.parse_args()
    label, ref_dir = a.ref_judged.split('=', 1)
    gate, run, ref = gates(a.answers), per_question_judged(Path(a.judged)), per_question_judged(Path(ref_dir))
    keys = sorted(set(gate) & set(run) & set(ref))
    print(f'{len(keys)} shared questions ({len(run)} judged, {len(gate)} with a gate record); reference {label}\n')
    if not keys:
        raise SystemExit('No shared questions: check that --answers and --judged are the same run')
    print(f'{"subtask":<9}{"gate":<11}{"n":>5}{"gate %":>9}{"ref %":>8}{"fixed":>7}{"broken":>8}{"net":>6}{"SE before":>11}{"SE after":>10}')
    groups = collections.defaultdict(list)
    for k in keys:
        groups[(run[k][0], state(gate[k]))].append(k)
        groups[('ALL', state(gate[k]))].append(k)
    for task in ['ALL'] + sorted({t for t, _s in groups if t != 'ALL'}):
        for s in STATES:
            ks = groups.get((task, s))
            if not ks:
                continue
            fixed = sum(run[k][1] and not ref[k][1] for k in ks)
            broken = sum(ref[k][1] and not run[k][1] for k in ks)
            print(f'{task:<9}{s:<11}{len(ks):>5}{100 * sum(run[k][1] for k in ks) / len(ks):>9.2f}'
                  f'{100 * sum(ref[k][1] for k in ks) / len(ks):>8.2f}{fixed:>7}{broken:>8}{fixed - broken:>+6}'
                  f'{mean([gate[k].get("se_without") for k in ks]):>11}{mean([gate[k].get("se_with") for k in ks]):>10}')


if __name__ == '__main__':
    main()
