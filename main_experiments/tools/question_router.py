#!/usr/bin/env python3
"""Would routing by question type help? Offline test on saved answers, no GPU.

A text-only classifier calls each question "past" (needs earlier video) or "now", and a policy picks which finished
run's answer to use: e.g. 6 recent frames for now-questions, 16 for past ones. It never sees the options, the task label
or the answer. The word rules were written before any score was computed with them and are the same on both benchmarks:
do not tune them on these results.

  python main_experiments/tools/question_router.py --benchmark ovo --recent6 <dir> --more "Recent-16=<dir>" \
      --more "Recent-32=<dir>" [--prism <dir or exported .json>] [--examples 5]
  python main_experiments/tools/question_router.py --benchmark ovo --export <run dir> --to /tmp/prism_ovo.json

--export writes question key, task and correctness only, so a run can be read from another account.
Main tests: "now: Recent-6, past: Recent-16" against Recent-6, and "now: PRISM, past: Recent-16" against PRISM.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import OVO_GROUPS, headline, paired_test, pairs, per_question, table
from main_experiments.tools.compare_question_sets import FIELDS, normal
from main_experiments.tools.summarize_progressive_arbitration import records

# Checked in this order: words that point to earlier video, then words that point to the present, then past tense.
EARLIER = re.compile(r"\b(before|earlier|previous(ly)?|prior to|so far|until now|up to now|how many times|initially|"
                     r"originally|at the (beginning|start)|in the beginning|first|last time|ago|already|sequence|in what order|"
                     r"chronological|summari[sz]e|summary|throughout|since|history|past)\b", re.I)
PRESENT = re.compile(r"\b(right now|now|currently|current|at (this|the) moment|at present|presently)\b", re.I)
PAST_TENSE = re.compile(r"\b(was|were|did|had|has been|have been)\b", re.I)


def classify(question):
    text = ' '.join(str(question or '').split())
    if EARLIER.search(text):
        return 'past'
    if PRESENT.search(text):
        return 'now'
    return 'past' if PAST_TENSE.search(text) else 'now'


def question_text(row):
    """The question as the model reads it, without options or fixed answer instructions."""
    task = row.get('task')
    if task == 'REC':
        return f"How many times did they {row.get('activity')}?"
    if task == 'SSR':
        return f"Is this person performing the tutorial step: {row.get('step')}"
    return row.get('question') or ''


def answers_by_question(rows, benchmark):
    """{key: (task, correct, row)} with keys that mean the same question in every account.

    StreamingBench's _index is a position in the question file, and two accounts can hold that file in a different order,
    so questions are matched by their content (hashed). Questions that cannot be told apart that way are left out.
    """
    out, repeated = {}, set()
    for r in rows:
        (key, (task, correct)), = per_question([r], benchmark).items()
        if benchmark != 'ovo':
            parts = normal(tuple(r.get(f) for f in FIELDS))[1:]  # the category names differ between file releases
            key = hashlib.sha1(json.dumps(parts).encode()).hexdigest()[:20]
        if key in out:
            repeated.add(key)
        out[key] = (task, correct, r)
    return {k: v for k, v in out.items() if k not in repeated}


def load(path, benchmark):
    """{key: (task, correct)} from a run directory or an exported file."""
    path = Path(path)
    if path.is_file():
        return {k: (t, bool(c)) for k, (t, c) in json.loads(path.read_text()).items()}
    return {k: v[:2] for k, v in answers_by_question(records(path, dedupe=True), benchmark).items()}


def route(kinds, now, past):
    return {k: (past if kind == 'past' else now)[k] for k, kind in kinds.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench'])
    p.add_argument('--recent6')
    p.add_argument('--more', action='append', default=[], help='Label=run with more recent frames; the first is the main one')
    p.add_argument('--prism')
    p.add_argument('--examples', type=int, default=0)
    p.add_argument('--export')
    p.add_argument('--to')
    a = p.parse_args()
    if a.export:
        data = load(a.export, a.benchmark)
        Path(a.to).write_text(json.dumps(data))
        Path(a.to).chmod(0o644)
        print(f'wrote {len(data)} questions to {a.to}')
        return
    found = answers_by_question(records(Path(a.recent6), dedupe=True), a.benchmark)
    runs = {'Recent-6': {k: v[:2] for k, v in found.items()}}
    keyed = {k: v[2] for k, v in found.items()}
    runs.update({label: load(path, a.benchmark) for label, path in pairs(a.more)})
    if a.prism:
        runs['PRISM'] = load(a.prism, a.benchmark)
    keys = sorted(set.intersection(*(set(r) for r in runs.values())))
    runs = {label: {k: r[k] for k in keys} for label, r in runs.items()}
    base = runs['Recent-6']
    for label, r in runs.items():
        wrong = sum(str(r[k][0]).replace('Perception', 'Recognition') != str(base[k][0]).replace('Perception', 'Recognition')
                    for k in keys)
        if wrong > 0.05 * len(keys) or not keys:  # a few questions moved to another category between releases
            raise SystemExit(f'{label}: {wrong} of {len(keys)} questions have another task than in Recent-6; not the same questions')
    text = {k: question_text(keyed[k]) for k in keys}
    kinds = {k: classify(text[k]) for k in keys}
    print(f'## {a.benchmark}: {len(keys)} shared questions, {sum(v == "past" for v in kinds.values())} classified as past; '
          f'{sum(not t for t in text.values())} without question text\n')

    by_task = collections.defaultdict(list)
    for k in keys:
        by_task[base[k][0]].append(k)
    order = [t for _g, ts in OVO_GROUPS for t in ts if t in by_task] if a.benchmark == 'ovo' else sorted(by_task)
    print(table(['Task', 'Questions', 'Classified as past', *runs], [
        [t, str(len(by_task[t])), f"{100 * sum(kinds[k] == 'past' for k in by_task[t]) / len(by_task[t]):.0f}%",
         *(f'{100 * sum(r[k][1] for k in by_task[t]) / len(by_task[t]):.1f}' for r in runs.values())] for t in order]))
    group = {t: g for g, ts in OVO_GROUPS for t in ts}
    if a.benchmark == 'ovo':
        judged = [k for k in keys if group[base[k][0]] != 'Forward']
        right = sum((kinds[k] == 'past') == (group[base[k][0]] == 'Backward') for k in judged)
        print(f'\nClassifier agrees with Real-Time/Backward labels on {100 * right / len(judged):.1f}% of {len(judged)} questions.')

    print('\nAccuracy by predicted type (plain average over questions):\n')
    print(table(['Predicted', 'Questions', *runs], [
        [kind, str(len(ks)), *(f'{100 * sum(r[k][1] for k in ks) / len(ks):.1f}' for r in runs.values())]
        for kind in ('now', 'past') if (ks := [k for k in keys if kinds[k] == kind])]))

    policies = {f'{label} for all': r for label, r in runs.items()}
    more = [label for label, _path in pairs(a.more)]
    for label in more:
        policies[f'now: Recent-6, past: {label}'] = route(kinds, base, runs[label])
        if a.prism:
            policies[f'now: PRISM, past: {label}'] = route(kinds, runs['PRISM'], runs[label])
    if a.prism:
        policies['now: Recent-6, past: PRISM'] = route(kinds, base, runs['PRISM'])
    if more:
        policies[f'reversed: now {more[0]}, past Recent-6'] = route(kinds, runs[more[0]], base)
    if a.benchmark == 'ovo' and more:  # Ceiling only: reads the benchmark's labels, which a real system does not have.
        for name, groups in (('Backward', ('Backward',)), ('Backward + Forward', ('Backward', 'Forward'))):
            labels = {k: 'past' if group[base[k][0]] in groups else 'now' for k in keys}
            for now in ('Recent-6', 'PRISM') if a.prism else ('Recent-6',):
                policies[f'CEILING, true labels ({name}): {now} / {more[0]}'] = route(labels, runs[now], runs[more[0]])

    def test(reference, answers):
        t = paired_test(reference, answers, a.benchmark)
        return [f"{t['delta']:+.2f} [{t['low']:+.2f}, {t['high']:+.2f}]", f"{t['gained']} / {t['lost']}", f"{t['p']:.3f}"]
    out = []
    for name, answers in policies.items():
        row = [name, f'{headline([answers[k] for k in keys], a.benchmark):.2f}', *test(base, answers)]
        out.append(row + (test(runs['PRISM'], answers) if a.prism else []))
    header = ['Policy', 'Score', 'Δ vs Recent-6 [95% CI]', 'Fixed / broken', 'p']
    print('\n' + table(header + (['Δ vs PRISM [95% CI]', 'Fixed / broken', 'p'] if a.prism else []), out))
    for kind in ('now', 'past') if a.examples else ():
        print(f'\nExamples classified as {kind}:')
        chosen = [k for k in keys if kinds[k] == kind]
        for k in chosen[::max(1, len(chosen) // a.examples)][:a.examples]:
            print(f'  [{base[k][0]}] {text[k][:140]}')


if __name__ == '__main__':
    main()
