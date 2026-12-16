#!/usr/bin/env python3
"""Do two StreamingBench runs (e.g. from two accounts) cover the same questions? No GPU.

  python main_experiments/tools/compare_question_sets.py --run <dir> --to /tmp/sb_questions.json   # in one account
  python main_experiments/tools/compare_question_sets.py --run <dir> --against /tmp/sb_questions.json   # in the other

The file holds the public benchmark fields only (video, time, task, question, right option), no model output.
"""
import argparse
import collections
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.summarize_progressive_arbitration import records

FIELDS = ('task_type', 'video', 'time_stamp', 'question', 'answer_gt')


def normal(row):
    """A question tuple (FIELDS order) without the cosmetic differences between releases of the question file:
    "... Perception" = "... Recognition", 0:05:39 = 00:05:39, and spacing, case or punctuation in the question."""
    task, video, time, question, answer = row
    try:
        seconds = 0
        for part in str(time).split(':'):
            seconds = 60 * seconds + int(part)
    except ValueError:
        seconds = str(time)
    words = ' '.join(''.join(c if c.isalnum() else ' ' for c in str(question).lower()).split())
    return str(task).replace('Perception', 'Recognition'), video, seconds, words, str(answer).strip().upper()[:1]


def real_differences(a, b):
    """Pair the questions after normalising them; what is left are real edits."""
    import difflib
    left, right = [collections.defaultdict(list) for _ in range(2)]
    for rows, side in ((a, left), (b, right)):
        for row in rows:
            side[normal(row)[1:3]].append((normal(row), row))
    counts, shown, unpaired = collections.Counter(), [], 0
    for place, items in left.items():
        others = list(right.get(place, []))
        for n, row in items:
            if not others:
                unpaired += 1
                continue
            best = max(others, key=lambda o: difflib.SequenceMatcher(None, n[3], o[0][3]).ratio())
            if difflib.SequenceMatcher(None, n[3], best[0][3]).ratio() < 0.6:
                unpaired += 1
                continue
            others.remove(best)
            changed = [f for f, i in (('category', 0), ('wording', 3), ('right option', 4)) if n[i] != best[0][i]]
            counts[' + '.join(changed) or 'same question'] += 1
            if 'right option' in changed:
                shown.append(f'  {json.dumps(row, ensure_ascii=False)[:220]}\n    there: {json.dumps(best[1], ensure_ascii=False)[:220]}')
    lines = ['\nAfter ignoring category renaming, time format and punctuation:']
    lines += [f'  {k}: {v}' for k, v in counts.most_common()] + [f'  no counterpart: {unpaired}']
    return '\n'.join(lines + ['Questions whose right option differs (first 8):'] + shown[:8])


def compare(a, b):
    """Printable report on two lists of question tuples (FIELDS order)."""
    lines = [f'{len(a)} and {len(b)} questions; {len(a) - len(set(a))} and {len(b) - len(set(b))} exact repeats']
    ca, cb = collections.Counter(a), collections.Counter(b)
    same, only_a, only_b = ca & cb, ca - cb, cb - ca
    lines.append(f'identical in both: {sum(same.values())}')
    for task in sorted({t[0] for t in a + b}, key=str):
        count = [sum(n for t, n in c.items() if t[0] == task) for c in (ca, cb, same)]
        lines.append(f'  {task}: {count[0]} here, {count[1]} there, {count[2]} identical')
    for skip in range(len(FIELDS)):  # which single field explains the rest?
        drop = lambda c: collections.Counter(tuple(v for i, v in enumerate(t) if i != skip) for t in c.elements())
        lines.append(f'of the rest, {sum((drop(only_a) & drop(only_b)).values())} match if "{FIELDS[skip]}" is ignored')
    for name, extra in (('here', only_a), ('there', only_b)):
        lines.append(f'only {name}: {sum(extra.values())}')
        lines += [f'  {json.dumps(t)[:260]}' for t in sorted(extra, key=lambda t: (str(t[3]), str(t)))[:5]]
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True)
    p.add_argument('--to')
    p.add_argument('--against')
    p.add_argument('--raw', action='store_true', help='also compare the fields exactly as stored')
    a = p.parse_args()
    mine = [tuple(r.get(f) for f in FIELDS) for r in records(Path(a.run), dedupe=True)]
    if a.to:
        Path(a.to).write_text(json.dumps(mine))
        Path(a.to).chmod(0o644)
        print(f'wrote {len(mine)} questions to {a.to}')
    if a.against:
        theirs = [tuple(t) for t in json.loads(Path(a.against).read_text())]
        print(compare(mine, theirs) if a.raw else f'{len(mine)} and {len(theirs)} questions')
        print(real_differences(mine, theirs))


if __name__ == '__main__':
    main()
