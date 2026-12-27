#!/usr/bin/env python3
"""Paired test of our saved OVO-Bench runs against the official OASIS run, on the present + past questions it answers.

  python main_experiments/tools/official_oasis_test.py --oasis reports/oasis_official/ovo --run PRISM=<dir> --run Recent-6=<dir>

OASIS is scored by its own scorer (the stored `correct`), our runs by the strict reading of rescore_verbose_replies.py.
Questions are matched by task and id, and only if the question text and the right option agree; the rest is counted and
left out. Accuracy is over questions, as in the papers. A question OASIS crashed on counts as wrong for OASIS. CPU only.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import pairs, paired_test  # noqa: E402
from main_experiments.tools.rescore_verbose_replies import strict  # noqa: E402
from main_experiments.tools.summarize_progressive_arbitration import records  # noqa: E402

GROUPS = {'present': {'OCR', 'OJR', 'ACR', 'STU', 'ATR', 'FPD'}, 'past': {'EPM', 'HLD', 'ASI'}}


def norm(text):
    return ' '.join(str(text or '').lower().split())


def official(directory):
    """{(task, id): (question, right option, correct)} of every question the official run reached."""
    out = {}
    for path in sorted(glob.glob(f'{directory}/shard*/*_output.json')):
        for item in json.loads(Path(path).read_text())['results']:
            for bp in item['breakpoint']:
                if 'correct' in bp or 'error' in bp:
                    out[bp['task'], str(bp['id'])] = (norm(bp['question']), str(bp['gt']).strip().upper()[:1], bool(bp.get('correct')))
    return out


def matched(theirs, rows):
    """(OASIS, ours, questions that do not agree) on the shared questions, as {key: (task, correct)}."""
    a, b, differ = {}, {}, 0
    for r in rows:
        key = (r.get('task'), str(r.get('id')))
        if key not in theirs or 'ground_truth' not in r:
            continue
        question, gt, ok = theirs[key]
        if (r.get('question') and norm(r['question']) != question) or str(r['ground_truth']).strip().upper()[:1] != gt:
            differ += 1
            continue
        a[key], b[key] = (key[0], ok), (key[0], strict(r, 'ovo')[0])
    return a, b, differ


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--oasis', required=True)
    p.add_argument('--run', action='append', required=True, help='Label=result dir')
    args = p.parse_args()
    theirs = official(args.oasis)
    print(f'official OASIS: {len(theirs)} questions\n')
    print('| Method | Questions | n | Method | OASIS | Method minus OASIS | 95% CI | only method right / only OASIS right | p |')
    print('|---|---|' + '---:|' * 7)
    for label, directory in pairs(args.run):
        a, b, differ = matched(theirs, records(Path(directory), dedupe=True))
        for name, tasks in {'all': set().union(*GROUPS.values()), **GROUPS}.items():
            x = {k: v for k, v in a.items() if v[0] in tasks}
            y = {k: v for k, v in b.items() if v[0] in tasks}
            t = paired_test(x, y, 'questions')  # any name but 'ovo' = plain accuracy over questions
            if t:
                score = lambda d: 100 * sum(ok for _task, ok in d.values()) / len(d)
                print(f"| {label} | {name} | {t['n']} | {score(y):.2f} | {score(x):.2f} | {t['delta']:+.2f} | "
                      f"[{t['low']:+.2f}, {t['high']:+.2f}] | {t['gained']} / {t['lost']} | {t['p']:.3g} |")
        if differ:
            print(f'{label}: {differ} questions differ between the two files and are left out')


if __name__ == '__main__':
    main()
