#!/usr/bin/env python3
"""Is one StreamBench method's judged lead real recall or the judge rewarding longer answers? (CPU, judged dirs only)

For two judged runs A and B on the same questions:
  1. per task: judge accuracy, mean answer length (words), and a judge-free check, the share of reference-answer
     content words found in the answer (recall) and the share of answer words found in the reference (precision)
  2. judge accuracy by answer-length bucket, per method: if B wins only in long answers, length bias is likely
  3. questions B fixes and breaks vs A, with their lengths and recall
  4. examples where the judge says yes for B and no for A

Usage: python main_experiments/tools/judge_audit.py --a PRISM=reports/streambench_judging/prism_voi_349370 \
           --b StreamScout=reports/streambench_judging/prism_voi_396404 [--examples 12]
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import table

PRED_KEYS = ('predict', 'pred', 'prediction', 'model_answer', 'response', 'output', 'answer_pred')
GOLD_KEYS = ('answer', 'gt', 'gt_answer', 'ground_truth', 'reference', 'label')
STOP = set('a an the of to in on at and or is are was were be been it its this that these those with for by from as '
           'he she they his her their there what which who whom when where why how do does did i you we'.split())
BUCKETS = ((0, 5), (5, 10), (10, 20), (20, 40), (40, 10 ** 6))


def words(text):
    return re.findall(r"[a-z0-9']+", str(text or '').lower())


def content(text):
    return [w for w in words(text) if w not in STOP]


def pick(row, keys):
    for k in keys:
        if row.get(k) not in (None, ''):
            return k
    return None


def load(directory):
    text = (Path(directory) / 'judge' / 'judged.json').read_text().strip()
    rows = json.loads(text) if text.startswith('[') else [json.loads(l) for l in text.splitlines() if l.strip()]
    pk, gk = pick(rows[0], PRED_KEYS), pick(rows[0], GOLD_KEYS)
    if pk is None or gk is None:
        sys.exit(f'{directory}: cannot find answer/reference fields in {sorted(rows[0])}')
    out = {}
    for r in rows:
        pred, gold = str(r.get(pk) or ''), str(r.get(gk) or '')
        g, p = set(content(gold)), content(pred)
        out[str(r['id'])] = dict(task=r.get('class'), ok=r.get('llama_pred') == 'yes', pred=pred, gold=gold,
                                 question=r.get('question') or r.get('Q') or '', n=len(words(pred)),
                                 recall=len(g & set(p)) / len(g) if g else None,
                                 precision=sum(w in g for w in p) / len(p) if p else 0.0)
    return out, (pk, gk)


def pct(xs):
    return f'{100 * statistics.mean(xs):.1f}' if xs else '—'


def avg(xs, d=1):
    xs = [x for x in xs if x is not None]
    return f'{statistics.mean(xs):.{d}f}' if xs else '—'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--a', required=True, help='Label=judging dir (reference method)')
    p.add_argument('--b', required=True, help='Label=judging dir (method whose lead is audited)')
    p.add_argument('--examples', type=int, default=12)
    args = p.parse_args()
    (la, da), (lb, db) = (x.split('=', 1) for x in (args.a, args.b))
    A, fa = load(da)
    B, fb = load(db)
    ids = sorted(set(A) & set(B))
    print(f'# Judge audit: {lb} vs {la} on {len(ids)} shared questions (fields {la}: {fa}, {lb}: {fb})\n')

    rows = []
    for task in sorted({A[i]['task'] for i in ids}) + [None]:
        sel = [i for i in ids if task is None or A[i]['task'] == task]
        rows.append([task or 'All', str(len(sel))] + [f(M, sel) for M in (A, B) for f in (
            lambda M, s: pct([M[i]['ok'] for i in s]), lambda M, s: avg([M[i]['n'] for i in s]),
            lambda M, s: pct([M[i]['recall'] for i in s if M[i]['recall'] is not None]),
            lambda M, s: pct([M[i]['precision'] for i in s]))])
    head = ['Task', 'Questions'] + [f'{l} {m}' for l in (la, lb) for m in
                                    ('judge acc %', 'words', 'ref-word recall %', 'answer-word precision %')]
    print('## 1. Per task: judge accuracy, answer length, judge-free word overlap with the reference\n')
    print(table(head, rows))

    print('\n## 2. Judge accuracy by answer length (each method bucketed by its own answer length)\n')
    rows = []
    for lo, hi in BUCKETS:
        label = f'{lo}–{hi - 1} words' if hi < 10 ** 6 else f'≥ {lo} words'
        rows.append([label] + [x for M in (A, B) for x in
                               (str(sum(lo <= M[i]['n'] < hi for i in ids)),
                                pct([M[i]['ok'] for i in ids if lo <= M[i]['n'] < hi]))])
    print(table(['Length', f'{la} questions', f'{la} acc %', f'{lb} questions', f'{lb} acc %'], rows))

    fixed = [i for i in ids if B[i]['ok'] and not A[i]['ok']]
    broken = [i for i in ids if A[i]['ok'] and not B[i]['ok']]
    print(f'\n## 3. {lb} fixes {len(fixed)} and breaks {len(broken)} questions vs {la}\n')
    rows = [[name, str(len(s)), avg([A[i]['n'] for i in s]), avg([B[i]['n'] for i in s]),
             pct([A[i]['recall'] for i in s if A[i]['recall'] is not None]),
             pct([B[i]['recall'] for i in s if B[i]['recall'] is not None])] for name, s in (('fixed', fixed),
                                                                                             ('broken', broken))]
    print(table(['', 'Questions', f'{la} words', f'{lb} words', f'{la} ref-word recall %', f'{lb} ref-word recall %'],
                rows))
    strict = [i for i in fixed if (B[i]['recall'] or 0) >= 0.5 > (A[i]['recall'] or 0)]
    print(f'\nOf the fixed questions, {len(strict)} ({100 * len(strict) / max(len(fixed), 1):.0f}%) also pass a '
          f'judge-free check: {lb} contains at least half of the reference content words and {la} does not.')

    print(f'\n## 4. Examples: judge yes for {lb}, no for {la}\n')
    for i in fixed[:args.examples]:
        print(f'- [{A[i]["task"]}] Q: {A[i]["question"][:160]}\n  Reference: {A[i]["gold"][:160]}\n'
              f'  {la}: {A[i]["pred"][:200]}\n  {lb}: {B[i]["pred"][:200]}\n')


if __name__ == '__main__':
    main()
