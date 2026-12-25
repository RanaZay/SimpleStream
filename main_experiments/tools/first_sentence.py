#!/usr/bin/env python3
"""Does a StreamBench lead survive when every method's answer is cut to its first sentence? (the judge may favour length)

  cut    --run <result dir> --out answers.json                       write the run's answers, cut, for the same judge
  report --full Label=<judged dir> ... --cut Label=<judged dir> ...  scores before and after, and paired leads

The first run given is the one the others are compared with. Used by first_sentence_check.sh. CPU only.
"""
import argparse
import json
import math
import re
import statistics
from pathlib import Path

ABBREVIATION = re.compile(r'(?:\b(?:mr|mrs|ms|dr|prof|st|vs|etc|no|approx|e\.g|i\.e|a\.m|p\.m|u\.s)|\b[A-Z]|(?:^|\s)\d+)\.$', re.I)


def first_sentence(text):
    """Up to the first '.', '!' or '?' that ends a sentence, or a line break (not after ':', which opens a list).
    List numbers ('1.'), initials and common abbreviations do not end a sentence."""
    text = text.strip()
    for m in re.finditer(r'[.!?]+["\')\]*]*(?=\s|$)|\n+', text):
        head = text[:m.start()].rstrip()
        if m.group().startswith('\n'):
            if head and not head.endswith(':') and not re.search(r'(?:^|\s)\d+\.$', head):
                return head
            continue
        if m.group()[0] == '.' and m.end() < len(text) and ABBREVIATION.search(text[:m.start() + 1]):
            continue
        return text[:m.end()]
    return text


def cut_run(run, out):
    payload = json.loads((Path(run) / 'streambench_v0_3_smoke_results.json').read_text())
    before, after = [], []
    for row in payload['results']:
        for result in row.get('methods', []):
            text = result.get('prediction')
            if not result.get('error') and isinstance(text, str) and text.strip():
                result['prediction'] = first_sentence(text)
                before.append(len(text.split()))
                after.append(len(result['prediction'].split()))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(payload, ensure_ascii=False))
    print(f"{run} (model {(payload.get('config') or {}).get('qa_model')}): {len(after)} answers, words per answer "
          f'{statistics.mean(before):.1f} -> {statistics.mean(after):.1f}', flush=True)


def load(directory):
    text = (Path(directory) / 'judge' / 'judged.json').read_text()
    rows = {str(r['id']): r for r in (json.loads(l) for l in text.splitlines() if l.strip())}
    return rows, json.loads((Path(directory) / 'summary.json').read_text())


def mcnemar(fixed, broken):
    n = fixed + broken
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2 ** n)


def report(full, cut):
    names = [x.split('=', 1)[0] for x in full]
    if names != [x.split('=', 1)[0] for x in cut]:
        raise SystemExit('--full and --cut need the same labels in the same order')
    F, C = ({n: load(x.split('=', 1)[1]) for n, x in zip(names, xs)} for xs in (full, cut))
    words = lambda rows: statistics.mean(len(r['predict'].split()) for r in rows.values())
    print('\n# StreamBench judge score: whole answers and first sentence only\n')
    print('| Method | Whole answer | Words | First sentence | Words | Change |\n|---|---:|---:|---:|---:|---:|')
    for n in names:
        (fr, fs), (cr, cs) = F[n], C[n]
        a, b = fs['accuracy_percent'], cs['accuracy_percent']
        print(f'| {n} | {a:.2f} | {words(fr):.1f} | {b:.2f} | {words(cr):.1f} | {b - a:+.2f} |')
    base = names[0]
    print(f'\n# {base} against each method, on the questions both answered\n')
    print(f'| {base} minus | Whole answer | p | First sentence | p |\n|---|---:|---:|---:|---:|')
    for n in names[1:]:
        cells = []
        for M in (F, C):
            A, B = M[base][0], M[n][0]
            ids = A.keys() & B.keys()
            ok = lambda R, i: R[i]['llama_pred'] == 'yes'
            fixed = sum(ok(A, i) and not ok(B, i) for i in ids)
            broken = sum(ok(B, i) and not ok(A, i) for i in ids)
            cells += [f'{100 * (fixed - broken) / len(ids):+.2f}', f'{mcnemar(fixed, broken):.3g}']
        print(f'| {n} | ' + ' | '.join(cells) + ' |')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('cut')
    c.add_argument('--run', required=True)
    c.add_argument('--out', required=True)
    r = sub.add_parser('report')
    r.add_argument('--full', nargs='+', required=True)
    r.add_argument('--cut', nargs='+', required=True)
    args = p.parse_args()
    cut_run(args.run, args.out) if args.command == 'cut' else report(args.full, args.cut)


if __name__ == '__main__':
    main()
