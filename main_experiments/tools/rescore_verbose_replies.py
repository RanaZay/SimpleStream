#!/usr/bin/env python3
"""Rescore saved runs whose replies are sentences instead of a bare answer (Qwen3.5 often explains its choice).

The stored scorers assume a bare reply. extract_mcq_answer upper-cases the reply and takes the FIRST standalone A-D,
so "Based on the frames, a red car..." scores as "A" (the article). score_yes_no counts "NO" inside any word
("NOT", "KNOW") as a no; score_ovo_rec joins every digit of the reply into one number. MiniCPM replies are bare
letters, so its scores do not change; Qwen3.5 replies are sentences in 16-49% of questions.

The strict reading here: drop any thinking block; a bare answer is taken as is; otherwise the LAST explicit statement
("answer is B", "option B", "(B)", "B." on its own line, "yes"/"no" as words, "N times") wins; nothing explicit = no
answer (wrong). Every method is rescored with the same rule.

  python main_experiments/tools/rescore_verbose_replies.py --benchmark streamingbench --run Recent-6=<dir> --run PRISM=<dir>
"""
import argparse
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import OVO_GROUPS, headline, pairs, paired_test  # noqa: E402
from main_experiments.tools.summarize_progressive_arbitration import correctness, records  # noqa: E402

LETTER = r'\(?\*{0,2}([A-E])\*{0,2}\)?'
MCQ_PATTERNS = (
    re.compile(r'(?:answer|option|choice)\s*(?:is|would be|:)?\s*:?\s*' + LETTER + r'(?![A-Za-z])', re.I),
    re.compile(r'\(([A-E])\)'),
    re.compile(r'(?m)^\s*\**([A-E])[.):]\s'),
    re.compile(r'(?m)^\s*\**([A-E])\**\s*$'),
)
BARE = re.compile(r'^\s*\(?([A-E])\)?\s*[.):]?\s*$')


def clean(text):
    text = str(text or '')
    if '</think>' in text:
        text = text.split('</think>')[-1]
    return re.sub(r'<think>.*', '', text, flags=re.S).strip()


def mcq(text):
    text = clean(text)
    m = BARE.match(text) or re.match(r'^\s*\(?([A-E])[.)]\s', text)
    if m:
        return m.group(1)
    for pattern in MCQ_PATTERNS:  # Case-sensitive letter: "a" (the article) never counts.
        hits = [h for h in pattern.findall(text) if h.isupper()]
        if hits:
            return hits[-1]
    return None


def yes_no(text):
    words = re.findall(r'\b(yes|no)\b', clean(text), flags=re.I)
    return words[-1].lower() if words else None


def count(text):
    text = clean(text)
    if re.fullmatch(r'\s*(\d+)\s*\.?\s*', text):
        return int(text.strip().rstrip('.'))
    for pattern in (r'answer\s*(?:is|:)\s*(\d+)', r'(\d+)\s*times', r'total\s*(?:of|is|:)?\s*(\d+)'):
        hits = re.findall(pattern, text, flags=re.I)
        if hits:
            return int(hits[-1])
    words = dict(zero=0, one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10)
    hits = re.findall(r'\b(\d+|' + '|'.join(words) + r')\b', text, flags=re.I)
    return None if not hits else int(hits[-1]) if hits[-1].isdigit() else words[hits[-1].lower()]


def strict(row, benchmark):
    """(correct, kind) under the strict reading; kind: bare / explained / none."""
    if row.get('error'):
        return False, 'none'
    text = row.get('response')
    t = row.get('task')
    if benchmark == 'ovo' and t == 'REC':
        value, bare = count(text), bool(re.fullmatch(r'\s*\d+\s*\.?\s*', clean(text)))
        ok = value is not None and value == int(row.get('count', row.get('gt')))
    elif benchmark == 'ovo' and t in ('SSR', 'CRR'):
        value, bare = yes_no(text), clean(text).lower().rstrip('.') in ('yes', 'no')
        ok = value is not None and (value == 'yes') == bool(int(row.get('type', row.get('gt'))))
    else:
        value, bare = mcq(text), bool(BARE.match(clean(text)))
        gt = row.get('ground_truth') if benchmark == 'ovo' else row.get('answer_gt')
        ok = value is not None and value == str(gt).strip().upper()[:1]
    return ok, 'bare' if bare else 'explained' if value is not None else 'none'


def stored(row, benchmark):
    if benchmark == 'ovo':
        return bool(correctness(row, 'ovo'))
    return bool(row.get('correct')) and not row.get('error')


def key(row, benchmark):
    if benchmark == 'ovo':
        return str(row['pair_key'])
    return str(row['_index']) if isinstance(row.get('_index'), int) else str(row['pair_key'])


def task(row, benchmark):
    return row.get('task') if benchmark == 'ovo' else (row.get('task_type') or 'unknown')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench'])
    p.add_argument('--run', action='append', required=True, help='Label=result dir; the first is the baseline')
    p.add_argument('--examples', type=int, default=0, help='print this many replies that changed score, per run')
    args = p.parse_args()
    b = args.benchmark
    old, new, rows_out = {}, {}, []
    for label, directory in pairs(args.run):
        rows = records(Path(directory), dedupe=True)
        kinds = {'bare': 0, 'explained': 0, 'none': 0}
        o, n, shown = {}, {}, 0
        for r in rows:
            ok, kind = strict(r, b)
            kinds[kind] += 1
            o[key(r, b)] = (task(r, b), stored(r, b))
            n[key(r, b)] = (task(r, b), ok)
            if args.examples and shown < args.examples and ok != stored(r, b):
                shown += 1
                print(f'  {label} {key(r, b)}: stored {stored(r, b)}, strict {ok}: {clean(r.get("response"))[:140]!r}')
        old[label], new[label] = o, n
        total = max(1, len(rows))
        row = [label, len(rows), f"{100 * kinds['bare'] / total:.1f}%", f"{100 * kinds['explained'] / total:.1f}%",
               f"{100 * kinds['none'] / total:.1f}%", f'{headline(list(o.values()), b):.2f}',
               f'{headline(list(n.values()), b):.2f}']
        if b == 'ovo':
            rb = [m for g, members in OVO_GROUPS if g != 'Forward' for m in members]
            row.append(f"{headline([v for v in n.values() if v[0] in rb], b):.2f}")
        rows_out.append(row)
    header = ['Method', 'Answers', 'bare answer', 'explained, answer found', 'no answer found', 'score as stored',
              'score, strict reading'] + (['strict, Real-Time + Backward'] if b == 'ovo' else [])
    print(f'\n## {b}: replies and scores, stored scorer vs strict reading\n')
    print('| ' + ' | '.join(header) + ' |\n|---|' + '---:|' * (len(header) - 1))
    for r in rows_out:
        print('| ' + ' | '.join(str(c) for c in r) + ' |')
    labels = list(new)
    base = labels[0]
    print(f'\n## {b}: paired comparison with {base}, strict reading\n')
    print('| Method | Questions | Δ (pts) | 95% CI | Fixed / broken | p |\n|---|---:|---:|---:|---:|---:|')
    for label in labels[1:]:
        t = paired_test(new[base], new[label], b)
        if t:
            print(f"| {label} | {t['n']} | {t['delta']:+.2f} | [{t['low']:+.2f}, {t['high']:+.2f}] | "
                  f"{t['gained']} / {t['lost']} | {t['p']:.3f} |")
        if b == 'ovo':
            rb = {m for g, members in OVO_GROUPS if g != 'Forward' for m in members}
            t = paired_test({k: v for k, v in new[base].items() if v[0] in rb},
                            {k: v for k, v in new[label].items() if v[0] in rb}, b)
            if t:
                print(f"| {label}, Real-Time + Backward | {t['n']} | {t['delta']:+.2f} | [{t['low']:+.2f}, "
                      f"{t['high']:+.2f}] | {t['gained']} / {t['lost']} | {t['p']:.3f} |")


if __name__ == '__main__':
    main()
