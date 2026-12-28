#!/usr/bin/env python3
"""Would a stronger second step help PRISM where it is still unsure? Replayed on one saved run, no GPU.

A run made with PRISM_VOI_EXTRA=1 (queue_competitors.sh <model> prism_extra) stores, next to PRISM's answer, three more
answers to every question: `think` (PRISM's frames, reasons first), `wide` (recent frames + frames spread over the whole
past) and `wide_think`. Policy tested here: keep PRISM's answer when its final uncertainty is at most T, otherwise take
the second step's answer. The step and T are chosen on one half of the videos and scored on the other, then swapped, so
the reported score never comes from questions used to choose. T = -1 always uses the second step; the choice may also
be to keep PRISM. A last part gives the second step only to questions whose text asks about earlier video (the fixed word
rules of question_router.py, which never see the task label or the options). Strict reading of
rescore_verbose_replies.py for every answer.

  python main_experiments/tools/extra_replay.py --benchmark ovo --run <dir>
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import OVO_GROUPS, headline, paired_test, table  # noqa: E402
from main_experiments.tools.question_router import classify, question_text  # noqa: E402
from main_experiments.tools.rescore_verbose_replies import key, strict, task  # noqa: E402
from main_experiments.tools.selective_answering import halves  # noqa: E402
from main_experiments.tools.summarize_progressive_arbitration import profile, records  # noqa: E402

STEPS = ('think', 'wide', 'wide_think')
# PRISM's frame search on top of the wide context, and the 16 newest frames (queue_competitors.sh prism_stack).
STACKED = ('wide_voi', 'wide_voi_think', 'wide_far', 'wide_far_think', 'wide16_think')
SHARES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7)  # share of questions sent to the second step


def load(path, benchmark):
    rows = []
    for r in records(Path(path), dedupe=True):
        _p, meta, timing = profile(r)
        extra = meta.get('extra') or {}
        video = next((str(r[f]) for f in ('video', 'video_path', 'video_name') if r.get(f)), key(r, benchmark))
        ok = {'prism': bool(strict(r, benchmark)[0])}
        ms = {'prism': (timing or {}).get('PRISM_end_to_end_latency_ms') or 0.0}
        for step in STEPS + STACKED:  # A missing or failed second step leaves PRISM's answer in place.
            e = extra.get(step) or {}
            ok[step] = bool(strict(dict(r, response=e['answer']), benchmark)[0]) if 'answer' in e else ok['prism']
            ms[step] = e.get('ms') or 0.0
        rows.append(dict(kind=classify(question_text(r)), key=key(r, benchmark), task=task(r, benchmark), video=video, ok=ok, ms=ms,
                         se=meta.get('se_final'), extra=bool(extra), stored=[s for s in extra if 'answer' in (extra[s] or {})]))
    return rows


def answers(rows, step, threshold):
    """{question: (task, correct)} when questions with uncertainty above `threshold` take the second step."""
    return {r['key']: (r['task'], r['ok'][step if r['se'] is not None and r['se'] > threshold else 'prism']) for r in rows}


def by_type(rows, steps, use):
    """Second step where use(row), PRISM elsewhere; steps: one step, or {question: step}."""
    pick = (lambda r: steps) if isinstance(steps, str) else (lambda r: steps[r['key']])
    return {r['key']: (r['task'], r['ok'][pick(r) if use(r) else 'prism']) for r in rows}


def past_step(rows, benchmark):
    """{question: step} for past questions; the step is chosen on the other half of the videos (or stays PRISM)."""
    half, out, picks = halves([r['video'] for r in rows]), {}, []
    past = lambda r: r['kind'] == 'past'
    for h in (0, 1):
        other = [r for r, x in zip(rows, half) if x != h]
        step = max(('prism', *STEPS), key=lambda s: headline(list(by_type(other, s, past).values()), benchmark))
        out.update({r['key']: step for r, x in zip(rows, half) if x == h})
        picks.append(step)
    return out, picks


def stack_report(rows, benchmark, steps):
    """Past questions only: does PRISM's frame search (or 16 newest frames) improve on the plain wide_think?"""
    past = lambda r: r['kind'] == 'past'
    reference = by_type(rows, 'wide_think', past)
    print('\n## The same policy (now: PRISM), against wide_think for the past questions\n')
    out = []
    for s in steps:
        t = paired_test(reference, by_type(rows, s, past), benchmark)
        out.append([f'past: {s}', f"{t['delta']:+.2f}", f"[{t['low']:+.2f}, {t['high']:+.2f}]", f"{t['gained']} / {t['lost']}", f"{t['p']:.3f}"])
    print(table(['Past step', 'vs wide_think', '95% CI', 'Fixed / broken', 'p'], out))


def type_report(rows, benchmark, base):
    past, group = (lambda r: r['kind'] == 'past'), {t: g for g, ts in OVO_GROUPS for t in ts}
    print('\n## Second step only for questions about the past, detected from the question text\n')
    tasks = sorted({r['task'] for r in rows})
    print('Detected as past: ' + ', '.join(
        f"{t} {100 * np.mean([past(r) for r in rows if r['task'] == t]):.0f}%" for t in tasks) + '\n')
    chosen, picks = past_step(rows, benchmark)
    policies = [(f'past: {s}', s, past) for s in STEPS]
    policies.append((f"past: step chosen on the other half ({' / '.join(picks)})", chosen, past))
    if benchmark == 'ovo':  # Ceiling only: reads the benchmark's labels, which a real system does not have.
        policies += [('CEILING, true labels: Backward: wide_think', 'wide_think', lambda r: group[r['task']] == 'Backward'),
                     ('CEILING, true labels: all but Real-Time: wide_think', 'wide_think', lambda r: group[r['task']] in ('Backward', 'Forward'))]
    out = []
    for name, step, use in policies:
        new = by_type(rows, step, use)
        t = paired_test(base, new, benchmark)
        line = [name, f"{100 * np.mean([use(r) for r in rows]):.0f}%", f'{headline(list(new.values()), benchmark):.2f}',
                f"{t['delta']:+.2f}", f"[{t['low']:+.2f}, {t['high']:+.2f}]", f"{t['p']:.3f}"]
        if benchmark == 'ovo':  # the present + past questions of the papers, plain accuracy
            keep = {r['key'] for r in rows if group[r['task']] in ('Real-Time', 'Backward')}
            a, b = ({k: v for k, v in d.items() if k in keep} for d in (base, new))
            u = paired_test(a, b, 'questions') if keep else None
            line += [f"{100 * np.mean([v[1] for v in b.values()]):.2f}", f"{u['delta']:+.2f}", f"{u['p']:.3f}"] if u else ['', '', '']
        out.append(line)
    print(table(['Now: PRISM', 'Questions sent', 'Score', 'vs PRISM', '95% CI', 'p']
                + (['Present + past only', 'vs PRISM', 'p'] if benchmark == 'ovo' else []), out))


def choose(rows, benchmark):
    se = [r['se'] for r in rows if r['se'] is not None]
    options = [('prism', float('inf'))] + [(s, t) for s in STEPS
                                           for t in [-1.0] + [float(np.quantile(se, 1 - share)) for share in SHARES]]
    return max(options, key=lambda o: headline(list(answers(rows, *o).values()), benchmark))


def crossfit(rows, benchmark):
    half = halves([r['video'] for r in rows])
    out, picks = {}, []
    for h in (0, 1):
        step, threshold = choose([r for r, x in zip(rows, half) if x != h], benchmark)
        test = [r for r, x in zip(rows, half) if x == h]
        out.update(answers(test, step, threshold))
        used = [r for r in test if step != 'prism' and r['se'] is not None and r['se'] > threshold]
        picks.append((step, threshold, len(used) / max(1, len(test)), sum(r['ms'][step] for r in used)))
    return out, picks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench'])
    p.add_argument('--run', required=True)
    p.add_argument('--title', default='')
    args = p.parse_args()
    b, rows = args.benchmark, load(args.run, args.benchmark)
    have = sum(r['extra'] for r in rows)
    print(f'\n# {args.title or b}: {len(rows)} questions, {have} with recorded second steps')
    if not have:
        raise SystemExit('No second steps stored: was the run made with PRISM_VOI_EXTRA=1?')
    global STEPS  # Only the steps this run recorded.
    STEPS = tuple(s for s in STEPS + STACKED if any(s in r['stored'] for r in rows))
    print('answers stored: ' + ', '.join(f"{s} {sum(s in r['stored'] for r in rows)}" for s in STEPS))
    base = answers(rows, 'prism', float('inf'))
    print('\n## Each second step used for every question\n')
    out = [['PRISM', f'{headline(list(base.values()), b):.2f}', '', '', '', f"{np.mean([r['ms']['prism'] for r in rows]) / 1000:.1f}"]]
    for step in STEPS:
        new = answers(rows, step, -1.0)
        t = paired_test(base, new, b)
        out.append([step, f'{headline(list(new.values()), b):.2f}', f"{t['delta']:+.2f}", f"[{t['low']:+.2f}, {t['high']:+.2f}]",
                    f"{t['p']:.3f}", f"+{np.mean([r['ms'][step] for r in rows]) / 1000:.1f}"])
    print(table(['Answer from', 'Score', 'vs PRISM', '95% CI', 'p', 'Seconds'], out))
    print('\n## By task (accuracy, %)\n')
    tasks = sorted({r['task'] for r in rows})
    print(table(['Task', 'Questions', 'PRISM', *STEPS],
                [[str(t), str(sum(r['task'] == t for r in rows))]
                 + [f"{100 * np.mean([r['ok'][s] for r in rows if r['task'] == t]):.1f}" for s in ('prism', *STEPS)]
                 for t in tasks]))
    print('\n## By share of least sure questions (accuracy on them, %; chosen on all questions, only to look at)\n')
    known = sorted((r for r in rows if r['se'] is not None), key=lambda r: -r['se'])
    print(table(['Least sure', 'PRISM', *STEPS],
                [[f'{share:.0%}'] + [f"{100 * np.mean([r['ok'][s] for r in known[:int(share * len(known))]]):.1f}"
                                     for s in ('prism', *STEPS)] for share in SHARES]))
    new, picks = crossfit(rows, b)
    t = paired_test(base, new, b)
    print('\n## Second step and threshold chosen on one half of the videos, scored on the other\n')
    for step, threshold, share, _ms in picks:
        print(f'chosen: {step}, uncertainty above {threshold:.3f}, used for {share:.0%} of the questions')
    print(f"PRISM {headline(list(base.values()), b):.2f} -> {headline(list(new.values()), b):.2f} ({t['delta']:+.2f}, 95% CI "
          f"[{t['low']:+.2f}, {t['high']:+.2f}], p = {t['p']:.3f}); extra seconds per question "
          f"{sum(x[3] for x in picks) / len(rows) / 1000:.2f}")
    type_report(rows, b, base)
    if set(STEPS) & set(STACKED) and 'wide_think' in STEPS:
        stack_report(rows, b, [s for s in STEPS if s in STACKED])


if __name__ == '__main__':
    main()
