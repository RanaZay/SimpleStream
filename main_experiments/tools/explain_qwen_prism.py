#!/usr/bin/env python3
"""Two offline questions about PRISM on Qwen3.5, from saved runs only (no GPU).

cost     Where PRISM's time goes, per question format (multiple choice / open) and OVO group, next to Recent-6 on the
         same model: seconds in each step, forward passes, vision tokens, how often memory is searched. Then a replay
         of a higher uncertainty threshold: questions whose reference uncertainty is at most t skip the memory search
         and keep the Recent-6 answer (PRISM with frames only answers them from exactly the Recent-6 frames).
captions Why the caption gate helps one model and hurts another. The gate run differs from PRISM by more than captions
         (EfficientStream ranking, whole-stream memory, the newest frame again as 4 tiles), and every row stores both
         option predictions the gate compared: without captions (trace[0]) and with them (caption_gate.info). So the
         gain splits into "tricks without captions", "captions always on" and "the gate's choice".

  python main_experiments/tools/explain_qwen_prism.py cost --benchmark streamingbench \
      --run Recent-6=<dir> --run PRISM=<dir> [--run "PRISM 0.8B=<dir>" ...]   # pairs: Recent-6 label then PRISM label
  python main_experiments/tools/explain_qwen_prism.py captions --benchmark streamingbench \
      --run Recent-6=<dir> --run CapGate=<dir>
Several models in one call: repeat the pair, labels "Recent-6 <model>" / "PRISM <model>" (or "CapGate <model>").
"""
import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.benchmark_tables import OVO_GROUPS, headline, pairs  # noqa: E402
from main_experiments.tools.summarize_progressive_arbitration import correctness, profile, records  # noqa: E402

GROUP = {t: g for g, members in OVO_GROUPS for t in members}
STEPS = (('reference_uncertainty_ms', 'uncertainty of Recent-6 frames'),
         ('retrieval_total_ms', 'memory ranking (CLIP)'),
         ('context_uncertainty_ms', 'uncertainty with memory frames'),
         ('caption_gate_ms', 'caption gate'),
         ('final_generation_ms', 'final answer'))


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def fmt(v, digits=2):
    return '—' if v is None else f'{v:.{digits}f}'


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|---|' + '---:|' * (len(header) - 1)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])


def key(row, benchmark):
    if benchmark == 'ovo':
        return str(row['pair_key'])
    return str(row['_index']) if isinstance(row.get('_index'), int) else str(row['pair_key'])


def task(row, benchmark):
    return row.get('task') if benchmark == 'ovo' else (row.get('task_type') or 'unknown')


def right(row, benchmark, response=None):
    """Is `response` (default: the stored answer) right for this row? Errors count as wrong."""
    if response is None:
        return bool(correctness(row, benchmark)) if benchmark == 'ovo' else bool(row.get('correct')) and not row.get('error')
    if benchmark == 'ovo':
        return bool(correctness({k: v for k, v in row.items() if k not in ('correct', 'error')} | {'response': response}, 'ovo'))
    return str(response).strip().upper()[:1] == str(row.get('answer_gt', '')).strip().upper()[:1]


def score(items, benchmark):
    return headline(items, benchmark) if items else None


def fmt_kind(meta):
    return {'mcq': 'multiple choice', 'open': 'open'}.get(meta.get('format'), meta.get('format') or '?')


def load(directory, benchmark):
    return {key(r, benchmark): r for r in records(Path(directory), dedupe=True)}


def models(runs, first):
    """[(model suffix, baseline rows label, method label)] from labels '<first> X' / '<other> X'."""
    labels = [label for label, _ in runs]
    out = []
    for label in labels:
        if label.split(' ')[0] == first:
            suffix = label[len(first):]
            others = [o for o in labels if o != label and o.endswith(suffix) and o.split(' ')[0] != first]
            out += [(suffix.strip() or '-', label, o) for o in others]
    return out


def cost(args):
    runs = pairs(args.run)
    data = {label: load(d, args.benchmark) for label, d in runs}
    for model, base_label, label in models(runs, 'Recent-6'):
        base, rows = data[base_label], data[label]
        print(f'\n## {label}: where the time goes ({args.benchmark}, model {model})\n')
        groups = {}
        for k, r in rows.items():
            p, meta, t = profile(r)
            if not t:
                continue
            g = fmt_kind(meta)
            if args.benchmark == 'ovo':
                g += ', ' + GROUP.get(r.get('task'), '?')
            groups.setdefault(g, []).append((k, r, meta, t))
        header = ['Questions', 'n', 'Recent-6 s', 'PRISM s', 'ratio'] + [name for _k, name in STEPS] + \
                 ['memory searched', 'frames tried', 'frames kept', 'scoring passes', 'vision tokens', 'Recent-6 vision tokens']
        out = []
        for g, items in sorted(groups.items()):
            b = mean([profile(base[k])[2].get('PRISM_end_to_end_latency_ms') for k, *_ in items if k in base])
            e = mean([t.get('PRISM_end_to_end_latency_ms') for *_x, t in items])
            out.append([g, len(items), fmt(b and b / 1000), fmt(e and e / 1000), fmt(e / b if b and e else None, 1)] +
                       [fmt((mean([t.get(s) or 0.0 for *_x, t in items]) or 0) / 1000) for s, _n in STEPS] +
                       [f"{100 * mean([len(m.get('trace') or []) > 1 for _k, _r, m, _t in items]):.0f}%",
                        fmt(mean([max(0, len(m.get('trace') or []) - 1) for _k, _r, m, _t in items]), 1),
                        fmt(mean([m.get('selected_memory_depth') for _k, _r, m, _t in items]), 2),
                        fmt(mean([m.get('vlm_scoring_calls') for _k, _r, m, _t in items]), 1),
                        fmt(mean([t.get('num_vision_tokens') for *_x, t in items]), 0),
                        fmt(mean([profile(base[k])[2].get('num_vision_tokens') for k, *_ in items if k in base]), 0)])
        print(table(header, out))
        print('\nSeconds are means per question, decoding excluded. "scoring passes" = forward passes to measure '
              'uncertainty (one per option set; open questions: one per sampled answer and context).')
        print(f'\n## {label}: higher threshold, replayed (questions at or under it keep the Recent-6 answer)\n')
        shared = [k for k in rows if k in base]
        out = []
        for t_ in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
            items, secs, skipped = [], [], 0
            for k in shared:
                r = rows[k]
                _p, meta, t = profile(r)
                se0 = meta.get('se_reference')
                skip = se0 is not None and se0 <= t_ and t_ > 0
                use = base[k] if skip else r
                items.append((task(r, args.benchmark), right(use, args.benchmark)))
                full = (t or {}).get('PRISM_end_to_end_latency_ms')
                if full is not None:
                    secs.append(full - ((t.get('retrieval_total_ms') or 0) + (t.get('context_uncertainty_ms') or 0)
                                        if skip else 0))
                skipped += skip
            out.append([t_ if t_ else 'PRISM as run (λ = 0)', fmt(score(items, args.benchmark)),
                        f'{100 * skipped / max(1, len(shared)):.0f}%', fmt(mean(secs) and mean(secs) / 1000)])
        base_items = [(task(base[k], args.benchmark), right(base[k], args.benchmark)) for k in shared]
        out.append(['Recent-6', fmt(score(base_items, args.benchmark)), '100%',
                    fmt(mean([profile(base[k])[2].get('PRISM_end_to_end_latency_ms') for k in shared]) / 1000)])
        print(table(['Threshold (nats)', 'Accuracy', 'memory skipped', 'seconds per answer'], out))
        print('\nSeconds for a skipped question = PRISM\'s own time minus ranking and memory scoring (its uncertainty '
              'check and final answer stay): an estimate, not a measurement.')


def captions(args):
    runs = pairs(args.run)
    data = {label: load(d, args.benchmark) for label, d in runs}
    for model, base_label, label in models(runs, 'Recent-6'):
        base, rows = data[base_label], data[label]
        print(f'\n## {label}: what the gain is made of ({args.benchmark}, model {model})\n')
        shared = [k for k in rows if k in base]
        kinds = {}
        n_gate = n_used = n_tried = 0
        caps, se_w, se_c = [], [], []
        for k in shared:
            r = rows[k]
            _p, meta, t = profile(r)
            g = meta.get('caption_gate') or {}
            trace = meta.get('trace') or [{}]
            mcq = meta.get('format') == 'mcq'
            without = trace[0].get('prediction') if mcq else trace[0].get('answer')
            with_c = (g.get('info') or {}).get('prediction') if mcq else g.get('answer')
            n_gate += bool(g)
            n_tried += g.get('se_with') is not None
            n_used += bool(g.get('used'))
            caps.append((t or {}).get('captions_in_memory'))
            se_w.append(g.get('se_without'))
            se_c.append(g.get('se_with'))
            tk = task(r, args.benchmark)
            row = kinds.setdefault(fmt_kind(meta), dict(base=[], without=[], with_c=[], final=[], used=[], n=0))
            row['n'] += 1
            row['base'].append((tk, right(base[k], args.benchmark)))
            row['final'].append((tk, right(r, args.benchmark)))
            if without is not None:
                row['without'].append((tk, right(r, args.benchmark, without)))
            if with_c is not None:
                row['with_c'].append((tk, right(r, args.benchmark, with_c)))
            if g.get('used'):
                row['used'].append((k, tk))
        out = []
        for kind, v in kinds.items():
            out.append([kind, v['n'], fmt(score(v['base'], args.benchmark)),
                        fmt(score(v['without'], args.benchmark)) + f" ({len(v['without'])})",
                        fmt(score(v['with_c'], args.benchmark)) + f" ({len(v['with_c'])})",
                        fmt(score(v['final'], args.benchmark)), f"{100 * len(v['used']) / max(1, v['n']):.0f}%"])
        print(table(['Questions', 'n', 'Recent-6', 'tricks, no captions*', 'tricks + captions always*',
                     'gate run (final)', 'captions kept'], out))
        print(f'\n*Option-logit prediction of the context the gate compared (open questions: its greedy answer); in '
              f'brackets the questions where it is stored. Gate tried captions on {n_tried} of {n_gate} questions. '
              f'Captions offered per question: {fmt(mean(caps), 1)}. Mean uncertainty without captions '
              f'{fmt(mean(se_w))}, with {fmt(mean(se_c))} nats.')
        # Where the gain sits: per task, the three steps.
        per = {}
        for k in shared:
            r = rows[k]
            _p, meta, _t = profile(r)
            g = meta.get('caption_gate') or {}
            trace = meta.get('trace') or [{}]
            mcq = meta.get('format') == 'mcq'
            without = trace[0].get('prediction') if mcq else trace[0].get('answer')
            with_c = (g.get('info') or {}).get('prediction') if mcq else g.get('answer')
            d = per.setdefault(task(r, args.benchmark), [0, 0, 0, 0, 0])
            d[0] += 1
            d[1] += right(base[k], args.benchmark)
            d[2] += right(r, args.benchmark, without) if without is not None else right(base[k], args.benchmark)
            d[3] += right(r, args.benchmark, with_c) if with_c is not None else right(r, args.benchmark, without) if without is not None else 0
            d[4] += right(r, args.benchmark)
        rows_out = [[t, n, fmt(100 * b / n, 1), f'{100 * (w - b) / n:+.1f}', f'{100 * (c - w) / n:+.1f}',
                     f'{100 * (f - b) / n:+.1f}'] for t, (n, b, w, c, f) in sorted(per.items(), key=lambda x: -x[1][0])]
        print('\nPer task, points over Recent-6: what the tricks add without captions, what captions add on top, '
              'and the gate run as answered.\n')
        print(table(['Task', 'n', 'Recent-6', 'tricks', '+ captions', 'gate run vs Recent-6'], rows_out))


def logits(args):
    """Generated answer vs the option-logit prediction PRISM already computed, on the same questions (MCQ only)."""
    for label, directory in pairs(args.run):
        rows = load(directory, args.benchmark)
        items = dict(gen=[], ref=[], fin=[])
        agree, unparsed, examples = 0, 0, []
        for k, r in rows.items():
            _p, meta, _t = profile(r)
            trace = meta.get('trace') or []
            if meta.get('format') != 'mcq' or not trace:
                continue
            depth = meta.get('selected_memory_depth') or 0
            final = next((x for x in trace if x.get('depth') == depth), trace[0])
            gate = meta.get('caption_gate') or {}
            if depth == 0 and gate.get('used'):  # Captions kept, no memory frame: the gate's own prediction.
                final = dict(final, prediction=(gate.get('info') or {}).get('prediction'))
            tk = task(r, args.benchmark)
            gen = right(r, args.benchmark)
            items['gen'].append((tk, gen))
            items['ref'].append((tk, right(r, args.benchmark, trace[0].get('prediction') or '')))
            fin = right(r, args.benchmark, final.get('prediction') or '')
            items['fin'].append((tk, fin))
            text = str(r.get('response') or '').strip()
            letter = text[:1].upper() if text[:1].upper() in 'ABCDE' and (len(text) == 1 or not text[1].isalpha()) else None
            unparsed += letter is None
            agree += letter == str(final.get('prediction') or '').upper()[:1]
            if fin and not gen and len(examples) < args.examples:
                examples.append((k, final.get('prediction'), r.get('answer_gt', r.get('ground_truth')), text[:160]))
        n = len(items['gen'])
        if not n:
            print(f'\n{label}: no multiple-choice rows with a trace')
            continue
        print(f'\n## {label}: generated answer vs option logits ({n} multiple-choice questions)\n')
        print(table(['Answer taken from', 'Accuracy'],
                    [['generated reply (as scored)', fmt(score(items['gen'], args.benchmark))],
                     ['option logits, Recent frames (+ tiles if on), no memory', fmt(score(items['ref'], args.benchmark))],
                     ['option logits, final context', fmt(score(items['fin'], args.benchmark))]]))
        print(f'\nReplies that are not a bare letter: {unparsed} ({100 * unparsed / n:.1f}%). '
              f'Reply letter = final logit prediction: {100 * agree / n:.1f}%.')
        for k, pred, gt, text in examples:
            print(f'  {k}: logits {pred}, right {gt}, reply {text!r}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['cost', 'captions', 'logits'])
    p.add_argument('--examples', type=int, default=6)
    p.add_argument('--benchmark', required=True, choices=['ovo', 'streamingbench'])
    p.add_argument('--run', action='append', required=True, help='Label=result dir; "Recent-6 <model>" first of a pair')
    args = p.parse_args()
    dict(cost=cost, captions=captions, logits=logits)[args.what](args)


if __name__ == '__main__':
    main()
