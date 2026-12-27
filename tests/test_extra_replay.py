"""The second-step replay: thresholds, held-out choice and safe fallback."""
import numpy as np

from main_experiments.tools import extra_replay as er


def rows(n=400, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        se = float(rng.random())
        prism = bool(rng.random() < 0.9 - 0.6 * se)
        better = bool(rng.random() < 0.65)
        out.append(dict(key=str(i), task='T', video=f'v{i}', se=se, extra=True,
                        ok=dict(prism=prism, think=better, wide=False, wide_think=False),
                        ms=dict(prism=1000., think=2000., wide=1., wide_think=1.)))
    return out


def test_threshold_only_changes_unsure_questions():
    r = rows()
    a, b = er.answers(r, 'think', 0.5), er.answers(r, 'prism', float('inf'))
    assert all(a[x['key']] == b[x['key']] for x in r if x['se'] <= 0.5)
    assert all(a[x['key']][1] == x['ok']['think'] for x in r if x['se'] > 0.5)


def test_held_out_choice_finds_the_helpful_step_and_not_a_useless_one():
    r = rows(1200)
    new, picks = er.crossfit(r, 'streamingbench')
    assert [p[0] for p in picks] == ['think', 'think'] and all(0.05 < p[2] < 0.95 for p in picks)
    assert sum(v[1] for v in new.values()) > sum(x['ok']['prism'] for x in r)
    for x in r:
        x['ok']['think'] = False
    assert [p[0] for p in er.crossfit(r, 'streamingbench')[1]] == ['prism', 'prism']


def test_question_without_uncertainty_keeps_prism():
    r = rows(10)
    r[0]['se'] = None
    assert er.answers(r, 'think', -1.0)['0'][1] == r[0]['ok']['prism']
