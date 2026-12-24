import numpy as np

from main_experiments.tools.controller_replay import best_share, cross_fitted, sent


def test_sent_picks_the_least_sure():
    se = np.array([0.1, 0.9, 0.5, 0.7])
    assert sent(se, 0).sum() == 0 and sent(se, 1).all()
    assert list(sent(se, 0.5)) == [False, True, False, True]
    assert sent(np.zeros(10), 0.3).sum() == 0  # Ties at the cut stay with the fast answer.


def test_best_share_and_cross_fit():
    n = 200
    se = np.tile(np.linspace(0, 1, n // 2), 2)
    tasks = np.array(['t'] * n)
    fast, strong = se < 0.7, se >= 0.7  # Strong is right exactly where the model is unsure.
    assert abs(best_share(se, fast, strong, tasks, 'streamingbench') - 0.3) < 0.051
    half = np.array([0] * (n // 2) + [1] * (n // 2))
    go = cross_fitted(se, fast, strong, tasks, half, 'streamingbench')
    assert np.where(go, strong, fast).mean() > 0.95
    assert best_share(se, fast, np.zeros(n, bool), tasks, 'streamingbench') == 0  # A useless method is never called.
