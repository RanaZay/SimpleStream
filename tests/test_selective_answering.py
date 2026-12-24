import numpy as np

from main_experiments.tools.selective_answering import accuracy_at, auroc, halves, held_out


def test_auroc_direction_and_ties():
    assert auroc([0.0, 0.1, 0.9, 1.0], [True, True, False, False]) == 1.0
    assert auroc([1.0, 0.9, 0.1, 0.0], [True, True, False, False]) == 0.0
    assert auroc([0.0, 0.0, 0.0], [True, False, True]) == 0.5
    assert auroc([0.0, 1.0], [True, True]) is None


def test_accuracy_at_keeps_ties_in_expectation():
    assert accuracy_at([0, 0, 1, 2], [1, 1, 0, 0], 0.5) == 1.0
    for ok in ([1, 0, 1, 0], [0, 1, 0, 1]):  # All tied: withholding cannot help, whatever the file order.
        assert accuracy_at([0, 0, 0, 0], ok, 0.5) == 0.5
    assert accuracy_at([0, 1, 1], [1, 1, 0], 1.0) == 2 / 3


def test_held_out_threshold_comes_from_the_other_half():
    half = np.array([0] * 10 + [1] * 10)
    se = np.concatenate([np.arange(10) / 10, 5 + np.arange(10) / 10])
    ok = np.ones(20, bool)
    share, _yes, _no = held_out(se, ok, half, 0.5)
    assert share == 0.5  # Half 0 all below the other half's cut, half 1 all above: 10 of 20.


def test_halves_are_fixed_and_keep_a_video_together():
    videos = ['a', 'b', 'a', 'c', 'b']
    h = halves(videos)
    assert h[0] == h[2] and h[1] == h[4] and (h == halves(videos)).all()
