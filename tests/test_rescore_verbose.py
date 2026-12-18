from main_experiments.tools.rescore_verbose_replies import count, mcq, strict, yes_no


def test_mcq_reads_explicit_answer_not_the_article():
    assert mcq('B') == 'B'
    assert mcq('Based on the frames, a red car is seen. The answer is C.') == 'C'
    assert mcq('The person removes the bread and puts it on a plate.') is None
    assert mcq('The car is not visible.\n</think>\n\nC') == 'C'
    assert mcq('**Answer: D**') == 'D'


def test_yes_no_and_count():
    assert yes_no('No, the person does not know.') == 'no'
    assert yes_no('KNOWN NOTHING') is None
    assert count('3') == 3 and count('He jumps 4 times in frames 1, 2') == 4


def test_strict_row_kinds():
    row = dict(response='Based on the frames, a cup. The best option is B.', answer_gt='B')
    assert strict(row, 'streamingbench') == (True, 'explained')
    assert strict(dict(response='A', answer_gt='B'), 'streamingbench') == (False, 'bare')
    assert strict(dict(response='yes', task='SSR', type=1), 'ovo') == (True, 'bare')
