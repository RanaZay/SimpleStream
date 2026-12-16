import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.question_router import classify, question_text  # noqa: E402


def test_classifier_reads_only_the_wording():
    assert classify('What is the person holding right now?') == 'now'
    assert classify('What color is the car?') == 'now'
    assert classify('What did the person put in the drawer?') == 'past'
    assert classify('What is the person holding now that was on the table before?') == 'past'
    assert classify('What was the text that is currently shown?') == 'now'
    assert classify(question_text(dict(task='REC', activity='jump'))) == 'past'
    assert classify(question_text(dict(task='SSR', step='cut the paper'))) == 'now'


def test_router_end_to_end(tmp_path):
    def run(name, correct):
        rows = [dict(id=1, task='OCR', question='What is written now?', response='A', ground_truth='A' if correct[0] else 'B'),
                dict(id=2, task='EPM', question='Where did I put it?', response='A', ground_truth='A' if correct[1] else 'B'),
                dict(id=3, task='REC', activity='jump', test_info=[dict(response='2', count=2 if correct[2] else 3)])]
        (tmp_path / name).mkdir()
        (tmp_path / name / 'results_incremental.jsonl').write_text('\n'.join(map(json.dumps, rows)))
        return str(tmp_path / name)
    tool = [sys.executable, str(ROOT / 'main_experiments/tools/question_router.py'), '--benchmark', 'ovo']
    prism = str(tmp_path / 'prism.json')
    subprocess.run(tool + ['--export', run('prism', (1, 0, 0)), '--to', prism], check=True)
    assert 'What' not in Path(prism).read_text()
    out = subprocess.run(tool + ['--recent6', run('r6', (1, 0, 0)), '--more', 'Recent-16=' + run('r16', (0, 1, 1)),
                                 '--prism', prism, '--examples', '1'], check=True, capture_output=True, text=True).stdout
    line = next(x for x in out.splitlines() if x.startswith('| now: Recent-6, past: Recent-16 '))
    assert '| 100.00 | +66.67' in line
    assert 'agrees with Real-Time/Backward labels on 100.0%' in out


def test_questions_are_matched_by_content_not_by_position(tmp_path):
    def run(name, order):
        rows = [dict(_index=i, _key=str(i), video=f'v{q}', time_stamp='1', task_type='t', question=f'Is it {q}?', answer_gt='A',
                     correct=q == 0) for i, q in enumerate(order)]
        (tmp_path / name).mkdir()
        (tmp_path / name / 'results_incremental.jsonl').write_text('\n'.join(map(json.dumps, rows)))
        return str(tmp_path / name)
    out = subprocess.run([sys.executable, str(ROOT / 'main_experiments/tools/question_router.py'), '--benchmark', 'streamingbench',
                          '--recent6', run('a', (0, 1, 2)), '--more', 'Other=' + run('b', (2, 1, 0))],
                         check=True, capture_output=True, text=True).stdout
    assert next(x for x in out.splitlines() if x.startswith('| Other for all')).count('0 / 0') == 1


def test_question_set_comparison_names_the_field_that_differs():
    from main_experiments.tools.compare_question_sets import compare
    a = [('t', 'v1', '1', 'q1', 'A'), ('t', 'v2', '1', 'q2', 'A')]
    out = compare(a, [a[0], ('t', 'v2', '1', 'q2', 'B')])
    assert 'identical in both: 1' in out and '1 match if "answer_gt" is ignored' in out and '0 match if "video" is ignored' in out


def test_cosmetic_differences_are_not_counted_as_different_questions():
    from main_experiments.tools.compare_question_sets import normal, real_differences
    a = [('Object Perception', 'v1', '0:05:39', 'What is it?', 'A'), ('Counting', 'v2', '00:00:10', 'How many cups are shown?', 'B')]
    b = [('Object Recognition', 'v1', '00:05:39', 'What is  it', 'A'), ('Counting', 'v2', '00:00:10', 'How many cups are there?', 'C')]
    assert normal(a[0]) == normal(b[0]) and normal(a[1]) != normal(b[1])
    out = real_differences(a, b)
    assert 'same question: 1' in out and 'wording + right option: 1' in out and 'no counterpart: 0' in out
