import json
import tempfile
import unittest
from pathlib import Path

from main_experiments.tools.official_oasis_test import matched, official


class OfficialOasisTest(unittest.TestCase):
    def test_match(self):
        bp = lambda i, task, **k: dict(question=f'Q  {i}?', gt='C', task=task, id=i, **k)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'shard0').mkdir()
            (Path(tmp) / 'shard0/x_output.json').write_text(json.dumps(dict(results=[
                dict(breakpoint=[bp(0, 'EPM', correct=True)]), dict(breakpoint=[bp(1, 'OCR', error='x')]),
                dict(breakpoint=[bp(2, 'OCR', correct=False)]), dict(breakpoint=[bp(3, 'OCR')])])))
            theirs = official(tmp)
        self.assertEqual(len(theirs), 3)  # question 3 was never answered
        row = lambda i, task, reply, gt='C': dict(task=task, id=i, question=f'q {i}?', response=reply, ground_truth=gt)
        a, b, differ = matched(theirs, [row(0, 'EPM', 'A'), row(1, 'OCR', 'C.'), row(2, 'OCR', 'C', gt='B'),
                                        dict(task='REC', id=0, response='2', count=2)])
        self.assertEqual(differ, 1)
        self.assertEqual([v[1] for v in a.values()], [True, False])
        self.assertEqual([v[1] for v in b.values()], [False, True])


if __name__ == '__main__':
    unittest.main()
