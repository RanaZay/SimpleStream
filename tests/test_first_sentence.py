import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from main_experiments.tools.first_sentence import cut_run, first_sentence, mcnemar, report


class FirstSentence(unittest.TestCase):
    def test_cuts(self):
        for text, want in [
            ('He is running. He then stops.', 'He is running.'),
            ('It is yellow', 'It is yellow'),
            ('It costs 3.5 dollars. Cheap.', 'It costs 3.5 dollars.'),
            ('Dr. Smith waves. Then he leaves.', 'Dr. Smith waves.'),
            ('1. A red cup. 2. A plate.', '1. A red cup.'),
            ('A red cup\nIt is on the table.', 'A red cup'),
            ('He uses:\n- a knife\n- a fork', 'He uses:\n- a knife'),
            ('She said "stop." Then left.', 'She said "stop."'),
            ('Is it red? Yes.', 'Is it red?'),
            ('  He sees a cup. ', 'He sees a cup.')]:
            self.assertEqual(first_sentence(text), want)

    def test_cut_run_keeps_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [dict(methods=[dict(method='prism', prediction='A cup. On a table.')]),
                    dict(methods=[dict(method='prism', error='decode failure')])]
            Path(tmp, 'streambench_v0_3_smoke_results.json').write_text(json.dumps(dict(config={}, results=rows)))
            with contextlib.redirect_stdout(io.StringIO()):
                cut_run(tmp, Path(tmp, 'a', 'out.json'))
            out = json.loads(Path(tmp, 'a', 'out.json').read_text())['results']
            self.assertEqual(out[0]['methods'][0]['prediction'], 'A cup.')
            self.assertEqual(out[1], rows[1])

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            def judged(name, verdicts):
                d = Path(tmp, name)
                (d / 'judge').mkdir(parents=True)
                (d / 'judge/judged.json').write_text('\n'.join(json.dumps(dict(
                    id=str(i), predict='a b', llama_pred=v)) for i, v in enumerate(verdicts)))
                (d / 'summary.json').write_text(json.dumps(dict(accuracy_percent=100 * verdicts.count('yes') / 4)))
                return f'{name[0]}={d}'
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                report([judged('Afull', ['yes'] * 4), judged('Bfull', ['yes', 'yes', 'no', 'no'])],
                       [judged('Acut', ['yes', 'yes', 'yes', 'no']), judged('Bcut', ['yes', 'yes', 'yes', 'no'])])
            self.assertIn('| B | +50.00 | 0.5 | +0.00 | 1 |', out.getvalue())
        self.assertAlmostEqual(mcnemar(5, 0), 0.0625)


if __name__ == '__main__':
    unittest.main()
