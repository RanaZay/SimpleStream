"""Every StreamBench method gets the same instruction, and the question the memory search reads does not contain it."""
import ast
import os
import unittest
from pathlib import Path
from unittest import mock

from lib.minicpm.prism_unified import question_text

SOURCE = Path(__file__).parents[1] / 'main_experiments/minicpm_v46/streambench_v03/eval_streambench_v03_smoke.py'


def build_prompt():  # The two definitions alone: the module itself needs the video packages.
    tree = ast.parse(SOURCE.read_text())
    keep = [n for n in tree.body if getattr(n, 'name', '') == '_build_prompt'
            or (isinstance(n, ast.Assign) and n.targets[0].id == 'ANSWER_STYLES')]
    scope = {'os': os}
    exec(compile(ast.Module(keep, []), str(SOURCE), 'exec'), scope)
    return scope['_build_prompt']


class AnswerStyle(unittest.TestCase):
    def test_styles(self):
        build = build_prompt()
        for style, words in (('sentence', 'one complete sentence.'), ('short', 'at most 25 words.')):
            with mock.patch.dict(os.environ, STREAMBENCH_ANSWER_STYLE=style):
                prompt = build('What is on the table?')
            self.assertIn(words, prompt)
            self.assertEqual(question_text(prompt).strip(), 'What is on the table?')


if __name__ == '__main__':
    unittest.main()
