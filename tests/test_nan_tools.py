"""Tools that find replies and layers with invalid (NaN) numbers."""
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.count_broken_replies import broken
from main_experiments.tools.nan_probe import first_invalid


def test_broken_reply_detection():
    assert broken('!' * 256)
    assert not broken('A') and not broken('') and not broken(None) and not broken('The answer is A!!!')


def test_first_invalid_names_the_layer_that_created_the_nan():
    class Bad(torch.nn.Module):
        def forward(self, x, attention_mask=None):
            return x / 0 * 0
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), Bad(), torch.nn.Linear(2, 2))
    with first_invalid(model) as found:
        model(torch.ones(1, 2))
    assert found == ['1 (Bad)']
    with first_invalid(torch.nn.Sequential(torch.nn.Linear(2, 2))) as found:
        pass
    assert found == []


def test_count_tool_fallback_uses_reference_reply(tmp_path):
    def write(name, rows):
        d = tmp_path / name / 'rank_0'
        d.mkdir(parents=True)
        (d / 'results_incremental.jsonl').write_text('\n'.join(map(json.dumps, rows)))
        return tmp_path / name
    base = write('b', [dict(_key=f's::{i}', _index=i, task_type='t', response='A', correct=True, num_frames=6) for i in range(2)])
    run = write('r', [dict(_key='s::0', _index=0, task_type='t', response='!' * 200, correct=False, num_frames=7),
                      dict(_key='s::1', _index=1, task_type='t', response='A', correct=True, num_frames=6)])
    out = subprocess.run([sys.executable, str(ROOT / 'main_experiments/tools/count_broken_replies.py'), '--benchmark',
                          'streamingbench', '--lengths', '--run', f'base={base}', '--run', f'run={run}'],
                         capture_output=True, text=True, check=True).stdout
    assert '6f 0/1, 7f 1/1' in out
    assert 'rank_0 1/2' in out
    assert 'as stored 50.00' in out and 'fallback 100.00' in out
