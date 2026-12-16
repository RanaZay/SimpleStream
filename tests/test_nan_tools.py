"""Tools that find replies and layers with invalid (NaN) numbers."""
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main_experiments.tools.count_broken_replies import broken


def test_broken_reply_detection():
    assert broken('!' * 256)
    assert not broken('A') and not broken('') and not broken(None) and not broken('The answer is A!!!')


def test_deterministic_mode_marks_unwritten_memory_with_nan():
    code = ("import sys; sys.path.insert(0, '.');"
            "from main_experiments.tools.determinism import configure_determinism; configure_determinism();"
            "import torch, torch.utils.deterministic as d;"
            "assert torch.are_deterministic_algorithms_enabled();"
            "assert d.fill_uninitialized_memory")
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)


def test_first_invalid_names_the_layer_that_created_the_nan():
    from lib.minicpm.nan_trace import first_invalid

    class Bad(torch.nn.Module):
        def forward(self, x):
            return x / 0 * 0
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), Bad(), torch.nn.Linear(2, 2))
    with first_invalid(model) as found:
        model(torch.ones(1, 2))
    assert found == ['1 (Bad) inputs [(1, 2)]']


def test_trace_reports_a_repeated_failure(capsys):
    from types import SimpleNamespace
    from lib.minicpm import nan_trace

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bad = torch.nn.Linear(2, 2)
            torch.nn.init.constant_(self.bad.weight, float('nan'))

        def forward(self, x, use_cache, return_dict):
            return SimpleNamespace(logits=self.bad(x))
    nan_trace.trace(Model(), dict(x=torch.ones(1, 1, 2)), {}, '8 frames')
    out = capsys.readouterr().out
    assert out.count('INVALID') == 4 and 'bad (Linear)' in out


def test_split_patch_embedding_matches_the_full_layer(monkeypatch):
    from lib.minicpm import patch_embed_fix as fix
    monkeypatch.setattr(fix, 'LIMIT', 200)  # 2 output channels: up to 100 patches take the original path
    monkeypatch.setattr(fix, 'CHUNK', 32)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = torch.nn.Module()
            self.patch_embed.proj = torch.nn.Conv3d(1, 2, (2, 2, 2), stride=(2, 2, 2))
            self.other = torch.nn.Conv3d(1, 2, 1)
    model = Model()
    proj, sizes = model.patch_embed.proj, []
    small, large = torch.randn(100, 1, 2, 2, 2), torch.randn(101, 1, 2, 2, 2)
    with torch.no_grad():
        want_small, want_large = proj(small), proj(large)
        original = proj.forward
        proj.forward = lambda x: (sizes.append(len(x)), original(x))[1]
        assert fix.split_patch_embedding(model) == 1
        assert torch.equal(proj(small), want_small) and sizes == [100]
        assert torch.allclose(proj(large), want_large, atol=1e-6)
    assert sizes[1:] == [32, 32, 32, 5]


def test_invalid_reply_is_token_zero_repeated():
    from lib.minicpm.baseline import invalid_reply
    assert invalid_reply(torch.zeros(256, dtype=torch.long))
    assert not invalid_reply(torch.zeros(1, dtype=torch.long)) and not invalid_reply(torch.arange(256))


def test_sampling_from_nan_raises_instead_of_aborting():
    import pytest
    from transformers import GPT2Config, GPT2LMHeadModel
    from lib.minicpm.baseline import RaiseOnInvalidLogits
    model = GPT2LMHeadModel(GPT2Config(vocab_size=20, n_positions=32, n_embd=8, n_layer=1, n_head=1)).eval()
    ids = torch.ones(1, 4, dtype=torch.long)
    options = dict(max_new_tokens=2, do_sample=True, num_return_sequences=3, pad_token_id=0)
    torch.manual_seed(0)
    plain = model.generate(ids, **options)
    torch.manual_seed(0)
    assert torch.equal(plain, model.generate(ids, logits_processor=[RaiseOnInvalidLogits()], **options))
    with torch.no_grad():
        model.transformer.wte.weight.fill_(float('nan'))
    with pytest.raises(FloatingPointError):
        model.generate(ids, logits_processor=[RaiseOnInvalidLogits()], **options)


def test_nan_option_scores_raise_instead_of_reading_as_confidence(monkeypatch):
    import pytest
    from types import SimpleNamespace
    from lib.minicpm import progressive_sufficiency as ps
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: [ord(text) - ord('A')])
    monkeypatch.setattr(ps, '_build_minicpm_inputs', lambda *a, **k: {})
    monkeypatch.setattr(ps, '_synchronize_gpu_devices', lambda: None)
    options = [dict(letter='A', text='x'), dict(letter='B', text='y')]

    def qa(value):
        return SimpleNamespace(backbone='hf', processor=SimpleNamespace(tokenizer=tokenizer),
                               model=lambda **k: SimpleNamespace(logits=torch.full((1, 1, 4), value)))
    assert ps._score_options(qa(1.0), [], 'q', options)['option_probabilities'] == {'A': 0.5, 'B': 0.5}
    with pytest.raises(FloatingPointError):
        ps._score_options(qa(float('nan')), [], 'q', options)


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
