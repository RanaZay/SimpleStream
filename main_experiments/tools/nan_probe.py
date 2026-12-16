#!/usr/bin/env python3
"""Where do invalid (NaN) logits come from? Re-runs broken questions of a PRISM-VoI OVO run under several settings.

  python main_experiments/tools/nan_probe.py --model Qwen/Qwen3.5-4B --run <prism ovo dir> [--questions 3]

For each broken question: the context PRISM answered from (memory frames + newest 6), then the newest N frames, under
each attention backend and precision. Prints token count, whether the logits are valid, and the first layer whose
output is invalid although its inputs are valid. The last test repeats the open-ended sampling call that aborted.
"""
import argparse
import contextlib
import gc
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def tensors(value):
    import torch
    if torch.is_tensor(value):
        return [value] if value.is_floating_point() else []
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in tensors(v)]
    return []


def finite(value):
    return all(bool(t.isfinite().all()) for t in tensors(value))


@contextlib.contextmanager
def first_invalid(model):
    """Record the first leaf-most module whose output is not finite while its inputs are."""
    found, handles = [], []

    def hook(name):
        def run(_module, args, kwargs, output):
            # Attention masks legitimately hold -inf, so they are not part of the input check.
            inputs = [args, {k: v for k, v in kwargs.items() if 'mask' not in k}]
            if not found and not finite(output) and finite(inputs):
                found.append(f'{name} ({type(_module).__name__})')
        return run

    for name, module in model.named_modules():
        handles.append(module.register_forward_hook(hook(name), with_kwargs=True))
    try:
        yield found
    finally:
        for h in handles:
            h.remove()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--questions', type=int, default=3)
    a = p.parse_args()
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from lib.minicpm.baseline import RecentWindowQAModel, generation_options
    from lib.minicpm.oasis_memory import video_duration
    from lib.minicpm.progressive_sufficiency import _build_minicpm_inputs
    from lib.shared.recent_window import decode_video_to_chunks_qwen
    from main_experiments.tools.count_broken_replies import broken
    from main_experiments.tools.summarize_progressive_arbitration import profile, records

    folder = Path(os.environ.get('OVO_CHUNKED_DIR', ROOT / 'data/ovo_bench/chunked_videos'))
    cases = []
    for r in records(Path(a.run), dedupe=True):
        video = folder / f"{r.get('id')}.mp4"
        if broken(r.get('response')) and video.exists():
            meta = profile(r)[1]
            cases.append((r['pair_key'], video, meta.get('question_text') or 'What is shown?', meta.get('memory_times') or []))
    print(f'{len(cases)} broken questions; probing {min(len(cases), a.questions)}', flush=True)
    qa = RecentWindowQAModel(a.model, device='cuda:0')
    print('torch', torch.__version__, 'hip', torch.version.hip, 'params', qa.model.dtype, flush=True)

    loaded = []
    for key, video, question, times in cases[:a.questions]:
        end = video_duration(str(video))
        chunks, _ = decode_video_to_chunks_qwen(str(video), 1.0, 1.0, None, video_start=max(0.0, end - 45.0) or None)
        pool = [(float(t), f) for c in chunks for t, f in zip(
            list(getattr(c, 'frame_timestamps', None) or [c.start_time] * len(c.frames)), c.frames)]
        newest = [f for _t, f in pool[-6:]]
        memory = [min(pool, key=lambda x: abs(x[0] - t))[1] for t in times]
        loaded.append((key, f'Question: {question}\nOptions:\nA. yes\nB. no\nC. maybe\nD. unclear\nOnly give the best option.',
                       memory, newest, [f for _t, f in pool]))
        print(f'{key}: frame size {newest[-1].size}, {len(pool)} frames decoded, memory at {times}', flush=True)

    def test(label, frames, prompt, backend=None):
        inputs = _build_minicpm_inputs(qa, frames, prompt)
        context = sdpa_kernel([backend]) if backend is not None else contextlib.nullcontext()
        try:
            with torch.inference_mode(), context, first_invalid(qa.model) as found:
                logits = qa.model(**inputs, **generation_options(qa), use_cache=False, return_dict=True).logits[0, -1].float()
            ok = bool(logits.isfinite().all())
            print(f'  {label}: {len(frames)} frames, {inputs["input_ids"].shape[1]} tokens, '
                  f'{"valid" if ok else "INVALID"}{"" if not found else " | first invalid: " + found[0]}', flush=True)
        except Exception as exc:
            print(f'  {label}: {len(frames)} frames, {type(exc).__name__}: {str(exc)[:160]}', flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    def sweep(title, backend=None):
        print(f'\n### {title}', flush=True)
        for key, prompt, memory, newest, pool in loaded:
            print(key, flush=True)
            test('PRISM context', memory + newest, prompt, backend)
            test('PRISM context again', memory + newest, prompt, backend)
            for n in (6, 7, 8, 9, 12, 16):
                if len(pool) >= n:
                    test('newest', pool_tail(pool, n), prompt, backend)

    def pool_tail(pool, n):
        return pool[-n:]

    sweep('as run: bf16, sdpa (default kernels)')
    sweep('bf16, sdpa math kernel only', SDPBackend.MATH)
    try:
        qa.model.set_attn_implementation('eager')
        sweep('bf16, eager attention')
    except Exception as exc:
        print('eager attention unavailable:', exc, flush=True)
    qa.model.set_attn_implementation('sdpa')
    qa.model.float()
    sweep('float32, sdpa (default kernels)')
    qa.model.to(torch.bfloat16)

    print('\n### open-ended sampling, 5 samples at once from the newest 6 frames (the call that aborted)', flush=True)
    for key, _prompt, _memory, newest, _pool in loaded:
        inputs = _build_minicpm_inputs(qa, newest, 'Question: What is shown? Give a concise direct answer.')
        for m in (1, 2, 5):
            with torch.inference_mode():
                out = qa.model.generate(**inputs, **generation_options(qa), max_new_tokens=4, do_sample=True, top_p=1.0,
                                        temperature=1.0, num_return_sequences=m, remove_invalid_values=True,
                                        output_logits=True, return_dict_in_generate=True)
            valid = [bool(step.isfinite().all()) for step in out.logits]
            print(f'  {key}: {m} samples, {inputs["input_ids"].shape[1]} tokens, valid per step {valid}', flush=True)
    print('PROBE DONE', flush=True)


if __name__ == '__main__':
    main()
