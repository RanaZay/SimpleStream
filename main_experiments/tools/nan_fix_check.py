#!/usr/bin/env python3
"""Check the NaN fix on questions that failed: exit 0 only if they are all valid now and nothing else changed.

  python main_experiments/tools/nan_fix_check.py --model Qwen/Qwen3.5-4B --run <prism ovo dir> [--questions 6]

Deterministic mode fills new GPU memory with NaN unless determinism.py turns that off. On questions that gave '!!!!':
  old setting (fill on):  the option scores should be invalid again, which shows this is the cause;
  new setting (fill off): the scores, the greedy answer and 5 samples at once must be valid;
  unchanged results:      from the newest 6 frames, both settings must give exactly the same scores, so finished runs
                          without invalid replies stay correct.
"""
import argparse
import gc
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--questions', type=int, default=6)
    a = p.parse_args()
    from main_experiments.tools.determinism import configure_determinism
    configure_determinism()
    import torch
    import torch.utils.deterministic as deterministic
    assert torch.are_deterministic_algorithms_enabled() and not deterministic.fill_uninitialized_memory
    from lib.minicpm.baseline import RecentWindowQAModel, generation_options
    from lib.minicpm.oasis_memory import video_duration
    from lib.minicpm.prism_voi import sample_answers
    from lib.minicpm.progressive_sufficiency import _build_minicpm_inputs
    from lib.shared.recent_window import decode_video_to_chunks_qwen
    from main_experiments.tools.count_broken_replies import broken
    from main_experiments.tools.summarize_progressive_arbitration import profile, records

    folder = Path(os.environ.get('OVO_CHUNKED_DIR', ROOT / 'data/ovo_bench/chunked_videos'))
    cases = []
    for r in records(Path(a.run), dedupe=True):
        video = folder / f"{r.get('id')}.mp4"
        if broken(r.get('response')) and video.exists():
            cases.append((r['pair_key'], video, profile(r)[1].get('question_text') or 'What is shown?'))
    qa = RecentWindowQAModel(a.model, device='cuda:0')
    print(f'{len(cases)} broken questions, checking {min(len(cases), a.questions)}; torch {torch.__version__}', flush=True)

    def scores(frames, prompt, fill):
        gc.collect()
        torch.cuda.empty_cache()
        deterministic.fill_uninitialized_memory = fill
        try:
            inputs = _build_minicpm_inputs(qa, frames, prompt)
            with torch.inference_mode():
                out = qa.model(**inputs, **generation_options(qa), use_cache=False, return_dict=True).logits[0, -1].float().cpu()
            return out, int(inputs['input_ids'].shape[1])
        finally:
            deterministic.fill_uninitialized_memory = False

    old_invalid, failures, tested = 0, [], 0
    for key, video, question in cases[:a.questions]:
        end = video_duration(str(video))
        chunks, _ = decode_video_to_chunks_qwen(str(video), 1.0, 1.0, None, video_start=max(0.0, end - 20.0) or None)
        pool = [f for c in chunks for f in c.frames]
        prompt = f'Question: {question}\nOptions:\nA. yes\nB. no\nC. maybe\nD. unclear\nOnly give the best option.'
        for n in (8, 9, 12):
            if len(pool) < n:
                continue
            tested += 1
            before, length = scores(pool[-n:], prompt, True)
            after, _ = scores(pool[-n:], prompt, False)
            bad, good = not bool(before.isfinite().all()), bool(after.isfinite().all())
            old_invalid += bad
            print(f'{key} {n} frames, {length} tokens: old {"INVALID" if bad else "valid"}, new {"valid" if good else "INVALID"}',
                  flush=True)
            if not good:
                failures.append(f'{key}: {n} frames still invalid')
        x, _ = scores(pool[-6:], prompt, True)
        y, _ = scores(pool[-6:], prompt, False)
        same = bool(torch.equal(x, y))
        print(f'{key} 6 frames: old and new scores {"identical" if same else "DIFFER"}', flush=True)
        if not same:
            failures.append(f'{key}: 6-frame scores changed')
        try:
            greedy, samples = sample_answers(qa, pool[-9:], 'Question: What is shown? Give a concise direct answer.', 5)
            print(f'{key} open-ended: {greedy[:80]!r} + {len(samples)} samples ok', flush=True)
        except FloatingPointError as exc:
            failures.append(f'{key}: {exc}')
    print(f'\n{tested} long contexts: {old_invalid} invalid with the old setting; failures with the new one: {failures or "none"}')
    if not tested or failures:
        raise SystemExit('FIX CHECK FAILED')
    if not old_invalid:
        raise SystemExit('FIX CHECK INCONCLUSIVE: the old setting did not reproduce the problem')
    print('FIX CHECK PASSED')


if __name__ == '__main__':
    main()
