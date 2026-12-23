#!/usr/bin/env python3
"""Run the authors' OASIS evaluation (github.com/Solus-sano/OASIS, src/scripts/eval.py) unchanged on our AMD GPUs.

Their code, config, prompts, question files and scorer are used as released. Only what their NVIDIA-only setup cannot
do here is changed, from outside their files, and each change is printed when it happens:
  1. FlashAttention-2 is NVIDIA-only (their wheel is built for CUDA 12): models that ask for it get PyTorch's standard
     attention ("sdpa") instead. Same computation, tiny numerical differences.
  2. Our ROCm fix for the image patch layer (lib/minicpm/patch_embed_fix.py): above 2^24 patches x channels the
     Conv3d kernel fails to launch and returns garbage; the fix splits the batch and matches a CPU reference exactly.
     Smaller inputs take the original path.
Everything after `--` is passed to their eval.py, e.g.
  python run_official.py --oasis third_party/OASIS -- --metadata metadata/eval_ovo_bench.json --output_dir out
"""
import argparse
import importlib.util
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def patch_model_loading():
    import transformers.modeling_utils as mu
    sys.path.insert(0, str(ROOT))
    from lib.minicpm.patch_embed_fix import split_patch_embedding
    has_flash = importlib.util.find_spec('flash_attn') is not None
    original = mu.PreTrainedModel.from_pretrained.__func__

    def from_pretrained(cls, *args, **kwargs):
        if kwargs.get('attn_implementation') == 'flash_attention_2' and not has_flash:
            kwargs['attn_implementation'] = 'sdpa'
            print(f'[AMD change 1] {cls.__name__}: flash_attention_2 -> sdpa (flash_attn is not available)', flush=True)
        model = original(cls, *args, **kwargs)
        patched = split_patch_embedding(model)
        if patched:
            print(f'[AMD change 2] {cls.__name__}: ROCm patch-layer fix on {patched} layer(s)', flush=True)
        return model

    mu.PreTrainedModel.from_pretrained = classmethod(from_pretrained)


def main():
    if '--' not in sys.argv:
        raise SystemExit('usage: run_official.py --oasis <repo> -- <eval.py arguments>')
    cut = sys.argv.index('--')
    p = argparse.ArgumentParser()
    p.add_argument('--oasis', required=True, help='checkout of github.com/Solus-sano/OASIS')
    args = p.parse_args(sys.argv[1:cut])
    repo = Path(args.oasis).resolve()
    script = repo / 'src/scripts/eval.py'
    if not script.is_file():
        raise SystemExit(f'{script} not found')
    os.chdir(repo)  # their imports are `from src.oasis ...` and their paths are relative to the repo
    sys.path.insert(0, str(repo))
    patch_model_loading()
    import torch
    import transformers
    print(f'OASIS {repo}, torch {torch.__version__}, transformers {transformers.__version__}, '
          f'GPUs visible {torch.cuda.device_count()}', flush=True)
    sys.argv = [str(script)] + sys.argv[cut + 1:]
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
