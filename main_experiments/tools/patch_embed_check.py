#!/usr/bin/env python3
"""Is the image patch layer right for every input size? Compares the GPU layer with the same sum done on the CPU.

For each model it loads only that layer. 'old' is the plain layer, with new memory filled with NaN (as in our runs) and
without; 'new' is the split version (lib/minicpm/patch_embed_fix.py). Exit 0 only if 'new' is right at every size.
"""
import glob
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FRAMES = (1, 4, 6, 7, 8, 9, 10, 12, 16, 32, 64)  # 2,304 patches each at full resolution
LIMIT = 0.02  # relative error; bfloat16 rounding alone stays well below


def load_layer(name):
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    found = {}
    for path in glob.glob(os.path.join(snapshot_download(name, local_files_only=True), '*.safetensors')):
        with safe_open(path, 'pt') as f:
            for key in f.keys():
                if 'visual.patch_embed.proj.' in key:
                    found[key.rsplit('.', 1)[1]] = f.get_tensor(key)
    w = found['weight']
    layer = torch.nn.Conv3d(w.shape[1], w.shape[0], w.shape[2:], stride=w.shape[2:])
    layer.load_state_dict(found)
    return layer


def main():
    from main_experiments.tools.determinism import configure_determinism
    configure_determinism()
    import torch
    import torch.utils.deterministic as deterministic
    from lib.minicpm.patch_embed_fix import LIMIT as WORK_LIMIT, split_forward
    failed = []
    for name in sys.argv[1:]:
        layer = load_layer(name).to(torch.bfloat16)
        weight, bias = layer.weight.detach().float().flatten(1), layer.bias.detach().float()
        layer = layer.cuda()
        split = split_forward(layer)
        edge = WORK_LIMIT // layer.out_channels  # the largest input that still takes the original path
        print(f'\n{name}: relative error (NaN = invalid), worst of 3', flush=True)
        print('| Patches | old, NaN fill | old, no fill | new |\n|---:|---:|---:|---:|')
        for n in sorted({2304 * f for f in FRAMES} | {16384, 16464, edge, edge + 1}):
            x = (torch.rand(n, *layer.weight.shape[1:], generator=torch.Generator().manual_seed(n)) * 2 - 1).bfloat16()
            want = x.float().flatten(1) @ weight.T + bias
            x, row = x.cuda(), []
            for run, fill in ((layer.forward, True), (layer.forward, False), (split, True)):
                errors = []
                for _ in range(3):
                    for size in (2 ** 28, 2 ** 26, 2 ** 22):  # leave used memory behind, as earlier questions do
                        used = torch.full((size,), float('nan'), device='cuda')
                        del used
                    deterministic.fill_uninitialized_memory = fill
                    with torch.inference_mode():
                        got = run(x).flatten(1).float().cpu()
                    deterministic.fill_uninitialized_memory = True
                    errors.append(float((got - want).norm() / want.norm()))
                row.append(float('nan') if any(e != e for e in errors) else max(errors))
            print(f'| {n:,} | ' + ' | '.join(f'{e:.4f}' for e in row) + ' |', flush=True)
            if not row[2] <= LIMIT:
                failed.append(f'{name} at {n:,} patches')
    print('\nPATCH LAYER CHECK ' + (f'FAILED: {failed}' if failed else 'PASSED'))
    raise SystemExit(bool(failed))


if __name__ == '__main__':
    main()
