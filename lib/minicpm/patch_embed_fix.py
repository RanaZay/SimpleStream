"""Run the Qwen-VL image patch layer in batches.

Its Conv3d gets one batch entry per image patch. On our ROCm GPUs, when patches x output channels passes 2^24, MIOpen can
fail to launch its kernel ("invalid configuration argument") and PyTorch returns the output memory as it was: NaN or
leftovers. That is above 16,384 patches for Qwen3.5-4B (1,024 channels), 21,845 for the 0.8B (768) and 14,563 for
Qwen3-VL-8B (1,152), which matches every size that failed in patch_embed_check.py. Patches are independent, so splitting
the batch computes the same thing. Smaller inputs take the original path and give exactly the same numbers as before.
"""
LIMIT = 2 ** 24
CHUNK = 8192


def split_patch_embedding(model):
    """Patch every `patch_embed.proj` Conv3d of the model in place; returns how many were patched."""
    import torch
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv3d) and name.endswith('patch_embed.proj'):
            module.forward = split_forward(module)
            count += 1
    return count


def split_forward(layer):
    import torch
    forward, channels = layer.forward, layer.out_channels

    def run(x):
        if x.shape[0] * channels <= LIMIT:
            return forward(x)
        return torch.cat([forward(part) for part in x.split(CHUNK)])
    return run
