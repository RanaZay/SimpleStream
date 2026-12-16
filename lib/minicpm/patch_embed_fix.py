"""Run the Qwen-VL image patch layer in batches.

Its Conv3d gets one batch entry per image patch. On our ROCm GPUs it returned NaN in the failures we traced, all with
more than 16,384 patches (8+ full-resolution frames). Patches are independent, so splitting the batch computes the same
thing. Inputs up to 16,128 patches, which never failed, still take the original path and give exactly the same numbers.
"""
KEEP = 16128
CHUNK = 8192


def split_patch_embedding(model):
    """Patch every `patch_embed.proj` Conv3d of the model in place; returns how many were patched."""
    import torch
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv3d) and name.endswith('patch_embed.proj'):
            module.forward = _split(module.forward)
            count += 1
    return count


def _split(forward):
    import torch

    def run(x):
        if x.shape[0] <= KEEP:
            return forward(x)
        return torch.cat([forward(part) for part in x.split(CHUNK)])
    return run
