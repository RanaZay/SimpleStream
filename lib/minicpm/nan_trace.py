"""Diagnosis of invalid (NaN) logits inside a real run (PA_NAN_TRACE=1): is it repeatable, and which layer starts it?"""
import contextlib
import gc
import os

_LIMIT, _done = 4, 0


def enabled():
    return os.environ.get('PA_NAN_TRACE', '').strip() == '1'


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
    """Record the first innermost module whose output is not finite while its inputs are."""
    found, handles = [], []

    def hook(name):
        def run(_module, args, kwargs, output):
            # Attention masks legitimately hold -inf, so they are not part of the input check.
            inputs = [args, {k: v for k, v in kwargs.items() if 'mask' not in k}]
            if not found and not finite(output) and finite(inputs):
                shapes = [tuple(t.shape) for t in tensors(inputs)][:3]
                found.append(f'{name} ({type(_module).__name__}) inputs {shapes}')
        return run

    for name, module in model.named_modules():
        handles.append(module.register_forward_hook(hook(name), with_kwargs=True))
    try:
        yield found
    finally:
        for h in handles:
            h.remove()


def trace(model, inputs, options, label):
    """Repeat a failed forward: as it was, with per-layer checks, after emptying the memory cache, and once more."""
    global _done
    if _done >= _LIMIT:
        return
    _done += 1
    import torch

    def forward():
        with torch.inference_mode():
            return finite(model(**inputs, **options, use_cache=False, return_dict=True).logits[0, -1])
    results = [('repeat', forward())]
    with first_invalid(model) as found:
        results.append(('with layer checks', forward()))
    gc.collect()
    torch.cuda.empty_cache()
    results += [('after emptying the cache', forward()), ('again', forward())]
    text = ', '.join(f'{name} {"valid" if ok else "INVALID"}' for name, ok in results)
    print(f'[nan-trace] {label}: {text} | first invalid layer: {found[0] if found else "none seen"}', flush=True)
