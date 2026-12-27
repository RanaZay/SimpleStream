#!/usr/bin/env python3
"""Run the authors' OASIS evaluation (github.com/Solus-sano/OASIS, src/scripts/eval.py) unchanged on our AMD GPUs.

Their code, config, prompts, question files and scorer are used as released. Only what their NVIDIA-only setup cannot
do here is changed, from outside their files, and each change is printed when it happens:
  1. FlashAttention-2 is NVIDIA-only (their wheel is built for CUDA 12): models that ask for it get PyTorch's standard
     attention ("sdpa") instead, also where a flash_attn package is installed: the ROCm port on salman.khan crashes on
     the first call ("varlen_fwd() takes from 20 to 21 positional arguments but 22 were given"). Same computation,
     tiny numerical differences.
  2. Our ROCm fix for the image patch layer (lib/minicpm/patch_embed_fix.py): above 2^24 patches x channels the
     Conv3d kernel fails to launch and returns garbage; the fix splits the batch and matches a CPU reference exactly.
     Smaller inputs take the original path.
  3. Videos decord cannot read go through torchvision's read_video in their code. It converts every frame of the video,
     each with its own set of threads, and stops on long videos ("Resource temporarily unavailable", jobs 753191 and
     753192). read_same_frames() decodes the same way but converts only the frames their code then picks, one at a
     time. Same pixels (tests/test_oasis_official_video.py).
Other backbones (--backbone qwen3.5 or minicpm; the authors only released Qwen3-VL): their files still run unedited, but the
two names they import from transformers are pointed at the other model, printed as "[backbone change]":
  - the model is loaded with AutoModelForImageTextToText;
  - Qwen3.5 gets enable_thinking=False in the chat template (it thinks by default and would not reach an answer);
  - MiniCPM gets the frames of each of their videos as images in order, as in all our MiniCPM runs, because its
    processor does not take their Qwen video inputs.
Timing (nothing in the answers changes): the seconds of every answer, and of the memory work between answers, go to
latency.jsonl in the output folder, because their eval.py does not measure time. Video reading is not included.
Everything after `--` is passed to their eval.py, e.g.
  python run_official.py --oasis third_party/OASIS -- --metadata metadata/eval_ovo_bench.json --output_dir out
"""
import argparse
import json
import logging
import os
import runpy
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def patch_model_loading():
    import transformers.modeling_utils as mu
    sys.path.insert(0, str(ROOT))
    from lib.minicpm.patch_embed_fix import split_patch_embedding
    original = mu.PreTrainedModel.from_pretrained.__func__

    def from_pretrained(cls, *args, **kwargs):
        # AutoModel (their embedder goes through it) moves the setting from the arguments into the config.
        config = kwargs.get('config')
        in_config = getattr(config, '_attn_implementation', None) == 'flash_attention_2'
        if kwargs.get('attn_implementation') == 'flash_attention_2' or in_config:
            kwargs['attn_implementation'] = 'sdpa'
            if in_config:
                config._attn_implementation = 'sdpa'
            print(f'[AMD change 1] {cls.__name__}: flash_attention_2 -> sdpa', flush=True)
        model = original(cls, *args, **kwargs)
        patched = split_patch_embedding(model)
        if patched:
            print(f'[AMD change 2] {cls.__name__}: ROCm patch-layer fix on {patched} layer(s)', flush=True)
        return model

    mu.PreTrainedModel.from_pretrained = classmethod(from_pretrained)


def read_same_frames(filename, pts_unit='sec', output_format='TCHW'):
    """torchvision.io.read_video as their stream.py uses it (whole video, size(0), video[indices], info['video_fps'])."""
    import av
    import numpy as np
    import torch
    from av.video.reformatter import VideoReformatter
    if (pts_unit, output_format) != ('sec', 'TCHW'):
        raise ValueError('only the call made by their stream.py is covered')

    def frames(container):
        """Decoded frames up to the first decoding error, where read_video also stops without a message."""
        container.seek(0, any_frame=False, backward=True, stream=container.streams.video[0])
        try:
            yield from enumerate(container.decode(video=0))
        except av.FFmpegError:
            return

    with av.open(filename, metadata_errors='ignore') as container:
        rate = container.streams.video[0].average_rate
        position = {frame.pts: i for i, frame in frames(container)}  # a repeated time stamp keeps its last frame
    order = [position[t] for t in sorted(position) if t >= 0]

    class Video:
        def size(self, dim):
            assert dim == 0
            return len(order)

        def __getitem__(self, index):
            wanted = [order[i] for i in index.tolist()]
            if not wanted:
                return torch.empty((0, 3, 1, 1), dtype=torch.uint8)
            needed, last, images, convert = set(wanted), max(wanted), {}, VideoReformatter()
            with av.open(filename, metadata_errors='ignore') as container:
                for i, frame in frames(container):
                    if i in needed:
                        images[i] = convert.reformat(frame, format='rgb24').to_ndarray()
                    if i >= last:
                        break
            return torch.as_tensor(np.stack([images[i] for i in wanted])).permute(0, 3, 1, 2)

    print(f'[reader change 3] {filename}: {len(order)} frames, only the used ones converted', flush=True)
    return Video(), None, {'video_fps': float(rate)}


class OtherProcessor:
    """The calls their code makes on Qwen3-VL's processor, answered by another model's processor."""

    def __init__(self, processor, backbone):
        self.processor, self.backbone = processor, backbone

    def __getattr__(self, name):
        return getattr(self.processor, name)

    def apply_chat_template(self, messages, **kwargs):
        return self.processor.apply_chat_template(messages, enable_thinking=False, **kwargs)

    def __call__(self, text, images=None, videos=None, video_metadata=None, do_resize=False, **kwargs):
        if self.backbone != 'minicpm':
            if videos is None:  # their text-only calls (summary merging, QA summary)
                return self.processor(text=text, **kwargs)
            return self.processor(text=text, videos=videos, video_metadata=video_metadata, do_resize=do_resize, **kwargs)
        from PIL import Image
        prompt = text if isinstance(text, str) else text[0]
        videos = [] if videos is None else videos if isinstance(videos, list) else [videos]
        parts = prompt.split('<|video_pad|>')
        if len(parts) != len(videos) + 1:
            raise ValueError(f'{len(parts) - 1} video places in the prompt for {len(videos)} videos')
        frames = [Image.fromarray(f.round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy())
                  for video in videos for f in video]
        prompt = parts[0] + ''.join('\n'.join(['<|image_pad|>'] * len(v)) + p for v, p in zip(videos, parts[1:]))
        if frames:
            kwargs.update(images=frames, downsample_mode='16x', max_slice_nums=1, use_image_id=False)
        inputs = self.processor(text=[prompt], **kwargs)
        inputs['downsample_mode'] = '16x'  # generate() needs it too
        return inputs


def use_backbone(backbone):
    """Point the two names their files import from transformers at another model."""
    import sentence_transformers  # noqa: F401  (loaded before the swap, so their embedder keeps the real names)
    import transformers
    auto, load = transformers.AutoProcessor, transformers.AutoModelForImageTextToText

    class Model:
        @staticmethod
        def from_pretrained(path, **kwargs):
            model = load.from_pretrained(path, **kwargs)
            print(f'[backbone change] {type(model).__name__} from {path}', flush=True)
            return model

    class Processor:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return OtherProcessor(auto.from_pretrained(path, **kwargs), backbone)

    # transformers 5.16 puts a new `transformers` module in sys.modules while it loads some of its parts. Names set on the
    # module we imported above would be lost, so set them on the current one and check what an import now returns.
    current = sys.modules['transformers']
    current.Qwen3VLForConditionalGeneration, current.AutoProcessor = Model, Processor
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if Qwen3VLForConditionalGeneration is not Model or AutoProcessor is not Processor:
        raise SystemExit('the model swap did not take effect in this transformers version')


def time_answers(path):
    """Write one line per answered question: seconds from question to answer, and memory seconds since the last one."""
    from src.oasis.model import OasisModel
    answer, remember, reset = OasisModel.process_query, OasisModel.process_stream_input, OasisModel.reset
    state = dict(upkeep=0.0, frames=0)

    def process_stream_input(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return remember(self, *args, **kwargs)
        finally:
            state['upkeep'] += time.perf_counter() - start
            state['frames'] += 1

    def process_query(self, *args, **kwargs):
        start = time.perf_counter()
        response = answer(self, *args, **kwargs)
        row = dict(answer_s=time.perf_counter() - start, upkeep_s=state['upkeep'], stream_frames=state['frames'])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as f:
            f.write(json.dumps(row) + '\n')
        state.update(upkeep=0.0, frames=0)
        return response

    def fresh(self, *args, **kwargs):  # called before every video
        state.update(upkeep=0.0, frames=0)
        return reset(self, *args, **kwargs)

    OasisModel.process_query, OasisModel.process_stream_input, OasisModel.reset = process_query, process_stream_input, fresh


def main():
    if '--' not in sys.argv:
        raise SystemExit('usage: run_official.py --oasis <repo> -- <eval.py arguments>')
    cut = sys.argv.index('--')
    p = argparse.ArgumentParser()
    p.add_argument('--oasis', required=True, help='checkout of github.com/Solus-sano/OASIS')
    p.add_argument('--backbone', default='qwen3-vl', choices=['qwen3-vl', 'qwen3.5', 'minicpm'])
    args = p.parse_args(sys.argv[1:cut])
    repo = Path(args.oasis).resolve()
    script = repo / 'src/scripts/eval.py'
    if not script.is_file():
        raise SystemExit(f'{script} not found')
    os.chdir(repo)  # their imports are `from src.oasis ...` and their paths are relative to the repo
    sys.path.insert(0, str(repo))
    patch_model_loading()
    import torchvision.io
    torchvision.io.read_video = read_same_frames  # their stream.py calls io.read_video, only when decord fails
    if args.backbone != 'qwen3-vl':
        use_backbone(args.backbone)
    output = next((v for k, v in zip(sys.argv[cut + 1:], sys.argv[cut + 2:]) if k == '--output_dir'), None)
    if output:
        time_answers(Path(output).resolve() / 'latency.jsonl')
    import torch
    import transformers
    print(f'OASIS {repo}, torch {torch.__version__}, transformers {transformers.__version__}, '
          f'GPUs visible {torch.cuda.device_count()}', flush=True)
    sys.argv = [str(script)] + sys.argv[cut + 1:]
    code = 0
    try:
        runpy.run_path(str(script), run_name='__main__')
    except Exception:
        traceback.print_exc()
        code = 1
    # Leave at once: after a crash the process stayed alive for hours in its shutdown and kept the node (743700, 743747).
    # Their results are already on disk, one write per video.
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == '__main__':
    main()
