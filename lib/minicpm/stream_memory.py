"""EfficientStream's training-free stream tricks, ported onto PRISM-VoI (CVPR 2027 submission 4463, Secs. 3.2-3.3).

Retrieval score (Eq. 1): r = z(cos(e, phi(q))) + beta z(log(1 + var of the Laplacian)) + gamma z(time), z-scored over the
memory frames, highest first, at least `spacing` seconds apart. Sharpness keeps blurred frames out; the recency term
counters similarity's pull toward the start of the stream.

Caption memory with triggered summaries: the stream is cut into segments at abrupt changes between neighbouring
frames (MobileCLIP cosine below `KAPPA`, at least `MIN_SEGMENT` s apart, at most `MAX_SEGMENT` s long), each closed
segment is captioned once, a caption that repeats the previous one is dropped, and the memory is placed before the
question. EfficientStream's model writes these captions itself (trained); here MiniCPM-V-4.6 is prompted.

High-resolution newest frame: the newest recent frame is added again as its 2x2 tiles, so the processor sees it at twice
the resolution (EfficientStream keeps its newest chunk at source resolution and the window at 640x360).
"""
from __future__ import annotations

import difflib
import math
import time

KAPPA = 0.7
MIN_SEGMENT = 8.0
MAX_SEGMENT = 16.0
MAX_CAPTIONS = 64
CAPTION_FRAMES = 4
CAPTION_TOKENS = 48
REPEAT = 0.9
CAPTION_PROMPT = ('Describe what happens in these frames in one or two sentences: the main people, objects, actions '
                  'and any visible text.')

_neighbour = {}  # (video, time) -> cosine with the previous frame of the stream
_captions = {}   # (video, segment start, segment end) -> caption; a stream captions each segment once


def zscore(values):
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)) or 1.0
    return [(v - mean) / sd for v in values]


def sharpness(frame):
    """log(1 + variance of the Laplacian) of the grayscale frame; low for blurred frames."""
    import numpy as np
    g = np.asarray(frame.convert('L'), dtype=np.float32)
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    return math.log1p(float(lap.var()))


def es_rank(eligible, question, clip, stats, count, beta=0.3, gamma=1.0, spacing=3.0):
    """EfficientStream's retrieval score over the memory frames, best first, `spacing` s apart."""
    if not eligible:
        return []
    from lib.minicpm.progressive_arbitration import timed
    images = clip.image_vectors([c['frame'] for c in eligible], stats)
    with timed(stats, 'clip_text_encode_ms'):
        text = clip.text_vectors([question])[0]
    with timed(stats, 'es_score_ms'):
        relevance = (images @ text).detach().cpu().tolist()
        sharp = [sharpness(c['frame']) for c in eligible]
        score = [a + beta * b + gamma * c for a, b, c in
                 zip(zscore(relevance), zscore(sharp), zscore([c['end'] for c in eligible]))]
        for c, r, s in zip(eligible, relevance, score):
            c.update(relevance=float(r), es_score=s)
        picked = []
        for c in sorted(eligible, key=lambda c: (-c['es_score'], -c['end'])):
            if all(abs(c['end'] - p['end']) >= spacing for p in picked):
                picked.append(c)
            if len(picked) == count:
                break
    stats.update(num_candidates_input=len(eligible), num_candidates_output=len(picked))
    return picked


def tiles(frame):
    """The frame's 2x2 tiles, left to right, top to bottom."""
    w, h = frame.size
    return [frame.crop((x, y, x + w // 2, y + h // 2)) for y in (0, h // 2) for x in (0, w // 2)]


def _stamp(t):
    return f'{int(t // 60):02d}:{int(t % 60):02d}'


def segments(video, frames, clip, stats):
    """Closed segments [(start, end, frames)] of a time-ordered [(time, frame)] stream, cut at abrupt changes."""
    new = [i for i, (t, _f) in enumerate(frames) if i and (video, t) not in _neighbour]
    if new:
        need = sorted({j for i in new for j in (i - 1, i)})
        vectors = dict(zip(need, clip.image_vectors([frames[j][1] for j in need], stats, prefix='caption_clip')))
        for i in new:
            _neighbour[(video, frames[i][0])] = float(vectors[i - 1] @ vectors[i])
    out, start = [], 0
    for i in range(1, len(frames)):
        length = frames[i][0] - frames[start][0]
        if length >= MAX_SEGMENT or (_neighbour[(video, frames[i][0])] < KAPPA and length >= MIN_SEGMENT):
            out.append((frames[start][0], frames[i - 1][0] + 1.0, [f for _t, f in frames[start:i]]))
            start = i
    return out  # The open segment at the end is captioned once it closes.


def caption_memory(qa, video, history, before, clip, stats):
    """Captions of every closed segment that ends before `before` s, repeats dropped, newest MAX_CAPTIONS kept."""
    from lib.minicpm.progressive_sufficiency import _chunk_temporal_bounds
    from lib.minicpm.prism_retrieval_variants import representative_frame
    begin = time.perf_counter()
    frames = sorted((_chunk_temporal_bounds(c)[0], representative_frame(c)) for c in history
                    if _chunk_temporal_bounds(c)[1] <= before)
    size = frames[0][1].size if frames else None
    frames = [(t, f if f.size == size else f.resize(size)) for t, f in frames]
    kept, captioned = [], 0
    for start, end, members in segments(video, frames, clip, stats):
        key = (video, start, end)
        if key not in _captions:
            step = len(members) / CAPTION_FRAMES
            picks = sorted({min(len(members) - 1, int(step * (k + 0.5))) for k in range(CAPTION_FRAMES)})
            saved = qa.max_new_tokens
            qa.max_new_tokens = CAPTION_TOKENS
            try:
                _captions[key] = qa.generate_from_frames([members[k] for k in picks], CAPTION_PROMPT).strip()
            finally:
                qa.max_new_tokens = saved
            captioned += 1
        text = _captions[key]
        if text and not (kept and difflib.SequenceMatcher(None, kept[-1][2], text).ratio() >= REPEAT):
            kept.append((start, end, text))
    stats['stream_upkeep_ms'] = stats.get('stream_upkeep_ms', 0.0) + (time.perf_counter() - begin) * 1000
    stats['captions_new'] = stats.get('captions_new', 0) + captioned
    stats['captions_in_memory'] = len(kept[-MAX_CAPTIONS:])
    return kept[-MAX_CAPTIONS:]


def relevant_captions(captions, question, clip, k, stats):
    """The k captions closest to the question (MobileCLIP text-text cosine), returned in time order; k <= 0 keeps all.

    Pasting every caption lets a wrong or off-topic caption act as a fact; PRISM retrieves captions as it retrieves frames.
    """
    stats['captions_offered'] = len(captions)
    if k <= 0 or len(captions) <= k:
        return captions
    from lib.minicpm.progressive_arbitration import timed
    with timed(stats, 'caption_rank_ms'):
        vectors = clip.text_vectors([question] + [text for _s, _e, text in captions])
        score = (vectors[1:] @ vectors[0]).detach().cpu().tolist()
        keep = sorted(sorted(range(len(captions)), key=lambda i: -score[i])[:k])
    stats['captions_in_memory'] = len(keep)
    return [captions[i] for i in keep]


NOTE = ('Captions of earlier moments of the stream (written automatically, they may contain mistakes). '
        'For what is happening now, rely on the frames above:')


def with_captions(captions, prompt, note=False):
    if not captions:
        return prompt
    lines = '\n'.join(f'[{_stamp(s)}-{_stamp(e)}] {text}' for s, e, text in captions)
    head = NOTE if note else 'Captions of the stream so far:'
    return f'The frames above are the latest moments of a live video stream. {head}\n{lines}\n\n{prompt}'
