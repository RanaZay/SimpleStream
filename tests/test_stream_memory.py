"""Deterministic CPU fixtures for the EfficientStream tricks ported onto PRISM-VoI; no model accuracy claims."""
import unittest
from types import SimpleNamespace

import torch
from PIL import Image, ImageDraw, ImageFilter

from lib.minicpm import stream_memory as sm


class Clip:
    """Image vectors from the frame's mean colour; text vector fixed."""

    def __init__(self, text=(1.0, 0.0, 0.0)):
        self.text = torch.nn.functional.normalize(torch.tensor(text), dim=0)

    def image_vectors(self, frames, stats, prefix='clip'):
        v = torch.tensor([[float(x) for x in f.resize((1, 1)).getpixel((0, 0))] for f in frames]) + 1e-3
        return torch.nn.functional.normalize(v, dim=-1)

    def text_vectors(self, texts):
        return self.text[None].repeat(len(texts), 1)


def checker(color):
    im = Image.new('RGB', (32, 32), color)
    draw = ImageDraw.Draw(im)
    for i in range(0, 32, 4):
        draw.line([(i, 0), (i, 31)], fill=(0, 0, 0))
    return im


class Score(unittest.TestCase):
    def test_sharp_frames_score_higher_than_blurred(self):
        sharp = checker((200, 200, 200))
        self.assertGreater(sm.sharpness(sharp), sm.sharpness(sharp.filter(ImageFilter.GaussianBlur(3))))

    def test_es_rank_prefers_relevant_recent_frames_and_keeps_spacing(self):
        red, blue = checker((250, 10, 10)), checker((10, 10, 250))
        eligible = [dict(frame=red, end=1.0), dict(frame=red, end=2.0), dict(frame=red, end=50.0),
                    dict(frame=blue, end=60.0), dict(frame=red, end=51.0)]
        picked = sm.es_rank(eligible, 'red?', Clip(), {}, count=3, spacing=3.0)
        self.assertEqual(picked[0]['end'], 51.0)  # Relevant and recent; 50 is then too close.
        self.assertNotIn(50.0, [p['end'] for p in picked])
        self.assertEqual(len(picked), 3)

    def test_tiles_cover_the_frame(self):
        frame = Image.new('RGB', (40, 20))
        self.assertEqual([t.size for t in sm.tiles(frame)], [(20, 10)] * 4)


class Captions(unittest.TestCase):
    def setUp(self):
        sm._neighbour.clear()
        sm._captions.clear()

    def test_segments_cut_at_changes_and_at_the_length_cap(self):
        frames = [(float(t), checker((250, 10, 10) if t < 10 else (10, 10, 250))) for t in range(40)]
        cuts = [(s, e) for s, e, _f in sm.segments('v', frames, Clip(), {})]
        self.assertEqual(cuts[0], (0.0, 10.0))  # The colour change at 10 s, past the 8 s minimum.
        self.assertTrue(all(e - s <= sm.MAX_SEGMENT for s, e in cuts))

    def test_caption_memory_captions_each_segment_once_and_drops_repeats(self):
        calls = []

        def generate(frames, prompt):
            calls.append(len(frames))
            return 'a man cuts wood'
        qa = SimpleNamespace(max_new_tokens=64, generate_from_frames=generate)
        history = [SimpleNamespace(frames=[checker((250, 10, 10))], frame_timestamps=[t + 0.5], start_time=float(t),
                                   end_time=float(t + 1), chunk_index=t) for t in range(40)]
        import lib.minicpm.progressive_sufficiency as ps
        saved = ps._chunk_temporal_bounds
        ps._chunk_temporal_bounds = lambda c: (c.start_time, c.end_time)
        try:
            first = sm.caption_memory(qa, 'v', history, 40.0, Clip(), {})
            n = len(calls)
            again = sm.caption_memory(qa, 'v', history, 40.0, Clip(), {})
        finally:
            ps._chunk_temporal_bounds = saved
        self.assertEqual(len(calls), n)  # Nothing captioned twice.
        self.assertEqual(len(first), 1)  # Identical captions collapse to one.
        self.assertEqual(first, again)
        self.assertIn('[00:00-00:16] a man cuts wood', sm.with_captions(first, 'Q?'))


class CaptionSelection(unittest.TestCase):
    class TextClip:
        """Text vectors: 'knife' words point one way, everything else another."""
        def text_vectors(self, texts):
            return torch.nn.functional.normalize(torch.tensor([[1.0, 0.1] if 'knife' in t else [0.1, 1.0]
                                                              for t in texts]), dim=-1)

    def test_relevant_captions_keep_the_closest_in_time_order(self):
        caps = [(0.0, 8.0, 'a man washes vegetables'), (8.0, 16.0, 'he puts the knife in a drawer'),
                (16.0, 24.0, 'he sits down'), (24.0, 32.0, 'the knife is on the table')]
        kept = sm.relevant_captions(caps, 'where is the knife?', self.TextClip(), 2, {})
        self.assertEqual([c[0] for c in kept], [8.0, 24.0])
        self.assertEqual(sm.relevant_captions(caps, 'q', self.TextClip(), 0, {}), caps)

    def test_note_labels_captions_as_earlier(self):
        text = sm.with_captions([(0.0, 8.0, 'a man cooks')], 'Q?', note=True)
        self.assertIn('earlier moments', text)
        self.assertIn('[00:00-00:08] a man cooks', text)


if __name__ == '__main__':
    unittest.main()
