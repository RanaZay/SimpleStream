# Numbers reported by StreamScout, WRWS and OASIS (action item 1)

Extracted from the arXiv HTML pages. "summary" marks numbers the page did not show verbatim (to re-check in the PDF).

## Shared backbone: Qwen3-VL-8B (used by all three papers)

| Benchmark | Baseline in paper | Number | Method | Number | Source |
|---|---|---|---|---|---|
| OVO-Bench Overall (1,468 q) | uniform 0.5 fps, ≤64 frames | 60.08 | StreamScout zero-shot | 69.69 | StreamScout Table 1 |
| OVO-Bench Overall (1,468 q) | same | 60.08 | OASIS (StreamScout's run) | 69.19 | StreamScout Table 1 |
| OVO-Bench Perception / Backward | uniform 0.5 fps | 66.79 / 51.19 | OASIS | 78.14 / 57.21 | OASIS Table 1 |
| OVO-Bench Backward / Real-Time / Forward | Qwen3-VL-8B 1 fps | 44.00 / 65.00 / 46.30 | WRWS (K = 6) | 50.00 / 80.74 / 45.05 | WRWS Table 2 (column order inferred) |
| StreamingBench Real-Time | uniform 0.5 fps | 72.8 | StreamScout zero-shot | 80.3 | StreamScout Table 2 |
| StreamingBench Real-Time | same | 72.83 | OASIS | 78.22 | OASIS Table 2 |
| StreamingBench (WRWS column 1) | Qwen3-VL-8B 1 fps | 80.51 | WRWS | 81.11 | WRWS Table 2 |
| StreamBench Avg (LLaMA-3 judge) | uniform 0.5 fps | 56.0 | StreamScout zero-shot | 65.3 | StreamScout Table 2 |
| StreamBench Avg | same | 56.0 | OASIS | 62.1 | OASIS Table 9 (summary) |

## Other backbones

- Qwen2.5-VL-7B: StreamScout OVO 64.44, StreamingBench RT 77.7, StreamBench 49.7; OASIS StreamingBench RT 70.59, StreamBench 52.4; WRWS StreamingBench 79.47.
- Qwen3.5 appears only in WRWS (4B: StreamingBench 77.03 → 78.39; 35B-A3B). Qwen3.5-0.8B is in none of the three papers.
- MiniCPM-V appears only as a reference row in OASIS (v2.6, StreamBench 56.6). Our MiniCPM-V 4.6 numbers cannot be checked against any paper directly.

## Protocol differences to resolve before comparing

- Frames: StreamScout/OASIS baselines use uniform 0.5 fps up to 64 frames; WRWS and our Recent-6 use the newest K frames (K = 6 for Qwen3-VL).
- OVO-Bench: StreamScout reports Overall on 1,468 questions; we use 3,035 (Real-Time, Backward and Forward). OASIS reports only Perception and Backward.
- StreamingBench: papers report the Real-Time split (and ACU/MCU/SQA); our 2,500 questions are the Real-Time split.
- StreamScout memory: captions every 16 s by the backbone, CLIP ViT-L/14 cache of 64 frames, views of 4 / +8 / +12 frames, at most 24 frames. OASIS: 8 s window at 2 fps, 32 s buffer at 1 fps, Qwen3-Embedding-0.6B.
- Latency: StreamScout 1.87 s per OVO question (Qwen3-VL-8B, A100); OASIS 6.52 s end-to-end (A800) plus memory updates; WRWS 5.84 s VTAT (Qwen2.5-VL-7B).
