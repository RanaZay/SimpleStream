"""read_same_frames returns the frames that OASIS's stream.py gets from torchvision's read_video."""
import importlib.util
import shutil
import subprocess
import warnings
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('av')
io = pytest.importorskip('torchvision.io')
if not hasattr(io, 'read_video') or not shutil.which('ffmpeg'):
    pytest.skip('needs read_video and ffmpeg', allow_module_level=True)

SCRIPT = Path(__file__).resolve().parents[1] / 'main_experiments/tools/oasis_official/run_official.py'
spec = importlib.util.spec_from_file_location('run_official', SCRIPT)
run_official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_official)


def pick(read, path, fps):
    """The lines of _read_video_torchvision in their stream.py."""
    video, _, info = read(path, pts_unit='sec', output_format='TCHW')
    total, video_fps = video.size(0), info['video_fps']
    idx = torch.linspace(0, total - 1, int(total / video_fps * fps)).round().long()
    return total, video_fps, video[idx]


@pytest.mark.parametrize('case', ['bframes', 'cut', 'audio_offset'])
def test_same_frames(tmp_path, case):
    path = str(tmp_path / 'v.mp4')
    extra = ['-movflags', 'frag_keyframe+empty_moov'] if case == 'cut' else []
    if case == 'audio_offset':
        extra = ['-output_ts_offset', '1.3']
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=322x182:rate=25:duration=12', '-f', 'lavfi',
                    '-i', 'sine=duration=12', '-c:v', 'libx264', '-bf', '3', '-g', '50', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
                    *extra, path], check=True)
    if case == 'cut':  # a damaged file: only the first part can be decoded
        data = Path(path).read_bytes()
        Path(path).write_bytes(data[:len(data) * 6 // 10])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a = pick(io.read_video, path, 2.0)
    b = pick(run_official.read_same_frames, path, 2.0)
    assert a[:2] == b[:2] and a[0] > 100
    assert a[2].shape == b[2].shape and a[2].dtype == b[2].dtype and torch.equal(a[2], b[2])
