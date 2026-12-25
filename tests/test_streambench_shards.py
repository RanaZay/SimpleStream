"""Sharded StreamBench runs must keep the model chosen with QA_MODEL (it was lost before, so they ran MiniCPM)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from main_experiments.tools import run_progressive_arbitration as rpa


class FakeShard:
    seen = []

    def __init__(self, cmd, **_kwargs):
        FakeShard.seen.append(cmd)
        out = Path(cmd[cmd.index('--output-dir') + 1])
        out.mkdir(parents=True)
        (out / 'streambench_v0_3_smoke_results.json').write_text(json.dumps(dict(config={}, results=[])))

    def wait(self):
        return 0


class ShardCommand(unittest.TestCase):
    def run_with(self, extra, env):
        FakeShard.seen = []
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rpa.subprocess, 'Popen', FakeShard):
            rpa.run_shards(['py', '-m', 'x', '--output-dir', tmp] + extra, env, Path(tmp), 4)
        return FakeShard.seen

    def test_model_reaches_every_shard(self):
        model = 'Qwen/Qwen3.5-4B'
        for cmd in self.run_with(['--qa-model', model], {'QA_MODEL': model}):
            self.assertEqual(cmd[cmd.index('--qa-model') + 1], model)
            self.assertEqual(cmd.count('--output-dir'), 1)

    def test_lost_model_stops_the_run(self):
        with self.assertRaises(ValueError):
            self.run_with([], {'QA_MODEL': 'Qwen/Qwen3.5-4B'})


if __name__ == '__main__':
    unittest.main()
