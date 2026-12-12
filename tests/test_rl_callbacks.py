import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src.rl.callbacks import StepTimerCallback


class TestStepTimerCallback(unittest.TestCase):
    @mock.patch("src.rl.callbacks.time.perf_counter", side_effect=[10.0, 12.5])
    @mock.patch("src.rl.callbacks.print")
    def test_prints_and_writes_each_step(self, mock_print, _):
        with tempfile.TemporaryDirectory() as out_dir:
            cb = StepTimerCallback(out_dir, total_steps_planned=300)
            state = SimpleNamespace(global_step=7)

            cb.on_step_begin(None, state, None)
            cb.on_step_end(None, state, None)

            record = json.loads((Path(out_dir) / "timing_steps.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(record["step"], 7)
            self.assertEqual(record["seconds"], 2.5)
            mock_print.assert_called_once()
            self.assertEqual(mock_print.call_args.args[0], "[timing]")
            self.assertTrue(mock_print.call_args.kwargs["flush"])
