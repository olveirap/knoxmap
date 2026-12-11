"""Dynamic upper-bound and stall timeouts for knoxlots compilation."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from knoxbuild import mapstate
from tools import compile_map
from web import forecast


class CompileUpperBoundForecast(unittest.TestCase):
    def _town(self, where: Path, name: str, tiles: int, compile_s: float | None = None):
        folder = where / name
        folder.mkdir()
        (folder / f"{name}_info.json").write_text(
            json.dumps({"width_tiles": tiles, "height_tiles": 1}), encoding="utf-8"
        )
        if compile_s is not None:
            mapstate.stamp(str(folder), "compile", version="1.0", took=compile_s)
        return folder

    def test_upper_bound_uses_max_rate_not_median(self):
        with tempfile.TemporaryDirectory() as tmp:
            where = Path(tmp)
            self._town(where, "fast", 100, 100.0)    # 1 s/tile
            self._town(where, "mid", 100, 200.0)     # 2 s/tile
            self._town(where, "slow", 100, 500.0)    # 5 s/tile (max)
            target = self._town(where, "big", 1000)
            got = forecast.compile_upper_bound(target)
            # Max rate 5.0 * 1000 tiles * safety factor (>= 2.0)
            self.assertIsNotNone(got)
            self.assertGreaterEqual(got, 5000.0 * forecast.COMPILE_TIMEOUT_SAFETY)

    def test_upper_bound_returns_none_without_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = self._town(Path(tmp), "first", 1000)
            self.assertIsNone(forecast.compile_upper_bound(target))

    def test_knoxlots_timeout_scales_with_forecast_and_cell_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            where = Path(tmp)
            self._town(where, "prev", 100, 100.0)    # 1 s/tile
            target = self._town(where, "huge", 10000)
            # Forecast upper bound is 10000 * 1.0 * safety > BATCH_TIMEOUT
            t = compile_map.knoxlots_timeout(target, cells=100)
            self.assertGreater(t, compile_map.BATCH_TIMEOUT)
            self.assertGreaterEqual(t, 10000.0 * forecast.COMPILE_TIMEOUT_SAFETY)

    def test_knoxlots_timeout_falls_back_to_cell_count_without_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = self._town(Path(tmp), "first_huge", 10000)
            t = compile_map.knoxlots_timeout(target, cells=33666)
            self.assertGreaterEqual(t, 33666 * compile_map.KNOXLOTS_SECONDS_PER_CELL)
            self.assertEqual(compile_map.knoxlots_timeout(target, cells=10), compile_map.BATCH_TIMEOUT)


class StallTimeout(unittest.TestCase):
    def test_run_batch_times_out_when_stalled_without_progress(self):
        cmd = [sys.executable, "-c", "import time; time.sleep(5)"]
        with mock.patch.object(compile_map, "STOP_POLL_SECONDS", 0.05):
            with self.assertRaises(subprocess.TimeoutExpired):
                compile_map._run_batch(
                    cmd,
                    should_stop=None,
                    started=compile_map.time.time(),
                    timeout=30.0,
                    stall_timeout=0.15,
                    progress=lambda: 0,
                )

    def test_run_batch_does_not_stall_while_progress_advances(self):
        cmd = [sys.executable, "-c", "import time; time.sleep(0.35)"]
        counter = [0]

        def advancing():
            counter[0] += 1
            return counter[0]

        with mock.patch.object(compile_map, "STOP_POLL_SECONDS", 0.05):
            proc = compile_map._run_batch(
                cmd,
                should_stop=None,
                started=compile_map.time.time(),
                timeout=30.0,
                stall_timeout=0.15,
                progress=advancing,
            )
        self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
