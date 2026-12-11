"""Tests for knoxlots progress streaming, resume preservation, and fast hashing."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import compile_cells, compile_map


class FastHashing(unittest.TestCase):
    def test_lot_hashes_matches_sha256_in_parallel(self):
        with tempfile.TemporaryDirectory() as tmp:
            lots = Path(tmp)
            expected = {}
            for i in range(12):
                for name in (f"{i}_0.lotheader", f"world_{i}_0.lotpack", f"chunkdata_{i}_0.bin"):
                    data = f"payload-{name}".encode()
                    (lots / name).write_bytes(data)
                    expected[name] = hashlib.sha256(data).hexdigest()
            (lots / "ignored.txt").write_text("skip", encoding="utf-8")
            self.assertEqual(compile_cells.lot_hashes(lots), expected)

    def test_digest_if_changed_skips_reread_when_stat_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.bmp"
            p.write_bytes(b"hello world")
            h1, sig1 = compile_cells.digest_with_stat(p)
            self.assertEqual(h1, hashlib.sha256(b"hello world").hexdigest())

            # Unchanged stat -> must not call digest()
            with mock.patch.object(compile_cells, "digest", side_effect=AssertionError("should not re-hash")):
                h2 = compile_cells.digest_if_changed(p, h1, sig1)
            self.assertEqual(h2, h1)

            # Changed file -> must re-hash and return new digest
            p.write_bytes(b"hello world!!")
            h3 = compile_cells.digest_if_changed(p, h1, sig1)
            self.assertEqual(h3, hashlib.sha256(b"hello world!!").hexdigest())
            self.assertNotEqual(h3, h1)


class ProgressStreamingAndResume(unittest.TestCase):
    def test_run_batch_streams_stdout_progress_chunks(self):
        script = (
            "import sys, time\n"
            "for i in range(1, 5):\n"
            "    print(f'progress {i}/4', flush=True)\n"
            "    time.sleep(0.03)\n"
        )
        seen = []
        buf = [""]

        def on_out(chunk: str):
            buf[0] += chunk
            while "\n" in buf[0]:
                line, buf[0] = buf[0].split("\n", 1)
                if line.startswith("progress "):
                    seen.append(line.strip())

        with mock.patch.object(compile_map, "STOP_POLL_SECONDS", 0.02):
            proc = compile_map._run_batch(
                [sys.executable, "-c", script],
                should_stop=None,
                started=compile_map.time.time(),
                on_stdout=on_out,
            )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(seen, ["progress 1/4", "progress 2/4", "progress 3/4", "progress 4/4"])

    def test_knoxlots_compile_v2_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "knoxlots"
            fake.write_bytes(b"")
            with mock.patch.object(
                subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "2\n", "")
            ):
                self.assertTrue(compile_map._knoxlots_compile_v2(fake))
            # Clear cache for second assertion
            compile_map._V2_CACHE.clear()
            with mock.patch.object(
                subprocess, "run", return_value=subprocess.CompletedProcess([], 2, "", "usage")
            ):
                self.assertFalse(compile_map._knoxlots_compile_v2(fake))


if __name__ == "__main__":
    unittest.main()
