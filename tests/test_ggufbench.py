# -*- coding: utf-8 -*-
"""Tests for ggufbenchbaran - standard library only, a fake llama-cli."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import ggufbenchbaran as cli  # noqa: E402
import runner  # noqa: E402
import telemetry  # noqa: E402

FAKE_LLAMA = ("#!/bin/sh\n"
              "echo 'llama_print_timings: eval time = 100.00 ms / 10 runs "
              "( 10.00 ms per token, 100.00 tokens per second)'\n"
              "exit 0\n")
FAKE_OOM = ("#!/bin/sh\n"
            "echo 'llama_model_load: error loading model: failed to allocate buffer'\n"
            "exit 1\n")


def write(tmp, name, content, executable=False):
    path = os.path.join(tmp, name)
    os.makedirs(os.path.dirname(path) or tmp, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    if executable:
        os.chmod(path, 0o755)
    return path


class TelemetryTests(unittest.TestCase):
    def test_memory_snapshot(self):
        snapshot = telemetry.memory_snapshot()
        self.assertGreater(snapshot["rss_mb"], 0)
        self.assertGreater(snapshot["available_mb"], 0)

    def test_missing_pid_is_zero(self):
        self.assertEqual(telemetry.process_rss_mb(999999), 0.0)

    def test_summarize(self):
        samples = [{"rss_mb": 10, "vram_mb": None, "available_mb": 900},
                   {"rss_mb": 30, "vram_mb": 200, "available_mb": 700},
                   {"rss_mb": 20, "vram_mb": 100, "available_mb": 800}]
        result = telemetry.summarize(samples)
        self.assertEqual(result["peak_rss_mb"], 30)
        self.assertEqual(result["peak_vram_mb"], 200)
        self.assertEqual(result["min_available_mb"], 700)
        self.assertEqual(result["samples"], 3)

    def test_summarize_empty(self):
        result = telemetry.summarize([])
        self.assertEqual(result["peak_rss_mb"], 0.0)
        self.assertIsNone(result["peak_vram_mb"])


class RunnerTests(unittest.TestCase):
    def test_load_suite_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, "a.json", json.dumps(["one", "two"]))
            self.assertEqual(runner.load_suite(path), ["one", "two"])
            path = write(tmp, "b.json", json.dumps(
                {"prompts": [{"prompt": "three"}, "four"]}))
            self.assertEqual(runner.load_suite(path), ["three", "four"])

    def test_parse_tps_takes_the_last(self):
        text = "1.5 tokens per second\n100.00 tokens per second"
        self.assertEqual(runner.parse_tokens_per_second(text), 100.0)
        self.assertIsNone(runner.parse_tokens_per_second("nothing"))

    def test_run_with_telemetry_real_process(self):
        result = runner.run_with_telemetry(
            [sys.executable, "-c", "import time; time.sleep(0.3)"], interval=0.05)
        self.assertEqual(result["exit"], 0)
        self.assertGreaterEqual(len(result["samples"]), 1)
        self.assertGreaterEqual(result["wall_ms"], 0)

    def test_run_case_good(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = write(tmp, "llama", FAKE_LLAMA, executable=True)
            row = runner.run_case(binary, "m.gguf", 4096, "hello")
        self.assertEqual(row["exit"], 0)
        self.assertEqual(row["tps"], 100.0)
        self.assertFalse(row["oom"])
        self.assertFalse(row["timed_out"])

    def test_run_case_oom(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = write(tmp, "llama", FAKE_OOM, executable=True)
            row = runner.run_case(binary, "m.gguf", 16384, "hello")
        self.assertEqual(row["exit"], 1)
        self.assertTrue(row["oom"])

    def _report(self, tmp, binary, contexts):
        suite = write(tmp, "prompts.json", json.dumps(["hello"]))
        prompts = runner.load_suite(suite)
        return runner.run("m.gguf", binary, contexts, prompts, out_dir=tmp)

    def test_run_writes_the_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = write(tmp, "llama", FAKE_LLAMA, executable=True)
            report = self._report(tmp, binary, [4096, 8192])
            self.assertEqual(len(report["rows"]), 2)
            self.assertEqual(report["context_stability"], 1.0)
            with open(report["path"], encoding="utf-8") as fh:
                saved = json.load(fh)
        self.assertEqual(saved["contexts"], [4096, 8192])

    def test_run_stops_a_context_after_oom(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = write(tmp, "llama", FAKE_OOM, executable=True)
            report = self._report(tmp, binary, [4096, 16384])
        self.assertEqual(report["context_stability"], 0.0)
        self.assertEqual(len(report["rows"]), 2)  # one row per context, no crash

    def test_diff_reports_regressions(self):
        baseline = {"rows": [{"ctx": 4096, "prompt": 1, "tps": 100.0,
                              "peak_rss_mb": 800, "oom": False}]}
        candidate = {"rows": [{"ctx": 4096, "prompt": 1, "tps": 80.0,
                               "peak_rss_mb": 900, "oom": True}]}
        result = runner.diff_reports(baseline, candidate)
        severities = {item["severity"] for item in result["findings"]}
        self.assertEqual(severities, {"WARN", "FAIL"})
        self.assertEqual(result["rows"][0]["speed_pct"], -20.0)

    def test_diff_identical_is_clean(self):
        report = {"rows": [{"ctx": 4096, "prompt": 1, "tps": 100.0,
                            "peak_rss_mb": 800, "oom": False}]}
        self.assertEqual(runner.diff_reports(report, report)["findings"], [])


class CliTests(unittest.TestCase):
    def test_run_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = write(tmp, "llama", FAKE_LLAMA, executable=True)
            suite = write(tmp, "prompts.json", json.dumps(["hello"]))
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = cli.main(["run", "--model", "m.gguf", "--llama-bin", binary,
                                 "--suite", suite, "--ctx", "4096", "--out", tmp,
                                 "--json"])
            report = json.loads(buffer.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(report["rows"][0]["tps"], 100.0)

    def test_run_missing_suite_returns_2(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["run", "--model", "m.gguf", "--llama-bin", "x",
                                       "--suite", "/definitely/not/here.json"]), 2)

    def test_diff_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = write(tmp, "base.json", json.dumps({"rows": [
                {"ctx": 4096, "prompt": 1, "tps": 100.0, "peak_rss_mb": 800, "oom": False}]}))
            candidate = write(tmp, "cand.json", json.dumps({"rows": [
                {"ctx": 4096, "prompt": 1, "tps": 90.0, "peak_rss_mb": 900, "oom": True}]}))
            same = write(tmp, "same.json", json.dumps({"rows": [
                {"ctx": 4096, "prompt": 1, "tps": 100.0, "peak_rss_mb": 800, "oom": False}]}))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["diff", "--baseline", baseline,
                                           "--candidate", candidate]), 1)
                self.assertEqual(cli.main(["diff", "--baseline", baseline,
                                           "--candidate", same]), 0)


if __name__ == "__main__":
    unittest.main()
