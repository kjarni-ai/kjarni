"""Tests for test_report.py: the lines each runner prints, and what the
report makes of them."""
import unittest

import test_report as r

LOG = """\
test registry_decoders_match_pytorch_on_the_cpu ... qwen2.5-0.5b-instruct    Cpu f32 vs transformers: worst 2.19e-5, 96 greedy tokens matched, 0 failure(s)
gpt2                     Wgpu f32 vs transformers: worst 1.37e-4, 64 greedy tokens matched, 2 failure(s)
qwen3.5-27b              Cpu: not tested in float32: needs about 108 GB of memory, this machine has 64 GB
qwen3.5-4b               Wgpu: not tested in float32: too large for this GPU (Failed to load model 'x': out of GPU memory)
qwen3.5-27b              Wgpu: not tested in GGUF: needs about 38 GB of GPU memory; splitting its layers between GPU and CPU is #202 (Failed to load model)
qwen3.5-35b-a3b          Cpu GGUF vs llama.cpp: worst 5.52e-1, 96 greedy tokens matched, 0 failure(s)
skipping: no AVX2 on this CPU
skipping q4_k test: model not downloaded
--- SKIP: TestChat (0.00s)
test foo::bar ... FAILED
--- FAIL: TestEmbed (1.20s)
"""


class Report(unittest.TestCase):
    def setUp(self):
        self.logs = [("test-release", LOG)]

    def test_parity_lines_fill_the_table(self):
        t = r.parity(self.logs)
        self.assertEqual(t["qwen2.5-0.5b-instruct"][("Cpu", "f32")]["status"], "pass")
        self.assertEqual(t["qwen2.5-0.5b-instruct"][("Cpu", "f32")]["tokens"], 96)
        self.assertEqual(t["gpt2"][("Wgpu", "f32")]["status"], "FAIL")
        self.assertEqual(t["qwen3.5-35b-a3b"][("Cpu", "GGUF")]["reference"], "llama.cpp")

    def test_not_tested_keeps_the_reason_without_the_error(self):
        t = r.parity(self.logs)
        gpu = t["qwen3.5-27b"][("Wgpu", "GGUF")]
        self.assertEqual(gpu["status"], "not tested")
        self.assertTrue(gpu["why"].startswith("needs about 38 GB"))
        self.assertNotIn("Failed to load", gpu["why"])
        self.assertEqual(t["qwen3.5-4b"][("Wgpu", "f32")]["why"], "too large for this GPU")
        self.assertEqual(t["qwen3.5-27b"][("Cpu", "f32")]["why"],
                         "needs about 108 GB of memory, this machine has 64 GB")

    def test_hardware_skips_are_listed_and_others_fail(self):
        machine, unexpected = r.skips(self.logs)
        self.assertEqual(machine, ["test-release: skipping: no AVX2 on this CPU"])
        self.assertIn("test-release: skipping q4_k test: model not downloaded", unexpected)
        self.assertIn("test-release: --- SKIP: TestChat (0.00s)", unexpected)
        self.assertFalse(any("not tested in" in s for s in machine + unexpected))

    def test_failures_from_cargo_and_go(self):
        self.assertEqual(r.failures(self.logs), ["test-release: TestEmbed", "test-release: foo::bar"])

    def test_scrub_removes_home(self):
        import os
        self.assertEqual(r.scrub(os.path.expanduser("~") + "/x"), "~/x")


if __name__ == "__main__":
    unittest.main()
